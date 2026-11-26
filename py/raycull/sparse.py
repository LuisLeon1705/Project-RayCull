"""Atención podada por capa dentro del modelo (Fase 1).

Para cada consulta en la posición t, una capa podada atiende a:
  · bloque sumidero [0, S)                          (siempre)
  · región local [n_far(t)·S, t]                    (ventana ≥ W, siempre)
  · K bloques lejanos elegidos entre los candidatos 1 ≤ b < n_far(t)
Modos por capa: 'dense' (sin poda), 'local' (K = 0), 'index' (índice aprendido d=8),
'oracle' (top-K por masa real de atención del grupo KV).
"""
from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn.functional as F

from .qwen import rotate_half
from .teacher import S_BLOCK as S
from .teacher import W_LOCAL as W


def unrope(m, k_post: torch.Tensor, start: int = 0):
    """Invierte RoPE (con el YaRN actual): k_post [nkv, T, hd] -> pre-RoPE fp32."""
    pos = torch.arange(start, start + k_post.shape[1], device=k_post.device)
    cos, sin = m.cos_sin(pos)
    y = k_post.float()
    return (y * cos - rotate_half(y) * sin) / (m.att_factor**2)


class D8Index:
    """Cota min/max aprendida en d dims (pesos de un Indexer entrenado con U = 24 capas × nkv)."""

    def __init__(self, indexer, nkv: int, G: int):
        self.ix, self.nkv, self.G = indexer, nkv, G
        self.reps = {}

    def _phi(self, u, x):
        p = self.ix.phi
        x = (x - self.ix.k_mu[u]) / self.ix.k_sd[u]
        return F.gelu(x @ p.w1[u] + p.b1[u]) @ p.w2[u] + p.b2[u]

    def _psi(self, u, x):
        p = self.ix.psi
        x = (x - self.ix.q_mu[u]) / self.ix.q_sd[u]
        return F.gelu(x @ p.w1[u] + p.b1[u]) @ p.w2[u] + p.b2[u]

    @torch.no_grad()
    def build(self, m, P: int, layers):
        """Representación de los bloques completos del prefijo [0, P) para cada capa."""
        self.reps = {}
        NB = P // S
        for l in layers:
            kpre = unrope(m, m.cache_k[l, :, : NB * S])  # [nkv, NB*S, hd]
            mn, mx = [], []
            for g in range(self.nkv):
                z = self._phi(l * self.nkv + g, kpre[g]).view(NB, S, -1)
                mn.append(z.amin(1))
                mx.append(z.amax(1))
            self.reps[l] = (torch.stack(mn), torch.stack(mx))  # [nkv, NB, d]

    @torch.no_grad()
    def scores(self, l, q_pre):
        """q_pre [nq, C, hd] -> puntuación [nkv, C, NB]."""
        mn, mx = self.reps[l]
        nq, C, hd = q_pre.shape
        out = []
        for g in range(self.nkv):
            qg = q_pre[g * self.G:(g + 1) * self.G].float().permute(1, 0, 2).reshape(C, self.G * hd)
            pp = self._psi(l * self.nkv + g, qg)
            d = mn.shape[-1]
            qv, thr = pp[:, :d], pp[:, d]
            b = torch.maximum(qv[:, None, :] * mn[g][None], qv[:, None, :] * mx[g][None]).sum(-1)
            out.append(b - thr[:, None])
        return torch.stack(out)


SINK = 64  # tokens sumidero iniciales, siempre residentes


class Policy:
    """Máscara de atención podada. `S` = granularidad de selección (64 o 16 tokens).
    Registra la fracción de tokens atendidos y el solapamiento de la selección entre consultas
    consecutivas (|S_t ∩ S_t-1| / |S_t| y acierto contra la unión de las 4 anteriores)."""

    def __init__(self, m, modes: dict, keep: float, index=None, S: int = 64):
        self.m, self.modes, self.keep, self.index, self.S = m, modes, keep, index, S
        self.att = defaultdict(list)  # capa -> fracción de tokens atendidos
        self.ov1 = defaultdict(list)
        self.ov4 = defaultdict(list)
        self.hist = {}  # (capa) -> últimas selecciones [k, nkv, NB]
        self.quest = {}

    def _overlap(self, l, sel):
        """sel [nkv, C, NB] de consultas consecutivas."""
        rows = sel.permute(1, 0, 2)  # [C, nkv, NB]
        prev = self.hist.get(l)
        if prev is not None:
            nb = max(prev.shape[-1], rows.shape[-1])
            pad = lambda x: torch.nn.functional.pad(x, (0, nb - x.shape[-1]))  # noqa: E731
            rows = torch.cat([pad(prev), pad(rows)], 0)
            n_prev = prev.shape[0]
        else:
            n_prev = 0
        r = rows.float()
        for i in range(max(1, n_prev), r.shape[0]):
            cur = r[i]
            tot = cur.sum().clamp_min(1)
            self.ov1[l].append(float((cur * r[i - 1]).sum() / tot))
            if i >= 4:
                self.ov4[l].append(float((cur * r[i - 4:i].amax(0)).sum() / tot))
        self.hist[l] = rows[-4:].clone()

    @torch.no_grad()
    def __call__(self, l, q_pre, q_post, start, end):
        mode = self.modes.get(l, "dense")
        if mode == "dense":
            return None
        m, S = self.m, self.S
        dev = q_post.device
        nq, C, hd = q_post.shape
        nkv = m.nkv
        G = nq // nkv
        t = torch.arange(start, end, device=dev)
        nf = ((t + 1 - W) // S).clamp_min(0)  # [C] bloques lejanos completos
        pos = torch.arange(end, device=dev)
        allow = (pos[None, :] < SINK) | ((pos[None, :] >= nf[:, None] * S) & (pos[None, :] <= t[:, None]))  # [C, end]
        allow = allow.unsqueeze(0).expand(nkv, C, end).clone()
        NBc = int(nf.max())
        b0 = SINK // S
        if mode != "local" and NBc > b0:
            b = torch.arange(NBc, device=dev)
            cand = (b[None, :] >= b0) & (b[None, :] < nf[:, None])  # [C, NBc]
            if mode == "tok":
                sc = self.index.scores(l, q_pre, nf)[..., :NBc]
            elif mode == "index":
                sc = self.index.scores(l, q_pre)[..., :NBc]
            elif mode == "quest":  # cota de Quest: min/max por canal de las claves post-RoPE del bloque
                if l not in self.quest or self.quest[l][0].shape[1] < NBc:
                    kb = m.cache_k[l, :, : NBc * S].float().view(nkv, NBc, S, hd)
                    self.quest[l] = (kb.amin(2), kb.amax(2))
                mn, mx = (x[:, :NBc] for x in self.quest[l])
                sc = torch.empty(nkv, C, NBc, device=dev)
                for g in range(nkv):
                    qg = q_post[g * G:(g + 1) * G].float()  # [G, C, hd]
                    bnd = torch.maximum(qg[:, :, None, :] * mn[g][None, None], qg[:, :, None, :] * mx[g][None, None])
                    sc[g] = bnd.sum(-1).amax(0)
            else:  # oráculo: masa real del grupo KV sobre cada bloque
                K = m.cache_k[l, :, :end].float()
                sc = torch.empty(nkv, C, NBc, device=dev)
                causal = pos[None, :] <= t[:, None]
                for g in range(nkv):
                    lg = torch.einsum("hcd,td->hct", q_post[g * G:(g + 1) * G].float(), K[g]) / hd**0.5
                    p = torch.softmax(lg.masked_fill(~causal[None], -float("inf")), -1).mean(0)  # [C, end]
                    sc[g] = p[:, : NBc * S].reshape(C, NBc, S).sum(-1)
            s = sc.masked_fill(~cand[None], -float("inf"))
            nc = cand.sum(-1)
            Kq = torch.minimum((nc.float() * self.keep).round().clamp_min(1).long(), nc)
            rank = s.argsort(-1, descending=True).argsort(-1)
            sel = (rank < Kq[None, :, None]) & cand[None]
            allow[..., : NBc * S] |= sel.repeat_interleave(S, dim=-1)
            self._overlap(l, sel)
        self.att[l].append(float((allow.float().sum(-1) / (t + 1)[None]).mean()))
        return allow.repeat_interleave(G, dim=0).unsqueeze(0)
