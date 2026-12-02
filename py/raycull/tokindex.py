"""Índice a nivel de token (estilo indexador de DSA) para las capas de memoria.

c_t = φ([k_t, k_{t-1}])  ∈ R^d   (claves pre-RoPE; el par causal codifica el bigrama → cabezas de inducción)
z   = ψ(q_grupo)          ∈ R^d   (las G consultas pre-RoPE del grupo KV, concatenadas)
puntuación(t) = z · c_t ;  puntuación(bloque) = max_{t∈bloque} z · c_t   (bloques de S = 16)

Entrenamiento por destilación de la atención real del profesor:
  KL por token (distribución sobre los tokens lejanos) + KL por bloque (S=16, reducción max).
"""
from __future__ import annotations

import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .indexer import BMLP
from .runner import rope_apply
from .sparse import SINK, unrope
from .teacher import W_LOCAL as W

DEV = "cuda"


def with_prev(k):
    """k [..., N, hd] -> [..., N, 2·hd] = [k_t, k_{t-1}] (k_{-1} = 0)."""
    prev = F.pad(k[..., :-1, :], (0, 0, 1, 0))
    return torch.cat([k, prev], -1)


class TokIndex(nn.Module):
    def __init__(self, U: int, d: int, hd: int = 64, G: int = 7, hidden: int = 256):
        super().__init__()
        self.U, self.d = U, d
        self.phi = BMLP(U, 2 * hd, hidden, d)
        self.psi = BMLP(U, G * hd, hidden, d)
        self.log_tau = nn.Parameter(torch.full((U, 1, 1), math.log(0.5)))
        for n, dim in (("k", 2 * hd), ("q", G * hd)):
            self.register_buffer(f"{n}_mu", torch.zeros(U, 1, dim))
            self.register_buffer(f"{n}_sd", torch.ones(U, 1, dim))

    def codes(self, kk):  # kk [U, N, 2hd] -> [U, N, d]
        return self.phi((kk - self.k_mu) / self.k_sd)

    def queries(self, q):  # q [U, Q, G*hd] -> [U, Q, d]
        return self.psi((q - self.q_mu) / self.q_sd)


def unit_data(rec, layers, nkv=None):
    """Del registro de extracción (24 capas) toma las capas `layers` → U = len(layers)·nkv unidades."""
    nkv = nkv or rec.get("nkv", 2)
    all_layers = rec["layers"]
    li = [all_layers.index(l) for l in layers]
    keys = rec["keys"][li]  # [L, nkv, N, hd]
    L, _, N, hd = keys.shape
    q = rec["q"][:, li]  # [Q, L, nq, hd]
    Q, _, nq, _ = q.shape
    G = nq // nkv
    return {
        "keys": keys.reshape(L * nkv, N, hd),
        "q": q.view(Q, L, nkv, G, hd).permute(1, 2, 0, 3, 4).reshape(L * nkv, Q, G * hd),
        "qh": q.view(Q, L, nkv, G, hd).permute(1, 2, 3, 0, 4).reshape(L * nkv, G, Q, hd),  # por cabeza
        "pos": rec["pos"], "yarn": rec["yarn"],
        "theta": rec.get("theta", 1e6), "orig_max": rec.get("orig_max", 32768),
        "rope_scaling": rec.get("rope_scaling"),
    }


@torch.no_grad()
def teacher_tokens(u, S, chunk=0):
    """Distribución del profesor sobre tokens lejanos [U, Q, N] y masa lejana [U, Q] (por grupos de unidades).
    Con `chunk <= 0` ajusta automáticamente el micro-lote de unidades para acotar VRAM a ~256 MiB en cualquier G/NKV."""
    keys_all = u["keys"]
    U, N, hd = keys_all.shape
    if chunk <= 0:
        G, Q = u["qh"].shape[1], u["qh"].shape[2]
        bytes_per_u = max(1, 2 * G * Q * N * 4)
        chunk = max(1, min(U, (256 << 20) // bytes_per_u))
    pos = u["pos"].to(DEV)
    s = torch.arange(N, device=DEV)
    causal = s[None, :] <= pos[:, None]  # [Q, N]
    nf = ((pos + 1 - W) // S).clamp_min(0)
    far = (s[None, :] >= SINK) & (s[None, :] < nf[:, None] * S)  # [Q, N]
    out = []
    th, om, rs = u.get("theta", 1e6), u.get("orig_max", 32768), u.get("rope_scaling")
    for a in range(0, U, chunk):
        keys = keys_all[a:a + chunk].to(DEV).float()
        kp = rope_apply(keys, torch.arange(N), u["yarn"], th, om, rope_scaling=rs)
        qp = rope_apply(u["qh"][a:a + chunk].to(DEV).float(), pos, u["yarn"], th, om, rope_scaling=rs)  # [u, G, Q, hd]
        lg = torch.einsum("ugqd,und->ugqn", qp, kp) / hd**0.5
        p = torch.softmax(lg.masked_fill(~causal[None, None], -float("inf")), -1).mean(1)  # [u, Q, N]
        out.append(p * far[None])
        del lg, kp, qp
    pf = torch.cat(out, 0)
    return pf, pf.sum(-1), far


def train_tok(units, d, S=16, epochs=20, lr=2e-3, seed=0, log=print, cache_teacher=True):
    """cache_teacher=False recalcula la atención del profesor en cada paso (barato en GPU) en vez de guardar
    [U, Q, N] fp16 por secuencia en RAM (~90 MB por secuencia de 32K con U=28)."""
    torch.manual_seed(seed)
    U, _, hd = units[0]["keys"].shape
    G = units[0]["q"].shape[-1] // hd
    model = TokIndex(U, d, hd=hd, G=G).to(DEV)
    with torch.no_grad():
        kk = torch.cat([with_prev(u["keys"])[:, ::8].float() for u in units[:30]], 1).to(DEV)  # .float() copia solo el submuestreo
        qq = torch.cat([u["q"].float() for u in units[:30]], 1).to(DEV)
        model.k_mu.copy_(kk.mean(1, keepdim=True)); model.k_sd.copy_(kk.std(1, keepdim=True) + 1e-3)
        model.q_mu.copy_(qq.mean(1, keepdim=True)); model.q_sd.copy_(qq.std(1, keepdim=True) + 1e-3)
    n_val = max(4, len(units) // 10)
    rng = random.Random(seed)
    order_all = list(range(len(units)))
    rng.shuffle(order_all)
    va, tr = order_all[:n_val], order_all[n_val:]
    tcache = {}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(tr), pct_start=0.1)
    t0 = time.time()

    def step(i, train=True):
        u = units[i]
        if not cache_teacher:
            pf, fm, far = teacher_tokens(u, S)
        else:
            if i not in tcache:
                pf, fm, far = teacher_tokens(u, S)
                tcache[i] = (pf.half().cpu(), fm.cpu(), far.cpu())
            pf, fm, far = (x.to(DEV) for x in tcache[i])
        pf = pf.float()
        keys = u["keys"].to(DEV).float()
        N = keys.shape[1]
        c = model.codes(with_prev(keys))  # [U, N, d]
        z = model.queries(u["q"].to(DEV).float())  # [U, Q, d]
        sc = torch.einsum("uqd,und->uqn", z, c)  # [U, Q, N]
        tau = model.log_tau.exp()
        ok = fm > 1e-4
        neg = -1e9
        # KL por token
        P = pf / fm.clamp_min(1e-6).unsqueeze(-1)
        lq = F.log_softmax((sc / tau).masked_fill(~far[None], neg), -1)
        kl_t = (P * (torch.log(P.clamp_min(1e-9)) - lq)).masked_fill(~far[None], 0).sum(-1)
        # KL por bloque (S, reducción max)
        NB = N // S
        Pb = P[..., : NB * S].reshape(U, -1, NB, S).sum(-1)
        farb = far[:, : NB * S].reshape(-1, NB, S).any(-1)
        sb = sc[..., : NB * S].reshape(U, -1, NB, S).amax(-1)
        lqb = F.log_softmax((sb / tau).masked_fill(~farb[None], neg), -1)
        kl_b = (Pb * (torch.log(Pb.clamp_min(1e-9)) - lqb)).masked_fill(~farb[None], 0).sum(-1)
        w = fm * ok
        loss = ((kl_t + kl_b) * w).sum() / w.sum().clamp_min(1e-6)
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            return float(loss)
        # recall de masa al 2 % por bloques S
        nfb = farb.sum(-1)
        Kq = (nfb.float() * 0.02).round().clamp_min(1).long()
        rank = sb.masked_fill(~farb[None], -float("inf")).argsort(-1, descending=True).argsort(-1)
        sel = (rank < Kq[None, :, None]) & farb[None]
        return float(((Pb * sel).sum(-1)[ok]).mean())

    for ep in range(epochs):
        rng.shuffle(tr)
        tot = sum(step(i) for i in tr) / len(tr)
        if ep % 4 == 0 or ep == epochs - 1:
            with torch.no_grad():
                rec = sum(step(i, False) for i in va) / len(va)
            log(f"  [tok d={d}] época {ep}: KL={tot:.3f} | val recall-masa@2% (S={S}) = {rec:.3f} ({time.time() - t0:.0f}s)")
    return model


class TokIndexInfer:
    """Inferencia: códigos por token del prefijo (fp16 o int8 por token) y puntuación max por bloque."""

    def __init__(self, model: TokIndex, layers, nkv=2, G=7, S=16, int8=False, pre=None, keep_diag=0.05, Sp=64, bits=8):
        """pre: fracción de bloques de 64 tokens que deja pasar el prefiltro (cota min/max de los códigos
        de cada bloque de 64, que acota por arriba el máximo de z·c_t). None = sin prefiltro."""
        self.mdl, self.layers, self.nkv, self.G, self.S, self.int8 = model, list(layers), nkv, G, S, int8
        self.pre, self.keep_diag, self.Sp, self.bits = pre, keep_diag, Sp, bits
        self.codes, self.bnd = {}, {}
        self.diag = []  # recall del prefiltro respecto a la selección sin prefiltro

    def _u(self, l, g):
        return self.layers.index(l) * self.nkv + g

    def _mlp(self, bm, u, x, mu, sd):
        x = (x - mu[u]) / sd[u]
        return F.gelu(x @ bm.w1[u] + bm.b1[u]) @ bm.w2[u] + bm.b2[u]

    @torch.no_grad()
    def build(self, m, P, layers=None):
        self.codes, self.bnd = {}, {}
        NB = (P // 64) * 64 // self.S  # múltiplo de 64 tokens (el resto cae en la ventana local)
        for l in self.layers:
            kpre = unrope(m, m.cache_k[l, :, : NB * self.S])  # [nkv, N, hd]
            cs = []
            for g in range(self.nkv):
                u = self._u(l, g)
                c = self._mlp(self.mdl.phi, u, with_prev(kpre[g]), self.mdl.k_mu, self.mdl.k_sd)  # [N, d]
                if self.int8:  # cuantización simétrica por token a `bits` bits (8 o 4)
                    qmax = 2 ** (self.bits - 1) - 1
                    sc = c.abs().amax(-1, keepdim=True).clamp_min(1e-6) / qmax
                    c = (c / sc).round().clamp(-qmax, qmax) * sc
                cs.append(c.half())
            self.codes[l] = torch.stack(cs)  # [nkv, N, d]
            cb = self.codes[l].float().view(self.nkv, -1, self.Sp, cs[0].shape[-1])
            self.bnd[l] = (cb.amin(2), cb.amax(2))  # [nkv, NBp, d]

    @torch.no_grad()
    def scores(self, l, q_pre, nf=None):
        c = self.codes[l]
        nkv, N, d = c.shape
        nq, C, hd = q_pre.shape
        out = []
        for g in range(nkv):
            qg = q_pre[g * self.G:(g + 1) * self.G].float().permute(1, 0, 2).reshape(C, self.G * hd)
            z = self._mlp(self.mdl.psi, self._u(l, g), qg, self.mdl.q_mu, self.mdl.q_sd)  # [C, d]
            st = z @ c[g].float().T  # [C, N]
            sb = st.view(C, N // self.S, self.S).amax(-1)  # [C, NB16]
            if self.pre is not None and nf is not None:
                sb = self._prefilter(l, g, z, sb, nf)
            out.append(sb)
        return torch.stack(out)  # [nkv, C, NB]

    def _prefilter(self, l, g, z, sb, nf):
        """Deja solo los bloques de 16 dentro del `pre` mejor (por cota) de los bloques de 64 candidatos."""
        mn, mx = (x[g] for x in self.bnd[l])  # [NB64, d]
        C, NB16 = sb.shape
        NB64 = mn.shape[0]
        r = self.Sp // self.S
        bound = torch.maximum(z[:, None, :] * mn[None], z[:, None, :] * mx[None]).sum(-1)  # [C, NB64]
        nf64 = (nf + r - 1) // r
        b64 = torch.arange(NB64, device=sb.device)
        cand64 = (b64[None, :] >= SINK // self.Sp) & (b64[None, :] < nf64[:, None])
        nc = cand64.sum(-1)
        Pq = torch.minimum((nc.float() * self.pre).round().clamp_min(1).long(), nc)
        rank = bound.masked_fill(~cand64, -float("inf")).argsort(-1, descending=True).argsort(-1)
        keep64 = (rank < Pq[:, None]) & cand64
        mask16 = keep64.repeat_interleave(r, dim=1)[:, :NB16]
        # diagnóstico: fracción de la selección sin prefiltro (top keep_diag) que sobrevive al prefiltro
        b16 = torch.arange(NB16, device=sb.device)
        cand16 = (b16[None, :] >= 64 // self.S) & (b16[None, :] < nf[:, None])
        n16 = cand16.sum(-1)
        K = (n16.float() * self.keep_diag).round().clamp_min(1).long()
        rk = sb.masked_fill(~cand16, -float("inf")).argsort(-1, descending=True).argsort(-1)
        full = (rk < K[:, None]) & cand16
        ok = n16 > 0
        if ok.any():
            self.diag.append(float(((full & mask16).sum(-1)[ok].float() / full.sum(-1)[ok].clamp_min(1)).mean()))
        return sb.masked_fill(~mask16, -float("inf"))
