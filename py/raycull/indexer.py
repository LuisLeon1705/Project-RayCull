"""Indexadores aprendidos del ping (esfera 3D, cápsula 3D, producto escalar d=8/16) y su entrenamiento.

Una "unidad" = (capa de memoria, cabeza KV). Todas las unidades se entrenan en lote con pesos
independientes ([U, ...]). Entradas: claves pre-RoPE de la unidad (hd=64) y las G=7 consultas
pre-RoPE del grupo (concatenadas, 448).

Puntuación de bloque = margen dentro del ping, máximo sobre V volúmenes:
  esfera : m = r + rb - |c - p|                 (c, rb: esfera envolvente de los puntos del bloque)
  cápsula: m = r + rb - dist(c, segmento p→p+v)
  dot-d  : m = Σ_c max(q_c·min_c, q_c·max_c) - thr   (cota tipo Quest en el espacio aprendido)
El ranking usa m; el ping está vacío si max_b m < 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

S = 64


@dataclass
class Cfg:
    kind: str  # sphere | capsule | dot
    V: int = 1  # volúmenes por unidad
    d: int = 3  # dimensión del espacio (3 para esfera/cápsula)
    hidden: int = 256

    @property
    def name(self):
        return f"{self.kind}{self.d}_V{self.V}" if self.kind == "dot" else f"{self.kind}3_V{self.V}"

    @property
    def n_ping(self):  # parámetros de ping por volumen
        return {"sphere": 4, "capsule": 7, "dot": self.d + 1}[self.kind]


class BMLP(nn.Module):
    """MLP de 2 capas con pesos independientes por unidad: x [U, ..., i] -> [U, ..., o]."""

    def __init__(self, U, i, h, o):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(U, i, h) / math.sqrt(i))
        self.b1 = nn.Parameter(torch.zeros(U, 1, h))
        self.w2 = nn.Parameter(torch.randn(U, h, o) / math.sqrt(h))
        self.b2 = nn.Parameter(torch.zeros(U, 1, o))

    def forward(self, x):
        sh = x.shape
        x = x.reshape(sh[0], -1, sh[-1])
        y = torch.bmm(F.gelu(torch.bmm(x, self.w1) + self.b1), self.w2) + self.b2
        return y.reshape(*sh[:-1], y.shape[-1])


class Indexer(nn.Module):
    def __init__(self, cfg: Cfg, U: int, hd: int = 64, G: int = 7):
        super().__init__()
        self.cfg, self.U = cfg, U
        self.phi = BMLP(U, hd, cfg.hidden, cfg.V * cfg.d)
        self.psi = BMLP(U, G * hd, cfg.hidden, cfg.V * cfg.n_ping)
        self.log_tau = nn.Parameter(torch.full((U, 1, 1), math.log(0.1)))
        self.register_buffer("k_mu", torch.zeros(U, 1, hd))
        self.register_buffer("k_sd", torch.ones(U, 1, hd))
        self.register_buffer("q_mu", torch.zeros(U, 1, G * hd))
        self.register_buffer("q_sd", torch.ones(U, 1, G * hd))

    # ---- representación de bloques (una vez por secuencia) ----
    def blocks(self, keys):
        """keys [U, N, hd] -> dict de tensores [U, NB, V, ...]."""
        c = self.cfg
        U, N, _ = keys.shape
        NB = N // S
        z = self.phi((keys[:, : NB * S] - self.k_mu) / self.k_sd).view(U, NB, S, c.V, c.d)
        if c.kind == "dot":
            return {"mn": z.amin(2), "mx": z.amax(2), "feat": z.mean(2)}
        z = torch.tanh(z)
        ctr = z.mean(2)  # [U, NB, V, 3]
        rb = (z - ctr.unsqueeze(2)).norm(dim=-1).amax(2)  # [U, NB, V]
        return {"ctr": ctr, "rb": rb, "feat": ctr}

    # ---- márgenes de bloque para un lote de consultas ----
    def margins(self, q, blk):
        """q [U, Q, G*hd] -> márgenes [U, Q, NB] (máximo sobre volúmenes)."""
        c = self.cfg
        U, Q, _ = q.shape
        pp = self.psi((q - self.q_mu) / self.q_sd).view(U, Q, c.V, c.n_ping)
        if c.kind == "dot":
            qv, thr = pp[..., : c.d], pp[..., c.d]  # [U,Q,V,d], [U,Q,V]
            mn, mx = blk["mn"], blk["mx"]  # [U,NB,V,d]
            b = torch.maximum(torch.einsum("uqvd,ubvd->uqbvd", qv, mn), torch.einsum("uqvd,ubvd->uqbvd", qv, mx))
            m = b.sum(-1) - thr.unsqueeze(2)
        else:
            p = torch.tanh(pp[..., :3])
            r = F.softplus(pp[..., 3])
            ctr, rb = blk["ctr"], blk["rb"]  # [U,NB,V,3], [U,NB,V]
            w = ctr.unsqueeze(1) - p.unsqueeze(2)  # [U,Q,NB,V,3]
            if c.kind == "capsule":
                v = torch.tanh(pp[..., 4:7]).unsqueeze(2)  # [U,Q,1,V,3]
                t = ((w * v).sum(-1) / (v * v).sum(-1).clamp_min(1e-6)).clamp(0, 1)
                w = w - t.unsqueeze(-1) * v
            dist = (w.pow(2).sum(-1) + 1e-9).sqrt()
            m = r.unsqueeze(2) + rb.unsqueeze(1) - dist
        return m.amax(-1)

    def set_norm(self, keys_list, q_list):
        k = torch.cat(keys_list, 1).float()
        q = torch.cat(q_list, 1).float()
        self.k_mu.copy_(k.mean(1, keepdim=True))
        self.k_sd.copy_(k.std(1, keepdim=True) + 1e-3)
        self.q_mu.copy_(q.mean(1, keepdim=True))
        self.q_sd.copy_(q.std(1, keepdim=True) + 1e-3)


def vicreg(feat, gamma):
    """feat [U, NB, V, d]: varianza ≥ gamma por eje + covarianzas fuera de la diagonal → 0."""
    U, NB, V, d = feat.shape
    x = feat.permute(0, 2, 1, 3).reshape(U * V, NB, d)
    x = x - x.mean(1, keepdim=True)
    std = (x.var(1) + 1e-4).sqrt()
    l_var = F.relu(gamma - std).mean()
    cov = torch.bmm(x.transpose(1, 2), x) / max(NB - 1, 1)
    off = cov - torch.diag_embed(torch.diagonal(cov, dim1=1, dim2=2))
    l_cov = off.pow(2).sum((1, 2)).mean() / d
    return l_var, l_cov


def losses(model, keys, q, A, far, cand, eps_far=0.05, gamma=0.3):
    """keys [U,N,hd], q [U,Q,G*hd], A [U,Q,NB] (masa del profesor), far [U,Q], cand [Q,NB] bool."""
    blk = model.blocks(keys)
    m = model.margins(q, blk)  # [U,Q,NB]
    NB = m.shape[-1]
    A, cand = A[..., :NB], cand[:, :NB]
    tau = model.log_tau.exp()
    neg = torch.finfo(m.dtype).min / 4
    logits = torch.where(cand.unsqueeze(0), m / tau, torch.full_like(m, neg))
    logq = F.log_softmax(logits, -1)
    P = A / far.clamp_min(1e-6).unsqueeze(-1)
    kl = (P * (torch.log(P.clamp_min(1e-9)) - logq)).where(cand.unsqueeze(0), torch.zeros_like(P)).sum(-1)
    w = far
    l_kl = (kl * w).sum() / w.sum().clamp_min(1e-6)
    # ping vacío: máximo suave del margen sobre candidatos
    ts = 0.02
    mm = torch.where(cand.unsqueeze(0), m, torch.full_like(m, neg))
    smax = ts * torch.logsumexp(mm / ts, -1)
    y = (far >= eps_far).float()
    has = cand.any(-1).unsqueeze(0).expand_as(far)
    l_empty = F.binary_cross_entropy_with_logits(smax / 0.05, y, reduction="none")[has].mean()
    l_var, l_cov = vicreg(blk["feat"], gamma if model.cfg.kind != "dot" else 0.5)
    return l_kl, l_empty, l_var, l_cov
