"""Entrenamiento y evaluación de los indexadores del ping."""
from __future__ import annotations

import glob
import math
import os
import random
import time
from collections import defaultdict

import torch

from .indexer import S, Cfg, Indexer, losses
from .qwen import llama3_inv_freq, rotate_half, yarn_inv_freq
from .teacher import n_far

DEV = "cuda"
EPS_FAR = 0.05


def to_units(rec):
    """Reorganiza un registro de extracción por unidades U = capas × cabezas KV."""
    keys = rec["keys"]  # [L, nkv, N, hd]
    L, nkv, N, hd = keys.shape
    q = rec["q"]  # [Q, L, nq, hd]
    Q, _, nq, _ = q.shape
    G = nq // nkv
    qu = q.view(Q, L, nkv, G, hd).permute(1, 2, 0, 3, 4).reshape(L * nkv, Q, G * hd)
    A = rec["A"].permute(1, 2, 0, 3).reshape(L * nkv, Q, -1)
    far = rec["far"].permute(1, 2, 0).reshape(L * nkv, Q)
    pos = rec["pos"]
    NB = A.shape[-1]
    nf = torch.tensor([n_far(int(t)) for t in pos])
    b = torch.arange(NB)
    cand = (b[None, :] >= 1) & (b[None, :] < nf[:, None])
    return {"keys": keys.reshape(L * nkv, N, hd), "q": qu, "A": A, "far": far, "cand": cand, "pos": pos,
            "q_raw": q}


def load_dir(d):
    return [torch.load(f, weights_only=False) for f in sorted(glob.glob(os.path.join(d, "*.pt")))]


# ------------------------------------------------------------------ entrenamiento
def train(cfg: Cfg, train_units, epochs=10, lr=2e-3, seed=0, log=print):
    torch.manual_seed(seed)
    U = train_units[0]["keys"].shape[0]
    model = Indexer(cfg, U).to(DEV)
    model.set_norm([u["keys"][:, ::16].to(DEV) for u in train_units[:40]],
                   [u["q"].to(DEV) for u in train_units[:40]])
    n_val = max(4, len(train_units) // 10)
    tr, va = train_units[:-n_val], train_units[-n_val:]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total = epochs * len(tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.1)
    rng = random.Random(seed)
    t0 = time.time()
    for ep in range(epochs):
        order = list(range(len(tr)))
        rng.shuffle(order)
        acc = torch.zeros(4)
        for i in order:
            u = tr[i]
            l_kl, l_e, l_v, l_c = losses(model, u["keys"].to(DEV).float(), u["q"].to(DEV).float(),
                                         u["A"].to(DEV).float(), u["far"].to(DEV), u["cand"].to(DEV), EPS_FAR)
            loss = l_kl + 0.5 * l_e + 1.0 * l_v + 0.1 * l_c
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            acc += torch.tensor([l_kl.item(), l_e.item(), l_v.item(), l_c.item()])
        acc /= len(tr)
        if ep == epochs - 1 or ep % 3 == 0:
            vk = val_mass_recall(model, va)
            log(f"  [{cfg.name}] época {ep}: KL={acc[0]:.3f} vacío={acc[1]:.3f} var={acc[2]:.3f} "
                f"cov={acc[3]:.4f} | val recall-masa@5%={vk:.3f} ({time.time() - t0:.0f}s)")
    return model


@torch.no_grad()
def val_mass_recall(model, units, keep=0.05):
    vals = []
    for u in units:
        m = model.margins(u["q"].to(DEV).float(), model.blocks(u["keys"].to(DEV).float()))
        sel = select(m, u["cand"].to(DEV), keep)
        P = (u["A"].to(DEV).float() / u["far"].to(DEV).clamp_min(1e-6).unsqueeze(-1))[..., : sel.shape[-1]]
        ok = u["far"].to(DEV) >= EPS_FAR
        vals.append((P * sel).sum(-1)[ok])
    return float(torch.cat(vals).mean())


# ------------------------------------------------------------------ selección y métricas
def select(score, cand, keep):
    """score [U,Q,NB], cand [Q,NB] -> máscara bool de los K mejores candidatos por consulta.
    keep < 1: fracción de candidatos; keep >= 1: K fijo."""
    NB = score.shape[-1]
    cand = cand[:, :NB]
    s = torch.where(cand.unsqueeze(0), score, torch.full_like(score, -float("inf")))
    nc = cand.sum(-1)  # [Q]
    K = (nc.float() * keep).round().clamp_min(1).long() if keep < 1 else torch.full_like(nc, int(keep))
    K = torch.minimum(K, nc)
    rank = s.argsort(-1, descending=True).argsort(-1)
    return (rank < K.view(1, -1, 1)) & cand.unsqueeze(0)


def rope_apply(x, pos, factor, theta=1e6, orig_max=32768, rope_scaling=None):
    rs = rope_scaling or {}
    kind = rs.get("rope_type") or rs.get("type")
    if factor <= 1.0 and kind == "llama3":
        inv, att = llama3_inv_freq(
            x.shape[-1], theta,
            float(rs.get("factor", 8.0)),
            float(rs.get("low_freq_factor", 1.0)),
            float(rs.get("high_freq_factor", 4.0)),
            int(rs.get("original_max_position_embeddings", 8192)),
        )
    elif factor <= 1.0 and kind == "yarn":
        inv, att = yarn_inv_freq(
            x.shape[-1], theta,
            float(rs.get("factor", 1.0)),
            int(rs.get("original_max_position_embeddings", orig_max)),
            float(rs.get("beta_fast", 32.0)),
            float(rs.get("beta_slow", 1.0)),
        )
    elif factor <= 1.0 and kind == "linear":
        sc = max(float(rs.get("factor", 1.0)), 1.0)
        inv = (1.0 / (sc * (theta ** (torch.arange(0, x.shape[-1], 2, dtype=torch.float64) / x.shape[-1])))).float()
        att = 1.0
    else:
        inv, att = yarn_inv_freq(x.shape[-1], theta, factor, orig_max)
    f = pos.float().to(x.device)[:, None] * inv.to(x.device)[None, :]
    emb = torch.cat([f, f], -1)
    return x * (emb.cos() * att) + rotate_half(x) * (emb.sin() * att)


@torch.no_grad()
def quest_scores(rec, u):
    """Cota superior de Quest: min/max por canal de las claves post-RoPE del bloque, máximo sobre las
    G cabezas de consulta del grupo. [U, Q, NB]"""
    keys = u["keys"].to(DEV).float()  # [U,N,hd]
    U, N, hd = keys.shape
    NB = N // S
    kp = rope_apply(keys[:, : NB * S], torch.arange(NB * S), rec["yarn"]).view(U, NB, S, hd)
    mn, mx = kp.amin(2), kp.amax(2)
    q = rec["q"].to(DEV).float()  # [Q, L, nq, hd]
    Q, L, nq, _ = q.shape
    nkv = U // L
    G = nq // nkv
    qp = rope_apply(q.permute(1, 2, 0, 3), u["pos"], rec["yarn"])  # [L, nq, Q, hd] (RoPE por posición)
    qp = qp.view(L, nkv, G, Q, hd).reshape(U, G, Q, hd)
    out = torch.empty(U, Q, NB, device=DEV)
    for qi in range(Q):
        b = torch.maximum(torch.einsum("ugd,ubd->ugbd", qp[:, :, qi], mn), torch.einsum("ugd,ubd->ugbd", qp[:, :, qi], mx))
        out[:, qi] = b.sum(-1).amax(1)
    return out


@torch.no_grad()
def evaluate(models: dict, eval_recs, retrieval_unit: int, keeps=(0.01, 0.02, 0.05, 32), log=print):
    """Devuelve un dict (métrica, método, tipo, L, keep) -> lista de valores."""
    R = defaultdict(list)
    for rec in eval_recs:
        u = to_units(rec)
        kind, L = rec["kind"], rec["L"]
        n = rec["n"]
        pos = u["pos"]
        cand = u["cand"].to(DEV)
        A = u["A"].to(DEV).float()
        far = u["far"].to(DEV)
        P = A / far.clamp_min(1e-6).unsqueeze(-1)
        U, Q, NBA = A.shape
        keys = u["keys"].to(DEV).float()
        qq = u["q"].to(DEV).float()
        scores = {}
        empties = {}
        for name, mdl in models.items():
            m = mdl.margins(qq, mdl.blocks(keys))
            scores[name] = m
            mc = torch.where(cand[:, : m.shape[-1]].unsqueeze(0), m, torch.full_like(m, -float("inf")))
            empties[name] = mc.amax(-1) < 0  # [U,Q]
        NB = min(s.shape[-1] for s in scores.values()) if scores else NBA - 1
        scores = {k: v[..., :NB] for k, v in scores.items()}
        scores["quest64"] = quest_scores(rec, u)[..., :NB]
        scores["oracle"] = A[..., :NB]
        scores["recency"] = torch.arange(NB, device=DEV).float().expand(U, Q, NB)
        g = torch.Generator(device=DEV).manual_seed(int(n))
        scores["random"] = torch.rand(U, Q, NB, device=DEV, generator=g)
        Pn = P[..., :NB]
        candn = cand[:, :NB]
        # bloques de la aguja preguntada y pasos de respuesta (0-7)
        nd = rec["needles"][rec["target"]]
        a, b = nd["value_span"]
        nblk = list(range(a // S, (b - 1) // S + 1))
        ans_q = [i for i, t in enumerate(pos.tolist()) if n <= t < n + 8 and all(candn[i, x] for x in nblk)]
        R[("correcto", "denso", kind, L, 0)].append(float(rec["correct"]))
        for name, sc in scores.items():
            for keep in keeps:
                sel = select(sc, candn, keep)  # [U,Q,NB]
                if ans_q:
                    hit = torch.stack([sel[:, i, nblk].all(-1) for i in ans_q], 1).float()  # [U, nA]
                    R[("aguja_ret", name, kind, L, keep)].append(float(hit[retrieval_unit].mean()))
                    R[("aguja_media", name, kind, L, keep)].append(float(hit.mean()))
                ok = far >= EPS_FAR
                if ok.any():
                    R[("masa", name, kind, L, keep)].append(float((Pn * sel).sum(-1)[ok].mean()))
                if keep in (0.02, 32):
                    st = sel.float()
                    inter = (st[:, 1:] * st[:, :-1]).sum(-1) / st[:, 1:].sum(-1).clamp_min(1)
                    R[("solape_1", name, kind, L, keep)].append(float(inter.mean()))
                    w = 4
                    cache = torch.stack([st[:, max(0, i - w): i].amax(1) for i in range(w, Q)], 1)
                    hitc = (st[:, w:] * cache).sum(-1) / st[:, w:].sum(-1).clamp_min(1)
                    R[("solape_w4", name, kind, L, keep)].append(float(hitc.mean()))
            if name in empties:
                e = empties[name]
                R[("vacio", name, kind, L, 0)].append(float(e.float().mean()))
                R[("vacio_falso", name, kind, L, 0)].append(float((e & (far >= EPS_FAR)).float().mean()))
                R[("masa_perdida", name, kind, L, 0)].append(float((far * e).sum() / far.sum().clamp_min(1e-6)))
        R[("vacio", "profesor<5%", kind, L, 0)].append(float((far < EPS_FAR).float().mean()))
        log(f"  eval {kind} {L // 1024}K: correcto={rec['correct']} pasos-respuesta={len(ans_q)}")
    return R
