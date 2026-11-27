"""¿Cuántos bits necesitan K y V del arena? KL de la atención (consultas reales del 7B sobre sus claves reales)
frente a la exacta, para distintos cuantizadores, con y sin rotación Walsh-Hadamard. Uso: python tq_probe.py"""
import glob
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from raycull.runner import rope_apply  # noqa: E402

torch.manual_seed(0)
f = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "data", "big7b", "blk2", "*.pt")))[-2]
rec = torch.load(f, weights_only=False)
K = rec["keys"].float().cuda()  # [L, nkv, N, hd] pre-RoPE
Q = rec["q"].float().cuda()     # [nQ, L, nq, hd]
pos = rec["pos"].cuda()
L, nkv, N, hd = K.shape
G = Q.shape[2] // nkv
th = rec["theta"]
H = torch.tensor([[1.0]])
while H.shape[0] < hd:
    H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
H = (H / math.sqrt(hd)).cuda()
sign = (torch.randint(0, 2, (hd,), generator=torch.Generator().manual_seed(1)) * 2 - 1).float().cuda()
LM3 = torch.tensor([-2.1520, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1520]).cuda()
LM4 = torch.tensor([-2.7326, -2.0690, -1.6181, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
                    0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326]).cuda()


def q_lm(x, lv):  # Lloyd-Max por vector con escala RMS
    s = x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-8)
    idx = ((x / s)[..., None] - lv).abs().argmin(-1)
    return lv[idx] * s


def q_int(x, bits):  # simétrico por vector, absmax
    m = 2 ** (bits - 1) - 1
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / m
    return (x / s).round().clamp(-m, m) * s


def rot(x):
    return (x * sign) @ H.T


def unrot(y):
    return (y @ H) * sign


variants = {
    "int8 (sin rotar)": lambda x: q_int(x, 8),
    "int4 (sin rotar)": lambda x: q_int(x, 4),
    "int8 rotado": lambda x: unrot(q_int(rot(x), 8)),
    "int4 rotado": lambda x: unrot(q_int(rot(x), 4)),
    "LM 4 bits rotado": lambda x: unrot(q_lm(rot(x), LM4)),
    "LM 3 bits rotado": lambda x: unrot(q_lm(rot(x), LM3)),
    "LM 3 bits rotado, K centrada": None,
}
res = {k: [] for k in variants}
for l in range(L):
    for g in range(nkv):
        k = rope_apply(K[l, g], torch.arange(N), 1.0, th, rec["orig_max"])  # [N, hd]
        q = rope_apply(Q[:, l, g * G:(g + 1) * G].transpose(0, 1), pos, 1.0, th, rec["orig_max"])  # [G, nQ, hd]
        mask = torch.arange(N, device="cuda")[None, :] > pos[:, None]
        ref = torch.log_softmax((q @ k.T / math.sqrt(hd)).masked_fill(mask[None], -1e9), -1)
        for name, fn in variants.items():
            if fn is None:  # resta la media (por posición no se cancela tras RoPE: solo como cota)
                mu = k.mean(0, keepdim=True)
                kq = unrot(q_lm(rot(k - mu), LM3)) + mu
            else:
                kq = fn(k)
            lp = torch.log_softmax((q @ kq.T / math.sqrt(hd)).masked_fill(mask[None], -1e9), -1)
            res[name].append(float((ref.exp() * (ref - lp)).sum(-1).mean()))
for name, v in res.items():
    print(f"{name:<34} KL de la atención (solo K cuantizada) = {sum(v) / len(v):.4f} nats")

print("--- K con más bits (rotado) ---")
res2 = {b: [] for b in (5, 6, 7)}
resv = {k: [] for k in ["V int4 (sin rotar, v2)", "V int4 rotado", "V LM 3 bits rotado", "V LM 4 bits rotado"]}
vf = {"V int4 (sin rotar, v2)": lambda x: q_int(x, 4), "V int4 rotado": lambda x: unrot(q_int(rot(x), 4)),
      "V LM 3 bits rotado": lambda x: unrot(q_lm(rot(x), LM3)), "V LM 4 bits rotado": lambda x: unrot(q_lm(rot(x), LM4))}
for l in range(L):
    for g in range(nkv):
        k = rope_apply(K[l, g], torch.arange(N), 1.0, th, rec["orig_max"])
        q = rope_apply(Q[:, l, g * G:(g + 1) * G].transpose(0, 1), pos, 1.0, th, rec["orig_max"])
        mask = torch.arange(N, device="cuda")[None, :] > pos[:, None]
        ref = torch.log_softmax((q @ k.T / math.sqrt(hd)).masked_fill(mask[None], -1e9), -1)
        for b in res2:
            kq = unrot(q_int(rot(k), b))
            lp = torch.log_softmax((q @ kq.T / math.sqrt(hd)).masked_fill(mask[None], -1e9), -1)
            res2[b].append(float((ref.exp() * (ref - lp)).sum(-1).mean()))
        # V: usa las claves como sustituto de valores (misma escala) para medir el error relativo de la salida
        v = K[l, g]
        p = ref.exp()
        o = p @ v
        for name, fn in vf.items():
            oq = p @ fn(v)
            resv[name].append(float((oq - o).norm() / o.norm()))
for b, v in res2.items():
    print(f"int{b} rotado                        KL de la atención (solo K) = {sum(v) / len(v):.4f} nats")
for name, v in resv.items():
    print(f"{name:<34} error relativo de la salida de atención = {sum(v) / len(v):.4f}")
