"""Efecto en el modelo entero de cuantizar el arena (K y V lejanos), emulado en PyTorch con el 7B int4.
Prefill exacto de N tokens; después se cuantiza en la caché todo salvo los últimos RING tokens (lo que en el motor
vive en el arena; el anillo reciente queda en bf16) y se mide KL y ΔNLL en G tokens de continuación real, con
atención completa (sin selección: aísla el error de cuantización).
Uso: python tq_emulate.py [ref=../results/text7b_20000_5.json] [variantes=todas]"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from bigindex import Q4, SNAP  # noqa: E402
from raycull.big import BigQwen2  # noqa: E402
import tq_probe2 as P  # noqa: E402

RING = 4096
ref = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results", "text7b_20000_5.json")
r = json.load(open(ref))
ids, gen = r["ids"], r["gen"]
N, G = len(ids), len(gen)
m = BigQwen2(SNAP, "q4", Q4)
hd = m.hd
H = P.hadamard(hd)
sign = (torch.randint(0, 2, (hd,), generator=torch.Generator().manual_seed(1)) * 2 - 1).float().to("cuda")
rot = lambda x: (x * sign) @ H.T  # noqa: E731
unrot = lambda y: (y @ H) * sign  # noqa: E731
Vlm3 = lambda v: unrot(P.q_lm(rot(v), P.LM3))  # noqa: E731  (V de la tesela v3)
K8r = lambda k: unrot(P.q_int(rot(k), 8))  # noqa: E731
# nombre: (K, V, B por token y unidad con D=128)
VARS = {
    "v3 actual: K int8 rot · V LM3 rot": (K8r, Vlm3, 180),
    "K int8 rot (canal en capas 0 y 27) · V LM3": ("hyb", Vlm3, 180),
    "K canal int4 g16 · V LM3": (lambda k: P.q_chan(k, 4, 16), Vlm3, 146),
    "K canal int4 g64 · V LM3": (lambda k: P.q_chan(k, 4, 64), Vlm3, 122),
    "K canal int3 g64 · V LM3": (lambda k: P.q_chan(k, 3, 64), Vlm3, 106),
    "K LM3 rot · V LM3 rot (3 bits ambos)": (lambda k: unrot(P.q_lm(rot(k), P.LM3)), Vlm3, 100),
    "K exacta · V LM3 rot": (None, Vlm3, 0),
}
pick = sys.argv[2].split("|") if len(sys.argv) > 2 else list(VARS)
t0 = time.time()
m.alloc(N + G + 8)
t = torch.tensor(ids)
for s in range(0, N, 2048):
    m.forward(t[s:s + 2048], s)
k0, v0 = m.k[:, :, :N].clone(), m.v[:, :, :N].clone()
cont = torch.tensor([ids[-1]] + gen[:-1])  # entrada de la continuación forzada: predice gen[i] en el paso i
# la posición N-1 ya está en la caché; se recalcula desde N-1 para tener sus logits (predice gen[0])
lp_ref = m.forward(cont, N - 1, logp=True)
print(f"{os.path.basename(ref)}: N={N} G={G} · prefill y referencia {time.time() - t0:.0f}s", flush=True)
tgt = torch.tensor(gen)
nll_ref = -lp_ref.gather(-1, tgt[:, None])[:, 0]
arena = slice(0, N - 1 - RING)  # en el motor: todo lo anterior al anillo reciente
for name in pick:
    fk, fv, nb = VARS[name]
    for l in range(m.L):
        for g in range(m.nkv):
            k = k0[l, g, arena].float()
            v = v0[l, g, arena].float()
            if fk == "hyb":
                kq = P.q_chan(k, 8, 16) if l in (0, m.L - 1) else K8r(k)
            else:
                kq = k if fk is None else fk(k)
            m.k[l, g, arena] = kq.to(torch.bfloat16)
            m.v[l, g, arena] = (v if fv is None else fv(v)).to(torch.bfloat16)
    lp = m.forward(cont, N - 1, logp=True)
    kl = float((lp_ref.exp() * (lp_ref - lp)).sum(-1).mean())
    dn = float((-lp.gather(-1, tgt[:, None])[:, 0] - nll_ref).mean())
    agree = float((lp.argmax(-1) == lp_ref.argmax(-1)).float().mean())
    print(f"{name:<44} {nb:>4} B/tok · KL {kl:.5f} · ΔNLL {dn:+.4f} · argmax igual {agree:.3f}", flush=True)
    m.k[:, :, :N], m.v[:, :, :N] = k0, v0
