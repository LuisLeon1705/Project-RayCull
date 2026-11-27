"""Pérdida de la cuantización int4 g128: NLL por token del 7B con pesos bf16 frente a int4 (los del motor),
sobre texto real (validación de TinyStories/Dolly) y prompts NIAH. Uso: python q4_quality.py [n_seq=8] [len=2048]"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from bigindex import Q4, SNAP  # noqa: E402
from raycull.big import BigQwen2  # noqa: E402
from raycull.data import Builder  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

n_seq = int(sys.argv[1]) if len(sys.argv) > 1 else 8
L = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
tok = Tokenizer.from_file(os.path.join(Q4, "tokenizer.json"))
b = Builder(tok, "eval", seed=33)
seqs = [b.haystack(L + 1) for _ in range(n_seq)]
res = {}
for w in ["bf16", "q4"]:
    m = BigQwen2(SNAP, w, Q4)
    nll = []
    for ids in seqs:
        t = torch.tensor(ids)
        m.alloc(L)
        nll.append(m.forward(t[:L], 0, targets=t[1:L + 1]).cpu())
    res[w] = torch.stack(nll)
    del m
d = res["q4"] - res["bf16"]
print(f"{n_seq} secuencias × {L} tokens · NLL bf16 {res['bf16'].mean():.4f} · NLL int4 {res['q4'].mean():.4f} · "
      f"Δ {d.mean():+.4f} nats/token (ppl ×{torch.exp(d.mean()):.3f}) · Δ en la 2.ª mitad {d[:, L // 2:].mean():+.4f}")
