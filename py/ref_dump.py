"""Referencia para validar el forward de raycull-engine: prompt NIAH, top-5 de logits del primer paso y
24 tokens voraces con el Qwen2 de PyTorch (py/raycull/qwen.py, bf16). Escribe ../results/ref_<n>.json."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from raycull.data import Builder  # noqa: E402
from raycull.qwen import DEFAULT_SNAPSHOT, Qwen2  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

tok = Tokenizer.from_file(os.path.join(DEFAULT_SNAPSHOT, "tokenizer.json"))
m = Qwen2()
b = Builder(tok, "eval", seed=5)
out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
for n in [int(x) for x in (sys.argv[1:] or ["3000", "20000"])]:
    p = b.niah(n, 1)
    ids = torch.tensor(p.ids, device="cuda")
    m.set_yarn(1.0)
    logits = m.prefill(ids, None, extra=40)
    top = torch.topk(logits, 5)
    gen = m.decode(logits, len(p.ids), 24, None)
    rec = {"ids": p.ids, "answer": p.answer, "gen": gen, "text": tok.decode(gen),
           "top5": [[int(i), float(v)] for v, i in zip(top.values, top.indices)]}
    f = os.path.join(out_dir, f"ref_{n}.json")
    json.dump(rec, open(f, "w"))
    print(f"{f}: {len(p.ids)} tokens, respuesta={p.answer}, generado={rec['text']!r}")
