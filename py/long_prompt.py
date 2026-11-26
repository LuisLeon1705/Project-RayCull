"""Prompts NIAH largos de texto real para medir la ingesta y la recuperación en raycull-engine.
Escribe py/data/long/niah_<n>_<seed>.json con ids, respuesta y profundidad de la aguja.
Uso: python long_prompt.py 262144 524288 [--seed=11]"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from raycull.data import Builder  # noqa: E402
from raycull.qwen import DEFAULT_SNAPSHOT  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
seed = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--seed=")), "11"))
tok = Tokenizer.from_file(os.path.join(DEFAULT_SNAPSHOT, "tokenizer.json"))
b = Builder(tok, "eval", seed=seed)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "long")
os.makedirs(out, exist_ok=True)
for n in [int(x) for x in (args or ["262144"])]:
    p = b.niah(n, 1)
    span = p.needles[0]["value_span"]
    rec = {"ids": p.ids, "answer": p.answer, "needle_pos": span[0], "depth": span[0] / len(p.ids)}
    f = os.path.join(out, f"niah_{n}_{seed}.json")
    json.dump(rec, open(f, "w"))
    print(f"{f}: {len(p.ids)} tokens, respuesta {p.answer}, aguja en {span[0]} ({rec['depth']:.2f})")
