"""Referencia de texto real para `raycull compare`: N tokens de prompt y G tokens de continuación real (forzada).
La KL del índice se mide en esas G posiciones de texto real (no en tokens de basura tras el fin de turno).
Uso: python text_ref.py [N=20000] [G=256] [seed=5] → results/text7b_<N>_<seed>.json"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from tokenizers import Tokenizer  # noqa: E402
from bigindex import Q4, ROOT  # noqa: E402
from raycull.data import Builder  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
G = int(sys.argv[2]) if len(sys.argv) > 2 else 256
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 5
tok = Tokenizer.from_file(os.path.join(Q4, "tokenizer.json"))
ids = Builder(tok, "val", seed=seed).haystack(N + G)
out = os.path.join(ROOT, "results", f"text7b_{N}_{seed}.json")
json.dump({"ids": ids[:N], "gen": ids[N:N + G], "answer": "", "top5": []}, open(out, "w"))
print(out, len(ids[:N]), len(ids[N:N + G]))
