"""Prompts multi-aguja de texto real para raycull-engine: un haystack con K agujas a profundidades repartidas
uniformemente (0,05 … 0,95) y una pregunta por aguja. El motor ingiere el haystack una vez y pregunta por cada
aguja rebobinando a la posición final del documento.

Escribe py/data/long/multi_<n>_<k>_<seed>.json con:
  ids        el haystack con las agujas (sin pregunta)
  needles    [{key, value, depth, pos}]
  questions  ids de "\\n\\nQuestion: ... {key}?\\nAnswer: The special magic number for {key} is:" por aguja
Uso: python long_multi.py 524288 1048576 [--k=16] [--seed=31]"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from raycull.data import ADJ, NOUN, Builder  # noqa: E402
from raycull.qwen import DEFAULT_SNAPSHOT  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opt = dict(a[2:].split("=") for a in sys.argv[1:] if a.startswith("--"))
k = int(opt.get("k", 16))
seed = int(opt.get("seed", 31))
tok = Tokenizer.from_file(os.path.join(DEFAULT_SNAPSHOT, "tokenizer.json"))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "long")
os.makedirs(out, exist_ok=True)
for n in [int(x) for x in (args or ["524288"])]:
    b = Builder(tok, "eval", seed=seed)
    rng = b.rng
    keys = []
    while len(keys) < k:
        key = f"{rng.choice(ADJ)}-{rng.choice(NOUN)}"
        if key not in keys:
            keys.append(key)
    needles = [{"key": key, "value": str(rng.randint(1_000_000, 9_999_999))} for key in keys]
    pieces = [(b.enc(f" The special magic number for {nd['key']} is:"), b.enc(" " + nd["value"]), b.enc(". ")) for nd in needles]
    budget = n - sum(len(a) + len(v) + len(c) for a, v, c in pieces)
    hay = b.haystack(budget)
    depths = [0.05 + 0.9 * i / max(1, k - 1) for i in range(k)]
    ids, last = [], 0
    for nd, (pre, val, post), d in zip(needles, pieces, depths):
        cut = int(d * budget)
        ids += hay[last:cut]
        last = cut
        ids += pre
        nd["pos"] = len(ids)
        nd["depth"] = round(len(ids) / n, 4)
        ids += val + post
    ids += hay[last:]
    questions = [b.enc(f"\n\nQuestion: What is the special magic number for {nd['key']}?\n"
                       f"Answer: The special magic number for {nd['key']} is:") for nd in needles]
    f = os.path.join(out, f"multi_{n}_{k}_{seed}.json")
    json.dump({"ids": ids, "needles": needles, "questions": questions}, open(f, "w"))
    print(f"{f}: {len(ids)} tokens, {k} agujas en profundidades {[nd['depth'] for nd in needles]}")
