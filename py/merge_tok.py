"""Combina la evaluación del índice por token interrumpida (log por prompt: NIAH 16K–128K y NLL 16K–64K)
con la ejecución solo-NLL (16K–128K, con solapamiento) y escribe results/phase1_summary_tok.md."""
import os
import re
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(__file__))
import phase1  # noqa: E402

D = phase1.DATA
pat = re.compile(r"^\[\d+s\] (NIAH|NLL) (\S+) (\d+)K #\d+: (.*)$")
R = defaultdict(list)
for line in open(os.path.join(D, "phase1_tok.log"), encoding="utf-8", errors="replace"):
    mt = pat.match(line.strip())
    if not mt:
        continue
    typ, kind, lk, rest = mt.groups()
    key = "niah" if typ == "NIAH" else "nll"
    for kv in rest.split():
        name, val = kv.rsplit("=", 1)
        R[(key, kind, int(lk) * 1024, name)].append(float(val))
n_log = sum(len(v) for v in R.values())

new = torch.load(os.path.join(D, "phase1_results_tokppl.pt"), weights_only=False)
for k, v in new["R"].items():
    R[k].extend(v)
lens = sorted({k[2] for k in R})
names = list(dict.fromkeys(k[3] for k in new["R"]))
print(f"valores del log: {n_log}; de la ejecución NLL: {sum(len(v) for v in new['R'].values())}")
phase1.report(dict(R), new["ATT"], lens, names, "_tok", new["OV"])
