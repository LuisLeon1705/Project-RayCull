"""Referencia densa de PyTorch para un prompt largo (py/data/long/*.json): prefill + 16 tokens voraces."""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from day2 import yarn_for  # noqa: E402
from raycull.qwen import Qwen2  # noqa: E402

rec = json.load(open(sys.argv[1]))
ngen = int(sys.argv[2]) if len(sys.argv) > 2 else 16
ids = torch.tensor(rec["ids"], device="cuda")
m = Qwen2()
m.set_yarn(float(sys.argv[3]) if len(sys.argv) > 3 else yarn_for(len(rec["ids"]) + ngen))
t = time.time()
logits = m.prefill(ids, None, extra=ngen + 8)
gen = m.decode(logits, len(rec["ids"]), ngen, None)
dig = "".join(chr(48 + g - 15) for g in gen if 15 <= g <= 24)
print(f"{len(rec['ids'])} tokens · YaRN ×{m.yarn} · {time.time() - t:.0f} s · respuesta {rec['answer']} · generado {gen} · cifras {dig!r}")
