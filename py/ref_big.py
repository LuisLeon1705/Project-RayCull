"""Referencias de PyTorch para el 7B (prompt NIAH de n tokens, top-5 del primer paso y tokens voraces).
Escribe ../results/ref7b_<pesos>_<n>.json para pesos bf16 (originales) y q4 (los int4 del motor, descuantizados).
Uso: python ref_big.py <snapshot_hf> <dir_q4> [n=2000] [pasos=24]"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from raycull.big import BigQwen2  # noqa: E402
from raycull.data import Builder  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

src, q4 = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 24
dca = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else None  # chunk_size,local_size[,orig]
weights = sys.argv[6].split(",") if len(sys.argv) > 6 else ["q4", "bf16"]
tok = Tokenizer.from_file(os.path.join(q4, "tokenizer.json"))
p = Builder(tok, "eval", seed=5).niah(n, 1)
out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
for w in weights:
    t0 = time.time()
    m = BigQwen2(src, w, q4)
    if dca:
        m.set_dca(dca[0], dca[1], dca[2] if len(dca) > 2 else 0)
    t1 = time.time()
    gen, top5 = m.generate(p.ids, steps)
    rec = {"ids": p.ids, "answer": p.answer, "gen": gen, "text": tok.decode(gen), "top5": top5, "weights": w}
    f = os.path.join(out_dir, f"ref7b_{w}_{n}" + (f"_dca{dca[0]}_{dca[1]}" if dca else "") + ".json")
    json.dump(rec, open(f, "w"))
    print(f"{f}: carga {t1 - t0:.0f} s, generación {time.time() - t1:.0f} s, respuesta {p.answer}, generado {rec['text']!r}, top5 {top5[:3]}", flush=True)
    del m
