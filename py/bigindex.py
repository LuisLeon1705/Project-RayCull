"""Índice por token (int4 d=16 sobre [k_t, k_{t-1}], S=16) para modelos grandes (Qwen2.5-7B) en 8 GB de VRAM.

  extract  una pasada del profesor por secuencia (BigQwen2: pesos en RAM, subidos capa a capa); guarda las claves
           pre-RoPE de todas las posiciones y las consultas pre-RoPE en ~40 posiciones, repartidas en ficheros
           por bloque de capas (py/data/<out>/blk<b>/<i>.pt).
  train    entrena un bloque de capas (U = capas·NKV unidades a la vez) con la destilación de tokindex.train_tok
           (KL por token + KL por bloque frente a la atención real del profesor).
  export   une los bloques en un safetensors raycull-tokidx-v1 para raycull-engine.

El profesor es por defecto el modelo cuantizado que sirve el motor (`--weights q4`), así el índice aprende la
atención que de verdad verá en el decode.

Ejemplo:
  python bigindex.py extract --n 80 --len 16384 --out big7b
  python bigindex.py train --data big7b --block 0      (… 1, 2, 3)
  python bigindex.py export --data big7b --out ../models/raycull_tokidx_qwen25_7b_1m_d16.safetensors
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from raycull.big import BigQwen2  # noqa: E402
from raycull.data import Builder, Prompt  # noqa: E402
from raycull.teacher import W_LOCAL  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "py", "data")
SNAP = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct-1M/snapshots/e28526f7bb80e2a9c8af03b831a9af3812f18fba")
Q4 = os.path.join(ROOT, "models", "qwen25-7b-1m-q4")
S_BLOCK = 16


def blocks_of(L, nb):
    per = (L + nb - 1) // nb
    return [list(range(b * per, min(L, (b + 1) * per))) for b in range(nb)]


def cmd_extract(a):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.q4, "tokenizer.json"))
    m = BigQwen2(a.src, a.weights, a.q4)
    blocks = blocks_of(m.L, a.blocks)
    b = Builder(tok, "train", seed=a.seed)
    rng = b.rng
    kinds = [int(x) for x in a.kinds.split(",")]
    for bi in range(len(blocks)):
        os.makedirs(os.path.join(DATA, a.out, f"blk{bi}"), exist_ok=True)
    for i in range(a.start, a.n):
        kind = kinds[i % len(kinds)]  # 0 texto · 1 NIAH 1 · 2 NIAH 4 · 3 pasaje repetido (copia) · 4 NIAH 8
        n = a.len - 16
        lo = W_LOCAL + 16 * S_BLOCK
        if kind == 0:
            ids = b.haystack(n)
            q_pos = {rng.randrange(lo, n) for _ in range(a.queries)}
        elif kind == 3:
            ln = rng.choice([128, 256, 512])
            X = b.haystack(ln)
            hay = b.haystack(n - 2 * ln)
            cut = int(rng.uniform(0.05, 0.7) * len(hay))
            ids = hay[:cut] + X + hay[cut:] + X
            q_pos = {rng.randrange(lo, n) for _ in range(a.queries * 2 // 5)} | {rng.randrange(n - ln + 4, n) for _ in range(a.queries * 3 // 5)}
        else:
            p = b.niah(n - 12, {1: 1, 2: 4, 4: 8}[kind])
            ans = b.enc(" " + p.answer)  # respuesta forzada: consultas en los tokens de la respuesta
            ids = p.ids + ans
            q_pos = {rng.randrange(lo, len(p.ids)) for _ in range(a.queries - 8)} | set(range(len(p.ids) - 1, len(ids)))
        N = len(ids)
        q_pos = sorted(t for t in q_pos if t < N and (t + 1 - W_LOCAL) // S_BLOCK >= 8)
        qi = {t: j for j, t in enumerate(q_pos)}
        keys = [torch.empty(m.nkv, N, m.hd, dtype=torch.float16) for _ in range(m.L)]
        qs = torch.empty(len(q_pos), m.L, m.nq, m.hd, dtype=torch.float16)
        state = {"start": 0}

        def hook(l, q_pre, k_pre, qr, K, V):
            s0 = state["start"]
            C = k_pre.shape[1]
            keys[l][:, s0:s0 + C] = k_pre.half().cpu()
            sel = [t for t in q_pos if s0 <= t < s0 + C]
            if sel:
                idx = torch.tensor([t - s0 for t in sel], device=q_pre.device)
                qs[[qi[t] for t in sel], l] = q_pre[:, idx].transpose(0, 1).half().cpu()

        t0 = time.time()
        m.alloc(N)
        t = torch.tensor(ids)
        for s in range(0, N, a.chunk):
            state["start"] = s
            m.forward(t[s:s + a.chunk], s, hook=hook)
        for bi, layers in enumerate(blocks):
            rec = {"keys": torch.stack([keys[l] for l in layers]), "q": qs[:, layers].contiguous(), "pos": torch.tensor(q_pos),
                   "yarn": 1.0, "theta": m.theta, "orig_max": m.orig_max, "layers": layers, "nkv": m.nkv, "kind": kind}
            torch.save(rec, os.path.join(DATA, a.out, f"blk{bi}", f"{i:04d}.pt"))
        print(f"{a.out} {i}: tipo={kind} N={N} consultas={len(q_pos)} {time.time() - t0:.1f}s", flush=True)


def cmd_train(a):
    from raycull.tokindex import train_tok, unit_data
    files = sorted(f for dd in a.data.split(",") for f in glob.glob(os.path.join(DATA, dd, f"blk{a.block}", "*.pt")))
    units, layers = [], None
    for f in files:
        rec = torch.load(f, weights_only=False)
        layers = rec["layers"]
        units.append(unit_data(rec, layers))
    print(f"bloque {a.block}: capas {layers}, {len(units)} secuencias, U = {units[0]['keys'].shape[0]}", flush=True)
    mdl = train_tok(units, a.d, S=S_BLOCK, epochs=a.epochs, lr=a.lr, cache_teacher=False)
    out = os.path.join(DATA, a.out or a.data.split(",")[0], "models")
    os.makedirs(out, exist_ok=True)
    torch.save({"d": a.d, "S": S_BLOCK, "state": mdl.state_dict(), "layers": layers, "nkv": units[0]["keys"].shape[0] // len(layers)},
               os.path.join(out, f"blk{a.block}_d{a.d}.pt"))


def cmd_export(a):
    from safetensors.torch import save_file
    cks = [torch.load(f, weights_only=False) for f in sorted(glob.glob(os.path.join(DATA, a.data, "models", f"blk*_d{a.d}.pt")),
                                                         key=lambda f: int(os.path.basename(f)[3:].split("_")[0]))]
    layers = [l for ck in cks for l in ck["layers"]]
    st = {}
    for k in cks[0]["state"]:
        st[k.replace(".", "_")] = torch.cat([ck["state"][k].detach().float().cpu() for ck in cks], 0).contiguous()
    hd = st["phi_w1"].shape[1] // 2
    nkv = cks[0]["nkv"]
    G = st["psi_w1"].shape[1] // hd
    meta = {"format": "raycull-tokidx-v1", "layers": json.dumps(layers), "d": str(a.d), "block": str(S_BLOCK), "bits": "4",
            "nkv": str(nkv), "group": str(G), "head_dim": str(hd), "hidden": "256", "unit_order": "layer_index*nkv + kv_head",
            "teacher": a.data}
    save_file(st, a.out, metadata=meta)
    print(f"exportado {a.out}: capas {layers[0]}..{layers[-1]} ({len(layers)}), " + ", ".join(f"{k}{tuple(v.shape)}" for k, v in st.items()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--src", default=SNAP)
    p.add_argument("--q4", default=Q4)
    p.add_argument("--weights", default="q4", choices=["q4", "bf16"])
    p.add_argument("--n", type=int, default=80)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--len", type=int, default=16384)
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--kinds", default="0,1,2,3")
    p.add_argument("--queries", type=int, default=40, help="consultas por secuencia (además de las de la respuesta)")
    p.add_argument("--seed", type=int, default=21)
    p.add_argument("--out", default="big7b")
    p = sub.add_parser("train")
    p.add_argument("--data", default="big7b")
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--out", default=None, help="carpeta (en py/data) donde guardar el modelo; por defecto la primera de --data")
    p.add_argument("--d", type=int, default=16)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=2e-3)
    p = sub.add_parser("export")
    p.add_argument("--data", default="big7b")
    p.add_argument("--d", type=int, default=16)
    p.add_argument("--out", default=os.path.join(ROOT, "models", "raycull_tokidx_qwen25_7b_1m_d16.safetensors"))
    a = ap.parse_args()
    {"extract": cmd_extract, "train": cmd_train, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
