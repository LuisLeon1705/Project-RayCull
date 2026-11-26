"""RayCull · Fase 1 — atención podada dentro del modelo (Qwen2.5-0.5B, prefill denso + cola podada).

Subcomandos:
  extract-train  datos de destilación de las 24 capas (16K) -> data/p1train/
  train          índice d=8 (cota min/max aprendida) para las 24 capas × 2 cabezas KV
  eval           NIAH (1 y 8 agujas) y pérdida en copia/texto con cada condición de poda
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import day2  # noqa: E402
from raycull.data import Builder, Prompt  # noqa: E402
from raycull.indexer import Cfg, Indexer  # noqa: E402
from raycull.sparse import D8Index, Policy  # noqa: E402
from raycull.teacher import S_BLOCK, W_LOCAL  # noqa: E402

DATA, RES = day2.DATA, day2.RES
ALL = list(range(24))
MEM = [11, 13, 16]


def cmd_extract_train(a):
    tok, m = day2.load()
    b = Builder(tok, "train", seed=a.seed)
    rng = b.rng
    d = os.path.join(DATA, a.out)
    os.makedirs(d, exist_ok=True)
    kinds = [int(x) for x in a.kinds.split(",")]
    for i in range(a.n):
        kind = kinds[i % len(kinds)]  # 0 texto · 1 NIAH 1 · 2 NIAH 4 · 3 pasaje repetido (copia)
        n = a.len - 16
        lo = W_LOCAL + 16 * S_BLOCK
        if kind == 0:
            p, steps = Prompt(ids=b.haystack(n), needles=[], target=-1, answer=""), 0
        elif kind == 3:
            ln = rng.choice([128, 256, 512])
            X = b.haystack(ln)
            hay = b.haystack(n - 2 * ln)
            cut = int(rng.uniform(0.05, 0.7) * len(hay))
            ids = hay[:cut] + X + hay[cut:] + X
            p, steps = Prompt(ids=ids, needles=[], target=-1, answer=""), 0
        else:
            p, steps = b.niah(n, 1 if kind == 1 else 4), 8
        q_pos = {rng.randrange(lo, n) for _ in range(40 if kind != 3 else 16)}
        if kind == 3:
            q_pos |= {rng.randrange(n - ln + 4, n) for _ in range(28)}  # consultas dentro de la repetición
        rec, dt = day2.extract(m, tok, p, ALL, steps, q_pos)
        torch.save(rec, os.path.join(d, f"{i:04d}.pt"))
        print(f"p1train {i}: tipo={kind} {dt:.1f}s", flush=True)


def cmd_train(a):
    from raycull.runner import to_units, train
    files = sorted(f for dd in a.data.split(",") for f in glob.glob(os.path.join(DATA, dd, "*.pt")))
    units = []
    for f in files:
        units.append(to_units(torch.load(f, weights_only=False)))
    print(f"{len(units)} secuencias, U = {units[0]['keys'].shape[0]} unidades")
    cfg = Cfg(kind="dot", V=1, d=a.d)
    mdl = train(cfg, units, epochs=a.epochs)
    os.makedirs(os.path.join(DATA, "models"), exist_ok=True)
    torch.save({"cfg": f"dot:1:{a.d}", "state": mdl.state_dict(), "U": len(ALL) * 2},
               os.path.join(DATA, "models", f"p1_all_dot{a.d}{a.tag}.pt"))


def cmd_train_tok(a):
    from raycull.tokindex import train_tok, unit_data
    layers = ALL if a.all24 else MEM
    files = sorted(f for dd in a.data.split(",") for f in glob.glob(os.path.join(DATA, dd, "*.pt")))
    units = [unit_data(torch.load(f, weights_only=False), layers) for f in files]
    print(f"{len(units)} secuencias (capas {layers})", flush=True)
    for d in [int(x) for x in a.dims.split(",")]:
        mdl = train_tok(units, d, S=a.S, epochs=a.epochs)
        tag = "tok24" if a.all24 else "tok"
        torch.save({"d": d, "S": a.S, "state": mdl.state_dict(), "U": len(layers) * 2, "layers": layers},
                   os.path.join(DATA, "models", f"p1_{tag}_d{d}_S{a.S}.pt"))


def load_tok(d, S=16, int8=False, pre=None, Sp=64, bits=8):
    from raycull.tokindex import TokIndex, TokIndexInfer
    ck = torch.load(os.path.join(DATA, "models", f"p1_tok_d{d}_S{S}.pt"), weights_only=False)
    mdl = TokIndex(ck["U"], d).cuda()
    mdl.load_state_dict(ck["state"])
    mdl.eval()
    return TokIndexInfer(mdl, MEM, S=S, int8=int8, pre=pre, Sp=Sp, bits=bits)


def load_tok24(bits=4):
    from raycull.tokindex import TokIndex, TokIndexInfer
    ck = torch.load(os.path.join(DATA, "models", "p1_tok24_d16_S16.pt"), weights_only=False)
    mdl = TokIndex(ck["U"], ck["d"]).cuda()
    mdl.load_state_dict(ck["state"])
    mdl.eval()
    return TokIndexInfer(mdl, ck["layers"], S=16, int8=True, bits=bits)


def cmd_export_tok(a):
    """Exporta el índice por token a safetensors para raycull-engine (fp32, unidad u = capa·nkv + cabeza)."""
    from safetensors.torch import save_file
    ck = torch.load(os.path.join(DATA, "models", a.model), weights_only=False)
    st = {k.replace(".", "_"): v.detach().float().contiguous().cpu() for k, v in ck["state"].items()}
    meta = {"format": "raycull-tokidx-v1", "layers": json.dumps(ck.get("layers", MEM)), "d": str(ck["d"]),
            "block": str(ck["S"]), "bits": "4", "nkv": "2", "group": "7", "head_dim": "64", "hidden": "256",
            "unit_order": "layer_index*nkv + kv_head", "phi_input": "concat(k_pre_rope[t], k_pre_rope[t-1]) normalizado con k_mu/k_sd",
            "psi_input": "concat de las G consultas pre-RoPE del grupo, normalizado con q_mu/q_sd",
            "mlp": "gelu(x @ w1 + b1) @ w2 + b2", "quant": "int4 simétrico por token, escala = max|c|/7 (fp16)"}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    save_file(st, a.out, metadata=meta)
    print(f"exportado {a.out}: " + ", ".join(f"{k}{tuple(v.shape)}" for k, v in st.items()))


# ------------------------------------------------------------------ evaluación
def pre_grid(spec):
    return [(int(x.split(":")[0]), float(x.split(":")[1])) for x in spec.split(",")]


def pre_conditions(grid):
    c = [("densa", {}, 1.0, 64, None), ("tok16i8_mem@0.05", {l: "tok" for l in MEM}, 0.05, 16, "d16i8")]
    for sp, p in grid:
        c.append((f"pre_S{sp}_{int(p * 100)}%@0.05", {l: "tok" for l in MEM}, 0.05, 16, f"p{sp}_{p}"))
    return c


def tok_conditions(keeps):
    c = [("densa", {}, 1.0, 64, None)]
    for k in keeps:
        c += [
            (f"oraculo16_mem@{k:g}", {l: "oracle" for l in MEM}, k, 16, None),
            (f"tok8_mem@{k:g}", {l: "tok" for l in MEM}, k, 16, "d8"),
            (f"tok16_mem@{k:g}", {l: "tok" for l in MEM}, k, 16, "d16"),
            (f"tok16i8_mem@{k:g}", {l: "tok" for l in MEM}, k, 16, "d16i8"),
            (f"tok8i8_mem@{k:g}", {l: "tok" for l in MEM}, k, 16, "d8i8"),
        ]
    return c


def conditions(keeps):
    c = [("densa", {}, 1.0), ("local_mem", {l: "local" for l in MEM}, 0.0), ("local_todas", {l: "local" for l in ALL}, 0.0)]
    for k in keeps:
        c += [
            (f"d8_mem@{k:g}", {l: "index" for l in MEM}, k),
            (f"oraculo_mem@{k:g}", {l: "oracle" for l in MEM}, k),
            (f"d8_todas@{k:g}", {l: "index" for l in ALL}, k),
            (f"oraculo_todas@{k:g}", {l: "oracle" for l in ALL}, k),
            (f"varB_d8@{k:g}", {**{l: "local" for l in ALL}, **{l: "index" for l in MEM}}, k),
            (f"quest_mem@{k:g}", {l: "quest" for l in MEM}, k),
        ]
    return c


def load_index(m, tag=""):
    ck = torch.load(os.path.join(DATA, "models", f"p1_all_dot8{tag}.pt"), weights_only=False)
    cfg = day2.parse_cfg(ck["cfg"])
    ix = Indexer(cfg, ck["U"]).cuda()
    ix.load_state_dict(ck["state"])
    ix.eval()
    return D8Index(ix, m.nkv, m.nq // m.nkv)


@torch.no_grad()
def decode_with(m, logits, n, steps, pol):
    out = []
    for i in range(steps):
        t = int(torch.argmax(logits))
        out.append(t)
        logits = m.forward_chunk(torch.tensor([t], device="cuda"), n + i, None, mask_fn=pol)
    return out


@torch.no_grad()
def nll_tail(m, ids, P, pol, first_logits, chunk=64):
    """NLL media (nats/token) de ids[P:] con la política dada (forzado por el profesor)."""
    tot, cnt = 0.0, 0
    prev = first_logits
    for s in range(P, len(ids), chunk):
        e = min(len(ids), s + chunk)
        lg = m.forward_chunk(ids[s:e], s, None, mask_fn=pol, all_logits=True)  # [C, V]
        pred = torch.cat([prev[None], lg[:-1]], 0)
        tgt = ids[s:e]
        if s == P:  # el primer token de la cola se predice desde el prefijo: se excluye
            pred, tgt = pred[1:], tgt[1:]
        tot += float(F.cross_entropy(pred, tgt, reduction="sum"))
        cnt += tgt.numel()
        prev = lg[-1]
    return tot / cnt


def cmd_eval(a):
    tok, m = day2.load()
    index = load_index(m, a.index)
    b = Builder(tok, "eval", seed=23)
    keeps = [float(x) for x in a.keeps.split(",")]
    if a.all24:
        idx = {"t24": load_tok24(), "t3": load_tok(16, int8=True, bits=4)}
        conds = [("densa", {}, 1.0, 64, None),
                 ("local_todas", {l: "local" for l in ALL}, 0.0, 16, None),
                 ("retrofit_tok3_i4@0.05", {l: "tok" for l in MEM}, 0.05, 16, "t3"),
                 ("oraculo16_todas@0.05", {l: "oracle" for l in ALL}, 0.05, 16, None),
                 ("sparse_all_tok24_i4@0.05", {l: "tok" for l in ALL}, 0.05, 16, "t24")]
    elif a.i4:
        idx = {"d16i8": load_tok(16, int8=True), "d16i4": load_tok(16, int8=True, bits=4)}
        conds = [("densa", {}, 1.0, 64, None)]
        for k in keeps:
            conds += [(f"tok16i8_mem@{k:g}", {l: "tok" for l in MEM}, k, 16, "d16i8"),
                      (f"tok16i4_mem@{k:g}", {l: "tok" for l in MEM}, k, 16, "d16i4")]
    elif a.pre:
        idx = {"d16i8": load_tok(16, int8=True)}
        grid = pre_grid(a.pre_grid)
        for sp, p in grid:
            idx[f"p{sp}_{p}"] = load_tok(16, int8=True, pre=p, Sp=sp)
        conds = pre_conditions(grid)
    elif a.tok:
        idx = {"d8": load_tok(8), "d16": load_tok(16), "d16i8": load_tok(16, int8=True), "d8i8": load_tok(8, int8=True)}
        conds = tok_conditions(keeps)
    else:
        idx = {}
        conds = [(n, md, k, 64, "blk") for n, md, k in conditions(keeps)]
    idx["blk"] = index
    if a.only:
        import re
        conds = [c for c in conds if re.search(a.only, c[0])]
    R = defaultdict(list)
    ATT = defaultdict(list)
    OV = defaultdict(list)
    lens = [int(x) for x in a.lens.split(",")]
    t0 = time.time()
    for L in lens:
        m.set_yarn(day2.yarn_for(L))
        # --- NIAH: prefill denso del pajar, pregunta + respuesta con poda ---
        for kind, nn in (("1aguja", 1), ("8agujas", 8)):
            for i in range(a.niah):
                p = b.niah(L - 64, nn)
                ids = torch.tensor(p.ids, device="cuda")
                n = len(p.ids)
                P = n - p.tail_len
                m.alloc_cache(n + 32)
                m.prefill(ids[:P], None, extra=n - P + 32)
                for ix in idx.values():
                    ix.build(m, P, ALL)
                for name, modes, k, S_, ik in conds:
                    pol = Policy(m, modes, k, idx.get(ik), S=S_)
                    lg = m.forward_chunk(ids[P:], P, None, mask_fn=pol)
                    ans = tok.decode(decode_with(m, lg, n, 9, pol))
                    R[("niah", kind, L, name)].append(float(p.answer in ans.replace(" ", "")))
                    for l, v in pol.att.items():
                        ATT[(L, name)].extend(v)
                    for l in pol.ov1:
                        OV[("ov1", L, name)].extend(pol.ov1[l])
                        OV[("ov4", L, name)].extend(pol.ov4[l])
                    if ik in idx and getattr(idx[ik], "diag", None):
                        OV[("pre", L, name)].extend(idx[ik].diag)
                        idx[ik].diag = []
                print(f"[{time.time() - t0:.0f}s] NIAH {kind} {L // 1024}K #{i}: "
                      + " ".join(f"{c[0]}={int(R[('niah', kind, L, c[0])][-1])}" for c in conds), flush=True)
        # --- copia (pasaje repetido) y texto normal: NLL de los últimos 512 tokens ---
        for kind in ("copia", "texto"):
            for i in range(a.ppl):
                rng = b.rng
                hay = b.haystack(L - 1024 - 64)
                X = b.haystack(512)
                cut = int(rng.uniform(0.1, 0.6) * len(hay))
                end = X if kind == "copia" else b.haystack(512)
                seq = hay[:cut] + X + hay[cut:] + end
                ids = torch.tensor(seq, device="cuda")
                P = len(seq) - 512
                m.alloc_cache(len(seq) + 8)
                first = m.prefill(ids[:P], None, extra=520)
                for ix in idx.values():
                    ix.build(m, P, ALL)
                for name, modes, k, S_, ik in conds:
                    pol = Policy(m, modes, k, idx.get(ik), S=S_)
                    R[("nll", kind, L, name)].append(nll_tail(m, ids, P, pol, first))
                    for l in pol.ov1:
                        OV[("ov1", L, name)].extend(pol.ov1[l])
                        OV[("ov4", L, name)].extend(pol.ov4[l])
                    if ik in idx and getattr(idx[ik], "diag", None):
                        OV[("pre", L, name)].extend(idx[ik].diag)
                        idx[ik].diag = []
                print(f"[{time.time() - t0:.0f}s] NLL {kind} {L // 1024}K #{i}: "
                      + " ".join(f"{c[0]}={R[('nll', kind, L, c[0])][-1]:.3f}" for c in conds), flush=True)
    torch.save({"R": dict(R), "ATT": dict(ATT), "OV": dict(OV)}, os.path.join(DATA, f"phase1_results{a.tag}.pt"))
    report(dict(R), dict(ATT), lens, [c[0] for c in conds], a.tag, dict(OV))


def report(R, ATT, lens, names, tag="", OV=None):
    out = ["# RayCull · Fase 1 — atención podada dentro del modelo",
           "Qwen2.5-0.5B · prefill denso del pajar · pregunta/respuesta (NIAH) o últimos 512 tokens (NLL) con poda.",
           "Capas de memoria: 11, 13, 16 · bloque S=64 · ventana local 1024 + bloque sumidero · YaRN >32K.", ""]
    mean = lambda v: sum(v) / len(v)  # noqa: E731

    def tab(title, key, kind, fmt, scale=1.0, delta=False):
        out.append(f"### {title}")
        out.append("| condición | " + " | ".join(f"{L // 1024}K" for L in lens) + " | tokens atendidos (máx. L) |")
        out.append("|---|" + "---|" * (len(lens) + 1))
        for nm in names:
            cells = []
            for L in lens:
                v = R.get((key, kind, L, nm))
                if not v:
                    cells.append("—")
                    continue
                x = mean(v) * scale
                if delta:
                    x -= mean(R[(key, kind, L, "densa")]) * scale
                cells.append(fmt.format(x))
            att = ATT.get((lens[-1], nm))
            cells.append(f"{100 * mean(att):.1f} %" if att else "100 %")
            out.append(f"| {nm} | " + " | ".join(cells) + " |")
        out.append("")

    tab("Exactitud NIAH, 1 aguja (%)", "niah", "1aguja", "{:.0f}", 100)
    tab("Exactitud NIAH, 8 agujas (%)", "niah", "8agujas", "{:.0f}", 100)
    tab("NLL en el pasaje repetido (nats/token)", "nll", "copia", "{:.3f}")
    tab("Δ NLL en el pasaje repetido frente a densa", "nll", "copia", "{:+.3f}", delta=True)
    tab("NLL en texto normal (nats/token)", "nll", "texto", "{:.3f}")
    tab("Δ NLL en texto normal frente a densa", "nll", "texto", "{:+.3f}", delta=True)
    if OV:
        for key, title in (("ov1", "Solapamiento entre consultas consecutivas |S_t ∩ S_t-1| / |S_t| (%)"),
                           ("ov4", "Acierto contra la unión de las 4 selecciones previas (%)"),
                           ("pre", "Recall del prefiltro: parte de la selección sin prefiltro que sobrevive (%)")):
            out.append(f"### {title}")
            out.append("| condición | " + " | ".join(f"{L // 1024}K" for L in lens) + " |")
            out.append("|---|" + "---|" * len(lens))
            for nm in names:
                cells = [f"{100 * mean(OV[(key, L, nm)]):.1f}" if OV.get((key, L, nm)) else "—" for L in lens]
                if any(c != "—" for c in cells):
                    out.append(f"| {nm} | " + " | ".join(cells) + " |")
            out.append("")
    txt = "\n".join(out)
    open(os.path.join(RES, f"phase1_summary{tag}.md"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract-train")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--len", type=int, default=16384)
    p.add_argument("--kinds", default="0,1,2")
    p.add_argument("--out", default="p1train")
    p.add_argument("--seed", type=int, default=17)
    p = sub.add_parser("train")
    p.add_argument("--d", type=int, default=8)
    p.add_argument("--data", default="p1train")
    p.add_argument("--tag", default="")
    p.add_argument("--epochs", type=int, default=20)
    p = sub.add_parser("eval")
    p.add_argument("--lens", default="16384,32768,65536,131072")
    p.add_argument("--keeps", default="0.02,0.05")
    p.add_argument("--niah", type=int, default=6)
    p.add_argument("--ppl", type=int, default=4)
    p.add_argument("--tag", default="")
    p.add_argument("--index", default="", help="sufijo del índice d=8 (p.ej. _copy)")
    p.add_argument("--only", default="")
    p.add_argument("--tok", action="store_true", help="evalúa los índices por token (S=16)")
    p.add_argument("--pre", action="store_true", help="evalúa el prefiltro jerárquico (cotas min/max por bloque)")
    p.add_argument("--i4", action="store_true", help="compara códigos int8 frente a int4")
    p.add_argument("--all24", action="store_true", help="evalúa sparse-all (índice por token en las 24 capas)")
    p.add_argument("--pre-grid", default="64:0.25,32:0.25,16:0.25,16:0.1", help="Sp:fracción,...")
    p = sub.add_parser("train-tok")
    p.add_argument("--data", default="p1train,p1copy")
    p.add_argument("--dims", default="8,16")
    p.add_argument("--S", type=int, default=16)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--all24", action="store_true", help="entrena las 24 capas (sparse-all)")
    p = sub.add_parser("export-tok")
    p.add_argument("--model", default="p1_tok24_d16_S16.pt")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "raycull_tokidx_qwen05_all24_d16.safetensors"))
    p = sub.add_parser("report")
    p.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "report":
        r = torch.load(os.path.join(DATA, f"phase1_results{a.tag}.pt"), weights_only=False)
        lens = sorted({k[2] for k in r["R"]})
        names = list(dict.fromkeys(k[3] for k in r["R"]))
        return report(r["R"], r["ATT"], lens, names, a.tag, r.get("OV"))
    {"extract-train": cmd_extract_train, "train": cmd_train, "eval": cmd_eval, "train-tok": cmd_train_tok,
     "export-tok": cmd_export_tok}[a.cmd](a)


if __name__ == "__main__":
    main()
