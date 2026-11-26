"""RayCull · Fase 0 · Día 2 — calidad del ping (recall, solapamiento entre pasos, ping vacío).

Subcomandos:
  probe          elige las capas de memoria (masa de atención sobre la aguja por capa/cabeza KV)
  extract-train  secuencias de 16K con consultas en posiciones aleatorias (+ NIAH) -> data/train/
  extract-eval   NIAH 1 y 8 agujas a 16K..256K con 32 pasos de decode -> data/eval/
  train          entrena los indexadores (esfera3, cápsula3, dot8, dot16) por destilación
  eval           recall de aguja / masa, solapamiento, ping vacío; baselines Quest, oráculo, aleatorio
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from tokenizers import Tokenizer  # noqa: E402

from raycull.data import Builder, Prompt  # noqa: E402
from raycull.qwen import DEFAULT_SNAPSHOT, Capture, Qwen2  # noqa: E402
from raycull.teacher import S_BLOCK, W_LOCAL, k_post_rope, n_far, teacher  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(os.path.dirname(ROOT), "results")


def load():
    tok = Tokenizer.from_file(os.path.join(DEFAULT_SNAPSHOT, "tokenizer.json"))
    return tok, Qwen2()


def yarn_for(n: int) -> float:
    return 1.0 if n <= 32768 else float(2 ** int((n - 1) // 32768).bit_length())


def run_prompt(m, p, layers, steps, extra_q=()):
    """Prefill + decode capturando claves pre-RoPE (capas `layers`) y q en los pasos de decode."""
    ids = torch.tensor(p.ids, device="cuda")
    n = len(p.ids)
    m.set_yarn(yarn_for(n + steps))
    cap = Capture(layers=list(layers), q_positions=set(extra_q))
    logits = m.prefill(ids, cap, extra=steps + 8)
    out = m.decode(logits, n, steps, cap) if steps else []
    return cap, out


# ------------------------------------------------------------------ probe
def cmd_probe(a):
    tok, m = load()
    b = Builder(tok, "train", seed=1)
    L = list(range(m.nl))
    mass = torch.zeros(m.nl, m.nkv)
    correct = 0
    for i in range(a.n):
        p = b.niah(a.len, 1)
        cap, out = run_prompt(m, p, L, 8)
        ans = tok.decode(out)
        correct += p.answer in ans.replace(" ", "")
        span = p.needles[0]["value_span"]
        n = len(p.ids)
        for l in L:
            kp = k_post_rope(m, cap.keys[l], n + 8)
            for s in range(8):
                t = n + s
                _, _, pg = teacher(m, kp, cap.queries[l][t].cuda(), t, (n + 8) // S_BLOCK + 1)
                mass[l] += pg[:, span[0]: span[1]].sum(-1).cpu() / 8
        print(f"probe {i}: respuesta={ans!r} esperado={p.answer}")
    mass /= a.n
    print(f"\nexactitud del modelo denso a {a.len}: {correct}/{a.n}")
    print("masa media de atención sobre los dígitos de la aguja (pasos 0-7), por capa y cabeza KV:")
    for l in L:
        print(f"  capa {l:2d}: " + "  ".join(f"kv{g}={mass[l, g]:.3f}" for g in range(m.nkv)))
    top = sorted(L, key=lambda l: -float(mass[l].max()))[: a.k]
    print("capas de memoria elegidas:", sorted(top))
    os.makedirs(DATA, exist_ok=True)
    json.dump({"layers": sorted(top), "mass": mass.tolist(), "acc": correct / a.n},
              open(os.path.join(DATA, "probe.json"), "w"), indent=1)


# ------------------------------------------------------------------ extracción
def extract(m, tok, p, layers, steps, q_pos):
    """Ejecuta el prompt y guarda claves pre-RoPE, consultas pre-RoPE y el profesor por bloque."""
    t0 = time.time()
    cap, out = run_prompt(m, p, layers, steps, extra_q=q_pos)
    n = len(p.ids)
    N = n + steps
    nb = (N + S_BLOCK - 1) // S_BLOCK
    qpos = sorted(set(q_pos) | set(range(n, n + steps)))
    qpos = [t for t in qpos if n_far(t) >= 2]
    keys = torch.stack([cap.keys[l][:, :N] for l in layers])  # [L, nkv, N, hd]
    Q = torch.stack([torch.stack([cap.queries[l][t] for l in layers]) for t in qpos])  # [nQ, L, nq, hd]
    A = torch.zeros(len(qpos), len(layers), m.nkv, nb, dtype=torch.float16)
    far = torch.zeros(len(qpos), len(layers), m.nkv)
    for li, l in enumerate(layers):
        kp = k_post_rope(m, cap.keys[l], N)
        for qi, t in enumerate(qpos):
            a_, f_, _ = teacher(m, kp, cap.queries[l][t].cuda(), t, nb)
            A[qi, li] = a_.half().cpu()
            far[qi, li] = f_.cpu()
        del kp
    ans = tok.decode(out) if out else ""
    rec = {
        "keys": keys.cpu(), "q": Q, "pos": torch.tensor(qpos), "A": A, "far": far, "n": n,
        "steps": steps, "yarn": m.yarn, "needles": p.needles, "target": p.target, "answer": p.answer,
        "decoded": ans, "correct": bool(p.answer) and p.answer in ans.replace(" ", ""), "layers": list(layers),
    }
    return rec, time.time() - t0


def layers_from_probe():
    return json.load(open(os.path.join(DATA, "probe.json")))["layers"]


def cmd_extract_train(a):
    tok, m = load()
    layers = layers_from_probe()
    b = Builder(tok, "train", seed=7)
    rng = b.rng
    d = os.path.join(DATA, "train")
    os.makedirs(d, exist_ok=True)
    for i in range(a.n):
        kind = i % 3  # 0: texto puro, 1: NIAH 1 aguja, 2: NIAH 4 agujas
        n = a.len - 16
        if kind == 0:
            p = Prompt(ids=b.haystack(n), needles=[], target=-1, answer="")
            steps = 0
        else:
            p = b.niah(n, 1 if kind == 1 else 4)
            steps = 8
        lo = W_LOCAL + 16 * S_BLOCK
        q_pos = {rng.randrange(lo, n) for _ in range(40)}
        s0 = rng.randrange(lo, n - 16)
        q_pos |= set(range(s0, s0 + 12))  # tramo consecutivo (solapamiento entre pasos)
        rec, dt = extract(m, tok, p, layers, steps, q_pos)
        torch.save(rec, os.path.join(d, f"{i:04d}.pt"))
        print(f"train {i}: tipo={kind} consultas={len(rec['pos'])} {dt:.1f}s", flush=True)


def cmd_extract_eval(a):
    tok, m = load()
    layers = layers_from_probe()
    b = Builder(tok, "eval", seed=11)
    d = os.path.join(DATA, "eval")
    os.makedirs(d, exist_ok=True)
    plan = [(int(x.split(":")[0]), int(x.split(":")[1])) for x in a.plan.split(",")]
    for L, cnt in plan:
        for kind, nn in (("single", 1), ("multi", 8)):
            for i in range(cnt):
                f = os.path.join(d, f"{kind}_{L // 1024}k_{i}.pt")
                if os.path.exists(f):
                    continue
                p = b.niah(L - 64, nn)
                rec, dt = extract(m, tok, p, layers, a.steps, set())
                rec["kind"], rec["L"] = kind, L
                torch.save(rec, f)
                print(f"eval {kind} {L // 1024}K #{i}: correcto={rec['correct']} "
                      f"({rec['decoded'][:12]!r} vs {p.answer}) yarn={rec['yarn']} {dt:.1f}s", flush=True)


# ------------------------------------------------------------------ entrenamiento / evaluación
CONFIGS = ["sphere:1:3", "sphere:4:3", "capsule:1:3", "capsule:4:3", "dot:1:8", "dot:1:16"]


def parse_cfg(s):
    from raycull.indexer import Cfg
    k, V, d = s.split(":")
    return Cfg(kind=k, V=int(V), d=int(d))


def cmd_train(a):
    from raycull.runner import load_dir, to_units, train
    recs = load_dir(os.path.join(DATA, "train"))
    units = [to_units(r) for r in recs]
    del recs
    print(f"{len(units)} secuencias de entrenamiento, {sum(u['q'].shape[1] for u in units)} consultas")
    os.makedirs(os.path.join(DATA, "models"), exist_ok=True)
    for s in a.configs.split(","):
        cfg = parse_cfg(s)
        mdl = train(cfg, units, epochs=a.epochs)
        torch.save({"cfg": s, "state": mdl.state_dict()}, os.path.join(DATA, "models", f"{cfg.name}.pt"))


def retrieval_unit():
    pj = json.load(open(os.path.join(DATA, "probe.json")))
    best = max(((li, g) for li, l in enumerate(pj["layers"]) for g in range(2)),
               key=lambda x: pj["mass"][pj["layers"][x[0]]][x[1]])
    return best[0] * 2 + best[1], f"capa {pj['layers'][best[0]]} kv{best[1]}"


def cmd_eval(a):
    import glob

    from raycull.indexer import Indexer
    from raycull.runner import evaluate
    models = {}
    for f in sorted(glob.glob(os.path.join(DATA, "models", "*.pt"))):
        ck = torch.load(f, weights_only=False)
        cfg = parse_cfg(ck["cfg"])
        mdl = Indexer(cfg, 6).cuda()
        mdl.load_state_dict(ck["state"])
        mdl.eval()
        models[cfg.name] = mdl
    ru, ru_name = retrieval_unit()
    files = sorted(glob.glob(os.path.join(DATA, "eval", "*.pt")))

    def gen():
        for f in files:
            yield torch.load(f, weights_only=False)

    R = evaluate(models, gen(), ru)
    torch.save(dict(R), os.path.join(DATA, "eval_results.pt"))
    report(R, ru_name)


def report(R, ru_name):
    import statistics as st
    os.makedirs(RES, exist_ok=True)
    rows = ["metric,method,kind,L,keep,mean,n"]
    for (met, meth, kind, L, keep), v in sorted(R.items(), key=lambda x: str(x[0])):
        rows.append(f"{met},{meth},{kind},{L},{keep},{st.mean(v):.4f},{len(v)}")
    open(os.path.join(RES, "day2.csv"), "w").write("\n".join(rows))
    lens = sorted({k[3] for k in R})
    meths = ["sphere3_V1", "sphere3_V4", "capsule3_V1", "capsule3_V4", "dot8_V1", "dot16_V1",
             "quest64", "oracle", "recency", "random"]
    out = []

    def table(title, met, kind, keep):
        out.append(f"\n### {title}")
        out.append("| método | " + " | ".join(f"{L // 1024}K" for L in lens) + " |")
        out.append("|---|" + "---|" * len(lens))
        for mt in meths:
            cells = []
            for L in lens:
                v = R.get((met, mt, kind, L, keep))
                cells.append(f"{100 * sum(v) / len(v):.1f}" if v else "—")
            if any(c != "—" for c in cells):
                out.append(f"| {mt} | " + " | ".join(cells) + " |")

    acc = " · ".join(f"{L // 1024}K: 1 aguja {100 * sum(R[('correcto', 'denso', 'single', L, 0)]) / len(R[('correcto', 'denso', 'single', L, 0)]):.0f}%"
                     f" / 8 agujas {100 * sum(R[('correcto', 'denso', 'multi', L, 0)]) / len(R[('correcto', 'denso', 'multi', L, 0)]):.0f}%"
                     for L in lens if ("correcto", "denso", "single", L, 0) in R)
    out.append(f"Exactitud del modelo denso (Qwen2.5-0.5B, YaRN >32K): {acc}")
    out.append(f"Unidad de recuperación: {ru_name}")
    table("Recall de la aguja (1 aguja), unidad de recuperación, 5 % conservado", "aguja_ret", "single", 0.05)
    table("Recall de la aguja (1 aguja), unidad de recuperación, 2 % conservado", "aguja_ret", "single", 0.02)
    table("Recall de la aguja (8 agujas, 1 preguntada), unidad de recuperación, 5 % conservado", "aguja_ret", "multi", 0.05)
    table("Recall de la aguja (8 agujas), unidad de recuperación, 2 % conservado", "aguja_ret", "multi", 0.02)
    table("Recall de la aguja (1 aguja), media de las 6 unidades, 5 %", "aguja_media", "single", 0.05)
    table("Recall de masa de atención (1 aguja), 5 % conservado", "masa", "single", 0.05)
    table("Recall de masa de atención (8 agujas), 2 % conservado", "masa", "multi", 0.02)
    table("Recall de masa de atención (1 aguja), K = 32 bloques fijos", "masa", "single", 32)
    table("Solapamiento paso a paso (|S_t ∩ S_t-1| / K), 1 aguja, 2 %", "solape_1", "single", 0.02)
    table("Acierto de caché con la unión de los 4 pasos previos, 1 aguja, 2 %", "solape_w4", "single", 0.02)
    table("Solapamiento paso a paso, K = 32", "solape_1", "single", 32)
    table("Tasa de ping vacío (1 aguja)", "vacio", "single", 0)
    table("Ping vacío falso (vacío con masa lejana ≥ 5 %)", "vacio_falso", "single", 0)
    table("Masa lejana perdida por pings vacíos", "masa_perdida", "single", 0)
    meths[:] = ["profesor<5%"]
    table("Referencia: consultas con masa lejana < 5 % según el profesor", "vacio", "single", 0)
    txt = "\n".join(out)
    print(txt)
    open(os.path.join(RES, "day2_summary.md"), "w", encoding="utf-8").write("# RayCull · Día 2\n" + txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--len", type=int, default=16384)
    p.add_argument("--k", type=int, default=3)
    p = sub.add_parser("extract-train")
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--len", type=int, default=16384)
    p = sub.add_parser("extract-eval")
    p.add_argument("--plan", default="16384:8,32768:8,65536:8,131072:6,262144:4")
    p.add_argument("--steps", type=int, default=32)
    p = sub.add_parser("train")
    p.add_argument("--configs", default=",".join(CONFIGS))
    p.add_argument("--epochs", type=int, default=20)
    sub.add_parser("eval")
    a = ap.parse_args()
    {"probe": cmd_probe, "extract-train": cmd_extract_train, "extract-eval": cmd_extract_eval,
     "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
