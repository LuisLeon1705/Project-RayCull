"""¿Puede K bajar a 3–4 bits sin romper la atención? Prueba cuantizadores con estadísticas por canal (estilo KIVI)
y centrado por grupo de tokens, frente al int8 rotado actual. KL de la atención real del 7B (consultas y claves
reales, con RoPE) frente a la exacta, solo K cuantizada.
Uso: python tq_probe2.py [carpeta=big7b] [bloques=0,1,2,3] [ficheros por bloque=1]
"""
import glob
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from raycull.runner import rope_apply  # noqa: E402

DEV = "cuda"
LM3 = torch.tensor([-2.1520, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1520], device=DEV)
LM4 = torch.tensor([-2.7326, -2.0690, -1.6181, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
                    0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326], device=DEV)


def hadamard(hd):
    H = torch.tensor([[1.0]])
    while H.shape[0] < hd:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return (H / math.sqrt(hd)).to(DEV)


def q_int(x, bits):  # simétrico por token (fila), absmax
    m = 2 ** (bits - 1) - 1
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / m
    return (x / s).round().clamp(-m, m) * s


def q_lm(x, lv):  # Lloyd-Max por token con escala RMS
    s = x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-8)
    return lv[((x / s)[..., None] - lv).abs().argmin(-1)] * s


def groups(x, gt):  # [N, hd] -> [N/gt, gt, hd] (descarta la cola)
    n = x.shape[0] // gt * gt
    return x[:n].view(-1, gt, x.shape[1]), n


def q_chan(x, bits, gt):  # asimétrico por canal sobre grupos de gt tokens (min/max fp16 por canal y grupo)
    xg, n = groups(x, gt)
    lo, hi = xg.amin(1, keepdim=True), xg.amax(1, keepdim=True)
    m = 2 ** bits - 1
    s = ((hi - lo) / m).clamp_min(1e-8)
    out = x.clone()
    out[:n] = (((xg - lo) / s).round().clamp(0, m) * s + lo).view(n, -1)
    return out


def centered(x, gt, inner):  # resta la media por canal del grupo (fp16) y cuantiza el resto con `inner`
    xg, n = groups(x, gt)
    mu = xg.mean(1, keepdim=True).half().float()
    out = x.clone()
    out[:n] = (inner((xg - mu).view(n, -1)).view_as(xg) + mu).view(n, -1)
    return out


def run():
    ddir = sys.argv[1] if len(sys.argv) > 1 else "big7b"
    blks = [int(b) for b in (sys.argv[2] if len(sys.argv) > 2 else "0,1,2,3").split(",")]
    nf = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    files = []
    for b in blks:
        files += sorted(glob.glob(os.path.join(os.path.dirname(__file__), "data", ddir, f"blk{b}", "*.pt")))[-nf:]
    rec0 = torch.load(files[0], weights_only=False)
    hd = rec0["keys"].shape[-1]
    H = hadamard(hd)
    sign = (torch.randint(0, 2, (hd,), generator=torch.Generator().manual_seed(1)) * 2 - 1).float().to(DEV)
    rot = lambda x: (x * sign) @ H.T  # noqa: E731
    unrot = lambda y: (y @ H) * sign  # noqa: E731
    # (nombre, bytes por token para D=128, función)
    V = [
        ("int8 rotado (actual)", 128 + 2, lambda k: unrot(q_int(rot(k), 8))),
        ("int6 rotado", 96 + 2, lambda k: unrot(q_int(rot(k), 6))),
        ("int5 rotado", 80 + 2, lambda k: unrot(q_int(rot(k), 5))),
        ("LM4 rotado", 64 + 2, lambda k: unrot(q_lm(rot(k), LM4))),
        ("canal int4 g16", 64 + 32, lambda k: q_chan(k, 4, 16)),
        ("canal int4 g64", 64 + 8, lambda k: q_chan(k, 4, 64)),
        ("canal int3 g16", 48 + 32, lambda k: q_chan(k, 3, 16)),
        ("canal int3 g64", 48 + 8, lambda k: q_chan(k, 3, 64)),
        ("centrada g16 + LM4 rot", 64 + 2 + 16, lambda k: centered(k, 16, lambda r: unrot(q_lm(rot(r), LM4)))),
        ("centrada g64 + LM4 rot", 64 + 2 + 4, lambda k: centered(k, 64, lambda r: unrot(q_lm(rot(r), LM4)))),
        ("centrada g16 + LM3 rot", 48 + 2 + 16, lambda k: centered(k, 16, lambda r: unrot(q_lm(rot(r), LM3)))),
        ("centrada g64 + LM3 rot", 48 + 2 + 4, lambda k: centered(k, 64, lambda r: unrot(q_lm(rot(r), LM3)))),
        ("centrada g16 + int5 rot", 80 + 2 + 16, lambda k: centered(k, 16, lambda r: unrot(q_int(rot(r), 5)))),
    ]
    res = {name: {} for name, _, _ in V}
    for f in files:
        rec = torch.load(f, weights_only=False)
        K = rec["keys"].float().to(DEV)  # [L, nkv, N, hd] pre-RoPE
        Q = rec["q"].float().to(DEV)     # [nQ, L, nq, hd]
        pos = rec["pos"].to(DEV)
        L, nkv, N, _ = K.shape
        G = Q.shape[2] // nkv
        mask = torch.arange(N, device=DEV)[None, :] > pos[:, None]
        for li in range(L):
            layer = rec["layers"][li]
            for g in range(nkv):
                k = rope_apply(K[li, g], torch.arange(N), 1.0, rec["theta"], rec["orig_max"])
                q = rope_apply(Q[:, li, g * G:(g + 1) * G].transpose(0, 1), pos, 1.0, rec["theta"], rec["orig_max"])
                ref = torch.log_softmax((q @ k.T / math.sqrt(hd)).masked_fill(mask[None], -1e9), -1)
                for name, _, fn in V:
                    lp = torch.log_softmax((q @ fn(k).T / math.sqrt(hd)).masked_fill(mask[None], -1e9), -1)
                    res[name].setdefault(layer, []).append(float((ref.exp() * (ref - lp)).sum(-1).mean()))
        del K, Q
    layers = sorted(next(iter(res.values())).keys())
    print(f"{len(files)} ficheros de {ddir}, capas {layers[0]}..{layers[-1]}; KL media por capa (solo K) y suma sobre capas")
    print(f"{'variante':<26} {'B/tok':>6} {'media':>8} {'peor capa':>10} {'suma':>8}")
    for name, nb, _ in V:
        per = [sum(v) / len(v) for v in res[name].values()]
        print(f"{name:<26} {nb:>6} {sum(per) / len(per):>8.4f} {max(per):>10.4f} {sum(per):>8.3f}")
    if os.environ.get("PER_LAYER"):
        sel = [n for n, _, _ in V if n in os.environ["PER_LAYER"].split(",")]
        print("capa " + " ".join(f"{n[:14]:>14}" for n in sel))
        for l in layers:
            print(f"{l:>4} " + " ".join(f"{sum(res[n][l]) / len(res[n][l]):>14.4f}" for n in sel))


if __name__ == "__main__":
    with torch.no_grad():
        run()
