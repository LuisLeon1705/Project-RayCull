"""Recall de masa de atención del índice frente al oráculo (top-K bloques por masa real), por bloque de capas.
Uso: python bigindex_recall.py [n=8] [modelos=big7b] [datos=big7b]  (entorno: D=16 dimensión, INT4=1, BLKS=0,1,2,3)
  modelos: carpeta de py/data con models/blk*_d{D}.pt; datos: carpeta con blk*/ (usa sus últimas n secuencias).
  Además del recall de masa al 2 % / 5 %, mide el acierto del bloque principal: si el bloque lejano con más masa del
  profesor entra en el top-128 / top-256 del índice (todas las consultas y las de recuperación, masa del bloque ≥ 0,3)."""
import glob
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from bigindex import DATA, S_BLOCK  # noqa: E402
from raycull.tokindex import TokIndex, teacher_tokens, unit_data, with_prev  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
mdir = sys.argv[2] if len(sys.argv) > 2 else "big7b"
ddir = sys.argv[3] if len(sys.argv) > 3 else mdir
S = S_BLOCK
INT4 = os.environ.get("INT4", "0") == "1"
BITS = int(os.environ.get("BITS", "4"))
DI = int(os.environ.get("D", "16"))
BLKS = [int(b) for b in os.environ.get("BLKS", "0,1,2,3").split(",")]
KS = [int(k) for k in os.environ.get("KS", "128,256").split(",")]  # presupuestos del acierto del bloque principal
for b in BLKS:
    mp = os.path.join(DATA, mdir, "models", f"blk{b}_d{DI}.pt")
    if not os.path.exists(mp):
        continue
    ck = torch.load(mp, weights_only=False)
    files = sorted(glob.glob(os.path.join(DATA, ddir, f"blk{b}", "*.pt")))[-n:]
    acc = {k: [] for k in ["idx2", "orc2", "idx5", "orc5"]}
    hit = {f"{t}{K}": [] for t in "hr" for K in KS}
    mdl = None
    for f in files:
        u = unit_data(torch.load(f, weights_only=False), ck["layers"])
        if mdl is None:
            U, _, hd = u["keys"].shape
            mdl = TokIndex(U, ck["d"], hd=hd, G=u["q"].shape[-1] // hd).cuda()
            mdl.load_state_dict(ck["state"])
            mdl.eval()
        with torch.no_grad():
            pf, fm, far = teacher_tokens(u, S)
            keys = u["keys"].cuda().float()
            N = keys.shape[1]
            cd = mdl.codes(with_prev(keys))
            if INT4:  # como tok_mlp2 del motor: int4 simétrico por token, escala absmax/7 (BITS=2/3: otros anchos)
                qm = 2 ** (BITS - 1) - 1
                if BITS == 2:  # 4 niveles ±1, ±3 (sin cero) con escala absmax/3
                    scl = cd.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 3
                    cd = ((cd / scl + 3) / 2).round().clamp(0, 3) * 2 - 3
                    cd = cd * scl
                else:
                    scl = cd.abs().amax(-1, keepdim=True).clamp_min(1e-6) / qm
                    cd = (cd / scl).round().clamp(-qm, qm) * scl
            sc = torch.einsum("uqd,und->uqn", mdl.queries(u["q"].cuda().float()), cd)
            NB = N // S
            P = pf / fm.clamp_min(1e-6).unsqueeze(-1)
            Pb = P[..., : NB * S].reshape(U, -1, NB, S).sum(-1)
            farb = far[:, : NB * S].reshape(-1, NB, S).any(-1)
            sb = sc[..., : NB * S].reshape(U, -1, NB, S).amax(-1).masked_fill(~farb[None], -float("inf"))
            ok = fm > 1e-4
            for frac, tag in [(0.02, "2"), (0.05, "5")]:
                K = (farb.sum(-1).float() * frac).round().clamp_min(1).long()
                for name, s in [("idx", sb), ("orc", Pb.masked_fill(~farb[None], -1.0))]:
                    rank = s.argsort(-1, descending=True).argsort(-1)
                    sel = (rank < K[None, :, None]) & farb[None]
                    acc[name + tag].append(float((Pb * sel).sum(-1)[ok].mean()))
            # bloque principal del profesor: ¿entra en el top-K del índice?
            top = Pb.masked_fill(~farb[None], -1.0).argmax(-1, keepdim=True)  # [U, Q, 1]
            peak = Pb.gather(-1, top)[..., 0]
            rk = (sb > sb.gather(-1, top)).sum(-1)  # bloques con puntuación mayor que el principal
            for K in KS:
                h = (rk < K)[ok]
                hit[f"h{K}"].append(float(h.float().mean()))
                rsel = ok & (peak >= 0.3)
                if rsel.any():
                    hit[f"r{K}"].append(float((rk < K)[rsel].float().mean()))
    r = {k: sum(v) / len(v) for k, v in acc.items()}
    r.update({k: (sum(v) / len(v) if v else float("nan")) for k, v in hit.items()})
    print(f"capas {ck['layers'][0]:>2}-{ck['layers'][-1]:<2}: recall@2% índice {r['idx2']:.3f} / oráculo {r['orc2']:.3f} · "
          f"recall@5% índice {r['idx5']:.3f} / oráculo {r['orc5']:.3f} · bloque principal en top-" + "/".join(map(str, KS)) + ": "
          + "/".join(f"{r[f'h{K}']:.3f}" for K in KS) + " (recuperación " + "/".join(f"{r[f'r{K}']:.3f}" for K in KS) + ")", flush=True)
