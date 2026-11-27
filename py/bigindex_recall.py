"""Recall de masa de atención del índice frente al oráculo (top-K bloques por masa real), por bloque de capas.
Uso: python bigindex_recall.py [n=8] [modelos=big7b] [datos=big7b]
  modelos: carpeta de py/data con models/blk*_d16.pt; datos: carpeta con blk*/ (usa sus últimas n secuencias)."""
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
for b in range(4):
    mp = os.path.join(DATA, mdir, "models", f"blk{b}_d16.pt")
    if not os.path.exists(mp):
        continue
    ck = torch.load(mp, weights_only=False)
    files = sorted(glob.glob(os.path.join(DATA, ddir, f"blk{b}", "*.pt")))[-n:]
    acc = {k: [] for k in ["idx2", "orc2", "idx5", "orc5"]}
    mdl = None
    for f in files:
        u = unit_data(torch.load(f, weights_only=False), ck["layers"])
        if mdl is None:
            U, _, hd = u["keys"].shape
            mdl = TokIndex(U, 16, hd=hd, G=u["q"].shape[-1] // hd).cuda()
            mdl.load_state_dict(ck["state"])
            mdl.eval()
        with torch.no_grad():
            pf, fm, far = teacher_tokens(u, S)
            keys = u["keys"].cuda().float()
            N = keys.shape[1]
            cd = mdl.codes(with_prev(keys))
            if INT4:  # como tok_mlp2 del motor: int4 simétrico por token, escala absmax/7
                scl = cd.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 7
                cd = (cd / scl).round().clamp(-7, 7) * scl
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
    r = {k: sum(v) / len(v) for k, v in acc.items()}
    print(f"capas {ck['layers'][0]:>2}-{ck['layers'][-1]:<2}: recall@2% índice {r['idx2']:.3f} / oráculo {r['orc2']:.3f} · "
          f"recall@5% índice {r['idx5']:.3f} / oráculo {r['orc5']:.3f}", flush=True)
