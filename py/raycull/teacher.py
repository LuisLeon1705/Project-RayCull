"""Profesor: atención densa real de una capa, agregada por cabeza KV y por bloque."""
from __future__ import annotations

import torch

S_BLOCK = 64     # tokens por bloque
W_LOCAL = 1024   # ventana local residente en GPU (fuera del índice)
SINK_BLOCKS = 1  # bloque(s) sumidero iniciales, siempre residentes (fuera del índice)


def n_far(t: int, S: int = S_BLOCK, W: int = W_LOCAL) -> int:
    """Nº de bloques completos anteriores a la ventana local para una consulta en la posición t."""
    return max(0, (t + 1 - W) // S)


@torch.no_grad()
def k_post_rope(m, keys_pre: torch.Tensor, T: int) -> torch.Tensor:
    """keys_pre [nkv, N, hd] (fp16, GPU) -> claves post-RoPE [nkv, T, hd] fp32."""
    pos = torch.arange(T, device=keys_pre.device)
    return m.rope_at(keys_pre[:, :T].float(), pos).float()


@torch.no_grad()
def teacher(m, k_post: torch.Tensor, q_pre: torch.Tensor, t: int, nb_total: int, S: int = S_BLOCK, W: int = W_LOCAL):
    """Para una consulta en la posición t (q_pre [nq, hd]) devuelve:
    A [nkv, nb_total] masa de atención por bloque lejano (0 fuera de los candidatos),
    far [nkv] masa total en bloques lejanos candidatos, pg [nkv, t+1] atención por token (media del grupo).
    """
    nkv = k_post.shape[0]
    nq, hd = q_pre.shape
    G = nq // nkv
    q = m.rope_at(q_pre.float().unsqueeze(1), torch.tensor([t])).float()[:, 0]  # [nq, hd]
    K = k_post[:, : t + 1]  # [nkv, t+1, hd]
    logits = torch.einsum("gjd,gtd->gjt", q.view(nkv, G, hd), K) / hd**0.5
    pg = torch.softmax(logits, dim=-1).mean(1)  # [nkv, t+1]
    nf = n_far(t, S, W)
    A = torch.zeros(nkv, nb_total, device=k_post.device)
    if nf > 0:
        A[:, :nf] = pg[:, : nf * S].reshape(nkv, nf, S).sum(-1)
    A[:, :SINK_BLOCKS] = 0
    return A, A.sum(-1), pg
