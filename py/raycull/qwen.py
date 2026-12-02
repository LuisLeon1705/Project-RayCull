"""Qwen2 mínimo en PyTorch (sin transformers) con prefill por trozos, decode y captura de q/k pre-RoPE.

- Pesos bf16 desde safetensors; caché KV preasignada (bf16) de tamaño fijo.
- RoPE estilo Qwen (rotate_half) con YaRN opcional (factor > 1) para contextos > 32K.
- Captura en las capas pedidas: claves pre-RoPE de todas las posiciones y consultas pre-RoPE en
  posiciones concretas (y en cada paso de decode).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.nn.attention.bias import causal_lower_right

DEFAULT_SNAPSHOT = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987"
)


def yarn_inv_freq(dim: int, base: float, factor: float, orig_max: int, beta_fast=32.0, beta_slow=1.0):
    """inv_freq y factor de atención de YaRN (misma fórmula que transformers)."""
    pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    inv_extra = 1.0 / pos_freqs
    if factor <= 1.0:
        return inv_extra.float(), 1.0
    inv_inter = 1.0 / (factor * pos_freqs)

    def corr_dim(n_rot):
        return (dim * math.log(orig_max / (n_rot * 2 * math.pi))) / (2 * math.log(base))

    low = max(math.floor(corr_dim(beta_fast)), 0)
    high = min(math.ceil(corr_dim(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    ramp = ((torch.arange(dim // 2, dtype=torch.float64) - low) / (high - low)).clamp(0, 1)
    extra_factor = 1 - ramp
    inv = inv_inter * (1 - extra_factor) + inv_extra * extra_factor
    return inv.float(), 0.1 * math.log(factor) + 1.0


def llama3_inv_freq(dim: int, base: float, factor: float = 8.0, low_freq_factor: float = 1.0,
                    high_freq_factor: float = 4.0, orig_max: int = 8192):
    """inv_freq de Llama-3 (`rope_type='llama3'`, misma fórmula que Hugging Face / model.rs)."""
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    low_wl = orig_max / low_freq_factor
    high_wl = orig_max / high_freq_factor
    wl = 2.0 * math.pi / inv
    smooth = (orig_max / wl - low_freq_factor) / (high_freq_factor - low_freq_factor)
    scaled = torch.where(
        wl < high_wl,
        inv,
        torch.where(wl > low_wl, inv / factor, (1.0 - smooth) * (inv / factor) + smooth * inv),
    )
    return scaled.float(), 1.0


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


@dataclass
class Capture:
    layers: list[int]
    q_positions: set[int] = field(default_factory=set)
    keys: dict = field(default_factory=dict)  # layer -> [n_kv, N, hd] fp16 (CPU o GPU)
    queries: dict = field(default_factory=dict)  # layer -> {pos: [n_q, hd] fp16}


class Qwen2:
    def __init__(self, path: str = DEFAULT_SNAPSHOT, device="cuda"):
        cfg = json.load(open(os.path.join(path, "config.json")))
        self.cfg = cfg
        self.nl = cfg["num_hidden_layers"]
        self.nq = cfg["num_attention_heads"]
        self.nkv = cfg["num_key_value_heads"]
        self.hd = cfg["hidden_size"] // self.nq
        self.eps = cfg["rms_norm_eps"]
        self.theta = cfg["rope_theta"]
        self.orig_max = cfg["max_position_embeddings"]
        self.device = device
        w = load_file(os.path.join(path, "model.safetensors"), device=device)
        w = {k: v.to(torch.bfloat16) for k, v in w.items()}
        self.w = w
        self.embed = w["model.embed_tokens.weight"]
        self.set_yarn(1.0)
        self.cache_k = self.cache_v = None

    # ---------------- RoPE ----------------
    def set_yarn(self, factor: float):
        self.yarn = factor
        inv, att = yarn_inv_freq(self.hd, self.theta, factor, self.orig_max)
        self.inv_freq = inv.to(self.device)
        self.att_factor = att

    def cos_sin(self, pos: torch.Tensor):
        f = pos.float()[:, None] * self.inv_freq[None, :]
        emb = torch.cat([f, f], dim=-1)
        return (emb.cos() * self.att_factor), (emb.sin() * self.att_factor)

    def rope(self, x, cos, sin):
        """x: [..., T, hd] ; cos/sin: [T, hd]"""
        return (x.float() * cos + rotate_half(x.float()) * sin).to(x.dtype)

    # ---------------- núcleo ----------------
    def rms(self, x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * w

    def alloc_cache(self, n_max: int):
        shape = (self.nl, self.nkv, n_max, self.hd)
        if self.cache_k is None or self.cache_k.shape[2] < n_max:
            self.cache_k = self.cache_v = None
            torch.cuda.empty_cache()
            self.cache_k = torch.empty(shape, dtype=torch.bfloat16, device=self.device)
            self.cache_v = torch.empty(shape, dtype=torch.bfloat16, device=self.device)

    @torch.no_grad()
    def forward_chunk(self, ids: torch.Tensor, start: int, cap: Capture | None, mask_fn=None, all_logits=False):
        """Procesa ids [C] en posiciones [start, start+C) usando la caché. Devuelve logits del último
        (o de todos si all_logits). `mask_fn(l, q_pre, q_post, start, end)` -> máscara bool
        [1, nq, C, end] (True = atender) o None para atención causal densa en la capa l."""
        C = ids.shape[0]
        end = start + C
        pos = torch.arange(start, end, device=self.device)
        cos, sin = self.cos_sin(pos)
        x = self.embed[ids]
        mask = causal_lower_right(C, end) if C > 1 else None
        for l in range(self.nl):
            p = f"model.layers.{l}."
            h = self.rms(x, self.w[p + "input_layernorm.weight"])
            q = F.linear(h, self.w[p + "self_attn.q_proj.weight"], self.w[p + "self_attn.q_proj.bias"])
            k = F.linear(h, self.w[p + "self_attn.k_proj.weight"], self.w[p + "self_attn.k_proj.bias"])
            v = F.linear(h, self.w[p + "self_attn.v_proj.weight"], self.w[p + "self_attn.v_proj.bias"])
            q = q.view(C, self.nq, self.hd).transpose(0, 1)  # [nq, C, hd]
            k = k.view(C, self.nkv, self.hd).transpose(0, 1)
            v = v.view(C, self.nkv, self.hd).transpose(0, 1)
            if cap is not None and l in cap.layers:
                cap.keys[l][:, start:end] = k.to(cap.keys[l].dtype).to(cap.keys[l].device)
                if cap.q_positions:
                    for t in range(start, end):
                        if t in cap.q_positions:
                            cap.queries[l][t] = q[:, t - start].half().cpu()
            q_pre = q
            q = self.rope(q, cos, sin)
            k = self.rope(k, cos, sin)
            self.cache_k[l, :, start:end] = k
            self.cache_v[l, :, start:end] = v
            K = self.cache_k[l, :, :end].unsqueeze(0)
            V = self.cache_v[l, :, :end].unsqueeze(0)
            lmask = mask_fn(l, q_pre, q, start, end) if mask_fn is not None else None
            if lmask is not None:
                o = F.scaled_dot_product_attention(q.unsqueeze(0), K, V, attn_mask=lmask, enable_gqa=True)
            else:
                o = F.scaled_dot_product_attention(q.unsqueeze(0), K, V, attn_mask=mask, enable_gqa=True)
            o = o[0].transpose(0, 1).reshape(C, self.nq * self.hd)
            x = x + F.linear(o, self.w[p + "self_attn.o_proj.weight"])
            h = self.rms(x, self.w[p + "post_attention_layernorm.weight"])
            g = F.linear(h, self.w[p + "mlp.gate_proj.weight"])
            u = F.linear(h, self.w[p + "mlp.up_proj.weight"])
            x = x + F.linear(F.silu(g) * u, self.w[p + "mlp.down_proj.weight"])
        if all_logits:
            return F.linear(self.rms(x, self.w["model.norm.weight"]), self.embed).float()
        x = self.rms(x[-1:], self.w["model.norm.weight"])
        return F.linear(x, self.embed)[0].float()

    @torch.no_grad()
    def prefill(self, ids: torch.Tensor, cap: Capture | None = None, chunk: int = 4096, extra: int = 64):
        n = ids.shape[0]
        self.alloc_cache(n + extra)
        if cap is not None:
            for l in cap.layers:
                cap.keys[l] = torch.empty((self.nkv, n + extra, self.hd), dtype=torch.float16, device=self.device)
                cap.queries.setdefault(l, {})
        logits = None
        for s in range(0, n, chunk):
            logits = self.forward_chunk(ids[s : s + chunk], s, cap)
        return logits

    @torch.no_grad()
    def decode(self, first_logits, start: int, steps: int, cap: Capture | None = None):
        """Decode voraz desde `start`; captura q pre-RoPE en cada paso (posición del token de entrada)."""
        out = []
        logits = first_logits
        for i in range(steps):
            tok = int(torch.argmax(logits))
            out.append(tok)
            if cap is not None:
                cap.q_positions.add(start + i)
            logits = self.forward_chunk(torch.tensor([tok], device=self.device), start + i, cap)
        return out

    def rope_at(self, x: torch.Tensor, positions: torch.Tensor):
        """Aplica RoPE (con el YaRN actual) a x [..., T, hd] en posiciones [T]."""
        cos, sin = self.cos_sin(positions.to(self.device))
        return self.rope(x.to(self.device), cos, sin)
