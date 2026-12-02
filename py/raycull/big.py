"""Forward de Qwen2 grande (7B) dentro de 8 GB de VRAM: los pesos viven en RAM (bf16) y se suben capa a capa.

Sirve de referencia para raycull-engine y de profesor para entrenar los índices por token:
- `weights="bf16"`: checkpoint original de Hugging Face (shards safetensors).
- `weights="q4"`: los mismos int4 que usa el motor (`raycull_q4g128.safetensors`), descuantizados a bf16.
La caché KV de todas las capas se queda en la GPU (57 KB/token en el 7B: ~0,9 GB a 16K).
"""
import json
import math
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .qwen import llama3_inv_freq, yarn_inv_freq


def _dequant(q, s, m, G=128):
    n, k8 = q.shape
    w = q.to(torch.int64) & 0xFFFFFFFF
    nib = (w[..., None] >> (torch.arange(8, device=q.device) * 4)) & 15
    x = nib.view(n, k8 * 8 // G, G).float() * s.float()[..., None] + m.float()[..., None]
    return x.view(n, k8 * 8).to(torch.bfloat16)


class BigQwen2:
    def __init__(self, src: str, weights: str = "bf16", q4_dir: str | None = None, device="cuda"):
        self.device = device
        cfg = json.load(open(os.path.join(src if weights == "bf16" else q4_dir, "config.json")))
        self.cfg = cfg
        self.L, self.H = cfg["num_hidden_layers"], cfg["hidden_size"]
        self.nq, self.nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.hd = cfg.get("head_dim", self.H // self.nq)
        self.eps, self.theta = cfg["rms_norm_eps"], cfg["rope_theta"]
        self.orig_max = cfg["max_position_embeddings"]
        self.layers = []
        if weights == "bf16":
            idx_path = os.path.join(src, "model.safetensors.index.json")
            hs = {}
            if os.path.exists(idx_path):
                idx = json.load(open(idx_path))["weight_map"]
            else:
                hs["model.safetensors"] = safe_open(os.path.join(src, "model.safetensors"), "pt", device="cpu")
                idx = {k: "model.safetensors" for k in hs["model.safetensors"].keys()}

            def get(n):
                f = idx[n]
                if f not in hs:
                    hs[f] = safe_open(os.path.join(src, f), "pt", device="cpu")
                return hs[f].get_tensor(n).to(torch.bfloat16)

            for i in range(self.L):
                p = f"model.layers.{i}."
                has_bias = all(p + f"self_attn.{x}_proj.bias" in idx for x in "qkv")
                self.layers.append({
                    "qkv": torch.cat([get(p + f"self_attn.{x}_proj.weight") for x in "qkv"]),
                    "bqkv": torch.cat([get(p + f"self_attn.{x}_proj.bias") for x in "qkv"]) if has_bias else None,
                    "o": get(p + "self_attn.o_proj.weight"),
                    "gu": torch.cat([get(p + "mlp.gate_proj.weight"), get(p + "mlp.up_proj.weight")]),
                    "d": get(p + "mlp.down_proj.weight"),
                    "ln1": get(p + "input_layernorm.weight"), "ln2": get(p + "post_attention_layernorm.weight"),
                })
            self.embed = get("model.embed_tokens.weight")
            self.norm = get("model.norm.weight").to(device)
            self.lm = self.embed if cfg.get("tie_word_embeddings", False) else get("lm_head.weight")
        else:
            f = safe_open(os.path.join(q4_dir, "raycull_q4g128.safetensors"), "pt", device="cpu")
            keys = set(f.keys())
            # int4 en RAM; se descuantizan en la GPU al usarlos
            dq = lambda p: (f.get_tensor(p + ".q"), f.get_tensor(p + ".s"), f.get_tensor(p + ".m"))  # noqa: E731
            for i in range(self.L):
                p = f"l.{i}."
                bqkv = f.get_tensor(p + "qkv.b") if (p + "qkv.b") in keys else None
                self.layers.append({"qkv": dq(p + "qkv"), "bqkv": bqkv, "o": dq(p + "o"), "gu": dq(p + "gu"),
                                    "d": dq(p + "d"), "ln1": f.get_tensor(p + "ln1"), "ln2": f.get_tensor(p + "ln2")})
            self.embed = f.get_tensor("embed")
            self.norm = f.get_tensor("norm").to(device)
            self.lm = self.embed if cfg.get("tie_word_embeddings", False) else dq("lm_head")
        self.apply_config_rope()
        self.k = self.v = None
        self.dca = None  # (L = chunk_size - local_size, chunk_size, orig) de Dual Chunk Attention
        self.n_total = 0

    def set_dca(self, chunk_size: int, local_size: int, orig: int = 0):
        """Dual Chunk Attention como en vLLM (v0.10.1, dual_chunk_rope.py / dual_chunk_flash_attn.py)."""
        self.dca = (chunk_size - local_size, chunk_size, orig)

    def _dev(self, v):
        if v is None:
            return None
        if isinstance(v, tuple):
            return _dequant(*(t.to(self.device) for t in v))
        return v.to(self.device)

    def set_yarn(self, factor: float, orig_max: int | None = None, beta_fast: float = 32.0, beta_slow: float = 1.0):
        inv, att = yarn_inv_freq(self.hd, self.theta, factor, orig_max or self.orig_max, beta_fast, beta_slow)
        self.inv_freq, self.att = inv.to(self.device), att

    def set_llama3_rope(self, factor: float = 8.0, low_freq_factor: float = 1.0, high_freq_factor: float = 4.0, orig_max: int = 8192):
        inv, att = llama3_inv_freq(self.hd, self.theta, factor, low_freq_factor, high_freq_factor, orig_max)
        self.inv_freq, self.att = inv.to(self.device), att

    def apply_config_rope(self):
        rs = self.cfg.get("rope_scaling") or {}
        kind = rs.get("rope_type") or rs.get("type")
        if kind == "llama3":
            self.set_llama3_rope(
                float(rs.get("factor", 8.0)),
                float(rs.get("low_freq_factor", 1.0)),
                float(rs.get("high_freq_factor", 4.0)),
                int(rs.get("original_max_position_embeddings", 8192)),
            )
        elif kind == "yarn":
            self.set_yarn(
                float(rs.get("factor", 1.0)),
                int(rs.get("original_max_position_embeddings", self.orig_max)),
                float(rs.get("beta_fast", 32.0)),
                float(rs.get("beta_slow", 1.0)),
            )
        elif kind == "linear":
            f = max(float(rs.get("factor", 1.0)), 1.0)
            inv = 1.0 / (f * (self.theta ** (torch.arange(0, self.hd, 2, dtype=torch.float64) / self.hd)))
            self.inv_freq, self.att = inv.float().to(self.device), 1.0
        else:
            self.set_yarn(1.0)

    def _rms(self, x, w):
        n = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).to(torch.bfloat16)
        return n * w.to(x.device)

    def _rope(self, x, pos):
        f = pos.reshape(-1)[:, None].float() * self.inv_freq[None]
        emb = torch.cat([f, f], -1)
        cos, sin = emb.cos() * self.att, emb.sin() * self.att
        x1, x2 = x[..., : self.hd // 2], x[..., self.hd // 2:]
        return (x.float() * cos + torch.cat([-x2, x1], -1).float() * sin).to(torch.bfloat16)

    @torch.no_grad()
    def _dca_attn(self, q_pre, K, V, start, C, rows=512):
        """Atención con Dual Chunk Attention para las consultas [start, start+C) (todas en un mismo trozo de L):
        intra (mismo trozo, causal, q en pos mod L), succ (trozo anterior, q en min(pos mod L + L, cs)) e inter
        (anteriores, q en cs); se fusionan por log-sum-exp. Temperatura max(1, 0,1·ln(n/orig)+1) si orig > 0."""
        L_, cs, orig = self.dca
        dev, nq, nkv, hd = self.device, self.nq, self.nkv, self.hd
        G = nq // nkv
        pos = torch.arange(start, start + C, device=dev)
        pm = pos % L_
        temp = max(1.0, 0.1 * math.log(self.n_total / orig) + 1.0) if orig > 0 else 1.0
        qv = [self._rope(q_pre, pm), self._rope(q_pre, torch.clamp(pm + L_, max=cs)), self._rope(q_pre, torch.full_like(pm, cs))]
        cq = start // L_
        P = cq * L_
        regions = [(0, P, start + C, True)]
        if cq >= 1:
            regions.append((1, P - L_, P, False))
        if cq >= 2:
            regions.append((2, 0, P - L_, False))
        out = torch.empty(nq, C, hd, device=dev)
        sc = temp / hd ** 0.5
        for g in range(nkv):
            for r0 in range(0, C, rows):
                r1 = min(C, r0 + rows)
                parts = []
                for v, k0, k1, causal in regions:
                    q = qv[v][g * G:(g + 1) * G, r0:r1].float() * sc  # [G, R, hd]
                    s = torch.einsum("grd,nd->grn", q, K[g, k0:k1].float())
                    if causal:
                        kp = torch.arange(k0, k1, device=dev)
                        s = s.masked_fill(kp[None, None, :] > pos[r0:r1][None, :, None], -float("inf"))
                    m = s.amax(-1, keepdim=True)
                    p = torch.exp(s - m)
                    parts.append((m, p.sum(-1, keepdim=True), torch.einsum("grn,nd->grd", p, V[g, k0:k1].float())))
                M = torch.stack([x[0] for x in parts]).amax(0)
                num = sum(torch.exp(x[0] - M) * x[2] for x in parts)
                den = sum(torch.exp(x[0] - M) * x[1] for x in parts)
                out[g * G:(g + 1) * G, r0:r1] = num / den
        return out.to(torch.bfloat16).transpose(0, 1).reshape(C, nq * hd), qv[0]

    def alloc(self, n):
        shape = (self.L, self.nkv, n, self.hd)
        self.k = torch.zeros(shape, dtype=torch.bfloat16, device=self.device)
        self.v = torch.zeros(shape, dtype=torch.bfloat16, device=self.device)

    @torch.no_grad()
    def forward(self, ids: torch.Tensor, start: int, hook=None, chunk_attn: int = 2048, targets=None, logp=False):
        """ids [C] en posiciones [start, start+C). Devuelve logits del último token. `hook(l, q_pre, k_pre, q_rot, K, V)`
        recibe por capa las consultas/claves pre-RoPE del trozo (para destilar el índice)."""
        dev = self.device
        C = ids.shape[0]
        x = self.embed[ids.cpu()].to(dev).float()
        pos = torch.arange(start, start + C, device=dev)
        nq, nkv, hd = self.nq, self.nkv, self.hd
        for l, w in enumerate(self.layers):
            g = {k: self._dev(v) for k, v in w.items()}
            h = self._rms(x, g["ln1"])
            qkv = h @ g["qkv"].T
            if g["bqkv"] is not None:
                qkv = qkv + g["bqkv"]
            qkv = qkv.to(torch.bfloat16)
            q, k, v = qkv.split([nq * hd, nkv * hd, nkv * hd], -1)
            q_pre = q.view(C, nq, hd).transpose(0, 1)
            k_pre = k.view(C, nkv, hd).transpose(0, 1)
            if self.dca is None:
                qr, kr = self._rope(q_pre, pos), self._rope(k_pre, pos)
            else:
                qr, kr = None, self._rope(k_pre, pos % self.dca[0])
            self.k[l, :, start:start + C] = kr
            self.v[l, :, start:start + C] = v.view(C, nkv, hd).transpose(0, 1)
            K, V = self.k[l, :, : start + C], self.v[l, :, : start + C]
            if self.dca is None:
                outs = []
                for c0 in range(0, C, chunk_attn):
                    c1 = min(C, c0 + chunk_attn)
                    mask = torch.arange(start + C, device=dev)[None, :] <= (start + torch.arange(c0, c1, device=dev))[:, None]
                    outs.append(F.scaled_dot_product_attention(qr[:, c0:c1][None], K[None], V[None], attn_mask=mask[None, None],
                                                               enable_gqa=True)[0])
                o = torch.cat(outs, 1).transpose(0, 1).reshape(C, nq * hd)
            else:
                o, qr = self._dca_attn(q_pre, K, V, start, C)
            if hook is not None:
                hook(l, q_pre, k_pre, qr, K, V)
            x = x + (o @ g["o"].T).float()
            h = self._rms(x, g["ln2"])
            gu = h @ g["gu"].T
            gate, up = gu.float().chunk(2, -1)
            a = (F.silu(gate.to(torch.bfloat16).float()) * up.to(torch.bfloat16).float()).to(torch.bfloat16)
            x = x + (a @ g["d"].T).float()
            del g
        if logp:  # log-softmax de todas las filas (CPU, fp32)
            lm = self._dev(self.lm)
            return torch.cat([torch.log_softmax((self._rms(x[r0:r0 + 256], self.norm) @ lm.T).float(), -1).cpu()
                              for r0 in range(0, C, 256)])
        if targets is not None:  # NLL de `targets` (siguiente token de cada posición), por filas para no llenar la VRAM
            lm = self._dev(self.lm)
            out = []
            for r0 in range(0, C, 256):
                lg = (self._rms(x[r0:r0 + 256], self.norm) @ lm.T).float()
                out.append(-torch.log_softmax(lg, -1).gather(-1, targets[r0:r0 + 256, None].to(dev))[:, 0])
            return torch.cat(out)
        h = self._rms(x[-1:], self.norm)
        return (h @ self._dev(self.lm).T).float()[0]

    @torch.no_grad()
    def generate(self, ids: list[int], steps: int, chunk: int = 2048):
        n = len(ids)
        self.n_total = n
        self.alloc(n + steps + 8)
        t = torch.tensor(ids)
        for s in range(0, n, chunk):
            logits = self.forward(t[s:s + chunk], s)
        top = torch.topk(logits, 5)
        out = [int(logits.argmax())]
        for i in range(steps - 1):
            self.n_total = n + i + 1
            logits = self.forward(torch.tensor([out[-1]]), n + i)
            out.append(int(logits.argmax()))
        return out, [[int(i), float(v)] for v, i in zip(top.values, top.indices)]
