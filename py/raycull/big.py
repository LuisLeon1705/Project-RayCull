"""Forward de Qwen2 grande (7B) dentro de 8 GB de VRAM: los pesos viven en RAM (bf16) y se suben capa a capa.

Sirve de referencia para raycull-engine y de profesor para entrenar los índices por token:
- `weights="bf16"`: checkpoint original de Hugging Face (shards safetensors).
- `weights="q4"`: los mismos int4 que usa el motor (`raycull_q4g128.safetensors`), descuantizados a bf16.
La caché KV de todas las capas se queda en la GPU (57 KB/token en el 7B: ~0,9 GB a 16K).
"""
import json
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .qwen import yarn_inv_freq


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
            idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
            hs = {}

            def get(n):
                f = idx[n]
                if f not in hs:
                    hs[f] = safe_open(os.path.join(src, f), "pt", device="cpu")
                return hs[f].get_tensor(n).to(torch.bfloat16)

            for i in range(self.L):
                p = f"model.layers.{i}."
                self.layers.append({
                    "qkv": torch.cat([get(p + f"self_attn.{x}_proj.weight") for x in "qkv"]),
                    "bqkv": torch.cat([get(p + f"self_attn.{x}_proj.bias") for x in "qkv"]),
                    "o": get(p + "self_attn.o_proj.weight"),
                    "gu": torch.cat([get(p + "mlp.gate_proj.weight"), get(p + "mlp.up_proj.weight")]),
                    "d": get(p + "mlp.down_proj.weight"),
                    "ln1": get(p + "input_layernorm.weight"), "ln2": get(p + "post_attention_layernorm.weight"),
                })
            self.embed = get("model.embed_tokens.weight")
            self.norm = get("model.norm.weight").to(device)
            self.lm = get("lm_head.weight")
        else:
            f = safe_open(os.path.join(q4_dir, "raycull_q4g128.safetensors"), "pt", device="cpu")
            # int4 en RAM; se descuantizan en la GPU al usarlos
            dq = lambda p: (f.get_tensor(p + ".q"), f.get_tensor(p + ".s"), f.get_tensor(p + ".m"))  # noqa: E731
            for i in range(self.L):
                p = f"l.{i}."
                self.layers.append({"qkv": dq(p + "qkv"), "bqkv": f.get_tensor(p + "qkv.b"), "o": dq(p + "o"), "gu": dq(p + "gu"),
                                    "d": dq(p + "d"), "ln1": f.get_tensor(p + "ln1"), "ln2": f.get_tensor(p + "ln2")})
            self.embed = f.get_tensor("embed")
            self.norm = f.get_tensor("norm").to(device)
            self.lm = dq("lm_head")
        self.set_yarn(1.0)
        self.k = self.v = None

    def _dev(self, v):
        if isinstance(v, tuple):
            return _dequant(*(t.to(self.device) for t in v))
        return v.to(self.device)

    def set_yarn(self, factor: float):
        inv, att = yarn_inv_freq(self.hd, self.theta, factor, self.orig_max)
        self.inv_freq, self.att = inv.to(self.device), att

    def _rms(self, x, w):
        n = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).to(torch.bfloat16)
        return n * w.to(x.device)

    def _rope(self, x, pos):
        f = pos[:, None].float() * self.inv_freq[None]
        emb = torch.cat([f, f], -1)
        cos, sin = emb.cos() * self.att, emb.sin() * self.att
        x1, x2 = x[..., : self.hd // 2], x[..., self.hd // 2:]
        return (x.float() * cos + torch.cat([-x2, x1], -1).float() * sin).to(torch.bfloat16)

    def alloc(self, n):
        shape = (self.L, self.nkv, n, self.hd)
        self.k = torch.zeros(shape, dtype=torch.bfloat16, device=self.device)
        self.v = torch.zeros(shape, dtype=torch.bfloat16, device=self.device)

    @torch.no_grad()
    def forward(self, ids: torch.Tensor, start: int, hook=None, chunk_attn: int = 2048, targets=None):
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
            qkv = (h @ g["qkv"].T + g["bqkv"]).to(torch.bfloat16)
            q, k, v = qkv.split([nq * hd, nkv * hd, nkv * hd], -1)
            q_pre = q.view(C, nq, hd).transpose(0, 1)
            k_pre = k.view(C, nkv, hd).transpose(0, 1)
            qr, kr = self._rope(q_pre, pos), self._rope(k_pre, pos)
            self.k[l, :, start:start + C] = kr
            self.v[l, :, start:start + C] = v.view(C, nkv, hd).transpose(0, 1)
            K, V = self.k[l, :, : start + C], self.v[l, :, : start + C]
            outs = []
            for c0 in range(0, C, chunk_attn):
                c1 = min(C, c0 + chunk_attn)
                mask = torch.arange(start + C, device=dev)[None, :] <= (start + torch.arange(c0, c1, device=dev))[:, None]
                outs.append(F.scaled_dot_product_attention(qr[:, c0:c1][None], K[None], V[None], attn_mask=mask[None, None],
                                                           enable_gqa=True)[0])
            o = torch.cat(outs, 1).transpose(0, 1).reshape(C, nq * hd)
            if hook is not None:
                hook(l, q_pre, k_pre, qr, K, V)
            x = x + (o @ g["o"].T).float()
            h = self._rms(x, g["ln2"])
            gu = h @ g["gu"].T
            gate, up = gu.float().chunk(2, -1)
            a = (F.silu(gate.to(torch.bfloat16).float()) * up.to(torch.bfloat16).float()).to(torch.bfloat16)
            x = x + (a @ g["d"].T).float()
            del g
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
        self.alloc(n + steps + 8)
        t = torch.tensor(ids)
        for s in range(0, n, chunk):
            logits = self.forward(t[s:s + chunk], s)
        top = torch.topk(logits, 5)
        out = [int(logits.argmax())]
        for i in range(steps - 1):
            logits = self.forward(torch.tensor([out[-1]]), n + i)
            out.append(int(logits.argmax()))
        return out, [[int(i), float(v)] for v, i in zip(top.values, top.indices)]
