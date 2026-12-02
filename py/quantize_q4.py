"""Cuantiza un checkpoint Qwen2 / Llama-3 (bf16, safetensors de Hugging Face) al formato raycull-q4g128-v1.

Cada proyección lineal W [n, k] pasa a int4 asimétrico por grupos de 128 columnas: w ≈ q·s + m, q ∈ [0, 15],
s y m en fp16 (redondeo al más cercano usando ya s y m redondeados a fp16). QKV y gate|up se fusionan por filas
(la cuantización es por fila, así que es lo mismo que cuantizarlas por separado). El embedding y las normas
quedan en bf16; lm_head se cuantiza si no está atado; los sesgos QKV son opcionales (Qwen2 sí, Llama-3 no).

Tensores de salida (empaquetado del kernel gemv_q4 / dequant_q4 de model.cu):
  l.{i}.{qkv,o,gu,d}.q  int32 [n, k/8]   (nibble j de la palabra w = columna 8w+j)
  l.{i}.{qkv,o,gu,d}.s  f16   [n, k/128]
  l.{i}.{qkv,o,gu,d}.m  f16   [n, k/128]
  l.{i}.qkv.b bf16 [n] (si hay sesgo) · l.{i}.ln1 / l.{i}.ln2 bf16 [h]
  embed bf16 [V, h] · norm bf16 [h] · lm_head.{q,s,m} (si no está atado)

Uso: python quantize_q4.py <snapshot_hf> <dir_salida>
"""
import json
import os
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

G = 128


def quantize(w: torch.Tensor):
    """w [n, k] (cualquier dtype) -> (q int32 [n, k/8], s f16, m f16, error relativo de Frobenius)."""
    n, k = w.shape
    assert k % G == 0, f"k={k} no es múltiplo de {G}"
    x = w.to("cuda", torch.float32).view(n, k // G, G)
    mn, mx = x.amin(-1), x.amax(-1)
    s = ((mx - mn) / 15).clamp_min(1e-8).half()
    m = mn.half()
    q = torch.round((x - m.float()[..., None]) / s.float()[..., None]).clamp(0, 15)
    deq = q * s.float()[..., None] + m.float()[..., None]
    err = float((deq - x).norm() / x.norm().clamp_min(1e-12))
    q = q.to(torch.int64).view(n, k // 8, 8)
    words = (q << (torch.arange(8, device="cuda") * 4)).sum(-1)
    words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    return words.cpu(), s.cpu(), m.cpu(), err


def dequantize(q: torch.Tensor, s: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Inverso de `quantize` (referencia para PyTorch): devuelve bf16 [n, k]."""
    n, k8 = q.shape
    w = q.to(torch.int64) & 0xFFFFFFFF
    nib = (w[..., None] >> (torch.arange(8, device=q.device) * 4)) & 15
    x = nib.view(n, k8 * 8 // G, G).float() * s.float()[..., None] + m.float()[..., None]
    return x.view(n, k8 * 8).to(torch.bfloat16)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    cfg = json.load(open(os.path.join(src, "config.json")))
    idx_path = os.path.join(src, "model.safetensors.index.json")
    handles = {}
    if os.path.exists(idx_path):
        idx = json.load(open(idx_path))["weight_map"]
    else:
        handles["model.safetensors"] = safe_open(os.path.join(src, "model.safetensors"), "pt", device="cpu")
        idx = {k: "model.safetensors" for k in handles["model.safetensors"].keys()}

    def get(name):
        f = idx[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(src, f), "pt", device="cpu")
        return handles[f].get_tensor(name)

    out, errs = {}, []
    t0 = time.time()

    def lin(prefix, ws):
        w = torch.cat([get(n) for n in ws], 0)
        q, s, m, e = quantize(w)
        out[f"{prefix}.q"], out[f"{prefix}.s"], out[f"{prefix}.m"] = q, s, m
        errs.append(e)

    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        lin(f"l.{i}.qkv", [p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"])
        if all(p + f"self_attn.{x}_proj.bias" in idx for x in "qkv"):
            out[f"l.{i}.qkv.b"] = torch.cat([get(p + f"self_attn.{x}_proj.bias") for x in "qkv"]).to(torch.bfloat16)
        lin(f"l.{i}.o", [p + "self_attn.o_proj.weight"])
        lin(f"l.{i}.gu", [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"])
        lin(f"l.{i}.d", [p + "mlp.down_proj.weight"])
        out[f"l.{i}.ln1"] = get(p + "input_layernorm.weight").to(torch.bfloat16)
        out[f"l.{i}.ln2"] = get(p + "post_attention_layernorm.weight").to(torch.bfloat16)
        print(f"capa {i}: error relativo medio {sum(errs[-4:]) / 4:.4f} ({time.time() - t0:.0f} s)", flush=True)
    out["embed"] = get("model.embed_tokens.weight").to(torch.bfloat16)
    out["norm"] = get("model.norm.weight").to(torch.bfloat16)
    if not cfg.get("tie_word_embeddings", False):
        lin("lm_head", ["lm_head.weight"])
    meta = {"format": "raycull-q4g128-v1", "group": str(G), "source": os.path.basename(os.path.normpath(src)),
            "mean_rel_err": f"{sum(errs) / len(errs):.5f}"}
    save_file(out, os.path.join(dst, "raycull_q4g128.safetensors"), metadata=meta)
    for f in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json", "merges.txt", "LICENSE"]:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), dst)
    size = os.path.getsize(os.path.join(dst, "raycull_q4g128.safetensors")) / 2**30
    print(f"{dst}: {size:.2f} GiB, error relativo medio de los pesos {sum(errs) / len(errs):.4f}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
