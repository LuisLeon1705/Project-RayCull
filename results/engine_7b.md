# raycull-engine con Qwen2.5-7B-Instruct-1M (int4) en una RTX 3070 de 8 GB

Modelo: 28 capas · 28 cabezas Q / 4 KV · head_dim 128 · rope_theta 1e7 (contexto nativo hasta 1M, con Dual
Chunk Attention más allá de 256K, que el motor aún no implementa). Ejecuciones en bruto: `longctx_7b_runs.txt`.

## 1. Pesos int4 por grupos de 128

- `py/quantize_q4.py`: RTN asimétrico por grupos de 128 (w ≈ q·s + m, s y m en fp16). QKV y gate|up van
  fusionados. Tarda 62 s y deja 4,51 GiB: 3,75 GB en VRAM (capas + lm_head) y el embedding de 1 GB en RAM
  mapeada, porque el decode solo lee una fila por token.
- Kernels: `gemv_q4` (decode, un warp por fila, lectura coalescente) y `dequant_q4` + cuBLAS (prefill).
- **Calidad:** +0,061 nats/token frente a bf16 (perplejidad ×1,063, 8 × 2048 tokens de texto real). Es la
  pérdida habitual de RTN; un escalado tipo AWQ la reduciría.

## 2. Arquitectura sin dimensiones fijas

- Las dimensiones salen de config.json (capas, cabezas, head_dim, θ, embeddings atados o no). Los kernels se
  compilan por geometría de cabeza (`build.rs`: D=64 14/2 y D=128 28/4). La CPU del nivel en RAM usa un núcleo
  AVX2 genérico en D, probado contra la referencia escalar con D=64 y D=128. El 0,5B no cambia: 24/24 frente a
  PyTorch, 193 tok/s a 256K.
- **Forward del 7B frente a PyTorch con los mismos pesos int4** (`py/raycull/big.py`: pesos en RAM, subidos
  capa a capa): a 2K, top-5 de logits a ≤ 0,16 y tokens idénticos hasta el `<|im_end|>`, aguja incluida.
- **YaRN:** solo se aplica si el contexto supera `max_position_embeddings`. El 7B-1M va sin escalar hasta 1M.

## 3. Índice por token del 7B (int4 d=16, [k_t, k_{t-1}], S=16)

- `py/bigindex.py extract`: el profesor es el propio 7B int4, con pesos en RAM. Son 80 secuencias de 16K de
  texto real (texto, NIAH-1, NIAH-4, copia), a ~23 s por secuencia, y ocupan 36 GB.
- `py/bigindex.py train --block b`: 4 bloques de 7 capas (28 unidades cada uno), ~2 min por bloque.
- Recall de masa de atención (8 secuencias):

| capas | índice @2 % | oráculo @2 % | índice @5 % | oráculo @5 % |
|---|---|---|---|---|
| 0–6 | 0,118 | 0,212 | 0,192 | 0,331 |
| 7–13 | 0,185 | 0,292 | 0,284 | 0,438 |
| 14–20 | 0,261 | 0,353 | 0,370 | 0,495 |
| 21–27 | 0,248 | 0,317 | 0,356 | 0,456 |

  En el 7B la atención lejana está muy repartida: ni el oráculo pasa del 50 % al 5 %. El índice logra el
  56–82 % de lo que logra el oráculo.

## 4. Resultados de punta a punta (sparse-all, keep = 5 %)

**20K (NIAH):**
- Densa y sparse-all recuperan la aguja; sparse-all coincide 24/24 con PyTorch denso.
- Dos niveles + prefill disperso frente a sparse-all en VRAM con prefill denso: KL 0,017 nats y aguja recuperada.

**Contexto largo con texto real, dos niveles** (caché caliente de 8K tokens por unidad, trozos de 2048):

| contexto (aguja) | ingesta dispersa | VRAM máx. | RAM (arena) | aguja | decode | aciertos de la caché | CPU por capa |
|---|---|---|---|---|---|---|---|
| 64K (93 %) | 33,9 s (1,9K tok/s) | 6,6 GiB | 1,8 GiB | ✅ | 64 tok/s | 88 % | 46 µs |
| 128K (93 %) | 74,7 s (1,8K tok/s) | 6,8 GiB | 3,6 GiB | ✅ | 39 tok/s | 81 % | 154 µs |
| 256K (82 %) | 191 s (1,4K tok/s) | 6,95 GiB | 7,2 GiB | ✅ | 21 tok/s | 36 % | 865 µs |

**Sin dos niveles**, el KV en bf16 del 7B (57 KB/token) solo cabe en VRAM hasta ~40K tokens. A 256K ocuparía
14,6 GB.

**Lectura.**

- Con el 7B el motor recupera la aguja a 256K de texto real con menos de 7 GiB de VRAM.
- A 256K la caché caliente de 8K tokens se queda corta: el 5 % de 256K son 13K tokens por unidad y paso.
  Aciertan solo el 36 % y la CPU (865 µs por capa × 28) domina el decode.

**Siguiente:**
- Un presupuesto fijo de tokens en lugar del 5 % (el top-2048 de DSA), que además hace viable 1M.
- Copia por segmentos del lejano en el prefill, que hoy necesita 2 × nb × 17 KB de VRAM.
- Dual Chunk Attention para pasar de 256K con calidad.
- Escalado AWQ de los pesos.
