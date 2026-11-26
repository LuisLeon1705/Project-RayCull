# raycull-engine: prefill con tensor cores e ingesta en dos niveles

RTX 3070 8 GB (WDDM) + Ryzen 7 5800X, Qwen2.5-0.5B, preset sparse-all (índice int4 d=16 en las 24 capas,
keep = 5 %). Trozos de prefill de 2048 tokens. Ejecuciones en bruto: `longctx_runs.txt`.

## Implementación (`model/prefill.rs`, `attn_prefill_tc` en `model.cu`)

- **Kernel estilo FlashAttention-2:** `mma.sync m16n8k16` bf16 → f32, CTA de 4 warps × 16 filas de consulta,
  bloques de 64 tokens en shared (V traspuesta, sin conflictos de banco) y softmax online en base 2.
- **Lista virtual de bloques de 16 tokens:** sumidero · lejanos [64, F) · locales [F, fila], con
  F = inicio de la región local del primer token del trozo. Los lejanos son o todos (**denso**) o los
  `pkeep` mejores por tesela de 64 consultas (**disperso**). En disperso la puntuación de un bloque es
  max_{q∈tesela} max_{t∈bloque} z_q·c_t (`tok_query_batch` + `tok_scores_tiles` con dp4a + top-K exacto por
  cubetas).
- **Ingesta en dos niveles, sin caché completa:**
  - K/V del trozo van al anillo bf16 (VRAM, ahora de 4096 posiciones).
  - Sus teselas int8 se construyen en VRAM y se copian al arena en RAM con una copia 2D asíncrona por capa.
    La primera versión escribía K traspuesta byte a byte por PCIe y era 2,4× más lenta.
  - Los códigos int4 del índice se escriben en VRAM.
  - Para atender lo lejano, por capa se copia la región lejana del arena a un búfer de VRAM. Hay doble búfer
    y un stream de copia, y la copia de la capa l+1 se solapa con el cálculo de la capa l.
- **Arreglo de RoPE en contexto largo:** con `--use_fast_math`, `cosf`/`sinf` se compilaban como
  `__cosf`/`__sinf`, imprecisos con ángulos grandes. Ahora el ángulo se calcula en fp32, como PyTorch, y
  el coseno y el seno en doble.

## Corrección

| prueba | resultado |
|---|---|
| densa, prefill tensor cores frente a PyTorch, 3K y 20K | 24/24 tokens voraces; top-5 de logits a ≤ 0,2 (P en bf16) |
| sparse-all 20K: VRAM+denso frente a dos niveles+denso (lejano int8) | KL 0,009 nats, argmax 22/24, aguja recuperada |
| sparse-all 20K: prefill denso frente a disperso (5 %) | KL 0,042 nats, ΔNLL −0,015, aguja recuperada |

## Velocidad de ingesta

| contexto | prefill fp32 (E2) | **tensor cores, denso** | **tensor cores, disperso 5 %** | VRAM máxima en la ingesta |
|---|---|---|---|---|
| 3K (VRAM) | 0,37 s | 0,15 s | — | 1,2 GiB |
| 20K (VRAM) | 9,1 s (2,2K tok/s) | 1,46 s (13,7K tok/s, **6,2×**) | 0,89 s (22K tok/s) | 1,4 GiB |
| 64K (dos niveles) | — | 9,6 s (6,8K tok/s) | 3,4 s (19K tok/s) | 2,1 GiB |
| 256K (dos niveles) | — | 134 s (1,95K tok/s) | **20,9 s (12,5K tok/s)** | **2,3 GiB** (densa en VRAM: 4,4) |
| 512K (dos niveles) | — | no medido (≈4× 256K) | **59,6 s (8,8K tok/s)** | **2,6 GiB** (+3,2 GiB de RAM) |
| 512K (densa, todo en VRAM) | — | 1030 s (509 tok/s) | — | 6,95 GiB (al límite; el decode cae a 9 tok/s) |

El denso es cuadrático y queda limitado por el cálculo (~25–30 TFLOPS útiles a 256K). El disperso crece casi
linealmente: el coste lo dominan la región local del trozo y la copia del lejano desde la RAM.

## Generación real con texto real (NIAH, una aguja)

| contexto, aguja | prefill | YaRN | aguja | decode | aciertos reales de la caché caliente | CPU por capa |
|---|---|---|---|---|---|---|
| 64K, 93 % | disperso | ×4 | ✅ | 177 tok/s | 78 % | 18 µs |
| 64K, 93 % | denso | ×4 | ✅ | 160 tok/s | 78 % | 21 µs |
| 256K, 82 % | disperso | ×8 | ✅ (9524198) | 105–118 tok/s | 58–69 % | 88–110 µs |
| 256K, 82 % | denso (lejano int8) | ×8 | ❌ ("9527…") | 94 tok/s | 65 % | 146 µs |
| 512K, 17 % | disperso | ×16 | ❌ (salida degenerada) | 66 tok/s | 61 % | 264 µs |

**Referencias densas para separar el motor del modelo:**

- **PyTorch denso (bf16) a 256K con YaRN ×8:** recupera la aguja y coincide con RayCull en los 9 primeros tokens.
- **Con YaRN ×16:** fallan PyTorch denso, la densa completa en Rust y retrofit-mem3. El factor ×16 salía de la
  regla de `day2.py`, que redondea por prompt + generación. Ahora el factor se calcula sobre el prompt.
- **512K, densa completa en VRAM (bf16):** también falla con YaRN ×16 (genera "1000…").

**Lectura.**

- **La ingesta en dos niveles funciona a 256K–512K con ~2,3–2,6 GiB de VRAM.** A 256K el sistema completo
  recupera la aguja con texto real: ingesta dispersa de 21 s, KV en dos niveles y decode a ~110 tok/s.
- **Los aciertos reales de la caché caliente rondan el 60–70 % a 256K–512K** (78 % a 64K). Es más que con KV
  sintético a 512K (44 %) y algo menos que a 256K (73 %). La CPU sigue siendo la ruta crítica del decode.
- **A 256K, el prefill denso con lo lejano en int8 falló donde el disperso acertó.** Es una sola aguja, pero
  sugiere que atender todo lo lejano bajo YaRN diluye la atención y que el int8 acumula error en 24 capas
  densas. Con texto real, el prefill disperso no es solo 6× más rápido: no fue peor.
- **512K es el límite del modelo base con YaRN ×16:** la densa exacta en VRAM falla igual. No es un límite del
  motor.
  Para medir recuperación a 512K haría falta un modelo con contexto nativo más largo o ajuste fino.
