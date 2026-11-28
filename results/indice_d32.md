# Índice d = 32 int4 para el 7B: mejor en la sonda, igual en las agujas

Qwen2.5-7B-Instruct-1M (int4), tesela v4. Índice entrenado con big7b (80 × 16K) + big7b32 (64 × 32K), 20 épocas
por bloque de 7 capas (~23 min por bloque). Fichero: `models/raycull_tokidx_qwen25_7b_1m_d32.safetensors`.
Datos en bruto: `multiaguja_7b_d32.txt`.

## Fuera del motor (8 × 32K de validación, códigos int4)

**Bloque principal** = el bloque lejano con más masa del profesor. **Recuperación** = consultas con una sola zona
dominante (masa del bloque ≥ 0,3), como al leer una aguja. Con top-8 a 32K se elige la misma fracción del contexto
que con 128 bloques a 512K.

| capas | recall@2 % d16 v1 → **d32** | bloque principal en top-8, recuperación: d16 v1 → **d32** |
|---|---|---|
| 0–6 | 0,092 → 0,101 | 0,755 → **0,880** |
| 7–13 | 0,131 → 0,141 | 0,801 → **0,854** |
| 14–20 | 0,203 → 0,224 | 0,888 → **0,950** |
| 21–27 | 0,205 → 0,222 | 0,890 → **0,958** |

**Variantes probadas** en el bloque 14–20 (bloque principal en top-4 / top-8, recuperación):

| variante | top-4 | top-8 | qué implica |
|---|---|---|---|
| d32 int4 | 0,931 | 0,950 | la mejora completa |
| d32 int3 | 0,913 | 0,947 | casi la misma mejora |
| d32 int2 | 0,842 | 0,899 | queda como d16 int4: la mejora se pierde |
| d16 v1 | 0,838 | 0,888 | referencia |

## En el motor

| | d16 | d32 |
|---|---|---|
| KL a 20K, texto 6 / 5 (128 bloques, frente a atención completa) | 0,0125 / 0,0074 | 0,0128 / 0,0082 |
| 6 agujas a 64K | 6/6 | 6/6 |
| **16 agujas a 512K** | 7/16 | **8/16** |
| **16 agujas a 1M** | 11/16 | **11/16** |
| ingesta a 1M | 685 s | 810 s |
| preguntas y respuestas a 1M | 47 tok/s | 41 tok/s |
| VRAM del proceso a 1M | — | 6,99 GB (índice ~2,1 GB) |

**Conclusión:** d = 32 no mejora la multi-aguja; lo poco que cambia está dentro del ruido de 16 preguntas, y cuesta
velocidad.
- **Por qué la sonda engaña:** las 16 agujas ocupan ~32 bloques, muy por debajo de los 128 que se eligen por
  cabeza, así que lo más probable es que entren en la selección también con d = 16.
- **El fallo es otro:** algunos fallos mezclan cifras de dos agujas (9177914, 9176285).
- **Siguiente paso, antes de entrenar nada más:** medir en el motor si los bloques de la aguja correcta están en la
  selección de cada capa y cabeza en el primer token de la respuesta.
- **Decisión:** se queda como opción (`--index=…_d32.safetensors`, con `--cmax` ≤ 1024). El índice por defecto
  sigue siendo d = 16.

## Cambios en el motor

- **Kernels del índice generalizados a d ∈ {16, 32}:**
  - códigos int4 de d/2 bytes;
  - cubin `tokidx_d128_i32`;
  - `raycull_cuda::tokidx_cubin`;
  - el cargador lee d de `phi_w2`.
- **Búfer de descuantización del prefill:**
  - antes se dimensionaba con el lm_head (1,09 GB en bf16), aunque este siempre va por GEMV de una fila;
  - ahora solo cuentan las capas, con un tope de 272 MB, y las matrices mayores se descuantizan por franjas;
  - libera ~0,8 GB de VRAM sin perder velocidad (ingesta a 64K: 1,87K tok/s).
