# raycull-engine: Qwen2.5-7B-Instruct-1M a 1M tokens en una RTX 3070 de 8 GB

Tres cambios para cruzar 1M con el 7B (int4) y uno impuesto por el hardware. Ejecuciones en bruto:
`longctx_7b_1m_runs.txt`.

## 0. Límite de memoria bloqueada → tesela v2 del arena

El driver solo deja fijar unos 30 GB de RAM mapeada en total (medido con `examples/pinned_limit.rs`). El arena
int8 del 7B a 1M ocupaba 31 GB, así que se cambió el formato:

- **Nueva tesela:** Kᵀ int8 + V int4 con signo + escalas fp16, 196 B por token y unidad (antes 264). A 1M son
  21,4 GiB.
- **Embedding (1 GB):** pasa a RAM normal; el host copia solo las filas de cada trozo a un búfer mapeado pequeño.
- **Coste de V en int4**, KL frente a todo en VRAM a 20K:

| configuración | KL antes | KL con V int4 |
|---|---|---|
| 0,5B, dos niveles + prefill denso | 0,0088 | 0,0081 |
| 0,5B, dos niveles + prefill disperso | 0,045 | 0,053 |
| 7B | 0,017 | 0,018 |

## 1. Presupuesto fijo de bloques (`--top-blocks`, `--ptop-blocks`)

- **Qué cambia:** K bloques fijos por cabeza KV en lugar del 5 % de lo lejano. `step_setup` usa K = min(kfix, nb)
  y el prefill disperso usa kt fijo por tesela de 64 consultas.
- **Efecto a 256K con el 7B** (128 bloques = 2048 tokens por unidad y paso): los aciertos de la caché caliente
  pasan del 36 % al 73 %, la CPU de 865 a 65 µs por capa y el decode de **21 a 56 tok/s**.
- **Calidad a 20K:** con 128 bloques la KL frente a todo en VRAM es 0,028–0,035, frente a 0,018 con el 5 %.
  A 20K, 128 bloques son más del 5 %. La diferencia la pone el arena (K int8, V int4): cuanta más atención
  va a lo lejano, más error de cuantización entra. Sin dos niveles, el mismo presupuesto mejora la KL de 0,020
  a 0,011. Una rotación Hadamard antes de cuantizar debería reducirla.

## 2. Prefill con VRAM constante

`attn_prefill_tc` ahora:

- recorre un rango de bloques virtuales;
- filtra por rango de posiciones de clave;
- acumula el estado online (o, m, l) entre llamadas, con fusión LSE.

Según el modo:

- **Disperso con dos niveles:** solo se reúnen del arena los bloques elegidos por cada tesela (`gather_tiles`),
  en un búfer fijo de 4 × 32 × kt teselas. Tanto la VRAM como el tráfico por trozo son constantes.
- **Denso con dos niveles:** lo lejano se copia por segmentos de 4096 bloques (64K tokens) a un búfer fijo y el
  estado se acumula entre segmentos.
- **Comprobación a 20K (0,5B):** denso en un segmento KL 0,003; forzado a 5 segmentos KL 0,006, con los mismos
  tokens; disperso con gather KL 0,043, igual que la versión anterior.

La VRAM máxima durante la ingesta queda en ~6,9 GiB a 256K, 512K y 1M.

## 3. Dual Chunk Attention

- **Especificación:** tomada del código de vLLM v0.10.1 (`dual_chunk_rope.py`, `dual_chunk_flash_attn.py`). La
  versión actual de vLLM ya no la incluye.
- **Fórmulas:**
  - L = chunk_size − local_size = 253 952.
  - Claves: se rotan con `pos mod L`.
  - Consultas, una rotación por región:

    | región | rotación de la consulta |
    |---|---|
    | intra (mismo trozo, causal) | `pos mod L` |
    | succ (trozo anterior) | `min(pos mod L + L, chunk_size)` |
    | inter (anteriores) | `chunk_size` |

  - Las tres regiones se fusionan por LSE.
  - Temperatura de la consulta: max(1, 0,1·ln(n/262 144) + 1).
  - Sin YaRN: las posiciones nunca pasan de chunk_size.
- **En el motor:**
  - `qkv_rope` escribe las tres variantes de q.
  - El decode hace un pase por región.
  - El prefill hace una llamada por región.
  - La CPU elige la variante según la región de cada bloque.
- **Validación frente a una referencia DCA propia en PyTorch** (`py/raycull/big.py`), con trozos artificiales de
  9216/1024 para que las tres regiones aparezcan a 20K:
  - todo en VRAM, densa: **top-5 de logits a ≤ 0,2 y 24/24 tokens**;
  - dos niveles + prefill disperso: KL 0,036 y aguja recuperada.

## 4. Resultados con texto real (7B int4, sparse-all, dos niveles, 128 bloques en prefill y decode)

| contexto (aguja) | ingesta | VRAM máx. | RAM | aguja | decode | aciertos de caché | CPU por capa |
|---|---|---|---|---|---|---|---|
| 256K (82 %) | 152 s (1,7K tok/s) | 6,91 GiB | 5,4 GiB | ✅ | 56 tok/s | 73 % | 65 µs |
| 512K (17 %) | 330 s (1,6K tok/s) | 6,95 GiB | 10,7 GiB | ✅ | 44 tok/s | 75 % | 107 µs |
| **1M = 1 048 576 (93 %)** | **904 s (1,2K tok/s)** | **6,95 GiB** | **21,4 GiB** | ✅ | **39 tok/s** | 64 % | 102 µs |

- **Fila de 1M:** usa la configuración correcta, DCA sin YaRN. Genera «3829594» y continúa limpio con
  «Question: What is the…».
- **Primera ejecución de 1M:** aplicó YaRN ×2 por error (1 048 576 > `max_position_embeddings` = 1 010 000) y
  también recuperó la aguja. Tardó 693 s y daba 43 tok/s.
- **Diferencia de tiempo de ingesta (693 frente a 904 s):** es varianza entre ejecuciones con la VRAM casi
  llena; no se debe a la configuración.

**Notas.**

- **Caché caliente:** 256K y 512K usan 8K tokens por unidad y trozos de 2048. A 1M hacen falta 4K tokens y
  trozos de 1024. Con la configuración de 512K, la VRAM llegaba a 7,84 de 8 GB y WDDM empezó a paginar: el
  primer intento llevaba 48 minutos sin terminar y lo paré.
- **512K:** la aguja está al 17 % del documento, en un trozo DCA anterior al de la pregunta. Se recupera por la
  atención entre trozos de DCA. A 512K, el 0,5B con YaRN ×16 no lo lograba.
- **Decode:** no se degrada con el contexto (56 → 44 → 39 tok/s), porque el presupuesto fijo hace que el trabajo
  por paso no crezca con N. Lo que sí crece es la puntuación del índice: ~1,1 GB de códigos leídos por paso a 1M.
