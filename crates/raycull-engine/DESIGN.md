# raycull-engine — diseño (Fase 2)

Motor de decode de contexto largo para Qwen2 (Qwen2.5-0.5B como modelo de trabajo) en Rust + CUDA.
Cada decisión remite a una medición de las fases anteriores (`results/`).

## 0. Modelos soportados

| modelo | geometría (capas · Q/KV · head_dim) | pesos | KV por token (bf16) | estado |
|---|---|---|---|---|
| Qwen2.5-0.5B | 24 · 14/2 · 64 | bf16 (0,99 GB) | 12 KB | completo (E2–E5, prefill tensor cores) |
| Qwen2.5-7B-Instruct-1M | 28 · 28/4 · 128 | int4 g128 propio (3,75 GB en VRAM; embedding 1 GB en RAM) | 57 KB | forward validado; índice de 28 capas; aguja a 256K en dos niveles (`results/engine_7b.md`) |

- Los kernels se compilan una vez por geometría de cabeza (`build.rs`: `-DHD -DNQ -DNKV`); el resto sale de
  config.json. Ambos modelos tienen G = 7, que asumen los kernels de atención.
- int4 (`py/quantize_q4.py`): asimétrico por grupos de 128, RTN. GEMV propio en el decode y descuantización a
  bf16 + cuBLAS en el prefill. Coste medido: +0,061 nats/token (perplejidad ×1,063).
- El 7B con KV entero en VRAM solo cabe hasta ~40K tokens. Más allá, los dos niveles son obligatorios.
- A 1M el arena del 7B ocupa 12,5 GiB de RAM con la tesela v4 (K int4 por canal, V 3 bits rotada; 21,4 GiB con la
  v2 y 19,7 con la v3). El driver solo deja fijar ~30 GB: Llama-3.1-8B (32 capas × 8 cabezas KV) seguiría al límite (~30,5 GiB a 1M). Más allá de 253 952 tokens se aplica Dual Chunk Attention (`--dca`).

## 1. Política de atención por capa

| política | qué atiende | dónde vive su KV | evidencia |
|---|---|---|---|
| `Dense`  | todo el historial | VRAM completa | referencia |
| `Local`  | sumidero (64) + ventana (1024) | anillo en VRAM | **NIAH 0 % sin ajuste fino** (Fase 1) |
| `Memory` | sumidero + ventana + top-K bloques de 16 elegidos por el índice por token | ventana en VRAM; lejano en caché caliente (VRAM) + arena int8 (RAM) | copia Δ ≈ 0, texto ≤ +0,02, NIAH = densa (Fase 1, índice d=16) |

Presets (`raycull plan` imprime presupuesto y estado de cada uno):

- **retrofit-mem3**: 21 `Dense` + 3 `Memory` (capas 11/13/16). Es el único validado hoy con el modelo sin
  tocar, pero las capas densas siguen leyendo todo su KV y la ganancia a 256K es de ~8 %.
- **sparse-all**: 24 `Memory`. Requiere entrenar el índice por token de las 24 capas y validar la calidad.
  El oráculo de la Fase 1 en las 24 capas al 5 % costó +0,02…+0,15 en copia y +0,01…+0,06 en texto, una pérdida
  moderada. Es el camino que da la ganancia real sin reentrenar el modelo: ~3× a 256K y cabe a 1M.
- **variant-b**: 21 `Local` + 3 `Memory`. Es la máxima ganancia, pero queda bloqueado hasta ajustar el modelo (Fase 3).

`raycull plan` (1 flujo, estimación por ancho de banda con las cifras de B1–B6):

| ctx | densa | retrofit-mem3 | sparse-all | variant-b |
|---|---|---|---|---|
| 16K  | 336 tok/s · 1,17 GiB | 338 · 1,17 | 386 · 1,19 | 393 · 1,02 |
| 128K | 154 · 2,48 | 164 · 2,35 | 335 · 1,43 | 385 · 1,05 |
| 256K | 95 · 3,98  | 103 · 3,67 | 291 · 1,48 | 377 · 1,05 |
| 1M   | 29 · 12,98 (no cabe) | 32 · 11,59 (no cabe) | 163 · 1,84 (+6,4 GiB RAM) | 335 · 1,10 |

Con 1 flujo, a contexto corto domina la lectura de los pesos (~1 GB por paso). Varios flujos la amortizan (hito E6).

## 2. Paso de decode (capa `Memory`)

Implementado así en `model/decode.rs` (E4/E5). Todo el paso es un único CUDA Graph; lo que cambia de paso a
paso lo calcula `step_setup` en la GPU (`StepDyn`).

```
q,k,v = proyecciones(h); K,V → anillo (VRAM) y arena int8 (RAM, zero-copy)   ── GPU
c_t   = φ([k_t, k_{t-1}]) → int4 + escala    ── GPU (tok_mlp1/2), índice en VRAM (10 B/token/cabeza)
z     = ψ(q_grupo)                           ── GPU (tok_mlp1/2)
bloques = top-K(max_{t∈b} z·c_t)             ── GPU (dp4a + selección por cubetas exacta)
aciertos/fallos según blk2slot; pedido       ── GPU (tier_post) → buzón
parcial GPU = atención(anillo + aciertos)    ── GPU (attn_decode_blk, sin lista intermedia)
plan CLOCK + parcial de fallos (AVX2)        ── CPU (tier.rs: coordinador + pool de 6 hilos) → buzón
o = fusión LSE(GPU, CPU)                     ── GPU (attn_reduce_tier, espera con tiempo límite)
promociones arena → ranuras calientes        ── GPU, stream lateral (tier_promote), fuera de la ruta crítica
```

- **Selector top-K** (`index::choose_selector`): multi-CTA si hay ≥ 32K bloques y ≤ 24 consultas; si no, un
  CTA por consulta. Coste con int4 v2 (B6): 53 µs por flujo a 128K (27 µs con 8 flujos) y 259 µs a 1M.
- **Caché caliente:** reemplazo CLOCK (una LRU enlazada costaba 80 µs por capa por fallos de L2 con 48
  unidades). Se dimensiona con `TierCfg::hot_tokens` (64K tokens por unidad por defecto) y como mucho
  `promote_max` promociones por unidad y paso. Aciertos: 77 % con texto real a 20K; 73 % / 44 % a 256K / 512K
  con KV sintético.
- **Sincronización GPU↔CPU:** solo zero-copy mapeado + sondeo (B2: 15–18 µs p50). Nunca memcpy + evento
  en la ruta crítica (B2: 64 µs p50 y ~300 µs p99 bajo WDDM).
- **Nivel en RAM:** arena pinned y mapeado (tesela v4: K int4 por canal con estadísticas por grupo de 64 tokens,
  V rotada a 3 bits; ver `kernels/step.cuh`). La atención
  AVX2 rinde ~16 GB/s sobre teselas aleatorias, con prefetch y páginas de 4 KB. Es la ruta crítica de E5:
  83 µs por capa a 256K y 281 µs a 512K.

## 3. Módulos

| módulo | estado | contenido |
|---|---|---|
| `config` | ✅ | `ModelConfig` (config.json), `LayerPolicy`, presets y validación (bloquea `Local` sin ajuste) |
| `plan` | ✅ | presupuesto VRAM/RAM y cota de tok/s por ancho de banda |
| `weights` | ✅ | safetensors por mmap → VRAM (bf16), validación de nombres (`raycull load`: 290 tensores, 0,39 s) |
| `index` | ✅ | kernels del índice por token (int4 dp4a) y selector adaptativo |
| `kv` | ✅ | `LocalRing`, `HotCache` CLOCK con fijado por paso y presupuesto de promoción, `ColdLayout` |
| `mailbox` | ✅ | buzón zero-copy (pedido, respuesta, banderas) |
| `attn` | ✅ referencia | fusión LSE de parciales (probada frente a atención completa) |
| `model` | ✅ E2/E3 | forward Qwen2 (cuBLAS bf16 + kernels propios), RoPE/YaRN, prefill y decode; capas Memory con índice por token en GPU (`results/engine_e2.md`) |
| `model::decode` | ✅ E4/E5 | paso de decode estático capturado en un CUDA Graph (`step`), activación y migración de los dos niveles (`enable_tier`) |
| `model::prefill` | ✅ | prefill por trozos con tensor cores (`attn_prefill_tc`, mma bf16): denso o disperso por el índice; con dos niveles escribe anillo + arena int8 + índice sin caché completa (`results/engine_prefill.md`) |
| `tier` | ✅ E5 | anillo + caché caliente en VRAM, arena int8 en RAM, hilo coordinador + pool AVX2, buzón por capa (`results/engine_e4e5.md`) |
| `pool` | ✅ | pool de hilos fijados con despacho por espera activa |
| `sched` | E6 | micro-lotes de flujos |

## 4. Hitos y criterios de aceptación

- **E1 (hecho):** estructura, planificador, carga de pesos, índice con selector, LRU, buzón, fusión; 8 tests.
- **E2 (hecho, ver `results/engine_e2.md`):** forward denso de decode y prefill por trozos en Rust; logits frente a PyTorch con error < 1e-2
  (bf16); tok/s denso de 16K a 128K.
- **E3 (hecho en GPU, KV en VRAM):** capas `Memory` en GPU (escritura del índice, selección, atención dispersa + fusión); las mismas
  selecciones y NLL que la política de Python (`py/raycull/sparse.py`) en copia/NIAH.
- **E4 (hecho, `results/engine_e4e5.md`):** paso estático + CUDA Graph y kernels del índice corregidos con
  el perfil. sparse-all va a 228 / 207 / 182 / 142 tok/s a 16K / 128K / 256K / 512K, frente a la densa con
  grafo 229 / 94 / 56 / 26.
- **E5 (hecho, `results/engine_e4e5.md`):** KV en dos niveles. A 512K usa 2,1 GiB de VRAM frente a 6,9
  (70 tok/s frente a 142). Frente a todo en VRAM: KL 0,004 nats y argmax 23/24 a 20K.
  Pendiente: modo híbrido (GPU por zero-copy + CPU) y probar 1M.
- **P (hecho, `results/engine_prefill.md`):** prefill con tensor cores, 6,2× más rápido que el fp32 a 20K.
  Ingesta en dos niveles con VRAM acotada (2,3 GiB de pico a 256K). Aguja recuperada a 256K con texto real.
- **7B a 1M (hecho, `results/engine_1m.md`):** tesela v2 del arena (V int4) para caber en los ~30 GB de memoria
  bloqueada, presupuesto fijo de bloques en decode y prefill, prefill con VRAM constante (gather de los bloques
  elegidos / segmentos con estado LSE) y Dual Chunk Attention validada frente a PyTorch. La aguja se recupera a
  256K, 512K y 1M de texto real con ≤ 6,95 GiB de VRAM y ~43 tok/s de decode a 1M.
- **Arena rotado (hecho, `results/turboquant.md`):** tesela v3 con rotación Walsh-Hadamard y signos por unidad.
  K en int8 rotada y V en 3 bits rotada: 180 B por token y unidad, con 5× menos KL que la v2 en el 7B. Medido: K a
  3–4 bits rompe el modelo. La caché caliente pasa a int8 rotada: 8K tokens por unidad caben a 1M. Batería
  multi-aguja preparada (`scripts/bateria_multiaguja.ps1`).
- **Arena compacto (hecho, `results/arena_compacto.md`, `results/tesela_v4.md`):** tesela v4, con K en int4
  asimétrico por canal (mín/escala f16 por grupo de 64 tokens, estilo KIVI) y V igual que en la v3. Son 122 B por
  token y unidad: 12,5 GiB a 1M. KL +0,0002–0,0003 frente a la v3, aguja y multi-aguja iguales.
  K se escribe por grupos completos: el prefill al acabar cada trozo y el decode al cerrar cada grupo, desde el
  anillo. Batería multi-aguja con 16 agujas: 7/16 a 512K y 11/16 a 1M; los fallos son de presupuesto de selección
  (16/16 a 128K con 512 bloques), no del modelo (`results/multiaguja_7b.md`).
- **E6:** varios flujos (micro-lotes), amortizando la lectura de pesos.
- **Q (paralelo, Python):** índice por token para las 24 capas y validación de calidad de `sparse-all`.
  Decide el preset por defecto.

## 5. Riesgos

1. **sparse-all puede degradar la calidad más de lo aceptable** (las capas bajas reparten la atención). Mitigación:
   dejar densas las capas donde el índice falle, que es el mismo mecanismo de políticas por capa.
2. **Muestras pequeñas** en la Fase 1 (4–8 por celda): repetir con más prompts antes de fijar el preset.
3. **WDDM:** los lanzamientos no eran el cuello de botella; el grafo ahorra solo 0,3–0,9 ms por paso. El jitter
   del planificador de Windows sí afecta a E5: hace falta fijar los hilos (principal en el núcleo 0,
   coordinador en el 1, pool en los núcleos 2–7).
5. **Localidad real de la caché caliente a 256K+:** sin medir. Las cifras de E5 a 256K–512K usan KV sintético;
   falta un prefill rápido para medir con texto real.
4. **YaRN > 32K** degrada al modelo denso. Las cifras de calidad a 128K–256K miden en parte al profesor.
   El factor debe salir de la longitud del prompt: 256K → ×8. Con ×16, que daba la regla de `day2.py` en cuanto
   prompt + generación pasaban de 256K, ni PyTorch denso recupera la aguja.
