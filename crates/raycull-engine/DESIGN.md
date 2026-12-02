# raycull-engine — diseño (Fase 2)

Motor de inferencia de contexto largo (1M+ tokens) para Qwen2 en Rust + CUDA (`sm_86`) + AVX2, diseñado para una
RTX 3070 de 8 GB de VRAM y 48 GB de RAM bajo Windows WDDM. Cada decisión remite a una medición en `results/`.

## 0. Modelos soportados

| modelo | geometría (capas · Q/KV · head_dim) | pesos | KV por token (bf16) | estado |
|---|---|---|---|---|
| Qwen2.5-0.5B | 24 · 14/2 (G=7) · 64 | bf16 (0,99 GB en VRAM) | 12 KB | completo (E2–E5, prefill tensor cores, dos niveles) |
| Qwen2.5-7B-Instruct-1M | 28 · 28/4 (G=7) · 128 | int4 g128 (3,50 GiB VRAM; embed 1,02 GiB RAM) | 57 KB | 1M multi-aguja (`22/32`, `52,5 tok/s`) y **2M en vivo** (`36,0 tok/s`, `26,69 GiB` pinned) |
| Llama-3.1-8B | 32 · 32/8 (G=4) · 128 | int4 g128 (~3,71 GiB VRAM; embed 0,98 GiB RAM) | 128 KB | cubins `model/tokidx_d128_q32_k8`, sin sesgos QKV, RoPE `llama3`, validado en GPU |
| Qwen2.5-14B-1M | 48 · 40/8 (G=5) · 128 | int4 g128 (~6,92 GiB VRAM; embed 1,45 GiB RAM) | 192 KB | cubins `model/tokidx_d128_q40_k8`, DCA, validado en GPU |

- **Compilación por geometría:** `crates/raycull-cuda/build.rs` compila `model.cu` y `tokidx.cu` por geometría
  (`-DHD -DNQ -DNKV`, más `-DDIDX=16|32` para el índice: `0.5B`, `7B`, `8B G=4` y `14B G=5`); los kernels exclusivos del
  benchmark B6 viven aparte en `tokidx_bench.cu`. El núcleo AVX2 de `tier.rs` despacha genéricamente `G ∈ {4,5,6,7,8}` y
  utiliza desplazamientos de 64 bits comprobados (`arena_tile_offset`, `kst_group_offset`, `klo_tile_offset`) para contextos
  ≥ 2M tokens (`> 4 GiB`). `qkv_rope` admite `bias = nullptr` y `model.rs` aplica automáticamente `rope_scaling` (`llama3`,
  `yarn`, `linear`) desde `config.json`.
- **Pesos int4 (`py/quantize_q4.py`) y streaming por capa (`--vram-layers=N`):** asimétrico por grupos de 128, RTN
  (`raycull_q4g128.safetensors`). En decode usa `gemv_q4`; en prefill descuantiza por franjas (`DEQ_MAX = 136M`
  elementos, 259 MiB en 7B) + cuBLAS bf16. Coste medido: +0,061 nats/token (perplejidad ×1,063). Con `--vram-layers=N`,
  las capas `0..N` residen en VRAM y `N..nl` viven en RAM pinned (`HostLayerW`), transmitiéndose de forma asíncrona
  mediante doble búfer (`WeightStage`, 2 ranuras VRAM + stream DMA dedicado con eventos fork/join **100 % capturable
  en CUDA Graph**; cero overhead cuando se omite). Medido en 7B Q4 (`--vram-layers=14`): `-1,50 GiB` VRAM, paridad
  exacta bit a bit (`24/24`), prefill `99,5 %` (`2006 tok/s`) y decode `10,6–12,8 tok/s` (~20 GB/s PCIe H2D).
- **Memoria a 1M (7B, tesela v4):** el arena pinned ocupa **13,34 GiB** totales (`12,47 GiB` de teselas + `0,88 GiB`
  de estadísticas `kst`, 122 B/token/unidad), más ~1,01 GiB del embedding en RAM paginable. Cabe con holgura bajo el
  límite de ~30 GB de memoria bloqueada del driver WDDM.
- **Dual Chunk Attention (`--dca=auto|on|off`):** por encima de `chunk_size − local_size` (253 952 tokens en el
  7B-1M), se activa automáticamente sin YaRN (`qkv_rope` genera las 3 variantes de `q`: intra/succ/inter, fusionadas
  por LSE tanto en prefill TC como en decode GPU+CPU).
- **Liberación de VRAM post-prefill:** los búferes exclusivos del prefill (`PrefillBufs`, reservados solo para el
  `PrefillMode` activo, y el búfer `deq` de descuantización int4) se liberan automáticamente al terminar
  `prefill_with`, devolviendo ~350–600 MiB de VRAM al decode.

## 1. Política de atención por capa y presupuestos

| política | qué atiende | dónde vive su KV | evidencia |
|---|---|---|---|
| `Dense` | todo el historial | VRAM completa (bf16) | referencia |
| `Local` | sumidero (64) + ventana (1024) | anillo en VRAM | **NIAH 0 % sin ajuste fino** (Fase 1) |
| `Memory` | sumidero + ventana + top-K bloques de 16 elegidos por el índice por token | anillo (bf16) + caché caliente CLOCK (int8 rotada) en VRAM; arena tesela v4 en RAM pinned | 7B a 1M con KL ~0,0007 frente a VRAM (`results/tesela_v4.md`) |

- **Presets (`raycull plan`):**
  - `retrofit-mem3`: capas mayoritariamente densas + 3 capas `Memory`.
  - `sparse-all`: todas las capas `Memory` (camino principal para 1M tokens).
  - `variant-b`: capas `Local` + `Memory` (bloqueado sin ajuste fino).
- **Presupuestos de selección:** fracción `--keep` (por defecto `0.05`), presupuesto fijo global (`--top-blocks`,
  `--ptop-blocks`) y presupuestos diferenciados por capa (`--layer-blocks=a-b:k`, `--layer-pblocks=a-b:k`) sin
  alterar el presupuesto base del resto de capas.
- **Índice por token (`d=16` por defecto, `d=32` opcional):** códigos int4 simétricos (`10 B/tok/cabeza` en `d=16`,
  `18 B/tok/cabeza` en `d=32`), cargados desde `raycull-tokidx-v1`. Con `d=32` el CLI ajusta automáticamente el trozo
  de prefill a `--cmax=1024` (límite de shared memory en `tok_scores_tiles`; `2048` en `d=16`). Ver
  `results/indice_d32.md`.
- **Índice jerárquico por sectores (`--sector-size=S --sector-topk=M [--ticket-index=PATH]`):** búsqueda opcional en
  2 etapas dentro del mismo CUDA Graph (`tokidx.cu`, sin impacto cuando está desactivada). Agrupa bloques contiguos en
  sectores de `S` tokens (`S >= 64`, múltiplo de 16) con tickets `bbox [lo, hi]` int8 + escala f32:
  - *Etapa 1:* cota superior exacta $\sum_d (\max(z_d,0)\,u_d + \min(z_d,0)\,l_d)$ vía `2× __dp4a` (`tok_sector_scores_bbox` +
    `radix_topk_sec`) → Top-`M` sectores.
  - *Etapa 2:* `tok_scores_i4_sectors` + `radix_topk_sectors` evalúa únicamente los `M × (S/16)` bloques candidatos
    (reducción `32×` con `S=64, M=512` a 1M) y actualiza el ticket del token actual incrementalmente (`tok_update_sector_bbox_dyn`).
  - *Modo híbrido (`--ticket-index=PATH`):* construye los tickets `d=32` en streaming durante el prefill (`merge=1`) sin
    asignar tabla `[Nmax]` `d=32` en VRAM, mientras la Etapa 2 puntúa bloques `d=16` (`2,12 → 1,50 GiB` de índice a 1M,
    `52,5 tok/s` reales y `22/32` combinado en `results/hito_sectores_tickets.md`).
- **Alta precisión selectiva de `K` (`--k8-layers=a-b`):** en las capas indicadas (p. ej. `14-22`), guarda 4 bits bajos
  adicionales de `K` (`arena_klo`, int8 asimétrico g64 en RAM, `19×` menos RMSE) y almacena `K` en `bf16` sin rotar en
  la caché caliente de VRAM (`hot16_k`). Ver `results/hito_precision_k_1m.md`.

## 2. Paso de decode (capa `Memory`, dos niveles)

Implementado en `model/decode.rs` y `tier.rs`. Todo el paso es un único CUDA Graph; los parámetros dinámicos del paso
los calcula `step_setup` en la GPU (`StepDyn`, 64 B).

```
q,k,v = proyecciones(h); K,V → anillo (VRAM bf16) y V → arena 3 bits rotada (RAM)  ── GPU (qkv_rope)
si pos+1 % 64 == 0: K del grupo de 64 desde el anillo → arena int4 + kst           ── GPU (kgroup_put)
c_t   = φ([k_t, k_{t-1}]) → int4 + escala f16 (10 o 18 B/tok/cabeza)               ── GPU (tok_mlp1/2)
z     = ψ(q_grupo)                                                                 ── GPU (tok_mlp1/2)
bloques = top-K exacto por cubetas en 1 CTA (radix fallback en empates masivos)    ── GPU (tok_scores_i4_ld + radix_topk_dyn)
aciertos/fallos según blk2slot; pedido (q_rot + sel)                               ── GPU (tier_post) → buzón zero-copy
parcial GPU = atención(anillo bf16 + aciertos int8 rotados), 1 o 3 pases DCA       ── GPU (attn_decode_blk)
plan CLOCK + parcial de fallos sobre arena v4 (AVX2+FMA+F16C, pool fijado)         ── CPU (tier.rs) → buzón zero-copy
o = fusión LSE(GPU, CPU) con espera acotada                                        ── GPU (attn_reduce_tier)
promociones arena v4 → caché caliente int8 rotada + actualización blk2slot         ── GPU, stream lateral (tier_promote)
ev_join (side → stream principal) antes de step_finish                             ── GPU (cierre determinista del paso)
```

- **Selector top-K:** selección exacta por cubetas lineales (2048 cubetas en 1 CTA de 1024 hilos, `bucket_body` en
  `tokidx.cu`) con fallback automático a `radix_body` si la cubeta frontera supera 2048 candidatos.
- **Caché caliente (VRAM):** reemplazo CLOCK en `HotCache` (`kv.rs`), con deduplicación $O(1)$ y fijado por paso;
  ranuras en **int8 rotada** (Walsh-Hadamard + signos por unidad) que duplican la capacidad frente a bf16 (8K tokens
  por unidad caben cómodamente a 1M en el 7B).
- **Nivel en RAM (tesela v4):** memoria pinned y mapeada (`arena` + `kst`):
  - `K` (post-RoPE, sin rotar): int4 asimétrico por canal con `mín`/`esc` f16 por grupo de 64 tokens (`kst`).
  - `V`: rotación Walsh-Hadamard + signos deterministas por unidad (`tq_sign`), cuantizada a 3 bits Lloyd-Max para
    $\mathcal{N}(0, 1)$ con escala RMS f16. La CPU acumula en el espacio rotado y des-rota una vez por cabeza.
  - Pool de hilos fijados (`pool.rs`, topología vía `available_parallelism()`, reparto `step_by(pool.n)` sobre todas
    las cabezas KV incluso si `threads < nkv`, búfer `q` pre-asignado sin heap en el bucle de capas).
- **Prefill (`model/prefill.rs`):** tensor cores (`attn_prefill_tc`, `mma.sync m16n8k16` bf16→f32). En `Sparse`
  reúne solo los bloques elegidos del arena (`gather_tiles`); en `Dense` con dos niveles usa doble búfer real en el
  stream de copia (`copy_segment` solapa el segmento `sgi+1` con el cómputo de `sgi`) y fusión LSE por segmentos.
  `rmsnorm` final + `lm_head` + `argmax` + `dtoh` solo se ejecutan en el último trozo.

## 3. Módulos de `raycull-engine`

| módulo | contenido |
|---|---|
| `config` | `ModelConfig` (`config.json`, DCA), `LayerPolicy`, presets, presupuestos globales/por capa y validación |
| `plan` | estimador de VRAM/RAM (tesela v4, caché int8, índice `d=16/32`, presupuestos fijos) y cota de tok/s |
| `weights` | cargador safetensors bf16 por mmap + validación de nombres (`raycull load`) |
| `kv` | `HotCache` CLOCK con fijado por paso, presupuesto de promoción y deduplicación |
| `pool` | pool de hilos fijados por espera activa (`&mut self`, `catch_unwind` sin deadlock), compartido con `raycull-bench` |
| `tier` | anillo bf16 + caché caliente int8 en VRAM, arena v4 + `kst` en RAM pinned, hilo coordinador + núcleo AVX2 |
| `model` | `Qwen2` (bf16 e int4 g128, embedding en VRAM o RAM), `TokIndexGpu` (`d=16/32`, `SectorIndexGpu`/`TicketIndexGpu`), RoPE/YaRN y DCA |
| `model::decode` | paso estático en CUDA Graph (`step`, selección plana o por sectores), buzón GPU↔CPU, `enable_tier` y migración |
| `model::prefill` | prefill por trozos TC (`Dense`/`Sparse`), doble búfer por segmentos, `gather_tiles`, streaming de tickets y liberación de scratch |
| `model::probe` / `sector_sim` | sonda diagnóstica `--probe=` (rango `tokidx` + `q·k` por capa/cabeza) y simulador offline `--sector-sim=1` |

## 4. Hitos completados y verificados

- **E1–E5 (`results/engine_e2.md`, `results/engine_e4e5.md`):** forward Qwen2 en GPU, índice por token, CUDA Graphs y
  KV en dos niveles con buzón zero-copy.
- **Prefill TC (`results/engine_prefill.md`):** FlashAttention-2 con tensor cores e ingesta en dos niveles con VRAM
  acotada (6,2× más rápido que fp32).
- **7B a 1M (`results/engine_1m.md`):** pesos int4 g128, presupuesto fijo de bloques, prefill con VRAM constante y
  Dual Chunk Attention validada 24/24 frente a PyTorch.
- **Tesela v3 → v4 (`results/turboquant.md`, `results/arena_compacto.md`, `results/tesela_v4.md`):** K int4 por canal
  g64 + V 3 bits rotada (122 B/tok/unidad = 13,34 GiB pinned a 1M) y caché caliente int8 rotada; KL ~0,0007 frente a
  todo en VRAM y ~47 tok/s a 1M.
- **Presupuestos por capa e índice `d=32` (`results/indice_d32.md`):** `--layer-blocks` / `--layer-pblocks`, cubins
  `d=32` opcionales (`tokidx_i32`, `tokidx_d128_i32`) y recorte de búfer de descuantización (`DEQ_MAX`).
- **Endurecimiento y tests (`results/hito_auditoria_d32.md`):** separación de `tokidx_bench.cu`, purga de módulos E1 muertos,
  liberación post-prefill de `pf`/`deq`, doble búfer real en `Dense`, y suite automatizada CPU + GPU (`10/10` + `6/6`).
- **Sonda diagnóstica y `K8` selectivo (`results/diag_agujas_d32.md`, `results/hito_precision_k_1m.md`):** `--probe=`
  y `--k8-layers=14-22` + `--layer-pblocks=14-22:512` elevan el multi-aguja a **`22/32`** (`10/16` a 512K + `12/16` a 1M)
  a `39,7 tok/s` (`6,79 GiB` VRAM decode).
- **Índice jerárquico por sectores (`results/hito_sectores_tickets.md`):** `--sector-size=64 --sector-topk=512` con modo
  híbrido `--ticket-index=d32` sobre `--index=d16` empata **`22/32`** (`11/16` a 512K + `11/16` a 1M), acelera el decode
  a 1M a **`52,5 tok/s` (`+32,2 %`)**, recorta 91 s de prefill (`785 s`) y reduce el índice a `1,50 GiB` (`6,56 GiB` VRAM decode).
- **Generalización `G ∈ {4..8}`, contexto 2M y `--vram-layers=N`:** despacho AVX2 genérico y 14 cubins (`0.5B`, `7B`,
  `Llama-3.1-8B G=4`, `Qwen2.5-14B G=5`), direccionamiento de 64 bits verificado en vivo a **2,097,152 tokens (`36,0 tok/s`)**,
  streaming de pesos con doble búfer compatible con CUDA Graph (`-1,50 GiB` VRAM y paridad bit a bit en 7B Q4),
  auto-sizing `NKV = 8` en `py/bigindex.py`, y suite de **14 tests CPU + 8 tests GPU** con 0 warnings.
- **Pendiente (E6):** varios flujos en paralelo (micro-lotes) para amortizar la lectura de pesos.

## 5. Riesgos y límites conocidos

1. **Techo intrínseco en multi-aguja 1M (`Qwen2.5-7B-1M q4` + DCA):** la sonda `--probe=` y las pruebas con `pblocks=512`
   y `K8` confirman que el límite restante (`~11–12/16` a 1M) corresponde a 3–4 agujas cuyos distractores empatan en
   atención dentro del propio modelo 7B cuantizado, no al recall del índice (`d=32` las sitúa en el top `0,08 %`).
2. **WDDM y techo de VRAM (8 GB):** el paginado del driver degrada bruscamente el prefill al acercarse a ~7,0 GiB;
   vigilar el ritmo de ingesta además de `mem_get_info`.
3. **Geometrías compiladas (`G ∈ {4,5,6,7,8}`):** `tier.rs` ya es genérico en `G` y `build.rs` compila cubins para
   `0.5B (14/2)`, `7B (28/4)`, `Llama-3.1-8B (32/8)` y `Qwen2.5-14B (40/8)`; nuevas geometrías (p. ej. `Qwen2.5-3B 16/2`)
   solo requieren añadir una entrada en `build.rs` y `lib.rs`.
4. **YaRN > 32K (modelos sin DCA):** en modelos sin DCA el factor YaRN debe calcularse desde la longitud del prompt
   (p. ej. 256K → ×8 en 0.5B; ×16 degrada incluso a PyTorch denso).
