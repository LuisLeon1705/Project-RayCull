# raycull-engine — diseño (Fase 2)

Motor de inferencia de contexto largo (1M+ tokens) para Qwen2 en Rust + CUDA (`sm_86`) + AVX2, diseñado para una
RTX 3070 de 8 GB de VRAM y 48 GB de RAM bajo Windows WDDM. Cada decisión remite a una medición en `results/`.

## 0. Modelos soportados

| modelo | geometría (capas · Q/KV · head_dim) | pesos | KV por token (bf16) | estado |
|---|---|---|---|---|
| Qwen2.5-0.5B | 24 · 14/2 · 64 | bf16 (0,99 GB en VRAM) | 12 KB | completo (E2–E5, prefill tensor cores, dos niveles) |
| Qwen2.5-7B-Instruct-1M | 28 · 28/4 · 128 | int4 g128 propio (3,75 GB en VRAM; embedding 1,01 GiB en RAM normal) | 57 KB | 1M tokens de texto real en dos niveles + DCA (`results/engine_1m.md`, `results/tesela_v4.md`) |

- **Compilación por geometría:** `crates/raycull-cuda/build.rs` compila `model.cu` y `tokidx.cu` por geometría
  (`-DHD -DNQ -DNKV`, más `-DDIDX=16|32` para el índice); los kernels exclusivos del benchmark B6 viven aparte en
  `tokidx_bench.cu`. El resto de dimensiones sale de `config.json`. Ambos modelos tienen `G = 7` (el núcleo AVX2 de
  `tier.rs` asume `G = 7`).
- **Pesos int4 (`py/quantize_q4.py`):** asimétrico por grupos de 128, RTN (`raycull_q4g128.safetensors`). En decode
  usa `gemv_q4`; en prefill descuantiza por franjas (`DEQ_MAX = 136M` elementos, 259 MiB en 7B) + cuBLAS bf16.
  Coste medido: +0,061 nats/token (perplejidad ×1,063).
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
| `model` | `Qwen2` (bf16 e int4 g128, embedding en VRAM o RAM), `TokIndexGpu` (`d=16/32`), RoPE/YaRN y DCA |
| `model::decode` | paso estático en CUDA Graph (`step`), buzón GPU↔CPU, `enable_tier` y migración |
| `model::prefill` | prefill por trozos TC (`Dense`/`Sparse`), doble búfer por segmentos, `gather_tiles` y liberación de scratch |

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
- **Endurecimiento y tests:** separación de `tokidx_bench.cu`, purga de módulos E1 muertos, liberación post-prefill de
  `pf`/`deq`, doble búfer real en `Dense`, y suite automatizada CPU + GPU (`cargo test --workspace` y `-- --ignored`).
- **Pendiente (E6):** varios flujos en paralelo (micro-lotes) para amortizar la lectura de pesos.

## 5. Riesgos y límites conocidos

1. **Multi-aguja a 512K/1M (16 agujas):** 7–8/16 a 512K y 11/16 a 1M con 128 bloques (`results/multiaguja_7b.md`,
   `results/indice_d32.md`). Los fallos mezclan o sustituyen otra aguja; queda pendiente instrumentar el recall real
   de los bloques de la aguja correcta por capa/cabeza dentro del motor.
2. **WDDM y techo de VRAM (8 GB):** el paginado del driver degrada bruscamente el prefill al acercarse a ~7,0 GiB;
   vigilar el ritmo de ingesta además de `mem_get_info`.
3. **Geometría `G = 7`:** `tier.rs` y `model.rs` asumen `G = 7` (Qwen2.5-0.5B y 7B); soportar Llama-3/Mistral (`G=4`)
   o Qwen-14B (`G=5`) requiere parametrizar `G` como genérico en `tier.rs` y añadir sus cubins en `build.rs`.
4. **YaRN > 32K (modelos sin DCA):** en modelos sin DCA el factor YaRN debe calcularse desde la longitud del prompt
   (p. ej. 256K → ×8 en 0.5B; ×16 degrada incluso a PyTorch denso).
