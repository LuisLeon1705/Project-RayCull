# raycull-engine: E4 (CUDA Graphs) y E5 (KV en dos niveles)

RTX 3070 8 GB (WDDM) + Ryzen 7 5800X, Qwen2.5-0.5B, índice int4 d=16 para las 24 capas, keep = 5 %.
Decode de 1 flujo con KV sintético (`raycull bench`, 16 pasos de calentamiento + 32 medidos). Datos brutos en
`engine_e4e5_bench.txt` y `engine_e4_legacy_rerun.txt`.

## E4: paso de decode estático + CUDA Graph

**Implementación.**

- `step_setup` lee (token, pos, seq) de memoria host mapeada y escribe en la GPU los parámetros del paso
  (`StepDyn`: posición, K, inicio de la región local, nº de bloques).
- Los kernels del paso tienen rejilla y punteros fijos y leen de ahí lo que cambia. Así el paso completo se
  captura una vez en un CUDA Graph: 24 capas con cuBLAS, el índice, la atención y el argmax, y en E5 también el
  buzón y el stream lateral.
- El token vuelve por zero-copy (`step_finish`), sin memcpy ni eventos.

**Hallazgo: el coste de lanzamiento en WDDM estaba sobreestimado.** El grafo solo, sin cambiar kernels, ahorró
0,3–0,9 ms por paso (+4–15 %), no los ~3 ms previstos. Los lanzamientos ya iban en cola y dominaba el tiempo
de GPU. El perfil con Nsight Systems a 256K señaló tres kernels de sparse-all mal paralelizados:

| kernel (ms/paso a 256K) | antes | después | cambio |
|---|---|---|---|
| MLP φ/ψ del índice para 1 token | 1,11 | 0,31 | `tok_mlp1/2`: 16 CTAs en vez de 1–2 |
| top-K (radix, 1 CTA por cabeza) | 0,88 | ≈0,4 | selección exacta por cubetas en 3 pasadas (mín/máx, histograma lineal, desempate exacto) |
| lista de tokens | 0,26 | 0 | `attn_decode_blk` deriva cada fila de la selección |

Lo que queda está cerca del suelo: las GEMV de pesos (~2,7 ms, de ellas 0,68 ms del lm_head atado de 272 MB)
y la atención dispersa (~0,85 ms).

**Resultado (tok/s, 1 flujo):**

| ctx | densa (E2) | densa + grafo | sparse-all (E2) | **sparse-all + grafo** | VRAM densa / sparse-all |
|---|---|---|---|---|---|
| 16K  | 197 | 229 | 159 | **228** | 1,24 / 1,28 GiB |
| 128K | 86  | 94  | 139 | **207 (2,2×)** | 2,55 / 2,65 |
| 256K | 52  | 56  | 122 | **182 (3,2×)** | 4,06 / 4,21 |
| 512K | 17  | 26  | 26  | **142 (5,4×)** | 6,94 / 6,94 |

**Validación.** Los modos legacy, sin grafo y con grafo dan los mismos tokens: densa 24/24 frente a PyTorch a 3K;
sparse-all con la secuencia idéntica a 20K.

A 512K sparse-all todavía cabe entera en los 8 GB (6,94 GiB) con este modelo.

## E5: KV en dos niveles para las capas Memory

**Implementación** (`crates/raycull-engine/src/tier.rs`, `model/decode.rs`, kernels `tier_*` en `model.cu`):

- **VRAM por capa y cabeza KV:**
  - anillo de 64 + 2048 posiciones (sumidero + ventana local);
  - caché caliente de bloques de 16 tokens en bf16 (64K tokens por unidad por defecto);
  - `blk2slot`, que dice qué bloques lejanos están en VRAM.
- **El índice int4 sigue entero en VRAM** (10 B por token y unidad).
- **RAM:** arena int8 en memoria pinned y mapeada.
  - Tesela de 16 tokens: Kᵀ[64][16] y V[16][64] en int8, más escalas por token.
  - `qkv_rope` escribe cada token nuevo directamente en el arena (zero-copy).
- **Por capa y paso:**
  1. La GPU elige los bloques y `tier_post` separa aciertos de fallos según `blk2slot`. Publica q y la
     selección en el buzón.
  2. La GPU atiende el anillo y los aciertos.
  3. El hilo coordinador de la CPU planifica con `HotCache`, atiende los fallos con AVX2 en un pool de 6 hilos y
     devuelve el parcial (m, l, acc).
  4. `attn_reduce_tier` lo espera (con tiempo límite) y lo fusiona por LSE.
  5. Las promociones (copiar el bloque del arena a su ranura caliente) van en un stream lateral que se une al
     final del paso. También quedan capturadas en el grafo.
- **Validación sin contexto largo:** `enable_tier(…, Some(n))` migra a los dos niveles una caché llena por el
  prefill y libera la caché completa.

**Calidad frente a sparse-all todo en VRAM** (`raycull tiercheck`, misma continuación forzada):

| prompt | argmax igual | KL media | ΔNLL del token de referencia | aciertos de la caché |
|---|---|---|---|---|
| NIAH 3K  | 24/24 | 0,0005 nats | −0,024 | 81 % |
| NIAH 20K | 23/24 (un casi-empate) | 0,0039 nats | +0,007 nats/token | 77 % |

En generación libre a 20K, la versión de dos niveles recupera la aguja y coincide con la de todo en VRAM en
23 de 24 tokens.

**Velocidad y memoria** (grafo, caché caliente de 64K tokens por unidad, hasta 256 promociones por unidad y paso):

| ctx | todo en VRAM | **dos niveles** | VRAM | RAM (arena) | aciertos | CPU por capa |
|---|---|---|---|---|---|---|
| 16K  | 228 tok/s · 1,28 GiB | 204 tok/s | 1,86 GiB* | 0,10 GiB | 91 % | 6 µs |
| 128K | 207 · 2,65 | 178 | 1,92 | 0,80 | 89 % | 22 µs |
| 256K | 182 · 4,21 | **125** | **1,98** | 1,59 | 73 % | 83 µs |
| 512K | 142 · 6,94 | **70** | **2,11** | 3,19 | 44 % | 281 µs |

\* A 16K la caché caliente (64K tokens) es mayor que el propio contexto: hay que dimensionarla por debajo del contexto.

Otras configuraciones medidas:

- 256K con caché de 32K tokens: ~100 tok/s con 1,61 GiB.
- 512K con caché de 128K tokens y 1024 promociones: 83 tok/s con 2,86 GiB.
- 512K con caché de 64K tokens y 1024 promociones: 62 tok/s, peor que con 256 promociones; el PCIe del stream
  lateral compite con la ruta crítica.

**Lectura.**

- **VRAM:** a 512K los dos niveles bajan la VRAM de 6,9 a 2,1 GiB (3,3×). La VRAM crece apenas con el contexto,
  solo por el índice. El precio es la mitad de velocidad.
- **Ruta crítica:** es la CPU. La GPU espera el parcial de cada capa. La atención AVX2 rinde ~16 GB/s sobre
  teselas aleatorias (páginas de 4 KB; la cuenta no tiene SeLockMemoryPrivilege para páginas grandes).
- **Los aciertos de 256K–512K son con KV y códigos sintéticos** (selecciones casi aleatorias entre pasos).
  Con texto real a 20K la caché acierta el 77 %, pero allí cabe todo el contexto lejano. Falta medir la localidad
  real a 256K+, que necesita un prefill rápido.

**Arreglos que hicieron falta** (de 24 a 125 tok/s a 256K):

- **Promoción:** la primera versión leía el arena con cargas `volatile` dependientes. Tardaba 1,4 ms por capa
  (0,75 GB/s) y frenaba a los kernels del stream principal. Ahora usa un CTA por tesela, con cargas de 16 B
  emitidas a la vez.
- **K traspuesta en la tesela:** la CPU puntúa 8 tokens por vector, sin sumas horizontales. Además se hace
  prefetch de las teselas siguientes.
- **LRU enlazada → CLOCK:** con 48 unidades, las tablas de la LRU no caben en L2. Planificar costaba 80 µs por
  capa. Con CLOCK, y las dos cabezas en paralelo, cuesta 20 µs.

## Pendiente / ideas

1. **Modo híbrido:** que la GPU atienda por zero-copy parte de los fallos mientras la CPU atiende el resto.
   Repartiría el ancho de banda PCIe y DDR4 y acortaría la espera por capa.
2. Páginas grandes para el arena: TLB.
3. Caché caliente en int8, que duplica la capacidad por GiB.
4. Rotación Hadamard antes de cuantizar K y V, para reducir el error int8 de los canales atípicos de K.
5. Prefill rápido con flash-attention en tensor cores: hace falta para medir la localidad real a 256K+.
6. Varios flujos (E6).
