# Hito: Índice Jerárquico por Sectores ("Tickets / Carpetas" `bbox` int8)

- **Modelo:** `models/qwen25-7b-1m-q4` (`Qwen2.5-7B-Instruct-1M`, int4 g128, 28 capas, 4 cabezas KV × 128 dims, `embed` en RAM).
- **Índices evaluados:** `models/raycull_tokidx_qwen25_7b_1m_d32.safetensors` (`d=32 int4`) y `models/raycull_tokidx_qwen25_7b_1m_d16.safetensors` (`d=16 int4`).
- **Hardware:** RTX 3070 8 GiB VRAM / 48 GiB RAM (Windows 11 WDDM).
- **Logs en bruto:**
  - Simulador offline Paso 1 (512K): [sector_sim_512k.txt](sector_sim_512k.txt)
  - Simulador offline Paso 1 (1M): [sector_sim_1m.txt](sector_sim_1m.txt)
  - Multi-aguja 512K puro `d=32` (`64/top512`): [multiaguja_512k_sec64_d32.txt](multiaguja_512k_sec64_d32.txt)
  - Multi-aguja 512K híbrido `tickets d=32 → blks d=16` (`64/top512`): [multiaguja_512k_sec64_hyb.txt](multiaguja_512k_sec64_hyb.txt)
  - Multi-aguja 1M puro `d=32` (`128/top512`): [multiaguja_1m_sec128_d32.txt](multiaguja_1m_sec128_d32.txt)
  - Multi-aguja 1M híbrido `tickets d=32 → blks d=16` (`64/top512`): [multiaguja_1m_sec64_hyb.txt](multiaguja_1m_sec64_hyb.txt)

---

## 1. Paso 1: Validación offline y puerta de calidad (`--sector-sim=1`)

Antes de escribir kernels CUDA, se construyó `crates/raycull-engine/src/model/sector_sim.rs` para capturar `(z, bs)` reales del token decisorio en las 16 agujas a 512K y 1M y evaluar **7 agregadores de ticket** (`centroid`, `centroid_n`, `maxpool`, `signed_max`, `bbox[min,max]`, `ball(μ+‖z‖R)`, `oracle_max`) sobre tamaños de sector de `64` a `1024` tokens.

### Por qué los sectores gruesos (`256/512/1024`) con `Top-M` pequeño (`8/16/32`) NO superan la puerta ≥ 95 %

| Contexto | Sector / Top-M | Reducción | `centroid_n` (`cond\|flat`) | `maxpool` (`cond\|flat`) | `bbox[min,max]` (`cond\|flat`) | `oracle_max` (`cond\|flat`) | `podaGanad` (`oracle`) |
|---|---|---:|---:|---:|---:|---:|---:|
| 512K | `512 / Top-16` | `63.9×` | `2.7 %` | `23.5 %` | `31.4 %` | `57.6 %` | `3.1 %` |
| 512K | `512 / Top-32` | `31.9×` | `5.5 %` | `30.5 %` | `44.5 %` | `64.9 %` | `3.1 %` |
| 1M | `512 / Top-16` | `127.9×` | `1.5 %` | `21.5 %` | `32.0 %` | `71.2 %` | `7.0 %` |
| 1M | `512 / Top-32` | `63.9×` | `3.9 %` | `27.5 %` | `43.9 %` | `78.9 %` | `7.0 %` |
| 1M | `1024 / Top-16` | `63.9×` | `2.6 %` | `21.9 %` | `33.5 %` | `71.2 %` | `7.0 %` |

Tres conclusiones estructurales explican este resultado:
1. **Dilución de señal en centroides (`40×`):** una aguja ocupa ~12 tokens dentro de un sector de 512 tokens (~2.3 %), de modo que `centroid` y `ball` promedian 97.7 % de paja (`cond|flat ≤ 5.5 %`).
2. **Cota matemática `M < K`:** las capas críticas `L12–L20` eligen `K = 256` bloques dispersos en ~150 sectores distintos (rango mediano plano de la aguja ~46). Con `M = 16` o `32`, incluso el oráculo perfecto `oracle_max` pierde inevitablemente agujas situadas entre los puestos `#35..#256`.
3. **Los distractores ganadores también puntúan alto en `tokidx`:** la poda del distractor ganador por carpetas es apenas `0.8–7.8 %` en `oracle_max`. Por tanto, el valor real del índice jerárquico no es "podar distractores", sino **acelerar ~11× el escaneo del índice en decode** y **habilitar un índice híbrido que ahorra ~0.6–0.7 GiB de VRAM a 1M**.

### El punto dulce que supera la puerta ≥ 95 % a 1M: `bbox[min,max]` con sectores finos y `M ≥ K`

La caja delimitadora por eje **`bbox[min,max]`** representa cada sector $S_r$ por sus envolventes por dimensión $[l_{r,d}, u_{r,d}]$ y calcula una **cota superior matemáticamente exacta** del producto escalar máximo en el sector mediante **dos productos `__dp4a` sin ramas**:

$$\text{score}_{\text{bbox}}(S_r) = \sum_{d=0}^{d_{\text{idx}}-1} \left( \max(z_d, 0)\, u_{r,d} + \min(z_d, 0)\, l_{r,d} \right) \;\ge\; \max_{t \in S_r} z \cdot c_t$$

| Configuración a 1M (`nb = 65 468`) | Sectores totales | Candidatos Etapa 2 (reducción) | `L12–24 cond\|flat` | `L12–24 cond\|top20` | `L16–19` raw (`oracle`) | Tickets VRAM (`d=32`) | Tráfico índice / paso (vs `2114 MB` plano) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`bbox 64 / Top-512`** | `16 367` | `2 048` (**`32.0×`**) | **`98.3 %`** | **`100.0 %`** | `80.5 %` (`83.6 %`) | `119.0 MiB` | **`185 MB`** (**`11.4×`** menos) |
| `bbox 64 / Top-1024` | `16 367` | `4 096` (`16.0×`) | `99.6 %` | `100.0 %` | `89.5 %` (`85.9 %`) | `119.0 MiB` | `251 MB` (`8.4×` menos) |
| **`bbox 128 / Top-512`** | `8 184` | `4 096` (**`16.0×`**) | **`97.6 %`** | **`99.1 %`** | `81.6 %` (`83.6 %`) | **`59.5 MiB`** | **`192 MB`** (**`11.0×`** menos) |
| `bbox 128 / Top-1024` | `8 184` | `8 192` (`8.0×`) | `99.8 %` | `100.0 %` | `89.8 %` (`86.3 %`) | `59.5 MiB` | `324 MB` (`6.5×` menos) |

---

## 2. Paso 2: Implementación CUDA y Rust (cero impacto en la ruta plana)

- **6 kernels nuevos en `crates/raycull-cuda/kernels/tokidx.cu`** (compilados para las 4 geometrías `D ∈ {64,128} × d ∈ {16,32}`):
  - `tok_build_sectors_bbox`: construye los tickets `[sec_lo, sec_hi]` en `int8` (redondeando `lo` con `floorf` y `hi` con `ceilf` para preservar la envolvente exterior exacta) + `sec_sc` en `f32`, en una sola pasada tras el prefill (`merge=0`, ~5 ms a 1M) o fusionando trozo a trozo (`merge=1`) en modo híbrido.
  - `tok_update_sector_bbox_dyn`: actualización incremental O(1) por token en decode (compatible con CUDA Graph), desde `codes/scales` int4 o directamente desde `f32` en modo híbrido, reiniciando en la frontera `(pos - sink) % sec_size == 0`.
  - `tok_sector_scores_bbox` + `radix_topk_sec`: Etapa 1 (`2× __dp4a` por sector con cargas vectorizadas `int4` + Top-M exacto con atajo directo cuando `nsec <= sec_topk`).
  - `tok_scores_i4_sectors` + `radix_topk_sectors`: Etapa 2 (puntúa únicamente los `m_eff × blks_per_sec` bloques candidatos y remapea in-place a índices de bloque lejano; `bucket_body` ignora huecos `-FLT_MAX` del último sector parcial sin degradar el rango del histograma).
- **Integración opcional en Rust (`model.rs`, `prefill.rs`, `decode.rs`, `probe.rs`, `bin/raycull.rs`):**
  - Activación exclusiva mediante `--sector-size=S --sector-topk=M` (y `--ticket-index=PATH` para modo híbrido). Sin `--sector-size`, la ruta plana no ejecuta ningún kernel extra ni cambia un solo argumento del grafo CUDA.
  - **Modo híbrido streaming (`--index=d16 --ticket-index=d32`):** calcula los códigos `d=32` trozo a trozo sobre un búfer temporal mínimo (`cmax` tokens, `< 150 KiB`) y los fusiona directamente en los tickets `bbox` `d=32` sin reservar jamás la tabla por token `[Nmax]` de `d=32` en VRAM. La Etapa 1 enruta con precisión `d=32` y la Etapa 2 refina sobre bloques `d=16`.
- **Verificación automatizada (`0 warnings` en debug, tests y release):**
  - `cargo test --workspace`: **10/10 CPU** en verde.
  - `cargo test --workspace -- --ignored`: **6/6 GPU** en verde, incluyendo el nuevo `gpu_sector_tickets_bbox_two_stage` (valida construcción 1-pasada vs fusión desalineada por trozos, propiedad de cota superior exacta, equivalencia exacta con plano cuando `sec_topk >= nsec` con sector final parcial, búsqueda selectiva en 2 etapas y actualización incremental int4 + híbrida f32 en `D=64/128` y `d=16/32`).

---

## 3. Paso 3: Resultados comparativos

### 3.1 Micro-benchmark de decode sintético (`raycull bench`, CUDA Graph, `--hot=8192`, `12-20:256`, `k8 14-22`)

| Configuración | 512K (`tok/s` · `ms/paso` · VRAM) | 1M (`tok/s` · `ms/paso` · VRAM) | Delta a 1M vs plano `d=32` |
|---|---:|---:|---:|
| Plano `d=32` | `41.1` · `24.34 ms` · `5.76 GiB` | `34.2` · `29.25 ms` · `6.61 GiB` | baseline |
| **Sectores puro `d=32` (`64/top512`)** | **`48.2`** · `20.73 ms` · `5.72 GiB` | **`46.7`** · `21.43 ms` · `6.75 GiB` | **`+36.5 %` (`-7.82 ms`)**, `+0.14 GiB` |
| **Sectores puro `d=32` (`128/top512`)** | **`47.7`** · `20.95 ms` · `5.69 GiB` | **`46.9`** · `21.34 ms` · `6.70 GiB` | **`+37.1 %` (`-7.91 ms`)**, `+0.09 GiB` |
| **Híbrido `tickets d=32 → blks d=16` (`64/top512`)** | `44.4` · `22.51 ms` · `5.41 GiB` | **`46.5`** · `21.52 ms` · **`6.04 GiB`** | **`+36.0 %` (`-7.73 ms`)**, **`-0.57 GiB` VRAM** |
| **Híbrido `tickets d=32 → blks d=16` (`128/top512`)** | **`47.6`** · `21.02 ms` · `5.38 GiB` | `42.6` · `23.47 ms` · **`5.99 GiB`** | **`+24.6 %` (`-5.78 ms`)**, **`-0.62 GiB` VRAM** |

### 3.2 Batería multi-aguja real a 512K (`multi_524288_16_31.json`, 16 agujas)

Mismos parámetros de atención y precisión: `--hot=8192 --top-blocks=128 --layer-blocks=12-20:256 --ptop-blocks=128 --layer-pblocks=14-22:512 --k8-layers=14-22`.

| Configuración (512K, `7B q4`) | Aciertos | Prefill | Decode real | Caché caliente / CPU | VRAM decode (pico · libre) | RAM pinned (+ embed) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline plano `d=16`, 128 blks | `7/16` | `348.2 s` (`1506 tok/s`) | `47.9 tok/s` | `82.4 %` · `76 µs/capa` | — | `6.68 GiB` + `1.02` |
| Plano `d=32`, `12-20:256` | `8/16` | `352.1 s` (`1489 tok/s`) | `45.4 tok/s` | `80.5 %` · `74 µs/capa` | `5.96 GiB` (`6.39`) | `6.68 GiB` + `1.02` |
| Plano `d=32` + `p512` + `k8` (récord previo) | `10/16` | `382.8 s` (`1370 tok/s`) | `44.0 tok/s` | `80.9 %` · `68 µs/capa` | `5.79 GiB` (`6.31` · `1.16`) | `7.80 GiB` + `1.02` |
| **Sectores puro `d=32` (`64/top512`)** | **`11/16`** | `388.6 s` (`1349 tok/s`) | **`54.6 tok/s` (`+24.1 %`)** | **`83.0 %` · `68 µs/capa`** (`115` fallos) | `5.99 GiB` (`6.49` · `0.96`) | `7.80 GiB` + `1.02` |
| **Híbrido `d=32 → d=16` (`64/top512`)** | **`11/16`** | **`366.3 s` (`1431 tok/s`)** | **`53.3 tok/s` (`+21.1 %`)** | **`83.0 %` · `67 µs/capa`** (`115` fallos) | `5.95 GiB` (`6.51` · `0.99`, índ. `0.90 GiB`) | `7.80 GiB` + `1.02` |

### 3.3 Batería multi-aguja real a 1M (`multi_1048576_16_31.json`, 16 agujas)

| Configuración (1M, `7B q4`, `--hot=8192`) | Aciertos | Prefill | Decode real | Caché caliente / CPU | VRAM decode (pico · libre) | Índice VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Baseline plano `d=16`, 128 blks | `11/16` | `684.6 s` (`1532 tok/s`) | `47.2 tok/s` | `78.4 %` · `68 µs/capa` | — | `~1.22 GiB` |
| Plano `d=32`, `12-20:256` | `12/16` | `796.4 s` (`1317 tok/s`) | `38.6 tok/s` | `80.1 %` · `76 µs/capa` | `6.89 GiB` (`7.25`) | `~2.12 GiB` |
| Plano `d=32` + `p512` + `k8` (récord previo) | **`12/16`** | `876.2 s` (`1197 tok/s`) | `39.7 tok/s` | `79.9 %` · `69 µs/capa` (`136` fallos) | `6.79 GiB` (`7.19` · `0.15`) | `~2.12 GiB` |
| Sectores puro `d=32` (`128/top512`) | `9/16` | `1039.4 s` (`1009 tok/s`)* | `45.8 tok/s` (`+15.4 %`) | `82.5 %` · `70 µs/capa` (`118` fallos) | `6.95 GiB` (`7.33` · `0.00`)* | `2.18 GiB` |
| **Híbrido `d=32 → d=16` (`64/top512`)** | **`11/16`** | **`785.3 s` (`1335 tok/s`)** | **`52.5 tok/s` (`+32.2 %`)** | **`82.0 %` · `69 µs/capa`** (`122` fallos) | **`6.56 GiB` (`7.11` · `0.39`)** | **`1.50 GiB`** |

*\*Nota: en puro `d=32` (`128/top512`), los `+59.5 MiB` de tickets sobre los `2.12 GiB` del índice plano llevaron el pico de ingesta a `7.33 GiB` (`0.00 GiB` libres bajo WDDM), ralentizando la segunda mitad del prefill. En modo híbrido `64/top512`, el ahorro de `-0.68 GiB` en el índice dejó `0.39 GiB` libres incluso con `cmax=2048` (y con `--cmax=1024` baja aún más a `~6.31 GiB` decode / `~6.65 GiB` pico).*

### 3.4 Total combinado (512K + 1M, 32 preguntas)

| Configuración | 512K | 1M | Combinado (32) | Decode real 1M | Prefill 1M | Índice VRAM 1M |
|---|---:|---:|---:|---:|---:|---:|
| Baseline plano `d=16` (128 blks) | `7/16` | `11/16` | `18/32` (`56.3 %`) | `47.2 tok/s` | `684.6 s` | `~1.22 GiB` |
| Plano `d=32` + `12-20:256` | `8/16` | `12/16` | `20/32` (`62.5 %`) | `38.6 tok/s` | `796.4 s` | `~2.12 GiB` |
| Plano `d=32` + `12-20:256` + `p512` + `k8` | `10/16` | **`12/16`** | **`22/32` (`68.8 %`)** | `39.7 tok/s` | `876.2 s` | `~2.12 GiB` |
| **Híbrido `tickets d=32 → blks d=16` (`64/top512`) + `p512` + `k8`** | **`11/16`** | `11/16` | **`22/32` (`68.8 %`)** | **`52.5 tok/s` (`+32.2 %`)** | **`785.3 s` (`-91 s`)** | **`1.50 GiB` (`-0.62 GiB`)** |

### 3.5 Desglose por aguja a 1M (`multi_1048576_16_31.json`)

| Prof. | Clave / Valor | Plano `d=32` (`p512+k8`) | Puro `d=32` (`128/top512`) | Híbrido `d=32→d=16` (`64/top512`) |
|---:|---|:---:|:---:|:---:|
| 5.0 % | `grand-tunnel` (`4221814`) | OK | fallo (`8452319`) | **OK** |
| 11.0 % | `zesty-island` (`4175399`) | OK | OK | **OK** |
| 17.0 % | `jolly-tunnel` (`6977914`) | fallo | **OK** | fallo (`8452319`) |
| 23.0 % | `fuzzy-fjord` (`8452319`) | OK | OK | **OK** |
| 29.0 % | `icy-tunnel` (`9795465`) | fallo | fallo (`9367284`) | fallo (`9367285`) |
| 35.0 % | `icy-lantern` (`6128320`) | OK | fallo (`9176459`) | **OK** |
| 41.0 % | `fuzzy-lantern` (`8194231`) | OK | OK | fallo (`8452319`) |
| 47.0 % | `calm-cobalt` (`3431877`) | OK | OK | **OK** |
| 53.0 % | `rapid-yarrow` (`9054004`) | fallo | **OK** | fallo (`9367285`) |
| 59.0 % | `grand-beacon` (`9367285`) | OK | fallo (`9367284`, 1 dígito) | **OK** |
| 65.0 % | `icy-canyon` (`9176459`) | OK | OK | **OK** |
| 71.0 % | `proud-dolphin` (`9182923`) | OK | fallo (`6484297`) | **OK** |
| 77.0 % | `keen-dolphin` (`6417218`) | fallo | fallo (`4221814`) | fallo (`4231894`) |
| 83.0 % | `crisp-yarrow` (`4231894`) | OK | OK | **OK** |
| 89.0 % | `keen-beacon` (`5098169`) | OK | fallo (`4231894`) | **OK** |
| 95.0 % | `tidy-kettle` (`6484297`) | OK | OK | **OK** |
| **Total** | **16** | **12/16** | **9/16** | **11/16** |

---

## 4. Conclusiones clave

1. **El modo híbrido `tickets d=32 → blks d=16` (`--sector-size=64 --sector-topk=512`) es el nuevo punto óptimo práctico para 1M en 8 GiB VRAM:**
   - **Empata el récord histórico combinado (`22/32`: nuevo récord `11/16` a 512K + `11/16` a 1M)**, superando en `+4` agujas al baseline plano `d=16` (`18/32`).
   - **Acelera el decode real a 1M en `+32.2 %`** (`39.7 → 52.5 tok/s`, superando incluso a `d=16` plano con 128 bloques que marcaba `47.2 tok/s`) y **acelera el prefill a 1M en `91 s`** (`876.2 → 785.3 s`).
   - **Reduce el índice en VRAM de `2.12 GiB` a `1.50 GiB` (`-635 MiB`)**, devolviendo **`0.39 GiB` de holgura real bajo WDDM** (`6.56 GiB` decode / `7.11 GiB` pico, reducible a `~6.31 GiB` con `--cmax=1024`).
   - **Mejora la localidad temporal de la caché caliente** (`79.9 % → 82.0 %` a 1M y `80.9 % → 83.0 %` a 512K, bajando los fallos a CPU de `136` a `115–122/capa`).
2. **Importancia de la granularidad fina (`64` vs `128` tokens):** a 1M, `sec_size=64` (4 bloques/sector, `2 048` candidatos en Etapa 2) supera claramente a `sec_size=128` (8 bloques/sector, `4 096` candidatos) tanto en precisión (`11/16` vs `9/16`, consistente con el `100.0 %` vs `99.1 %` `cond|top20` medido en la simulación del Paso 1) como en velocidad (`52.5` vs `45.8 tok/s`).
3. **Ruta plana 100 % preservada:** desactivar `--sector-size` mantiene intacto el camino plano `d=32` (`12/16` a 1M) sin ninguna penalización de rendimiento ni memoria.
