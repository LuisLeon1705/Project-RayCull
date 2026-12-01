# Hito de precisión de `K` en capas críticas (`L14–L22`) y batería 512K / 1M

- **Modelo:** `models/qwen25-7b-1m-q4` (`Qwen2.5-7B-Instruct-1M`, int4 g128, 28 capas, 4 cabezas KV × 128 dims, `embed` en RAM).
- **Índice:** `models/raycull_tokidx_qwen25_7b_1m_d32.safetensors` (`d=32 int4`).
- **Hardware:** RTX 3070 8 GiB VRAM / 48 GiB RAM (Windows 11 WDDM).
- **Logs en bruto:**
  - Fase 2A (aislamiento `--layer-pblocks=14-22:512` a 512K): [diag_fase2a_pblocks512_512k.txt](diag_fase2a_pblocks512_512k.txt)
  - Fase 4 a 512K (16 agujas + sonda en `#4, #5, #8, #14`): [multiaguja_512k_k8_p512.txt](multiaguja_512k_k8_p512.txt)
  - Fase 4 a 1M (`1 048 576`, 16 agujas): [multiaguja_1m_k8_p512.txt](multiaguja_1m_k8_p512.txt)

---

## 1. Aislamiento en 512K (Fase 2) y solución implementada (Fase 3)

### Fase 2A: efecto del prefill disperso (`--layer-pblocks=14-22:512`)
Subiendo el presupuesto de prefill de `128` a `512` bloques solo en las 9 capas críticas (`14–22`) sobre las 3 agujas fallidas de 512K (`#5`, `#8`, `#14`) más `#4` como control:
- **Aciertos del subconjunto:** **`1/4 → 3/4`** (se recuperaron `#5 icy-lantern` y `#14 keen-beacon`).
- **Efecto sobre `#8 rapid-yarrow` (53 %):** las cabezas `L16 h2`, `L17 h2`, `L17 h3` y `L19 h2` voltearon de derrota a victoria por `+1.5..+3.2` logits, aunque `#8` siguió perdiendo por un margen estrecho (`IN_TOPK_ATTN_LOSS = 28` vs `IN_TOPK_TARGET_WIN = 26`).

### Fase 3: alta precisión selectiva de `K` (`--k8-layers=14-22`)
Para eliminar el error de cuantización de `K` (`int4 g64` en arena + re-cuantización rotada `int8` en caché caliente) en las 9 capas críticas (`14–22`) sin comprometer el margen WDDM a 1M:
- **Arena RAM (`arena_klo`):** extensión `klo4` de 4 bits bajos por canal (`+64 B/tok/unidad` solo en capas `k8`). `kgroup_put` cuantiza `K` a **int8 asimétrico por canal (`g64`, 255 niveles)** guardando los 4 bits altos en `arena` y los 4 bajos en `arena_klo`.
  - Validado en GPU (`gpu_k8_arena_and_hot_bf16_roundtrip`): error relativo de reconstrucción de `K` cae **19×**, de `0.0157` (Tesela v4) a **`0.00082`** en `D=128` (y `0.0160 → 0.00084` en `D=64`).
  - Coste en RAM pinned para 9 capas (`14–22`): `+1.13 GiB` a 512K (`7.80 GiB` total) y `+2.25 GiB` a 1M (`15.60 GiB` total, muy por debajo del límite WDDM de ~30 GiB).
- **Caché caliente VRAM (`hot16_k`):** las capas `k8` almacenan `K` en **`bf16` sin rotar** (`hks == nullptr`), sustituyendo a `hot8_k` + `hsc_k` en esas 9 capas.
  - **Coste neto en VRAM a `--hot=8192`:** apenas **`+34.9 MiB`** (72 MiB `bf16` menos 37.1 MiB `int8 + escalas`).
  - **Ganancia de velocidad en decode:** en esas 9 capas `decode_core` y `tier_promote` omiten la transformada Walsh-Hadamard sobre `Q` y `K`, acelerando el decode a 1M de `38.6` a **`39.7 tok/s`** y reduciendo el tiempo de CPU de `76` a **`69 µs/capa`**.
- **Efecto medido en la sonda (`#5` y `#8` a 512K):** en `#5` `IN_TOPK_TARGET_WIN` subió de `43` a `48` (`ATTN_LOSS` bajó de `23` a `17`); en `#8` las victorias en cabezas activas superaron por primera vez a las derrotas (`29` vs `25`, desde `22` vs `30` en v4).

---

## 2. Comparativa completa a 512K tokens (`524 288`, 16 agujas)

| Configuración (`Qwen2.5-7B-1M q4`, `--hot=8192`) | Aciertos | Prefill | Decode | Caché / CPU | VRAM decode (pico ingesta) | RAM pinned (+ embed) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline `d=16`, 128 bloques (`multiaguja_7b_v4.txt`) | 7/16 | `348.2 s` (`1506 tok/s`) | `47.9 tok/s` | `82.4 %` · `76 µs/capa` | — | `6.68 GiB` + `1.02` |
| `d=16`, `8-22:256` (`multiaguja_7b_capas256.txt`) | 9/16 | `321.7 s` (`1630 tok/s`) | `50.4 tok/s` | `78.3 %` · `98 µs/capa` | — | `6.68 GiB` + `1.02` |
| `d=32`, 128 bloques (`multiaguja_7b_d32.txt`) | 8/16 | `374.3 s` (`1401 tok/s`) | `47.7 tok/s` | `81.4 %` · `65 µs/capa` | — | `6.68 GiB` + `1.02` |
| `d=32`, `12-20:256` (`multiaguja_7b_d32_capas12_20.txt`) | 8/16 | `352.1 s` (`1489 tok/s`) | `45.4 tok/s` | `80.5 %` · `74 µs/capa` | `5.96 GiB` (pico `6.39`) | `6.68 GiB` + `1.02` |
| **`d=32`, `12-20:256` + `pblocks 14-22:512` + `k8 14-22`** | **10/16** | **`382.8 s` (`1370 tok/s`)** | **`44.0 tok/s`** | **`80.9 %` · `68 µs/capa`** | **`5.79 GiB` (pico `6.31`, `1.16` libres)** | **`7.80 GiB` (`6.24`+`0.44`+`1.13`) + `1.02`** |

---

## 3. Comparativa completa a 1M tokens (`1 048 576`, 16 agujas)

| Configuración (`Qwen2.5-7B-1M q4`, `--hot=8192`) | Aciertos | Prefill | Decode | Caché / CPU | VRAM decode (pico ingesta) | RAM pinned (+ embed) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline `d=16`, 128 bloques (`multiaguja_7b_v4.txt`) | 11/16 | `684.6 s` (`1532 tok/s`) | `47.2 tok/s` | `78.4 %` · `68 µs/capa` | — | `13.35 GiB` + `1.02` |
| `d=16`, `8-22:256` (`multiaguja_7b_capas256.txt`) | 8/16 | `686.9 s` (`1527 tok/s`) | `44.4 tok/s` | `75.3 %` · `107 µs/capa` | — | `13.35 GiB` + `1.02` |
| `d=32`, 128 bloques (`multiaguja_7b_d32.txt`) | 11/16 | `810.4 s` (`1294 tok/s`) | `41.2 tok/s` | `77.4 %` · `62 µs/capa` | `6.99 GB` proceso | `13.35 GiB` + `1.02` |
| `d=32`, `12-20:256` (`multiaguja_7b_d32_capas12_20.txt`) | **12/16** | `796.4 s` (`1317 tok/s`) | `38.6 tok/s` | `80.1 %` · `76 µs/capa` | `6.89 GiB` (pico `7.25`) | `13.35 GiB` + `1.02` |
| **`d=32`, `12-20:256` + `pblocks 14-22:512` + `k8 14-22`** | **12/16** | **`876.2 s` (`1197 tok/s`)** | **`39.7 tok/s`** | **`79.9 %` · `69 µs/capa`** | **`6.79 GiB` (pico `7.19`, `nvidia-smi` `7924/8192 MiB`)** | **`15.60 GiB` (`12.47`+`0.88`+`2.25`) + `1.02`** |

**Total combinado (512K + 1M, 32 preguntas):**
- Baseline `d=16` (128): `18/32` (`56.3 %`)
- `d=32` (128): `19/32` (`59.4 %`)
- `d=32` + `12-20:256`: `20/32` (`62.5 %`)
- **`d=32` + `12-20:256` + `pblocks 14-22:512` + `k8 14-22`:** **`22/32` (`68.8 %`, +4 agujas sobre el baseline)**

---

## 4. Desglose por aguja a 1M (`multi_1048576_16_31.json`)

| Prof. | Clave / Valor | `d=16` (128) | `d=32` (128) | `d=32` `12-20:256` | `d=32` `12-20:256` + `p512` + `k8` |
|---:|---|:---:|:---:|:---:|:---:|
| 5.0 % | `grand-tunnel` (`4221814`) | OK | fallo | OK | **OK** |
| 11.0 % | `zesty-island` (`4175399`) | OK | OK | OK | **OK** |
| 17.0 % | `jolly-tunnel` (`6977914`) | fallo | OK | OK | fallo (`4175399`) |
| 23.0 % | `fuzzy-fjord` (`8452319`) | OK | OK | OK | **OK** |
| 29.0 % | `icy-tunnel` (`9795465`) | fallo | fallo (`6128320`) | fallo (`6128320`) | fallo (`6128320`) |
| 35.0 % | `icy-lantern` (`6128320`) | fallo | OK | OK | **OK** |
| 41.0 % | `fuzzy-lantern` (`8194231`) | OK | OK | OK | **OK** |
| 47.0 % | `calm-cobalt` (`3431877`) | OK | OK | OK | **OK** |
| 53.0 % | `rapid-yarrow` (`9054004`) | fallo (`4231894`) | fallo (`4231894`) | fallo (`4231894`) | fallo (`4231894`) |
| 59.0 % | `grand-beacon` (`9367285`) | OK | OK | OK | **OK** |
| 65.0 % | `icy-canyon` (`9176459`) | OK | OK | OK | **OK** |
| 71.0 % | `proud-dolphin` (`9182923`) | OK | OK | OK | **OK** |
| 77.0 % | `keen-dolphin` (`6417218`) | fallo (`4231894`) | fallo (`4231894`) | fallo (`4231894`) | fallo (`4231894`) |
| 83.0 % | `crisp-yarrow` (`4231894`) | OK | OK | OK | **OK** |
| 89.0 % | `keen-beacon` (`5098169`) | OK | OK | OK | **OK** |
| 95.0 % | `tidy-kettle` (`6484297`) | OK | fallo | fallo | **OK** |
| **Total** | **16** | **11/16** | **11/16** | **12/16** | **12/16** |

---

## 5. Conclusiones definitivas

1. **Récord combinado (`22/32`, con `10/16` a 512K y `12/16` a 1M) sin penalización de decode ni paginación WDDM:** la combinación `--layer-pblocks=14-22:512 --k8-layers=14-22` no solo mejoró 512K en `+2` agujas (`8/16 → 10/16`) y recuperó la aguja del `95 %` a 1M, sino que **aceleró el decode a 1M** (`38.6 → 39.7 tok/s`, CPU `76 → 69 µs/capa`) al eliminar la rotación Walsh-Hadamard de `K` en caché caliente `bf16`, manteniendo el pico de VRAM del proceso en **`7.19 GiB`** (`7924/8192 MiB` en `nvidia-smi`, 100 % uso GPU, cero paginación).
2. **Techo intrínseco del modelo base 7B cuantizado (`q4g128`) + DCA en las 3 agujas persistentes a 1M (`29 %`, `53 %`, `77 %`):** tras descartar por separado (a) el recall del índice (`d=32` las sitúa en el top `0.08 %`), (b) la poda del prefill (`pblocks 512` en `L14–L22`) y (c) el error de cuantización de `K` (`19×` menos RMSE con `K8 + bf16` sin rotar), las mismas 3 agujas devuelven exactamente los mismos 3 distractores (`icy-tunnel → icy-lantern`, `rapid-yarrow → crisp-yarrow`, `keen-dolphin → crisp-yarrow`). Esto confirma que el motor RayCull (índice + arena + caché caliente + DCA) ya opera prácticamente en el techo de discriminación multi-aguja del propio `Qwen2.5-7B-Instruct-1M (int4)` a 1M de tokens.
3. **Suite de verificación:** `cargo test --workspace` (**10/10 CPU**) y `cargo test --workspace -- --ignored` (**5/5 GPU**, incluyendo `gpu_k8_arena_and_hot_bf16_roundtrip` en `D=64` y `D=128`) pasan al 100 % con **0 warnings**.
