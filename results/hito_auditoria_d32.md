# Cierre del hito de auditoría (Fases A–D) y batería multi-aguja 512K / 1M con `d=32`

- **Commit base del motor:** `14d866c` (sincronizado en `origin/main` junto con `6a6d703` y `214e629`).
- **Modelo:** `models/qwen25-7b-1m-q4` (`Qwen2.5-7B-Instruct-1M`, int4 por grupo de 64, 28 capas, 4 cabezas KV × 128 dims, `embed` en RAM).
- **Índice:** `models/raycull_tokidx_qwen25_7b_1m_d32.safetensors` (`d=32 int4`).
- **Hardware:** RTX 3070 8 GiB VRAM / 48 GiB RAM (Windows 11 WDDM).
- **Configuración de la corrida:** `--prefill=sparse --hot=8192 --cmax=1024 --top-blocks=128 --ptop-blocks=128 --layer-blocks=12-20:256 --gen=12`, tesela v4 (`122 B/tok/unidad`), caché caliente int8 rotada (`8K` tokens/unidad), DCA automática (`253 952` / `32 768`, YaRN `×1`).
- **Datos en bruto:** [multiaguja_7b_d32_capas12_20.txt](multiaguja_7b_d32_capas12_20.txt) (frente a [multiaguja_7b_v4.txt](multiaguja_7b_v4.txt), [multiaguja_7b_capas256.txt](multiaguja_7b_capas256.txt) y [multiaguja_7b_d32.txt](multiaguja_7b_d32.txt)).

---

## 1. Comparativa directa a 1M tokens (`1 048 576`)

| Configuración (`Qwen2.5-7B-1M q4`, tesela v4, `--hot=8192`) | Aciertos | Prefill | Decode | Caché caliente / CPU | VRAM decode (pico ingesta) | RAM pinned total (+ embed) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline `d=16`, 128 bloques (`multiaguja_7b_v4.txt`) | **11/16** | `684.6 s` (`1532 tok/s`) | `47.2 tok/s` | `78.4 %` · `68 µs/capa` | — | `13.35 GiB`* (`12.47` arena) |
| `d=16`, `--layer-blocks=8-22:256` (`multiaguja_7b_capas256.txt`) | 8/16 | `686.9 s` (`1527 tok/s`) | `44.4 tok/s` | `75.3 %` · `107 µs/capa` | — | `13.35 GiB`* (`12.47` arena) |
| `d=32`, 128 bloques pre-auditoría (`multiaguja_7b_d32.txt`) | 11/16 | `810.4 s` (`1294 tok/s`) | `41.2 tok/s` | `77.4 %` · `62 µs/capa` | `6.99 GB` proceso | `13.35 GiB`* (`12.47` arena) |
| **`d=32`, `--layer-blocks=12-20:256` post-Fases A–D** | **12/16** | **`796.4 s` (`1317 tok/s`)** | **`38.6 tok/s`** | **`80.1 %` · `76 µs/capa`** | **`6.89 GiB` (pico `7.25 GiB`)** | **`13.35 GiB` (`12.47` arena + `0.88` kst) + `1.02 GiB` embed** |

> \* En los logs previos a la Fase C el CLI imprimía únicamente `arena.bytes` (`12.47 GiB`), omitiendo la tabla `kst` (`0.88 GiB` pinned) y los embeddings en host (`1.02 GiB`). La huella real de RAM pinned de la tesela v4 a 1M es `13.35 GiB` en todos los casos.

- **Margen WDDM verificado a 1M con `--hot=8192`:** no hizo falta bajar a `--hot=4096`. Durante el pico de ingesta `nvidia-smi` midió `7605 MiB / 8192 MiB` globales (`414 MiB` libres, **100 %** de uso GPU, `73 °C`), sin paginación WDDM ni degradación de throughput. Al finalizar el prefill, `release_prefill_bufs()` liberó `~0.36 GiB` (`pf` + `deq`), dejando el decode estable en `6.89 GiB`.

---

## 2. Comparativa directa a 512K tokens (`524 288`)

| Configuración (`Qwen2.5-7B-1M q4`, tesela v4, `--hot=8192`) | Aciertos | Prefill | Decode | Caché caliente / CPU | VRAM decode (pico ingesta) | RAM pinned total (+ embed) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline `d=16`, 128 bloques (`multiaguja_7b_v4.txt`) | 7/16 | `348.2 s` (`1506 tok/s`) | `47.9 tok/s` | `82.4 %` · `76 µs/capa` | — | `6.68 GiB`* (`6.24` arena) |
| `d=16`, `--layer-blocks=8-22:256` (`multiaguja_7b_capas256.txt`) | **9/16** | `321.7 s` (`1630 tok/s`) | `50.4 tok/s` | `78.3 %` · `98 µs/capa` | — | `6.68 GiB`* (`6.24` arena) |
| `d=32`, 128 bloques pre-auditoría (`multiaguja_7b_d32.txt`) | 8/16 | `374.3 s` (`1401 tok/s`) | `47.7 tok/s` | `81.4 %` · `65 µs/capa` | — | `6.68 GiB`* (`6.24` arena) |
| **`d=32`, `--layer-blocks=12-20:256` post-Fases A–D** | **8/16** | **`352.1 s` (`1489 tok/s`)** | **`45.4 tok/s`** | **`80.5 %` · `74 µs/capa`** | **`5.96 GiB` (pico `6.39 GiB`)** | **`6.68 GiB` (`6.24` arena + `0.44` kst) + `1.02 GiB` embed** |

---

## 3. Desglose por aguja a 1M (`multi_1048576_16_31.json`)

| Profundidad | Esperado | `d=16` (128) | `d=32` (128) | `d=32` (`12-20:256`) |
|---:|---:|:---:|:---:|:---:|
| 5.0 % | `4221814` | OK | fallo (`9367285`) | **OK** |
| 11.0 % | `4175399` | OK | OK | **OK** |
| 17.0 % | `6977914` | fallo (`8452319`) | OK | **OK** |
| 23.0 % | `8452319` | OK | OK | **OK** |
| 29.0 % | `9795465` | fallo (`9367285`) | fallo (`6128320`) | fallo (`6128320`) |
| 35.0 % | `6128320` | fallo (`9176459`) | OK | **OK** |
| 41.0 % | `8194231` | OK | OK | **OK** |
| 47.0 % | `3431877` | OK | OK | **OK** |
| 53.0 % | `9054004` | fallo (`4231894`) | fallo (`4231894`) | fallo (`4231894`) |
| 59.0 % | `9367285` | OK | OK | **OK** |
| 65.0 % | `9176459` | OK | OK | **OK** |
| 71.0 % | `9182923` | OK | OK | **OK** |
| 77.0 % | `6417218` | fallo (`4231894`) | fallo (`4231894`) | fallo (`4231894`) |
| 83.0 % | `4231894` | OK | OK | **OK** |
| 89.0 % | `5098169` | OK | OK | **OK** |
| 95.0 % | `6484297` | OK | fallo (`9182923`) | fallo (`9367285`) |
| **Total** | **16** | **11/16** | **11/16** | **12/16** |

---

## 4. Conclusiones del hito

1. **Mejora real a 1M tokens (`12/16`, +1 sobre el baseline `11/16`):** concentrar el presupuesto en las capas centrales (`12–20:256`) con `d=32` recuperó la aguja del 5.0 % sin perder ninguna de las 11 que ya acertaba `d=32` a 128 bloques, y sin disparar la tasa de fallos de caché caliente (`80.1 %` de aciertos en hot cache, mejor que el `77.4 %` previo con 128 uniforme).
2. **Prefill más rápido y menos VRAM tras Fases A–B:** la eliminación de `lm_head`/`argmax`/`sync` en trozos intermedios, la reserva por modo de `PrefillBufs`, el dimensionado correcto de `xn` y la liberación de `pf` + `deq` post-prefill aceleraron la ingesta de `d=32` en **-22.2 s a 512K** (`1401 → 1489 tok/s`, `+6.3 %`) y **-14.0 s a 1M** (`1294 → 1317 tok/s`), manteniendo 1M + `d=32` + `--hot=8192` dentro de los 8 GiB de la RTX 3070 sin paginar bajo WDDM.
3. **Patrón persistente en los 4 fallos a 1M (29 %, 53 %, 77 %, 95 %):** los 3 primeros fallan en **todas** las configuraciones (`d=16` y `d=32`, 128 y 256 bloques) devolviendo siempre el valor entero de otra aguja (cero corrupción de dígitos). El siguiente paso diagnóstico de alto impacto es instrumentar la selección top-K en el primer token de respuesta para confirmar si el bloque de esas 3 agujas se queda fuera del top-K o si entra y el modelo confunde las claves en atención.
