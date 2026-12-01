# Diagnóstico quirúrgico de las agujas fallidas con `d=32`: ¿selección del índice o resolución de atención?

- **Herramienta añadida (sin impacto en el hot-path / CUDA Graph):** [probe.rs](file:///e:/Project-RayCull/crates/raycull-engine/src/model/probe.rs) (`Qwen2::step_probe`) + bandera `--probe=[only:]<índices|fail|all>` en `raycull multineedle` ([raycull.rs](file:///e:/Project-RayCull/crates/raycull-engine/src/bin/raycull.rs)).
- **Qué mide:** en el paso exacto de decisión del primer dígito (al alimentar el token espacio `' '` tras `"is:"`), detiene la capa `Memory` tras `radix_topk_dyn` (antes de `tier_post`) y lee `ix.bs`, `ix.sel` y `q_rot` para evaluar, por cada `(capa, cabeza KV)`:
  1. Si el rango de bloques de la aguja (`[pos-5 .. pos+7]`) entró en el **Top-K de `tokidx` (`d=32`)** y su **ranking 1-based** sobre todos los `nb` bloques lejanos.
  2. La puntuación exacta `q_j · k_t / √D` con las claves reales de la **Tesela v4** en RAM y la variante de consulta de **Dual Chunk Attention** de su región, comparada **en la misma cabeza Q `j`** frente al bloque del distractor ganador y al máximo del Top-K.
- **Logs en bruto:**
  - 128K + DCA (`32768/4096`) con fracción 1M (`K=16, 12-20:32`): [diag_agujas_d32_probe.txt](diag_agujas_d32_probe.txt)
  - 512K + DCA nativa (`253952/32768`) con `K=128, 12-20:256`: [diag_agujas_d32_probe_512k.txt](diag_agujas_d32_probe_512k.txt)

---

## 1. Veredicto principal

**El cuello de botella restante NO es la selección del índice `tokidx (d=32)`, sino la resolución de atención `q · k` entre agujas competidoras en las capas de recuperación `L16–L23`.**

1. **A 128K** (`nb_far = 8125`, DCA `32768/4096`, `K=16` y `12-20:32` — misma fracción `0.2 % / 0.4 %` que a 1M), las 4 agujas que fallaban a 1M (`#4 29 %`, `#8 53 %`, `#12 77 %`, `#15 95 %`) se recuperaron **4/4** con ranking mediano `4–8 / 8125` en capas `12–24`.
2. **A 512K** (`nb_far = 32701`, DCA nativa, `K=128` y `12-20:256`), inspeccionando 2 fallos reales —incluyendo `#8 (53 % rapid-yarrow)`, que falla tanto a 512K como a 1M— junto al control positivo `#4 (29 % icy-tunnel)`:
   - **`tokidx d=32` metió la aguja correcta en el Top-K en el `83–85 %` de las cabezas de las capas `12–24`** (`43/52` en `#5`, `44/52` en `#8`), **incluso más** que en el control positivo `#4` (`42/52`).
   - En las cabezas de recuperación críticas (`L14 h1`, `L16 h0–h3`, `L17 h0–h3`, `L19 h2–h3`, `L21–L23`), la aguja correcta entró **en el 100 % de los casos**, habitualmente entre los puestos **`1` y `26` de `32 701` bloques** (top `0.08 %`).
   - En `#8 (53 % rapid-yarrow → grand-beacon)` solo hubo **2** cabezas `INDEX_MISS_WOULD_WIN` en todo el modelo (`L04 h0` y `L06 h1`, capas tempranas no recuperadoras), frente a **30** cabezas `IN_TOPK_ATTN_LOSS` concentradas en `L16–L25`.

---

## 2. Resumen por aguja a 512K (`nb_far = 32 701`, `K=128`, `12–20:256`)

| Aguja inspeccionada | Resultado | Distractor comparado | `tgt IN` global | `tgt IN` capas `12–24` (rk med / mín) | `INDEX_MISS_WOULD_WIN` | `IN_TOPK_ATTN_LOSS` | `IN_TOPK_TARGET_WIN` |
|---|---|---|---:|---:|---:|---:|---:|
| `#4 icy-tunnel` (29 %) | **OK** (`9795465`) | `#14 keen-beacon` (control) | `73/112` | `42/52` (`46` / `2`) | 1 | 31 | 32 |
| `#5 icy-lantern` (35 %) | **FALLO** (`9795465`) | `#4 icy-tunnel` (comparte `icy-`) | `72/112` | **`43/52`** (`46` / `1`) | 10 *(capas `0–8` y `24`)* | 21 | 43 |
| `#8 rapid-yarrow` (53 %) | **FALLO** (`9367285`) | `#9 grand-beacon` | `74/112` | **`44/52`** (`49` / `2`) | **2** *(solo `L04 h0`, `L06 h1`)* | **30** | 22 |
| `#14 keen-beacon` (89 %) | **FALLO** (`509816`*) | `#7 calm-cobalt` | `76/112` | **`44/52`** (`18` / `1`) | 5 | 24 | 47 |

> \* En la corrida de 4 agujas `#14` acertó los 6 primeros dígitos (`509816` de `5098169`) mientras que en la corrida completa de 16 agujas devolvió `6484297`: un cambio en el estado previo de la caché caliente `hot8` (int8 rotada frente a arena v4) bastó para inclinar la generación en un margen estrecho.

---

## 3. Comparativa cabeza a cabeza en las cabezas de recuperación dominantes (512K)

En las cabezas donde `q · k / √D` alcanza los mayores logits (`+10` a `+40`), **todas las agujas fallidas están dentro del Top-K con puestos excelentes**, pero pierden el pulso de `q · k` entre las capas `16` y `22`:

| Cabeza (`K`) | `#4 icy-tunnel` (**OK**) | `#5 icy-lantern` (**FALLO → `icy-tunnel`**) | `#8 rapid-yarrow` (**FALLO → `grand-beacon`**) |
|---|---|---|---|
| **L14 h1** (`256`) | IN `rk=13` · `+33.57` vs `+31.11` (`+2.46`) | IN `rk=2` · `+35.26` vs `+33.36` (`+1.90`) | IN `rk=26` · `+19.10` vs `+18.06` (`+1.04`) |
| **L16 h0** (`256`) | IN `rk=46` · `+31.50` vs `+30.42` (`+1.08`) | IN `rk=2` · `+18.71` vs `+17.00` (`+1.71`) | IN `rk=5` · `+39.91` vs `+37.26` (`+2.65`) |
| **L16 h2** (`256`) | IN `rk=6` · **`+27.21` vs `+24.48` (`+2.73`)** | IN `rk=1` · `+27.30` vs **`+27.42`** (`-0.12`) | IN `rk=17` · `+26.90` vs **`+27.90`** (`-1.00`) |
| **L17 h0** (`256`) | IN `rk=153` · `+22.86` vs `+24.05` (`-1.19`) | IN `rk=171` · `+24.12` vs `+23.03` (`+1.09`) | IN `rk=146` · `+21.34` vs **`+23.84`** (`-2.50`) |
| **L17 h2** (`256`) | IN `rk=38` · **`+24.24` vs `+19.73` (`+4.51`)** | IN `rk=46` · `+23.38` vs `+22.85` (`+0.53`) | IN `rk=11` · `+21.20` vs **`+21.35`** (`-0.15`) |
| **L19 h2** (`256`) | IN `rk=3` · **`+38.34` vs `+31.58` (`+6.76`)** | IN `rk=1` · `+35.84` vs **`+36.87`** (`-1.03`) | IN `rk=16` · `+33.85` vs **`+34.47`** (`-0.62`) |
| **L22 h0** (`128`) | IN `rk=2` · **`+12.13` vs `+6.71` (`+5.42`)** | IN `rk=2` · `+5.27` vs `+3.92` (`+1.35`) | IN `rk=8` · `+4.78` vs **`+11.09`** (`-6.31`) |
| **L22 h3** (`128`) | IN `rk=2` · **`+10.73` vs `+2.70` (`+8.03`)** | IN `rk=10` · `+7.29` vs **`+9.80`** (`-2.51`) | IN `rk=17` · `+6.76` vs **`+9.73`** (`-2.97`) |

Obsérvese la cascada en `#5` y `#8`: en `L14–L16 h0` el objetivo aún gana por `+1.0..+2.6` logits, pero a partir de `L16 h1–h3` / `L17` / `L19 h2` el distractor (presente en el mismo Top-K) lo adelanta por `0.1–2.5` logits, amplificando el desvío en las cabezas de copia de `L21–L23` (`-2.5` a `-6.3` logits).

---

## 4. Implicaciones para las próximas iteraciones

1. **No invertir más VRAM en ensanchar `tokidx` (`d=64`):** `d=32` (e incluso `d=16`) ya coloca las agujas en el Top-K de prácticamente todas las cabezas recuperadoras (`rk 1..26` sobre `32 701`).
2. **Dónde atacar el techo de `12/16`:**
   - **Precisión de `K` / caché caliente en capas críticas (`L14–L22`):** en `L16 h2`, `L17 h2` y `L19 h2` el margen que decide ganador vs distractor es de apenas `0.1–1.0` logits. Medir el impacto de conservar `K int8` (o cuantización más fina) frente a `K int4 g64` / `hot8` int8 rotada en esas 8–9 capas.
   - **Representación de las claves durante el prefill disperso:** comprobar si `--prefill=dense` (o mayor `ptop-blocks` en `L12–L20`) reduce la confusión entre claves que comparten prefijo/plantilla en `L16–L19` al construir las `K` de cada aguja durante la ingesta.
