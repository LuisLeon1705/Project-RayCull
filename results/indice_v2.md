# Reentrenamiento del índice del 7B con más datos y más largos (v2)

Qwen2.5-7B-Instruct-1M (int4), índice por token int4 d = 16, S = 16. Datos en bruto: `indice_v2_kl20k.txt`,
`indice_v2_b.txt`, `indice_v2_texto.txt`.

## Qué cambió

| | v1 (actual) | v2 |
|---|---|---|
| datos | 80 × 16K (tipos 0–3) | 80 × 16K + 64 × 32K (tipos 0–4, con NIAH de 8 agujas), 48 consultas por secuencia |
| entrenamiento | 20 épocas por bloque de 7 capas | igual, ~22 min por bloque (más ~10 min de carga) |
| fichero | `raycull_tokidx_qwen25_7b_1m_d16.safetensors` | `raycull_tokidx_qwen25_7b_1m_d16_v2.safetensors` (solo local) |

Validación aparte: 8 secuencias de 32K (`big7b_val`, semilla 97) que ninguno de los dos índices vio.

## Recall de masa fuera del motor (8 × 32K, códigos int4 como en el motor)

| capas | recall@2 % v1 | **v2** | oráculo | recall@5 % v1 | **v2** | oráculo |
|---|---|---|---|---|---|---|
| 0–6 | 0,092 | **0,098** | 0,235 | 0,163 | **0,171** | 0,365 |
| 7–13 | 0,131 | **0,138** | 0,315 | 0,223 | **0,233** | 0,469 |
| 14–20 | 0,203 | **0,215** | 0,373 | 0,312 | **0,328** | 0,524 |
| 21–27 | 0,205 | **0,214** | 0,328 | 0,314 | **0,327** | 0,476 |

- v2 mejora entre un 5 % y un 7 % relativo en todos los bloques.
- La cuantización int4 de los códigos apenas cuesta: −0,001 a −0,002.

## En el motor: sin diferencia medible

KL frente al mismo modelo con atención completa (`compare --a=vram:fp32:full --b=vram:sparse`), sobre 256 tokens
reales de continuación tras un prompt de 20K tokens:

| texto | presupuesto | KL v1 | KL v2 |
|---|---|---|---|
| semilla 5 | 5 % | 0,0130 | 0,0131 |
| semilla 5 | 128 bloques | 0,0071 | 0,0072 |
| semilla 6 | 5 % | 0,0267 | 0,0264 |
| semilla 6 | 128 bloques | 0,0127 | 0,0123 |

**Multi-aguja a 64K (6 agujas, dos niveles, 128 bloques):** 6/6 con los dos.

**Aviso sobre la referencia antigua `ref7b_q4_20000.json`:** daba v2 el doble de KL (0,095 frente a 0,056), pero
está mal planteada:
- de sus 24 pasos de continuación, solo 9 tienen sentido (la respuesta y un punto); el resto es `<|im_end|>`
  seguido de `<|im_start|>` repetido;
- la KL por paso (`compare` ya la imprime) es idéntica en los dos índices hasta el paso 16, y toda la diferencia
  cae en esa basura final.

Para medir índices hay que usar las referencias de texto real (`py/text_ref.py` → `results/text7b_*.json`).

## Conclusión

- **Los datos no son el cuello de botella.** Casi el doble de secuencias, el doble de largas, dan +5–7 % de recall
  y nada medible en el modelo.
- **Por qué:** el oráculo al 2 % solo recoge el 23–37 % de la masa (la atención lejana del 7B es difusa), y el
  índice ya alcanza el 40–65 % del oráculo; la KL que queda es pequeña (0,007–0,013 con 128 bloques).
- **Decisión:** v1 sigue siendo el índice por defecto y la release no cambia. v2 se queda en local.
- **Si se quiere más recall:** la palanca sería la capacidad del índice (d = 32, MLP más ancho) o una pérdida
  alineada con la selección real (recall de los top-128 bloques), no más datos.

## Cambios de herramientas

- `bigindex.py`:
  - tipo 4 (NIAH de 8 agujas), `--queries`, `--data` con varias carpetas y `--out` para el modelo;
  - `train_tok(cache_teacher=False)` recalcula la atención del profesor en GPU en vez de guardarla en RAM;
  - la inicialización de las normas ya no retiene 30 copias float de las claves (con 32K pasaba de 43 GB).
- `bigindex_recall.py`: `[n] [modelos] [datos]`, salta bloques sin modelo y acepta `INT4=1`.
- `raycull compare`:
  - configuración `kv:prefill:full` (atención completa como referencia);
  - KL por paso;
  - caché dimensionada a la continuación.
- `py/text_ref.py`: referencias de texto real (N de prompt + G de continuación).
