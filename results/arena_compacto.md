# ¿Cuánto puede encoger el arena? K y V a 3–4 bits, emulado en el modelo entero

**Implementado:** K int4 por canal g64 · V LM3 rotada como tesela v4 del motor (`tesela_v4.md`).

Qwen2.5-7B-Instruct-1M (int4). Herramientas:
- `py/tq_probe2.py`: KL de la atención por capa, con solo K cuantizada.
- `py/tq_emulate.py`: modelo entero en PyTorch. Hace el prefill exacto de 20K tokens, cuantiza en la caché todo
  salvo los últimos 4096 (lo que en el motor vive en el arena) y mide KL y ΔNLL en 256 tokens de continuación de
  texto real, con atención completa para aislar el error de cuantización.

## Por capa: la rotación por token falla en las capas 0 y 27

KL de la atención con solo K cuantizada (4 secuencias de 16K, las 28 capas):

| K | B/token | media | peor capa |
|---|---|---|---|
| int8 rotado (tesela v3) | 130 | 0,0015 | 0,021 (capa 0); 0,015 (capa 27); el resto ≤ 0,0012 |
| int6 rotado | 98 | 0,090 | 1,94 |
| Lloyd-Max 4 bits rotado | 66 | 1,32 | 27,7 |
| int4 por canal, estadísticas cada 16 tokens | 96 | 0,0040 | 0,0060 |
| int4 por canal, cada 64 tokens | 72 | 0,0087 | 0,014 |
| int3 por canal, cada 64 tokens | 56 | 0,040 | 0,062 |
| centrada por grupo + LM4 rotado | 70–82 | 0,013–0,016 | 0,026–0,031 |

- **Rotación por token:** las capas 0 y 27 tienen canales de K enormes. La rotación los reparte por todo el
  vector, y la escala por token se come la resolución del resto.
- **Por canal, estilo KIVI:** asimétrico, con min/max fp16 por canal y grupo de tokens. Aísla esos canales: es
  peor que el int8 rotado en las capas normales, pero no tiene casos patológicos.

## En el modelo entero (20K de prompt + 256 tokens reales, dos textos)

| arena (K · V) | B/token/unidad | GiB a 1M | KL texto 5 | KL texto 6 | ΔNLL |
|---|---|---|---|---|---|
| K exacta · V LM3 rot (solo el coste de V) | — | — | 0,0013 | 0,0013 | ≈ 0 |
| **tesela v3 actual:** K int8 rot · V LM3 rot | 180 | 19,7 | 0,0015 | 0,0013 | +0,009 / +0,000 |
| K int8 rot (por canal en capas 0 y 27) · V LM3 | 180 | 19,7 | 0,0014 | — | +0,005 |
| K int4 por canal g16 · V LM3 | 146 | 16,0 | 0,0017 | — | +0,007 |
| **K int4 por canal g64 · V LM3** | **122** | **13,3** | **0,0021** | **0,0021** | +0,006 / +0,001 |
| **K int3 por canal g64 · V LM3** | **106** | **11,6** | **0,0051** | **0,0047** | +0,015 / −0,006 |
| K LM3 rot · V LM3 rot (3 bits ambos, rotados) | 100 | 10,9 | **6,66** | — | +6,58 (roto) |

**Cómo se lee:**
- **V a 3 bits rotado** cuesta 0,0013 por sí solo: es la mayor parte del error actual.
- **K rotada a 3 bits** rompe el modelo, como ya se vio.
- **Con estadísticas por canal, K admite 3–4 bits:**
  - int4 por canal g64 añade +0,0006 y baja el arena a 13,3 GiB a 1M;
  - int3 por canal g64 añade +0,0035 y lo baja a 11,6 GiB.
- **Para comparar:** la selección de 128 bloques cuesta 0,007–0,013 sobre el mismo texto, así que incluso int3
  queda por debajo del error que ya mete la selección.

## Encaje en el motor

- **K por canal sin rotar:** la puntuación es q·k = Σ_c (q_c·s_c)·código_c + Σ_c q_c·min_c.
  - Por grupo, se calcula q'_c = q_c·s_c y el sesgo q·min una sola vez; por token queda un producto escalar con
    códigos de 3–4 bits.
  - K deja de necesitar la rotación; V sigue rotada.
- **Grupos de 64 tokens = 4 bloques de 16:** las estadísticas se comparten entre 4 teselas consecutivas.
  - Cada tesela lleva sus códigos.
  - Las estadísticas van en una tabla aparte por (unidad, grupo de 64), que el prefill escribe al cerrar cada grupo.
- **Promoción a la caché caliente** (int8 rotada): descuantizar, rotar y requantizar en la GPU.
