# B6 · Coste del índice por token (RTX 3070)

Diseño medido: puntuación por token `escala_t · (z · c_t)` con c_t ∈ int8^16 (u otras variantes), máximo por
bloque de 16 tokens y top-K exacto de bloques (radix select). BH = flujos × 3 capas de memoria × 2 cabezas KV.
Validado contra CPU: error de puntuación ~2e-7 y conjunto top-K idéntico en las tres variantes.
Tabla completa en `b6.csv` (presupuestos del 2 % y del 5 %: el coste apenas cambia con K).

## µs por flujo y paso (las 3 capas de memoria), presupuesto 5 %

| contexto | i8 d16, 1 flujo | i8 d16, 8 flujos | i8 d16, 16 flujos | f16 d16, 8 flujos | i8 d8, 8 flujos |
|---|---|---|---|---|---|
| 16K  | 35  | 9,7 | 8,0 | 12,8 | 8,0 |
| 64K  | 49  | 25  | 23  | 39   | 17  |
| 128K | 80  | 46  | 43  | 73   | 32  |
| 256K | 132 | 88  | 85  | 143  | 59  |
| 1M   | 489 | 356 | 340 | 595  | 238 |

- La puntuación lee el índice a 330–355 GB/s (≈ 75–80 % del pico de 448 GB/s): limitada por memoria.
- La selección top-K cuesta 25–55 µs hasta 256K y 160–340 µs a 1M (un CTA por consulta, 4 pasadas): optimizable.
- int8 es ~1,6× más rápido que fp16 y no pierde calidad (Fase 1). d=8 solo ahorra ~30 % y no sabe copiar.

## Lectura

El índice por token es **O(N)**, como la atención densa, pero lee mucho menos: con Qwen2.5-0.5B (2 cabezas KV × 64 dims)
son 108 B/token (6 volúmenes × 18 B) frente a 1.536 B/token del KV fp16 de las 3 capas de memoria (~7 %).

Estimación para las 3 capas de memoria a 128K con 1 flujo: densa ≈ 201 MB a ~400 GB/s ≈ 500 µs; índice (80 µs)
+ atención sobre el 5 % (~10 MB, ~35 µs) ≈ 115 µs → **~4×**. Con 8 flujos, ~70 µs → **~7×**. En modelos con más
cabezas KV o head_dim = 128 la relación mejora (el índice cuesta lo mismo por volumen; el KV crece).

A 1M tokens el índice ocupa 108 MB por flujo en VRAM (el KV de las capas de memoria, 1,5 GB).

**Mejora natural:** prefiltro jerárquico. Una cota barata por bloque de 64 (el índice del Día 2, 1/64 de lectura) elige
el ~20–25 % de los bloques y el índice por token solo puntúa ahí. Reduciría la lectura del índice unas 4×, a condición
de que el prefiltro no pierda el bloque de origen en la copia (hay que medirlo en calidad).

## Prefiltro jerárquico (calidad, `py/phase1.py eval --pre`) — descartado

Cota min/max de los códigos del propio índice por bloque de Sp tokens → solo pasa la fracción indicada de bloques →
puntuación por token dentro de ellos. 16K y 64K, 2 secuencias por longitud, presupuesto final del 5 %.

| prefiltro | recall de la selección sin prefiltro | Δ NLL copia 16K | Δ NLL copia 64K | lectura del índice |
|---|---|---|---|---|
| Sp=64, 25 % | 53 % | +0,38…+0,58 | +0,85 | ~4× menos |
| Sp=32, 25 % | 65 % | +0,24…+0,27 | +0,53 | ~3,4× menos |
| Sp=16, 25 % | 79 % | +0,03…+0,06 | +0,12 | ~2,8× menos |
| Sp=16, 10 % | 50 % | +0,26…+0,34 | +0,54 | ~6× menos |

Las cotas min/max vuelven a ser demasiado holgadas para la copia. El único con pérdida pequeña (Sp=16, 25 %) ahorra
~2,8× en lectura pero añade una segunda selección top-K (25–40 µs): estimado ≈ 73 µs frente a 80 µs a 128K con 1 flujo.

## Códigos int4 (alternativa adoptada)

Calidad (`--i4`, 16K/64K): con el 5 %, int4 queda a ≤ 0,01 nats de int8 en copia y texto, con NIAH idéntico
(al 2 %: +0,002…+0,018 en copia). Coste (B6, kernel `tok_scores_i4_d16`, validado contra CPU):

| contexto | i8 d16, 1 flujo | i4 d16, 1 flujo | i8 d16, 8 flujos | i4 d16, 8 flujos |
|---|---|---|---|---|
| 128K | 82 µs | 67 µs | 47 µs | 36 µs |
| 1M   | 492 µs | 451 µs | 379 µs | 287 µs |

int4 lee 10 B/token frente a 18 pero solo es ~1,2–1,4× más rápido: el desempaquetado de nibbles vuelve el kernel
limitado por cómputo (250 GB/s frente a 330). Queda margen con un desempaquetado vectorizado.

## Optimización v2 (Fase 2): dp4a + selector adaptativo

Puntuación int4 con `__dp4a` (consulta cuantizada a int8 en el kernel, cargas uint4): 348 GB/s, ya limitada por
memoria; 1,35× más rápida que int4 v1 y 1,8× que int8. Selectores (todos validados contra CPU):
un CTA por consulta (v1) gana hasta 512K; el multi-CTA solo gana a 1M con ≤ 24 consultas (77 frente a 129 µs con
1 flujo); el v2 con agregación por warp no mejora en ningún caso.

| contexto | int8 v1, 1 / 8 flujos | **int4 v2 + selector adaptativo, 1 / 8 flujos** |
|---|---|---|
| 128K | 82 / 47 µs | **53 / 27 µs** |
| 256K | 131 / 88 µs | **90 / 52 µs** |
| 1M   | 492 / 379 µs | **259 / 223 µs** |
