# Arena rotado (estilo TurboQuant) y caché caliente int8: medidas a 20K

Qwen2.5-7B-Instruct-1M (int4) y Qwen2.5-0.5B. Datos en bruto: `turboquant_20k.txt`. Sonda de cuantización:
`py/tq_probe.py`.

## Qué se pidió y qué se midió antes de implementarlo del todo

**Petición:** rotación Walsh-Hadamard con signos ±1 por unidad, K y V rotados a 3 bits por coordenada con escala
fp16, unos 104–112 B por token y unidad, y atención en la CPU en el espacio rotado.

**Primera implementación (K y V a 3 bits):**
- **Tamaño:** 100 B por token y unidad.
- **Coherencia del formato:** el codificador de la GPU y el decodificador de la CPU coinciden
  (`examples/tq_gpu_check.rs`, error de reconstrucción 0,185, el esperado de Lloyd-Max a 3 bits).
- **Calidad: rota el modelo.** KL frente a todo en VRAM de 3,5 a 7 nats, salida basura.

**Sonda con claves y consultas reales del 7B** (capas 14–20). Mide la KL de la distribución de atención por capa
cuantizando solo K, y el error de la salida cuantizando solo V:

| K | KL por capa | V | error relativo de la salida |
|---|---|---|---|
| int8 sin rotar (tesela v2) | 0,0011 | int4 sin rotar (tesela v2) | 0,106 |
| **int8 rotado** | **0,0002** | **3 bits rotado (Lloyd-Max)** | **0,103** |
| int7 rotado | 0,0008 | int4 rotado | 0,052 |
| int6 rotado | 0,0034 | 4 bits rotado (Lloyd-Max) | 0,050 |
| int5 rotado | 0,015 | | |
| 4 bits rotado (Lloyd-Max) | 0,060 | | |
| 3 bits rotado (Lloyd-Max) | 0,22 | | |

**Conclusión:** en Qwen, K no tolera 3–4 bits. Sus claves tienen un componente medio grande (el sesgo de
`k_proj`) y logits altos; 0,06–0,22 nats por capa, acumulados en 28 capas, dan los varios nats observados. La
rotación sí es útil: con el mismo int8, K tiene 5× menos error. V a 3 bits rotado iguala al int4 sin rotar.

## Lo implementado: tesela v3

- **Rotación:** y = H·diag(s)·x por unidad (capa × cabeza KV). H es Walsh-Hadamard normalizada y los signos salen
  de un hash determinista de (unidad, dimensión), el mismo en la GPU (`tq_sign`) y en la CPU.
- **Formato:** K rotada en int8 (absmax/127) y V rotada en códigos de 3 bits de Lloyd-Max para N(0,1) con escala
  = RMS. **180 B por token y unidad** (antes 196), unos 19,7 GB a 1M (antes 21,4).
- **Dónde se rota:**
  - GPU, `arena_put`: FWHT en shared antes de cuantizar.
  - Promoción: K se copia tal cual y V se recuantiza a int8, sin des-rotar (la caché caliente está en el espacio
    rotado).
  - Prefill: des-rota cada fila al cargarla (6 etapas en registros y 1 con `shfl_xor`).
  - CPU: rota q una vez por pedido, puntúa y acumula V en el espacio rotado y des-rota una vez cada salida.
- **El índice int4 no cambia,** porque usa K antes del RoPE.

## Caché caliente en int8, en el espacio rotado

El arena vive en RAM: comprimirlo no libera VRAM. Para que quepa una caché caliente mayor, sus ranuras pasan de
bf16 a int8 por fila, en el espacio rotado:

- en el decode, q se rota una vez por cabeza con una FWHT entre lanes de 7 etapas;
- las filas calientes se acumulan en un acumulador de V rotado aparte, que se des-rota una vez por warp.

El mismo número de tokens ocupa la mitad de VRAM.

## Calidad a 20K (KL frente a todo en VRAM con la misma política)

| configuración | tesela v2 | v3, caché bf16 | v3, caché int8 sin rotar | **v3, caché int8 rotada** |
|---|---|---|---|---|
| 7B, 5 % | 0,018 | 0,0027 | 0,0051 | **0,0035** |
| 7B, 128 bloques | 0,028 | 0,0045 | 0,056 | **0,0060** |
| 0,5B, prefill denso | 0,008 | 0,012 | 0,007 | 0,014 |
| 0,5B, prefill disperso | 0,053 | 0,039 | — | — |

- **7B:** la versión final pierde **5× menos** que la tesela v2, con ΔNLL ≈ 0 y la aguja recuperada en todos los
  casos.
- **0,5B (D = 64):** queda igual o algo peor; con D = 64 la rotación reparte menos.

## Caché caliente a 1M (reserva de búferes para 1M, ejecutando el prompt de 64K)

| caché caliente por unidad | ingesta | decode | aguja |
|---|---|---|---|
| 8K tokens (int8 rotada) | 1,72K tok/s | 58 tok/s | ✅ |
| 12K tokens | 1,26K tok/s | 62 tok/s | ✅, pero la ingesta cae un 27 %: WDDM empieza a paginar |

- **Recomendación:** 8K, el doble que en la tanda de 1M anterior, con la misma VRAM.
- **Aviso sobre el contador:** el «VRAM GiB» del CLI satura en 6,95 GiB (lo que deja libre el driver), así que no
  distingue entre 8K y 12K. El indicador fiable es el ritmo de ingesta.

## Multi-aguja

- **`py/long_multi.py`:** genera haystacks con K agujas al 5–95 % de profundidad.
- **`raycull multineedle`:** ingiere una vez y, por aguja, fuerza la pregunta, genera y rebobina. Restaura el
  arrastre k_{t−1} del índice; el resto de posiciones se reescriben.
- **Prueba a 64K con 6 agujas:** 6/6 recuperadas, ingesta de 37 s y ~1 s por pregunta.
- **Preparado para la batería larga:** `scripts/bateria_multiaguja.ps1`, con 16 agujas a 512K y 1M (prompts ya
  generados en `py/data/long/multi_*_16_31.json`).
