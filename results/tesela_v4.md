# Tesela v4 del arena: K int4 por canal + V 3 bits rotada (122 B por token y unidad)

Qwen2.5-7B-Instruct-1M (int4), dos niveles, prefill disperso, 128 bloques por cabeza, caché caliente int8 rotada de
8K tokens por unidad. Por qué este formato: `arena_compacto.md` (K rotada a 3 bits rompe el modelo; K por canal a
4 bits casi no cuesta). Datos en bruto: `tesela_v4_kl.txt`, `tesela_v3_kl.txt`, `tesela_v4_05b.txt`,
`multiaguja_7b_v4.txt`, `multiaguja_7b_v3_1m_ref.txt`.

## Formato

| | v3 | **v4** |
|---|---|---|
| K | int8 rotada (Walsh-Hadamard), escala por token | **int4 asimétrico por canal**, mín/escala f16 por canal y grupo de 64 tokens (tabla `kst` aparte) |
| V | 3 bits rotada (Lloyd-Max), escala RMS por token | igual |
| B por token y unidad (D = 128) | 180 | **122** |

**Dónde se escribe K.** Las estadísticas necesitan las 64 filas del grupo, así que K ya no se escribe token a
token:
- **prefill:** `kgroup_put` cuantiza los grupos completos de cada trozo;
- **decode:** el mismo kernel, dentro del grafo, cierra el grupo cuando pos+1 es múltiplo de 64, leyendo las filas
  del anillo de VRAM;
- **migración desde la caché completa:** igual que el prefill.

Es seguro porque un bloque solo se lee del arena cuando sale de la ventana local (1024 tokens ≥ 64).

**Lectores:**
- **CPU (AVX2):** q·k = Σ_c (q_c·esc_c)·código_c + q·mín. K ya no se rota; V se sigue acumulando en el espacio
  rotado.
- **Promoción a la caché caliente:** descuantiza K, la rota y la recuantiza a int8.
- **Prefill:** las copias por segmentos y la reunión de bloques llevan las estadísticas a VRAM junto a las teselas.

**Comprobaciones:**
- `cargo test`: 10/10, con la atención AVX2 frente a la referencia escalar con la tesela v4.
- `examples/tq_gpu_check.rs`: el codificador de la GPU y el decodificador de la CPU coinciden. Error de
  reconstrucción: K 1,2 % y V 17 % (3 bits).

## Calidad a 20K (256 tokens de continuación de texto real)

| texto | dos niveles frente a todo en VRAM, v3 | **v4** | frente a atención completa, v3 | **v4** |
|---|---|---|---|---|
| semilla 5 | 0,0006 | 0,0008 | 0,0069 | 0,0074 |
| semilla 6 | 0,0009 | 0,0012 | 0,0126 | 0,0126 |

- La v4 añade +0,0002–0,0003 de KL, lo que predecía la emulación en PyTorch.
- Frente a la atención completa domina la selección de 128 bloques: 0,007–0,013 tanto en VRAM como en dos niveles.
- **0,5B** (D = 64; referencia antigua de 24 pasos, poco fiable): prefill denso 0,013 → 0,022, disperso
  0,041 → 0,037.
- **Multi-aguja a 64K (6 agujas):** 6/6.

## A 1M (16 agujas, misma máquina recién reiniciada, una detrás de otra)

| | v3 | **v4** |
|---|---|---|
| RAM del arena | 19,69 GiB | **12,47 GiB** (−37 %) |
| ingesta | 728 s (1,44K tok/s) | **685 s (1,53K tok/s)** |
| preguntas y respuestas | 43,4 tok/s | **47,2 tok/s** |
| atención en la CPU por capa | 84 µs | 68 µs |
| agujas | 11/16 | 11/16 (las mismas fallan, con casi las mismas respuestas) |

**512K con la v4:** 7/16 (igual que la v3), 6,24 GiB de RAM (antes 9,85), ingesta 348 s.

**Aviso sobre las medidas de velocidad.** Tras horas de trabajo seguidas, la máquina entró en un estado en que la
ingesta de 1M caía de 1,5K a ~0,35K tok/s:
- la GPU estaba al 100 % pero solo a 103 W, señal de que esperaba lecturas;
- la v3 había medido 984 s en ese mismo estado;
- un reinicio lo arregló.

Las comparaciones de velocidad solo valen ejecutadas una detrás de otra en el mismo estado.
