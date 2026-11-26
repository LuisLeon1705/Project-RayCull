# raycull-engine · hitos E2/E3 (forward en Rust + capas Memory con índice por token)

## Exactitud
- Forward denso en Rust frente al Qwen2 de PyTorch (`py/ref_dump.py`): 24/24 tokens voraces idénticos a 3K y 20K;
  top-5 de logits a ≤ 0,05–0,15 (residual fp32 en Rust frente a bf16 en PyTorch).
- sparse-all conservando el 100 % de los bloques: 24/24 tokens idénticos a la densa, lo que valida la escritura del
  índice, la selección y las listas de tokens por cabeza.
- sparse-all al 5 % (20K): los 12 primeros tokens coinciden, incluida la respuesta NIAH completa.

## Calidad de sparse-all (Python, `results/phase1_summary_all24.md`, 16K / 64K, 5 %)
| Δ frente a densa | retrofit (3 capas) | oráculo 24 capas | sparse-all (índice int4 d=16) |
|---|---|---|---|
| copia | +0,003 / +0,059 | +0,030 / +0,154 | +0,041 / +0,244 |
| texto | −0,002 / +0,013 | +0,014 / +0,033 | +0,010 / +0,039 |
| NIAH 1 y 8 agujas | = densa salvo 1 prompt | = densa | = densa salvo 1 prompt |

## Velocidad de decode real (`raycull bench`, KV sintético, 1 flujo, sin CUDA Graphs)
| ctx | densa | retrofit-mem3 | sparse-all |
|---|---|---|---|
| 16K  | 202 tok/s | 181 | 162 |
| 64K  | 135 | 122 | 162 |
| 128K | 88  | 88  | 147 (1,7×) |
| 256K | 55  | 55  | 128 (2,3×) |

- Sobrecoste de lanzamientos: ~8 µs por kernel bajo WDDM. Un paso denso lanza ~244 kernels y sparse-all ~170 más
  (≈ 2 y 3,4 ms por paso). Es el objetivo de E4 (CUDA Graphs).
- VRAM: el KV completo sigue en VRAM en todos los modos (4,2 GiB a 256K). El ahorro de VRAM del plan (1,5 GiB) llega
  con E5 (KV lejano en caché caliente + arena int8 en RAM).
- Prefill: kernel fp32 sin núcleos tensoriales, ~1.000 tok/s a 20K y cuadrático. Hace falta flash-attention con mma
  (pendiente) para prefills de 128K–256K.
