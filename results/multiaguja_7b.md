# Batería multi-aguja del 7B a 512K y 1M (índice v1, tesela v3)

Qwen2.5-7B-Instruct-1M (int4), dos niveles, prefill disperso, caché caliente int8 rotada de 8K tokens por unidad,
trozos de 1024. 16 agujas «The special magic number for {adj}-{noun} is: NNNNNNN» al 5–95 % de profundidad, las
mismas en todas las longitudes (semilla 31). Datos en bruto: `multiaguja_7b.txt`, `multiaguja_diag_*.txt`.

## Batería (`scripts/bateria_multiaguja.ps1`: 128 bloques por cabeza en prefill y decode)

| longitud | aciertos | ingesta | RAM del arena | preguntas y respuestas |
|---|---|---|---|---|
| 512K | **7/16** | 335 s (1,57K tok/s) | 9,85 GiB | 52 tok/s |
| 1M | **11/16** | 984 s (1,07K tok/s) | 19,69 GiB | 46 tok/s |

**Los fallos nunca son basura:** siempre es el número de **otra aguja** del texto. El modelo encuentra agujas, pero
no siempre la de la clave preguntada; a veces la que responde comparte palabra con la buscada (icy-tunnel →
icy-lantern, keen-dolphin → keen-beacon).

## Diagnóstico: es la selección, no el modelo

**128K (16 agujas, mismas claves):**

| configuración | aciertos | preguntas y respuestas |
|---|---|---|
| prefill disperso, 128 bloques | 14/16 | 64 tok/s |
| prefill denso, 128 bloques en el decode | 15/16 | 65 tok/s |
| prefill disperso, **512 bloques** | **16/16** | 42 tok/s |
| prefill denso, 1024 bloques | 16/16 | 17 tok/s |
| DCA forzada (trozos de 32K), 512 bloques | 15/16 | 37 tok/s |
| DCA forzada, 128 bloques | 14/16 | 60 tok/s |

**512K, solo el presupuesto del decode (prefill en 128):** 128 bloques → 7/16, 256 → 9/16, 512 → 12/16.

**Lectura:**
- Con presupuesto suficiente, el modelo distingue las 16 claves: 16/16 a 128K.
- La DCA apenas influye.
- Lo que crece con la longitud es el número de bloques distractores. Con el mismo presupuesto, el índice acierta
  menos la aguja correcta entre 16 casi idénticas. A igual *fracción* del contexto se comporta parecido: 512 bloques
  a 512K dan 12/16; 128 a 128K, 14/16.
- 1M (11/16) sale mejor que 512K (7/16) con las mismas agujas: con 16 preguntas el resultado tiene mucho ruido.

**Coste de subir el presupuesto:** cuanto más grande, más fallos de la caché caliente y más atención en la CPU
(315 µs por capa con 512 bloques a 512K, frente a 44 con 128). Esa atención está limitada por la lectura del
arena, así que un arena más compacto la abarata directamente.
