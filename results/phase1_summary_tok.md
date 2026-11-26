# RayCull · Fase 1 — atención podada dentro del modelo
Qwen2.5-0.5B · prefill denso del pajar · pregunta/respuesta (NIAH) o últimos 512 tokens (NLL) con poda.
Capas de memoria: 11, 13, 16 · bloque S=64 · ventana local 1024 + bloque sumidero · YaRN >32K.

### Exactitud NIAH, 1 aguja (%)
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | 100 | 100 | 83 | 67 | 100 % |
| oraculo16_mem@0.02 | 100 | 100 | 83 | 67 | 100 % |
| tok8_mem@0.02 | 100 | 100 | 100 | 67 | 100 % |
| tok16_mem@0.02 | 100 | 100 | 83 | 67 | 100 % |
| tok16i8_mem@0.02 | 100 | 100 | 83 | 67 | 100 % |
| tok8i8_mem@0.02 | 100 | 100 | 100 | 67 | 100 % |
| oraculo16_mem@0.05 | 100 | 100 | 83 | 67 | 100 % |
| tok8_mem@0.05 | 100 | 100 | 100 | 100 | 100 % |
| tok16_mem@0.05 | 100 | 100 | 83 | 67 | 100 % |
| tok16i8_mem@0.05 | 100 | 100 | 83 | 83 | 100 % |
| tok8i8_mem@0.05 | 100 | 100 | 100 | 100 | 100 % |

### Exactitud NIAH, 8 agujas (%)
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | 100 | 83 | 50 | 67 | 100 % |
| oraculo16_mem@0.02 | 100 | 67 | 50 | 67 | 100 % |
| tok8_mem@0.02 | 100 | 67 | 50 | 33 | 100 % |
| tok16_mem@0.02 | 100 | 67 | 50 | 50 | 100 % |
| tok16i8_mem@0.02 | 100 | 67 | 50 | 50 | 100 % |
| tok8i8_mem@0.02 | 100 | 67 | 50 | 33 | 100 % |
| oraculo16_mem@0.05 | 100 | 83 | 50 | 67 | 100 % |
| tok8_mem@0.05 | 100 | 67 | 33 | 67 | 100 % |
| tok16_mem@0.05 | 100 | 67 | 50 | 67 | 100 % |
| tok16i8_mem@0.05 | 100 | 67 | 50 | 67 | 100 % |
| tok8i8_mem@0.05 | 100 | 67 | 33 | 67 | 100 % |

### NLL en el pasaje repetido (nats/token)
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | 0.091 | 0.139 | 1.069 | 0.852 | 100 % |
| oraculo16_mem@0.02 | 0.088 | 0.135 | 1.103 | 0.847 | 100 % |
| tok8_mem@0.02 | 0.698 | 0.926 | 1.273 | 1.283 | 100 % |
| tok16_mem@0.02 | 0.101 | 0.161 | 1.081 | 0.753 | 100 % |
| tok16i8_mem@0.02 | 0.101 | 0.161 | 1.083 | 0.752 | 100 % |
| tok8i8_mem@0.02 | 0.700 | 0.927 | 1.270 | 1.279 | 100 % |
| oraculo16_mem@0.05 | 0.089 | 0.136 | 1.088 | 0.853 | 100 % |
| tok8_mem@0.05 | 0.366 | 0.561 | 1.139 | 1.030 | 100 % |
| tok16_mem@0.05 | 0.094 | 0.142 | 1.103 | 0.761 | 100 % |
| tok16i8_mem@0.05 | 0.094 | 0.142 | 1.103 | 0.760 | 100 % |
| tok8i8_mem@0.05 | 0.364 | 0.562 | 1.145 | 1.029 | 100 % |

### Δ NLL en el pasaje repetido frente a densa
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | +0.000 | +0.000 | +0.000 | +0.000 | 100 % |
| oraculo16_mem@0.02 | -0.003 | -0.004 | +0.035 | -0.006 | 100 % |
| tok8_mem@0.02 | +0.607 | +0.787 | +0.205 | +0.431 | 100 % |
| tok16_mem@0.02 | +0.009 | +0.022 | +0.012 | -0.099 | 100 % |
| tok16i8_mem@0.02 | +0.010 | +0.022 | +0.014 | -0.100 | 100 % |
| tok8i8_mem@0.02 | +0.609 | +0.788 | +0.202 | +0.426 | 100 % |
| oraculo16_mem@0.05 | -0.002 | -0.003 | +0.020 | +0.001 | 100 % |
| tok8_mem@0.05 | +0.275 | +0.422 | +0.070 | +0.177 | 100 % |
| tok16_mem@0.05 | +0.002 | +0.003 | +0.034 | -0.092 | 100 % |
| tok16i8_mem@0.05 | +0.002 | +0.003 | +0.035 | -0.093 | 100 % |
| tok8i8_mem@0.05 | +0.273 | +0.423 | +0.076 | +0.177 | 100 % |

### NLL en texto normal (nats/token)
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | 1.821 | 1.626 | 2.018 | 1.875 | 100 % |
| oraculo16_mem@0.02 | 1.824 | 1.625 | 2.023 | 1.893 | 100 % |
| tok8_mem@0.02 | 1.831 | 1.634 | 2.032 | 1.928 | 100 % |
| tok16_mem@0.02 | 1.823 | 1.627 | 2.032 | 1.915 | 100 % |
| tok16i8_mem@0.02 | 1.824 | 1.627 | 2.031 | 1.914 | 100 % |
| tok8i8_mem@0.02 | 1.830 | 1.635 | 2.032 | 1.928 | 100 % |
| oraculo16_mem@0.05 | 1.822 | 1.622 | 2.018 | 1.883 | 100 % |
| tok8_mem@0.05 | 1.824 | 1.627 | 2.021 | 1.895 | 100 % |
| tok16_mem@0.05 | 1.820 | 1.622 | 2.023 | 1.896 | 100 % |
| tok16i8_mem@0.05 | 1.821 | 1.623 | 2.023 | 1.896 | 100 % |
| tok8i8_mem@0.05 | 1.824 | 1.627 | 2.022 | 1.896 | 100 % |

### Δ NLL en texto normal frente a densa
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | +0.000 | +0.000 | +0.000 | +0.000 | 100 % |
| oraculo16_mem@0.02 | +0.002 | -0.001 | +0.005 | +0.018 | 100 % |
| tok8_mem@0.02 | +0.009 | +0.008 | +0.014 | +0.053 | 100 % |
| tok16_mem@0.02 | +0.002 | +0.001 | +0.015 | +0.040 | 100 % |
| tok16i8_mem@0.02 | +0.002 | +0.002 | +0.013 | +0.039 | 100 % |
| tok8i8_mem@0.02 | +0.009 | +0.009 | +0.014 | +0.053 | 100 % |
| oraculo16_mem@0.05 | +0.000 | -0.003 | +0.000 | +0.008 | 100 % |
| tok8_mem@0.05 | +0.002 | +0.001 | +0.004 | +0.020 | 100 % |
| tok16_mem@0.05 | -0.001 | -0.003 | +0.006 | +0.020 | 100 % |
| tok16i8_mem@0.05 | -0.001 | -0.003 | +0.005 | +0.021 | 100 % |
| tok8i8_mem@0.05 | +0.003 | +0.001 | +0.004 | +0.020 | 100 % |

### Solapamiento entre consultas consecutivas |S_t ∩ S_t-1| / |S_t| (%)
| condición | 16K | 32K | 64K | 128K |
|---|---|---|---|---|
| oraculo16_mem@0.02 | 43.1 | 39.7 | 38.8 | 38.2 |
| tok8_mem@0.02 | 30.6 | 26.9 | 26.9 | 28.7 |
| tok16_mem@0.02 | 32.7 | 28.6 | 28.4 | 30.5 |
| tok16i8_mem@0.02 | 32.6 | 28.6 | 28.3 | 30.5 |
| tok8i8_mem@0.02 | 30.6 | 26.8 | 26.9 | 28.7 |
| oraculo16_mem@0.05 | 50.7 | 47.3 | 47.2 | 47.6 |
| tok8_mem@0.05 | 39.3 | 35.8 | 35.7 | 37.7 |
| tok16_mem@0.05 | 40.4 | 36.7 | 36.7 | 39.3 |
| tok16i8_mem@0.05 | 40.4 | 36.7 | 36.7 | 39.3 |
| tok8i8_mem@0.05 | 39.3 | 35.8 | 35.7 | 37.7 |

### Acierto contra la unión de las 4 selecciones previas (%)
| condición | 16K | 32K | 64K | 128K |
|---|---|---|---|---|
| oraculo16_mem@0.02 | 58.8 | 55.6 | 54.7 | 54.0 |
| tok8_mem@0.02 | 46.2 | 42.1 | 41.7 | 43.3 |
| tok16_mem@0.02 | 47.7 | 43.4 | 43.0 | 45.4 |
| tok16i8_mem@0.02 | 47.7 | 43.5 | 43.0 | 45.4 |
| tok8i8_mem@0.02 | 46.2 | 42.0 | 41.7 | 43.3 |
| oraculo16_mem@0.05 | 68.3 | 65.4 | 65.1 | 65.5 |
| tok8_mem@0.05 | 58.1 | 54.8 | 54.3 | 55.8 |
| tok16_mem@0.05 | 58.8 | 55.3 | 55.0 | 57.5 |
| tok16i8_mem@0.05 | 58.8 | 55.3 | 55.0 | 57.5 |
| tok8i8_mem@0.05 | 58.2 | 54.8 | 54.3 | 55.8 |


> Nota: la columna "tokens atendidos" sale como 100 % porque la ejecución solo-NLL no la registra. En las capas
> podadas la fracción real es la misma que en `phase1_summary.md`: ~2,8 % (2 %) y ~5,8 % (5 %).
> NIAH: 6 prompts por celda (log de la ejecución interrumpida). NLL: 8 secuencias a 16K–64K y 4 a 128K.

## Conclusiones del índice por token (S = 16, capas 11/13/16)

1. **La copia queda resuelta con d = 16.** Δ NLL en el pasaje repetido: +0,002…+0,034 al 5 % y +0,009…+0,022 al 2 %
   (a 128K incluso −0,09: mejor que la densa). El índice por bloque estaba en +1,1…+1,6. Iguala al oráculo de S = 16.
2. **int8 no cuesta nada:** tok16i8 coincide con fp16 en todas las métricas (diferencias ≤ 0,002 nats).
3. **d = 8 no basta para copiar** (+0,07…+0,79), aunque en NIAH de 1 aguja al 5 % acierta el 100 % hasta 128K,
   por encima de la densa. d = 16 sigue al profesor de cerca, aciertos y fallos incluidos (67 % a 128K, como la densa).
4. **Texto normal:** d = 16 al 5 % está a −0,003…+0,020 de la densa (oráculo: −0,003…+0,008); al 2 % llega a +0,04 a 128K.
5. **El solapamiento baja con S = 16:** el 29–40 % de los bloques se repiten entre tokens consecutivos y el 43–58 %
   aparecen en la unión de las 4 selecciones previas (oráculo: 38–51 % / 54–68 %). Medido en lectura forzada de texto,
   no en decode de NIAH como el Día 2 (56–78 % con S = 64), así que no es directamente comparable. Para la caché caliente:
   ~45–55 % de los bloques de 16 tokens serían nuevos en cada paso (~1 KB de KV por bloque y cabeza).

**Diseño recomendado para las capas de memoria:** índice por token d = 16 en int8 (16 B/token + escala), φ sobre
[k_t, k_{t-1}], selección top-K de bloques de 16 tokens con reducción max, presupuesto del 5 %.
