# RayCull · Fase 1 — atención podada dentro del modelo
Qwen2.5-0.5B · prefill denso del pajar · pregunta/respuesta (NIAH) o últimos 512 tokens (NLL) con poda.
Capas de memoria: 11, 13, 16 · bloque S=64 · ventana local 1024 + bloque sumidero · YaRN >32K.

### Exactitud NIAH, 1 aguja (%)
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | 100 | 100 | 83 | 67 | 100 % |
| local_mem | 0 | 0 | 0 | 0 | 0.8 % |
| local_todas | 0 | 0 | 0 | 0 | 0.8 % |
| d8_mem@0.02 | 100 | 100 | 100 | 100 | 2.8 % |
| oraculo_mem@0.02 | 100 | 100 | 83 | 67 | 2.8 % |
| d8_todas@0.02 | 100 | 83 | 50 | 83 | 2.8 % |
| oraculo_todas@0.02 | 100 | 100 | 83 | 67 | 2.8 % |
| varB_d8@0.02 | 0 | 0 | 0 | 0 | 1.1 % |
| d8_mem@0.05 | 100 | 100 | 83 | 83 | 5.8 % |
| oraculo_mem@0.05 | 100 | 100 | 83 | 67 | 5.8 % |
| d8_todas@0.05 | 100 | 83 | 50 | 67 | 5.8 % |
| oraculo_todas@0.05 | 100 | 100 | 83 | 83 | 5.8 % |
| varB_d8@0.05 | 0 | 0 | 0 | 0 | 1.5 % |

### Exactitud NIAH, 8 agujas (%)
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | 100 | 83 | 50 | 50 | 100 % |
| local_mem | 17 | 0 | 0 | 0 | 0.8 % |
| local_todas | 17 | 0 | 0 | 0 | 0.8 % |
| d8_mem@0.02 | 67 | 67 | 33 | 17 | 2.8 % |
| oraculo_mem@0.02 | 100 | 83 | 50 | 50 | 2.8 % |
| d8_todas@0.02 | 17 | 33 | 50 | 0 | 2.8 % |
| oraculo_todas@0.02 | 100 | 67 | 33 | 17 | 2.8 % |
| varB_d8@0.02 | 17 | 0 | 0 | 17 | 1.1 % |
| d8_mem@0.05 | 100 | 83 | 50 | 17 | 5.8 % |
| oraculo_mem@0.05 | 83 | 83 | 50 | 50 | 5.8 % |
| d8_todas@0.05 | 67 | 50 | 50 | 0 | 5.8 % |
| oraculo_todas@0.05 | 83 | 83 | 33 | 17 | 5.8 % |
| varB_d8@0.05 | 17 | 0 | 0 | 0 | 1.5 % |

### NLL en el pasaje repetido (nats/token)
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | 0.101 | 0.151 | 1.061 | 0.496 | 100 % |
| local_mem | 1.597 | 1.828 | 1.796 | 2.048 | 0.8 % |
| local_todas | 1.670 | 1.848 | 1.819 | 1.974 | 0.8 % |
| d8_mem@0.02 | 1.535 | 1.790 | 1.739 | 1.919 | 2.8 % |
| oraculo_mem@0.02 | 0.096 | 0.143 | 1.127 | 0.505 | 2.8 % |
| d8_todas@0.02 | 1.651 | 1.838 | 1.790 | 1.922 | 2.8 % |
| oraculo_todas@0.02 | 0.176 | 0.289 | 1.279 | 0.770 | 2.8 % |
| varB_d8@0.02 | 1.664 | 1.841 | 1.802 | 1.946 | 1.1 % |
| d8_mem@0.05 | 1.471 | 1.691 | 1.688 | 1.814 | 5.8 % |
| oraculo_mem@0.05 | 0.095 | 0.146 | 1.097 | 0.500 | 5.8 % |
| d8_todas@0.05 | 1.622 | 1.812 | 1.763 | 1.880 | 5.8 % |
| oraculo_todas@0.05 | 0.125 | 0.217 | 1.215 | 0.639 | 5.8 % |
| varB_d8@0.05 | 1.648 | 1.838 | 1.790 | 1.925 | 1.5 % |

### Δ NLL en el pasaje repetido frente a densa
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | +0.000 | +0.000 | +0.000 | +0.000 | 100 % |
| local_mem | +1.495 | +1.676 | +0.735 | +1.552 | 0.8 % |
| local_todas | +1.569 | +1.697 | +0.758 | +1.478 | 0.8 % |
| d8_mem@0.02 | +1.434 | +1.639 | +0.678 | +1.423 | 2.8 % |
| oraculo_mem@0.02 | -0.005 | -0.008 | +0.066 | +0.009 | 2.8 % |
| d8_todas@0.02 | +1.550 | +1.687 | +0.729 | +1.426 | 2.8 % |
| oraculo_todas@0.02 | +0.075 | +0.138 | +0.218 | +0.274 | 2.8 % |
| varB_d8@0.02 | +1.562 | +1.690 | +0.741 | +1.450 | 1.1 % |
| d8_mem@0.05 | +1.370 | +1.540 | +0.628 | +1.318 | 5.8 % |
| oraculo_mem@0.05 | -0.006 | -0.005 | +0.036 | +0.004 | 5.8 % |
| d8_todas@0.05 | +1.520 | +1.661 | +0.702 | +1.384 | 5.8 % |
| oraculo_todas@0.05 | +0.024 | +0.065 | +0.154 | +0.142 | 5.8 % |
| varB_d8@0.05 | +1.547 | +1.686 | +0.730 | +1.429 | 1.5 % |

### NLL en texto normal (nats/token)
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | 1.881 | 1.697 | 2.155 | 2.100 | 100 % |
| local_mem | 1.914 | 1.747 | 2.194 | 2.182 | 0.8 % |
| local_todas | 1.939 | 1.793 | 2.215 | 2.089 | 0.8 % |
| d8_mem@0.02 | 1.907 | 1.730 | 2.179 | 2.130 | 2.8 % |
| oraculo_mem@0.02 | 1.891 | 1.701 | 2.171 | 2.129 | 2.8 % |
| d8_todas@0.02 | 1.928 | 1.773 | 2.185 | 2.091 | 2.8 % |
| oraculo_todas@0.02 | 1.906 | 1.717 | 2.207 | 2.219 | 2.8 % |
| varB_d8@0.02 | 1.935 | 1.786 | 2.204 | 2.072 | 1.1 % |
| d8_mem@0.05 | 1.902 | 1.719 | 2.172 | 2.112 | 5.8 % |
| oraculo_mem@0.05 | 1.887 | 1.694 | 2.157 | 2.110 | 5.8 % |
| d8_todas@0.05 | 1.915 | 1.756 | 2.178 | 2.077 | 5.8 % |
| oraculo_todas@0.05 | 1.902 | 1.706 | 2.187 | 2.157 | 5.8 % |
| varB_d8@0.05 | 1.933 | 1.782 | 2.201 | 2.059 | 1.5 % |

### Δ NLL en texto normal frente a densa
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | +0.000 | +0.000 | +0.000 | +0.000 | 100 % |
| local_mem | +0.033 | +0.050 | +0.039 | +0.082 | 0.8 % |
| local_todas | +0.058 | +0.095 | +0.060 | -0.010 | 0.8 % |
| d8_mem@0.02 | +0.026 | +0.033 | +0.024 | +0.031 | 2.8 % |
| oraculo_mem@0.02 | +0.010 | +0.003 | +0.016 | +0.030 | 2.8 % |
| d8_todas@0.02 | +0.047 | +0.075 | +0.030 | -0.009 | 2.8 % |
| oraculo_todas@0.02 | +0.026 | +0.020 | +0.052 | +0.120 | 2.8 % |
| varB_d8@0.02 | +0.055 | +0.088 | +0.049 | -0.027 | 1.1 % |
| d8_mem@0.05 | +0.021 | +0.022 | +0.017 | +0.012 | 5.8 % |
| oraculo_mem@0.05 | +0.006 | -0.003 | +0.002 | +0.010 | 5.8 % |
| d8_todas@0.05 | +0.035 | +0.059 | +0.023 | -0.022 | 5.8 % |
| oraculo_todas@0.05 | +0.021 | +0.008 | +0.032 | +0.058 | 5.8 % |
| varB_d8@0.05 | +0.053 | +0.084 | +0.046 | -0.040 | 1.5 % |


## Conclusiones de la Fase 1

Variantes adicionales: `phase1_summary_copy.md` (índice d=8 reentrenado con pasajes repetidos) y
`phase1_summary_quest.md` (Quest de 64 dims, post-RoPE, en las capas de memoria).

1. **El presupuesto basta; la selección es el cuello de botella.** El oráculo en las 3 capas de memoria al 2–5 %
   iguala a la densa: NIAH idéntico, copia Δ ≈ 0 (−0,008…+0,07), texto +0,00…+0,03 nats.
2. **El índice d=8 por bloque recupera agujas, no copia.** 1 aguja: 100 % de 16K a 128K (la densa: 83 %/67 % a
   64K/128K). 8 agujas: necesita el 5 %. Copia: Δ +1,1…+1,5 nats, casi igual que sin memoria; entrenar con
   repeticiones solo lo baja a +1,07 (16K, 5 %).
3. **Quest falla igual en copia** (+1,10…+1,37) y además pierde la aguja a 128K (0–17 %). Las cotas min/max sobre
   bloques de 64 tokens no tienen resolución para emparejamientos exactos de token (cabezas de inducción),
   ni en 8 ni en 64 dimensiones.
4. **Podar las 24 capas** con el índice actual degrada NIAH (50 % a 64K) y texto; con el oráculo cuesta
   +0,02…+0,27 en copia. **Variante B sin ajuste fino: NIAH 0 %** — exige entrenar el modelo con esa arquitectura.

**Siguiente experimento propuesto:** índice a nivel de token (puntuación aprendida d=8–16 por token, bloque =
máximo de sus tokens, como el indexador de DSA) y/o bloques de 16 tokens en las capas de memoria; coste
estimado con B3 ≈ 0,1–0,2 ms por flujo a 128K, frente a 1,35 ms de la densa.
