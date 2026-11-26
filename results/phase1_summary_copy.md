# RayCull · Fase 1 — atención podada dentro del modelo
Qwen2.5-0.5B · prefill denso del pajar · pregunta/respuesta (NIAH) o últimos 512 tokens (NLL) con poda.
Capas de memoria: 11, 13, 16 · bloque S=64 · ventana local 1024 + bloque sumidero · YaRN >32K.

### Exactitud NIAH, 1 aguja (%)
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | 100 | 100 | 83 | 67 | 100 % |
| d8_mem@0.02 | 100 | 100 | 100 | 100 | 2.8 % |
| d8_todas@0.02 | 83 | 83 | 50 | 67 | 2.8 % |
| d8_mem@0.05 | 100 | 100 | 100 | 100 | 5.8 % |
| d8_todas@0.05 | 100 | 83 | 67 | 67 | 5.8 % |

### Exactitud NIAH, 8 agujas (%)
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | 100 | 67 | 50 | 50 | 100 % |
| d8_mem@0.02 | 67 | 50 | 33 | 17 | 2.8 % |
| d8_todas@0.02 | 33 | 17 | 0 | 0 | 2.8 % |
| d8_mem@0.05 | 100 | 67 | 50 | 0 | 5.8 % |
| d8_todas@0.05 | 67 | 33 | 33 | 0 | 5.8 % |

### NLL en el pasaje repetido (nats/token)
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | 0.101 | 0.151 | 1.061 | 0.496 | 100 % |
| d8_mem@0.02 | 1.319 | 1.614 | 1.621 | 1.789 | 2.8 % |
| d8_todas@0.02 | 1.624 | 1.812 | 1.774 | 1.898 | 2.8 % |
| d8_mem@0.05 | 1.167 | 1.454 | 1.467 | 1.528 | 5.8 % |
| d8_todas@0.05 | 1.548 | 1.720 | 1.727 | 1.762 | 5.8 % |

### Δ NLL en el pasaje repetido frente a densa
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | +0.000 | +0.000 | +0.000 | +0.000 | 100 % |
| d8_mem@0.02 | +1.217 | +1.463 | +0.560 | +1.293 | 2.8 % |
| d8_todas@0.02 | +1.523 | +1.661 | +0.713 | +1.401 | 2.8 % |
| d8_mem@0.05 | +1.065 | +1.302 | +0.407 | +1.032 | 5.8 % |
| d8_todas@0.05 | +1.447 | +1.569 | +0.666 | +1.265 | 5.8 % |

### NLL en texto normal (nats/token)
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | 1.881 | 1.697 | 2.155 | 2.100 | 100 % |
| d8_mem@0.02 | 1.908 | 1.727 | 2.179 | 2.145 | 2.8 % |
| d8_todas@0.02 | 1.925 | 1.773 | 2.187 | 2.082 | 2.8 % |
| d8_mem@0.05 | 1.900 | 1.716 | 2.173 | 2.130 | 5.8 % |
| d8_todas@0.05 | 1.916 | 1.755 | 2.172 | 2.079 | 5.8 % |

### Δ NLL en texto normal frente a densa
| condición | 16K | 32K | 64K | 128K | tokens atendidos (máx. L) |
|---|---|---|---|---|---|
| densa | +0.000 | +0.000 | +0.000 | +0.000 | 100 % |
| d8_mem@0.02 | +0.027 | +0.030 | +0.024 | +0.045 | 2.8 % |
| d8_todas@0.02 | +0.044 | +0.075 | +0.032 | -0.018 | 2.8 % |
| d8_mem@0.05 | +0.020 | +0.019 | +0.018 | +0.030 | 5.8 % |
| d8_todas@0.05 | +0.035 | +0.058 | +0.017 | -0.020 | 5.8 % |

