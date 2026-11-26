# RayCull · Fase 1 — atención podada dentro del modelo
Qwen2.5-0.5B · prefill denso del pajar · pregunta/respuesta (NIAH) o últimos 512 tokens (NLL) con poda.
Capas de memoria: 11, 13, 16 · bloque S=64 · ventana local 1024 + bloque sumidero · YaRN >32K.

### Exactitud NIAH, 1 aguja (%)
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | — | — | 100 % |
| tok16i8_mem@0.05 | — | — | 100 % |
| pre_S64_25%@0.05 | — | — | 100 % |
| pre_S32_25%@0.05 | — | — | 100 % |
| pre_S16_25%@0.05 | — | — | 100 % |
| pre_S16_10%@0.05 | — | — | 100 % |

### Exactitud NIAH, 8 agujas (%)
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | — | — | 100 % |
| tok16i8_mem@0.05 | — | — | 100 % |
| pre_S64_25%@0.05 | — | — | 100 % |
| pre_S32_25%@0.05 | — | — | 100 % |
| pre_S16_25%@0.05 | — | — | 100 % |
| pre_S16_10%@0.05 | — | — | 100 % |

### NLL en el pasaje repetido (nats/token)
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | 0.034 | 1.016 | 100 % |
| tok16i8_mem@0.05 | 0.035 | 1.031 | 100 % |
| pre_S64_25%@0.05 | 0.512 | 1.462 | 100 % |
| pre_S32_25%@0.05 | 0.288 | 1.288 | 100 % |
| pre_S16_25%@0.05 | 0.081 | 1.077 | 100 % |
| pre_S16_10%@0.05 | 0.336 | 1.266 | 100 % |

### Δ NLL en el pasaje repetido frente a densa
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | +0.000 | +0.000 | 100 % |
| tok16i8_mem@0.05 | +0.001 | +0.015 | 100 % |
| pre_S64_25%@0.05 | +0.478 | +0.446 | 100 % |
| pre_S32_25%@0.05 | +0.254 | +0.273 | 100 % |
| pre_S16_25%@0.05 | +0.047 | +0.062 | 100 % |
| pre_S16_10%@0.05 | +0.302 | +0.250 | 100 % |

### NLL en texto normal (nats/token)
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | 1.572 | 1.796 | 100 % |
| tok16i8_mem@0.05 | 1.577 | 1.808 | 100 % |
| pre_S64_25%@0.05 | 1.576 | 1.812 | 100 % |
| pre_S32_25%@0.05 | 1.572 | 1.805 | 100 % |
| pre_S16_25%@0.05 | 1.571 | 1.804 | 100 % |
| pre_S16_10%@0.05 | 1.575 | 1.812 | 100 % |

### Δ NLL en texto normal frente a densa
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | +0.000 | +0.000 | 100 % |
| tok16i8_mem@0.05 | +0.005 | +0.012 | 100 % |
| pre_S64_25%@0.05 | +0.004 | +0.015 | 100 % |
| pre_S32_25%@0.05 | +0.000 | +0.008 | 100 % |
| pre_S16_25%@0.05 | -0.000 | +0.007 | 100 % |
| pre_S16_10%@0.05 | +0.003 | +0.016 | 100 % |

### Solapamiento entre consultas consecutivas |S_t ∩ S_t-1| / |S_t| (%)
| condición | 16K | 64K |
|---|---|---|
| tok16i8_mem@0.05 | 40.8 | 36.4 |
| pre_S64_25%@0.05 | 41.7 | 37.3 |
| pre_S32_25%@0.05 | 41.8 | 37.6 |
| pre_S16_25%@0.05 | 42.0 | 37.9 |
| pre_S16_10%@0.05 | 44.7 | 40.8 |

### Acierto contra la unión de las 4 selecciones previas (%)
| condición | 16K | 64K |
|---|---|---|
| tok16i8_mem@0.05 | 58.9 | 55.0 |
| pre_S64_25%@0.05 | 61.3 | 57.4 |
| pre_S32_25%@0.05 | 60.9 | 57.1 |
| pre_S16_25%@0.05 | 60.6 | 56.9 |
| pre_S16_10%@0.05 | 63.8 | 60.5 |

### Recall del prefiltro: parte de la selección sin prefiltro que sobrevive (%)
| condición | 16K | 64K |
|---|---|---|
| pre_S64_25%@0.05 | 52.8 | 52.3 |
| pre_S32_25%@0.05 | 66.1 | 64.9 |
| pre_S16_25%@0.05 | 79.9 | 78.2 |
| pre_S16_10%@0.05 | 50.9 | 48.7 |

