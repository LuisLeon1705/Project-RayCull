# RayCull · Fase 1 — atención podada dentro del modelo
Qwen2.5-0.5B · prefill denso del pajar · pregunta/respuesta (NIAH) o últimos 512 tokens (NLL) con poda.
Capas de memoria: 11, 13, 16 · bloque S=64 · ventana local 1024 + bloque sumidero · YaRN >32K.

### Exactitud NIAH, 1 aguja (%)
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | 100 | 100 | 100 % |
| tok16i8_mem@0.02 | 100 | 100 | 3.6 % |
| tok16i4_mem@0.02 | 100 | 100 | 3.6 % |
| tok16i8_mem@0.05 | 100 | 100 | 6.6 % |
| tok16i4_mem@0.05 | 100 | 100 | 6.6 % |

### Exactitud NIAH, 8 agujas (%)
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | 100 | 100 | 100 % |
| tok16i8_mem@0.02 | 100 | 50 | 3.6 % |
| tok16i4_mem@0.02 | 100 | 50 | 3.6 % |
| tok16i8_mem@0.05 | 100 | 50 | 6.6 % |
| tok16i4_mem@0.05 | 100 | 50 | 6.6 % |

### NLL en el pasaje repetido (nats/token)
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | 0.061 | 1.057 | 100 % |
| tok16i8_mem@0.02 | 0.081 | 1.102 | 3.6 % |
| tok16i4_mem@0.02 | 0.091 | 1.112 | 3.6 % |
| tok16i8_mem@0.05 | 0.059 | 1.116 | 6.6 % |
| tok16i4_mem@0.05 | 0.063 | 1.111 | 6.6 % |

### Δ NLL en el pasaje repetido frente a densa
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | +0.000 | +0.000 | 100 % |
| tok16i8_mem@0.02 | +0.020 | +0.045 | 3.6 % |
| tok16i4_mem@0.02 | +0.030 | +0.054 | 3.6 % |
| tok16i8_mem@0.05 | -0.002 | +0.059 | 6.6 % |
| tok16i4_mem@0.05 | +0.002 | +0.054 | 6.6 % |

### NLL en texto normal (nats/token)
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | 1.742 | 1.951 | 100 % |
| tok16i8_mem@0.02 | 1.746 | 1.947 | 3.6 % |
| tok16i4_mem@0.02 | 1.748 | 1.947 | 3.6 % |
| tok16i8_mem@0.05 | 1.743 | 1.948 | 6.6 % |
| tok16i4_mem@0.05 | 1.742 | 1.949 | 6.6 % |

### Δ NLL en texto normal frente a densa
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | +0.000 | +0.000 | 100 % |
| tok16i8_mem@0.02 | +0.004 | -0.004 | 3.6 % |
| tok16i4_mem@0.02 | +0.006 | -0.004 | 3.6 % |
| tok16i8_mem@0.05 | +0.001 | -0.003 | 6.6 % |
| tok16i4_mem@0.05 | -0.000 | -0.002 | 6.6 % |

### Solapamiento entre consultas consecutivas |S_t ∩ S_t-1| / |S_t| (%)
| condición | 16K | 64K |
|---|---|---|
| tok16i8_mem@0.02 | 32.4 | 31.0 |
| tok16i4_mem@0.02 | 32.1 | 30.6 |
| tok16i8_mem@0.05 | 39.9 | 39.2 |
| tok16i4_mem@0.05 | 39.7 | 38.9 |

### Acierto contra la unión de las 4 selecciones previas (%)
| condición | 16K | 64K |
|---|---|---|
| tok16i8_mem@0.02 | 47.0 | 46.2 |
| tok16i4_mem@0.02 | 46.8 | 45.9 |
| tok16i8_mem@0.05 | 58.0 | 57.7 |
| tok16i4_mem@0.05 | 57.8 | 57.5 |

### Recall del prefiltro: parte de la selección sin prefiltro que sobrevive (%)
| condición | 16K | 64K |
|---|---|---|

