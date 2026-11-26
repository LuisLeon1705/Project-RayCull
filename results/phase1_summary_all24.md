# RayCull · Fase 1 — atención podada dentro del modelo
Qwen2.5-0.5B · prefill denso del pajar · pregunta/respuesta (NIAH) o últimos 512 tokens (NLL) con poda.
Capas de memoria: 11, 13, 16 · bloque S=64 · ventana local 1024 + bloque sumidero · YaRN >32K.

### Exactitud NIAH, 1 aguja (%)
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | 100 | 100 | 100 % |
| local_todas | 0 | 0 | 1.7 % |
| retrofit_tok3_i4@0.05 | 100 | 75 | 6.6 % |
| oraculo16_todas@0.05 | 100 | 100 | 6.6 % |
| sparse_all_tok24_i4@0.05 | 100 | 75 | 6.6 % |

### Exactitud NIAH, 8 agujas (%)
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | 75 | 25 | 100 % |
| local_todas | 0 | 0 | 1.7 % |
| retrofit_tok3_i4@0.05 | 75 | 25 | 6.6 % |
| oraculo16_todas@0.05 | 75 | 25 | 6.6 % |
| sparse_all_tok24_i4@0.05 | 75 | 25 | 6.6 % |

### NLL en el pasaje repetido (nats/token)
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | 0.103 | 1.044 | 100 % |
| local_todas | 1.687 | 1.647 | 1.7 % |
| retrofit_tok3_i4@0.05 | 0.106 | 1.103 | 6.6 % |
| oraculo16_todas@0.05 | 0.132 | 1.198 | 6.6 % |
| sparse_all_tok24_i4@0.05 | 0.144 | 1.288 | 6.6 % |

### Δ NLL en el pasaje repetido frente a densa
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | +0.000 | +0.000 | 100 % |
| local_todas | +1.584 | +0.603 | 1.7 % |
| retrofit_tok3_i4@0.05 | +0.003 | +0.059 | 6.6 % |
| oraculo16_todas@0.05 | +0.030 | +0.154 | 6.6 % |
| sparse_all_tok24_i4@0.05 | +0.041 | +0.244 | 6.6 % |

### NLL en texto normal (nats/token)
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | 1.744 | 1.898 | 100 % |
| local_todas | 1.802 | 1.917 | 1.7 % |
| retrofit_tok3_i4@0.05 | 1.742 | 1.911 | 6.6 % |
| oraculo16_todas@0.05 | 1.758 | 1.931 | 6.6 % |
| sparse_all_tok24_i4@0.05 | 1.754 | 1.937 | 6.6 % |

### Δ NLL en texto normal frente a densa
| condición | 16K | 64K | tokens atendidos (máx. L) |
|---|---|---|---|
| densa | +0.000 | +0.000 | 100 % |
| local_todas | +0.058 | +0.019 | 1.7 % |
| retrofit_tok3_i4@0.05 | -0.002 | +0.013 | 6.6 % |
| oraculo16_todas@0.05 | +0.014 | +0.033 | 6.6 % |
| sparse_all_tok24_i4@0.05 | +0.010 | +0.039 | 6.6 % |

### Solapamiento entre consultas consecutivas |S_t ∩ S_t-1| / |S_t| (%)
| condición | 16K | 64K |
|---|---|---|
| retrofit_tok3_i4@0.05 | 38.2 | 38.7 |
| oraculo16_todas@0.05 | 58.6 | 62.7 |
| sparse_all_tok24_i4@0.05 | 42.3 | 41.6 |

### Acierto contra la unión de las 4 selecciones previas (%)
| condición | 16K | 64K |
|---|---|---|
| retrofit_tok3_i4@0.05 | 55.9 | 56.7 |
| oraculo16_todas@0.05 | 76.4 | 79.7 |
| sparse_all_tok24_i4@0.05 | 64.1 | 64.0 |

### Recall del prefiltro: parte de la selección sin prefiltro que sobrevive (%)
| condición | 16K | 64K |
|---|---|---|

