# RayCull · Día 2
Exactitud del modelo denso (Qwen2.5-0.5B, YaRN >32K): 16K: 1 aguja 100% / 8 agujas 100% · 32K: 1 aguja 100% / 8 agujas 100% · 64K: 1 aguja 75% / 8 agujas 50% · 128K: 1 aguja 67% / 8 agujas 33% · 256K: 1 aguja 25% / 8 agujas 50%
Unidad de recuperación: capa 16 kv0

### Recall de la aguja (1 aguja), unidad de recuperación, 5 % conservado
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| sphere3_V1 | 100.0 | 87.5 | 82.8 | 100.0 | 78.1 |
| sphere3_V4 | 100.0 | 96.9 | 90.6 | 89.6 | 62.5 |
| capsule3_V1 | 100.0 | 100.0 | 82.8 | 77.1 | 68.8 |
| capsule3_V4 | 100.0 | 100.0 | 90.6 | 93.8 | 50.0 |
| dot8_V1 | 100.0 | 100.0 | 96.9 | 100.0 | 96.9 |
| dot16_V1 | 100.0 | 100.0 | 96.9 | 97.9 | 81.2 |
| quest64 | 100.0 | 100.0 | 82.8 | 70.8 | 40.6 |
| oracle | 100.0 | 100.0 | 85.9 | 81.2 | 65.6 |
| recency | 14.3 | 12.5 | 0.0 | 0.0 | 0.0 |
| random | 3.6 | 7.8 | 1.6 | 6.2 | 6.2 |

### Recall de la aguja (1 aguja), unidad de recuperación, 2 % conservado
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| sphere3_V1 | 100.0 | 87.5 | 75.0 | 100.0 | 50.0 |
| sphere3_V4 | 100.0 | 96.9 | 90.6 | 87.5 | 62.5 |
| capsule3_V1 | 100.0 | 100.0 | 62.5 | 60.4 | 50.0 |
| capsule3_V4 | 100.0 | 100.0 | 90.6 | 81.2 | 50.0 |
| dot8_V1 | 100.0 | 100.0 | 92.2 | 95.8 | 93.8 |
| dot16_V1 | 100.0 | 100.0 | 95.3 | 89.6 | 81.2 |
| quest64 | 100.0 | 93.8 | 60.9 | 64.6 | 31.2 |
| oracle | 100.0 | 100.0 | 79.7 | 81.2 | 65.6 |
| recency | 14.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| random | 0.0 | 0.0 | 1.6 | 4.2 | 0.0 |

### Recall de la aguja (8 agujas, 1 preguntada), unidad de recuperación, 5 % conservado
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| sphere3_V1 | 87.5 | 100.0 | 75.0 | 83.3 | 75.0 |
| sphere3_V4 | 100.0 | 96.9 | 73.4 | 87.5 | 93.8 |
| capsule3_V1 | 100.0 | 100.0 | 87.5 | 81.2 | 46.9 |
| capsule3_V4 | 100.0 | 100.0 | 95.3 | 79.2 | 71.9 |
| dot8_V1 | 100.0 | 100.0 | 100.0 | 97.9 | 100.0 |
| dot16_V1 | 100.0 | 100.0 | 100.0 | 100.0 | 81.2 |
| quest64 | 96.9 | 100.0 | 75.0 | 97.9 | 71.9 |
| oracle | 100.0 | 93.8 | 96.9 | 97.9 | 87.5 |
| recency | 12.5 | 12.5 | 0.0 | 0.0 | 0.0 |
| random | 3.1 | 4.7 | 1.6 | 4.2 | 6.2 |

### Recall de la aguja (8 agujas), unidad de recuperación, 2 % conservado
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| sphere3_V1 | 75.0 | 75.0 | 75.0 | 81.2 | 75.0 |
| sphere3_V4 | 87.5 | 84.4 | 71.9 | 87.5 | 93.8 |
| capsule3_V1 | 87.5 | 75.0 | 75.0 | 81.2 | 46.9 |
| capsule3_V4 | 65.6 | 87.5 | 93.8 | 79.2 | 71.9 |
| dot8_V1 | 79.7 | 87.5 | 100.0 | 97.9 | 81.2 |
| dot16_V1 | 79.7 | 93.8 | 98.4 | 93.8 | 75.0 |
| quest64 | 68.8 | 98.4 | 57.8 | 95.8 | 50.0 |
| oracle | 98.4 | 90.6 | 89.1 | 97.9 | 81.2 |
| recency | 12.5 | 0.0 | 0.0 | 0.0 | 0.0 |
| random | 3.1 | 1.6 | 1.6 | 0.0 | 0.0 |

### Recall de la aguja (1 aguja), media de las 6 unidades, 5 %
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| sphere3_V1 | 100.0 | 96.9 | 80.2 | 91.3 | 75.0 |
| sphere3_V4 | 100.0 | 95.3 | 89.8 | 87.2 | 61.5 |
| capsule3_V1 | 95.2 | 95.8 | 82.3 | 84.7 | 67.7 |
| capsule3_V4 | 100.0 | 96.4 | 90.6 | 83.7 | 65.6 |
| dot8_V1 | 100.0 | 98.7 | 92.7 | 87.8 | 73.4 |
| dot16_V1 | 100.0 | 99.0 | 91.4 | 87.5 | 75.0 |
| quest64 | 88.7 | 83.1 | 68.2 | 59.7 | 32.8 |
| oracle | 100.0 | 96.9 | 82.0 | 78.8 | 57.3 |
| recency | 14.3 | 12.5 | 0.0 | 0.0 | 0.0 |
| random | 6.3 | 4.9 | 2.6 | 3.5 | 7.3 |

### Recall de masa de atención (1 aguja), 5 % conservado
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| sphere3_V1 | 28.1 | 26.0 | 20.8 | 20.3 | 19.1 |
| sphere3_V4 | 27.8 | 27.4 | 21.9 | 20.3 | 16.0 |
| capsule3_V1 | 27.7 | 25.5 | 20.5 | 19.9 | 20.0 |
| capsule3_V4 | 28.3 | 26.0 | 21.0 | 19.7 | 16.3 |
| dot8_V1 | 34.4 | 31.8 | 30.6 | 27.0 | 23.7 |
| dot16_V1 | 35.1 | 32.5 | 30.4 | 26.9 | 24.2 |
| quest64 | 39.1 | 40.7 | 43.4 | 32.6 | 30.7 |
| oracle | 60.7 | 64.5 | 74.0 | 74.7 | 81.5 |
| recency | 13.5 | 10.1 | 10.1 | 6.9 | 8.6 |
| random | 5.3 | 5.1 | 4.8 | 4.9 | 5.0 |

### Recall de masa de atención (8 agujas), 2 % conservado
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| sphere3_V1 | 24.7 | 22.2 | 19.8 | 19.4 | 16.8 |
| sphere3_V4 | 23.5 | 23.1 | 18.6 | 20.2 | 18.2 |
| capsule3_V1 | 24.2 | 22.7 | 19.9 | 19.5 | 17.9 |
| capsule3_V4 | 22.7 | 22.6 | 20.1 | 19.7 | 15.0 |
| dot8_V1 | 30.2 | 26.7 | 22.5 | 22.6 | 20.5 |
| dot16_V1 | 31.2 | 26.9 | 24.2 | 23.1 | 19.8 |
| quest64 | 29.8 | 28.9 | 24.5 | 24.3 | 23.9 |
| oracle | 58.1 | 55.8 | 60.4 | 64.1 | 72.5 |
| recency | 6.1 | 2.6 | 2.4 | 2.6 | 3.3 |
| random | 2.2 | 1.9 | 2.0 | 2.1 | 2.0 |

### Recall de masa de atención (1 aguja), K = 32 bloques fijos
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| sphere3_V1 | 38.6 | 28.0 | 17.6 | 13.4 | 5.0 |
| sphere3_V4 | 39.0 | 29.5 | 18.8 | 13.6 | 6.0 |
| capsule3_V1 | 38.4 | 27.3 | 16.7 | 12.9 | 5.1 |
| capsule3_V4 | 38.9 | 28.1 | 18.0 | 13.1 | 6.2 |
| dot8_V1 | 49.5 | 34.5 | 25.3 | 16.6 | 7.7 |
| dot16_V1 | 50.0 | 35.1 | 25.1 | 16.4 | 8.0 |
| quest64 | 56.1 | 44.1 | 36.6 | 18.7 | 10.7 |
| oracle | 77.3 | 68.2 | 67.7 | 57.3 | 56.3 |
| recency | 28.1 | 11.1 | 5.0 | 1.9 | 1.9 |
| random | 13.4 | 6.3 | 3.1 | 1.5 | 0.8 |

### Solapamiento paso a paso (|S_t ∩ S_t-1| / K), 1 aguja, 2 %
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| sphere3_V1 | 75.5 | 77.7 | 73.0 | 70.4 | 69.9 |
| sphere3_V4 | 68.0 | 70.4 | 67.2 | 65.2 | 60.1 |
| capsule3_V1 | 69.6 | 75.3 | 69.7 | 65.3 | 68.3 |
| capsule3_V4 | 66.3 | 67.6 | 66.2 | 64.5 | 62.8 |
| dot8_V1 | 62.7 | 63.8 | 61.9 | 57.8 | 58.1 |
| dot16_V1 | 59.6 | 60.9 | 59.8 | 56.5 | 56.2 |
| quest64 | 47.2 | 49.2 | 48.7 | 42.1 | 42.8 |
| oracle | 47.4 | 49.0 | 49.0 | 40.8 | 37.9 |
| recency | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| random | 1.5 | 1.6 | 2.0 | 2.3 | 2.0 |

### Acierto de caché con la unión de los 4 pasos previos, 1 aguja, 2 %
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| sphere3_V1 | 84.2 | 85.3 | 83.2 | 80.2 | 80.8 |
| sphere3_V4 | 79.0 | 81.2 | 79.6 | 77.1 | 73.8 |
| capsule3_V1 | 81.6 | 84.8 | 81.0 | 78.0 | 78.2 |
| capsule3_V4 | 78.3 | 80.3 | 79.7 | 77.9 | 75.2 |
| dot8_V1 | 75.6 | 76.7 | 75.8 | 71.9 | 74.2 |
| dot16_V1 | 72.7 | 74.9 | 74.7 | 71.4 | 72.1 |
| quest64 | 64.0 | 66.9 | 66.3 | 60.4 | 59.9 |
| oracle | 61.4 | 62.0 | 64.0 | 55.1 | 51.9 |
| recency | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| random | 7.0 | 7.7 | 7.8 | 7.8 | 7.7 |

### Solapamiento paso a paso, K = 32
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| sphere3_V1 | 80.7 | 80.0 | 74.2 | 70.3 | 69.5 |
| sphere3_V4 | 74.8 | 73.9 | 68.7 | 64.9 | 59.4 |
| capsule3_V1 | 76.3 | 76.7 | 69.9 | 65.0 | 67.4 |
| capsule3_V4 | 76.2 | 72.4 | 67.4 | 64.0 | 60.9 |
| dot8_V1 | 74.7 | 70.1 | 64.8 | 56.4 | 53.2 |
| dot16_V1 | 71.9 | 67.9 | 62.4 | 55.0 | 51.6 |
| quest64 | 62.7 | 56.7 | 51.9 | 40.7 | 37.0 |
| oracle | 64.6 | 57.1 | 52.9 | 39.1 | 29.9 |
| recency | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| random | 13.5 | 6.8 | 3.3 | 1.8 | 0.8 |

### Tasa de ping vacío (1 aguja)
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| sphere3_V1 | 19.8 | 18.0 | 7.7 | 1.5 | 2.3 |
| sphere3_V4 | 21.8 | 19.9 | 12.6 | 5.0 | 3.6 |
| capsule3_V1 | 18.5 | 8.5 | 4.2 | 1.6 | 1.6 |
| capsule3_V4 | 21.1 | 16.3 | 11.0 | 4.2 | 5.6 |
| dot8_V1 | 20.2 | 21.6 | 15.0 | 7.2 | 6.9 |
| dot16_V1 | 23.2 | 26.2 | 17.8 | 10.3 | 7.8 |

### Ping vacío falso (vacío con masa lejana ≥ 5 %)
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| sphere3_V1 | 6.6 | 12.3 | 4.0 | 0.3 | 0.9 |
| sphere3_V4 | 7.4 | 13.0 | 7.9 | 3.0 | 2.7 |
| capsule3_V1 | 5.2 | 6.1 | 2.3 | 0.3 | 0.1 |
| capsule3_V4 | 6.7 | 10.0 | 5.1 | 2.3 | 4.0 |
| dot8_V1 | 4.8 | 13.7 | 7.0 | 3.2 | 3.9 |
| dot16_V1 | 6.8 | 17.5 | 9.4 | 5.0 | 4.0 |

### Masa lejana perdida por pings vacíos
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| sphere3_V1 | 8.3 | 9.8 | 3.4 | 0.2 | 0.6 |
| sphere3_V4 | 8.9 | 10.9 | 7.3 | 3.0 | 2.4 |
| capsule3_V1 | 6.6 | 5.7 | 1.7 | 0.2 | 0.1 |
| capsule3_V4 | 7.7 | 7.7 | 5.1 | 1.9 | 3.3 |
| dot8_V1 | 7.5 | 10.7 | 5.4 | 1.5 | 2.3 |
| dot16_V1 | 9.7 | 13.9 | 7.4 | 2.7 | 2.5 |

### Referencia: consultas con masa lejana < 5 % según el profesor
| método | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| profesor<5% | 21.4 | 9.7 | 9.3 | 7.5 | 6.9 |

## Conclusiones (Qwen2.5-0.5B, capas de memoria 11/13/16, S=64, ventana local 1024 + bloque sumidero)

- Puerta "1 aguja ≥95 % con ≤5 % conservado a 128K": **dot8 100 %, dot16 97,9 %** pasan; 3D: esfera×1 100 % (ruidoso), cápsula×4 93,8 %, esfera×4 89,6 %. A 256K solo **dot8 (96,9 %)** pasa; el 3D cae al 50–78 %.
- Puerta "8 agujas ≥80 % (5 %)": dot8 97,9 % / 100 % (128K/256K); dot16 100 % / 81 %; esfera×4 87,5 % / 93,8 %; cápsula×4 79 % / 72 %.
- "3D a 5–10 puntos de d=16": se cumple hasta 64K con 4 volúmenes; no a 256K frente a d=8.
- Los indexadores aprendidos (claves pre-RoPE, entrenados a 16K) superan al oráculo y a Quest a 128K–256K: el modelo denso con YaRN falla (1 aguja: 67 % a 128K, 25 % a 256K) y su atención se dispersa; el índice sigue encontrando la aguja.
- Recall de masa: 3D 16–28 %, d=8/16 20–35 %, Quest 24–43 %, oráculo 56–82 %. Es el punto débil: su efecto en la calidad requiere la prueba de extremo a extremo (Fase 1). Con K fijo = 32 la masa se hunde a 256K (5–8 %): K debe crecer con N.
- Solapamiento: 56–78 % entre pasos consecutivos; 72–85 % contra la unión de los 4 pasos previos → la caché caliente en VRAM recibe ~15–28 % de bloques nuevos por paso.
- Ping vacío: 16–26 % de vacíos a 16–32K pero solo 2–10 % a ≥128K, con 0,1–5 % de vacíos falsos. Ahorro pequeño justo donde importa: prioridad baja.
- Muestras pequeñas (4–8 prompts por celda, 8 pasos de respuesta): diferencias < ~10 puntos son ruido.

**Recomendación:** índice por defecto = cota min/max aprendida en **d = 8** (32 B/bloque en fp16); 3D (4 volúmenes) solo como variante para núcleos RT con > 1M bloques.
