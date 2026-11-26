# RayCull

Motor de lenguaje Rust + CUDA con memoria de contexto largo podada por un "ping" geométrico.
Arquitectura adoptada: **Variante B** (modelo en GPU con ventana local; M = 1–3 capas de memoria
global cuyo KV vive en la RAM de la CPU; ping en cápsula 3D sobre claves pre-RoPE con H volúmenes;
ping vacío para saltarse el viaje a la CPU).

## Estado: Fase 0 · Día 1 (micro-benchmarks de hardware)

```
crates/
  raycull-cuda/    build.rs (nvcc → cubin sm_86), kernels/*.cu, envoltura mínima de la API del driver
    kernels/misc.cu   relleno de datos, ciclos PCIe (memcpy/evento, zero-copy, kernel persistente)
    kernels/ping.cu   ping esfera/cápsula 3D y producto escalar d=16/64 con top-K por CTA + fusión
    kernels/attn.cu   atención de decode split-K (densa o sobre bloques seleccionados; VRAM o host mapeado)
    kernels/tokidx.cu índice por token de las capas de memoria y top-K exacto por radix select
  raycull-bench/   binario `raycull-bench`
    b1  ancho de banda DDR4 (lectura, triada, triada NT; 1–16 hilos fijados)
    b2  ida y vuelta GPU↔CPU (p50/p90/p99): memcpy+evento, zero-copy mapeado, kernel persistente
    b3  coste del ping (3D frente a d=16/64), validado contra CPU
    b4  atención dispersa en CPU (AVX2+F16C, f16/int8, arena ≫ L3, páginas grandes si hay privilegio)
    b5  atención en GPU: densa N=8K–128K, dispersa en VRAM, zero-copy desde host, memcpy por bloque
    b6  índice por token (int8/fp16, d=8/16): puntuación + máx. por bloque S=16 + top-K exacto (radix select)
    summary  combina results/*.csv y calcula el punto de cruce N*
  raycull-engine/  motor de inferencia (Fase 2): ver crates/raycull-engine/DESIGN.md
    raycull plan     presupuesto de VRAM/RAM y cota de tok/s por preset
    raycull load     carga los pesos de Qwen2.5-0.5B a VRAM y valida los tensores
results/           CSV por benchmark + summary.md
```

## Fase 0 · Día 2 (calidad, en `py/`)

PyTorch (venv `py/.venv`, torch cu130) + Qwen2.5-0.5B con un forward propio (`py/raycull/qwen.py`:
prefill por trozos, YaRN, captura de q/k pre-RoPE). Pajares de TinyStories + dolly (caché local de HF).

```powershell
cd py
.venv\Scripts\python.exe day2.py probe            # elige capas de memoria (data/probe.json)
.venv\Scripts\python.exe day2.py extract-train    # 150 secuencias de 16K (~4 min)
.venv\Scripts\python.exe day2.py extract-eval     # NIAH 16K–256K (~35 min)
.venv\Scripts\python.exe day2.py train            # 6 variantes (~10 min)
$env:PYTHONIOENCODING="utf-8"; .venv\Scripts\python.exe day2.py eval   # -> results/day2_summary.md
```

## Requisitos
- CUDA Toolkit 12.x/13.x (`CUDA_PATH`), Visual Studio Build Tools (cl.exe, lo localiza `build.rs`).
- Rust estable. `.cargo/config.toml` compila con `target-cpu=native` (AVX2/FMA/F16C).
- Otra GPU: `RAYCULL_CUDA_ARCH=sm_89` (por ejemplo) antes de compilar.

## Uso
```powershell
cargo run --release -p raycull-bench -- all              # todo (≈ 2–4 min; arena de 8 GiB en RAM)
cargo run --release -p raycull-bench -- all --quick --arena-gb=2
cargo run --release -p raycull-bench -- b2 b3            # benchmarks sueltos
cargo run --release -p raycull-bench -- summary          # recalcula el resumen desde results/*.csv
```

Todas las mediciones de GPU se validan antes de cronometrar: top-K frente a CPU y atención
(CPU AVX2 y GPU) frente a una referencia escalar en f64.

Páginas grandes en B4: requieren el derecho "Bloquear páginas en memoria" (secpol.msc → Directivas
locales → Asignación de derechos de usuario) para la cuenta, y cerrar sesión y volver a entrar.
