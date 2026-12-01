# RayCull

Motor de inferencia LLM de contexto largo (**1M+ tokens**) en **Rust + CUDA (`sm_86`) + AVX2**, optimizado para una
RTX 3070 de 8 GB de VRAM y 48 GB de RAM sobre Windows WDDM.

Soporta **Qwen2.5-0.5B** (bf16) y **Qwen2.5-7B-Instruct-1M** (int4 g128 propio) con atención dispersa guiada por un
índice por token (`d=16` o `d=32` int4), **Dual Chunk Attention**, prefill con tensor cores (`mma.sync` bf16→f32) y
caché KV en dos niveles:
- **Nivel 1 (VRAM):** anillo local bf16 + caché caliente CLOCK en **int8 rotada** (Walsh-Hadamard).
- **Nivel 2 (RAM pinned, zero-copy):** arena **tesela v4** (`K` int4 asimétrico por canal en grupos de 64 + `V` rotada
  a 3 bits Lloyd-Max, **122 B/token/unidad** ≈ 13,34 GiB pinned a 1M en el 7B), atendido en paralelo por un pool AVX2
  vía buzón mapeado con fusión LSE en GPU.

Ver diseño y mediciones detalladas en [`crates/raycull-engine/DESIGN.md`](crates/raycull-engine/DESIGN.md) y `results/`.

## Estructura del repositorio

```
crates/
  raycull-cuda/      build.rs (nvcc → cubin sm_86), kernels/*.cu y envoltura driver + cuBLAS + CUDA Graphs
    kernels/model.cu         forward Qwen2, int4 g128, prefill TC, decode split-K, tesela v4, DCA y buzón
    kernels/tokidx.cu        índice por token del motor (d=16/32, dp4a, top-K exacto por cubetas/radix)
    kernels/tokidx_bench.cu  kernels exclusivos del benchmark B6 (compilados una sola vez)
    kernels/attn.cu, ping.cu, misc.cu  kernels de micro-benchmarks Fase 0 (B2, B3, B5)
  raycull-engine/    motor de inferencia y CLI `raycull`
    src/model.rs, model/prefill.rs, model/decode.rs  forward, prefill TC con liberación de scratch, CUDA Graph
    src/tier.rs, kv.rs, pool.rs                      nivel en RAM (tesela v4 AVX2), caché CLOCK y pool fijado
    src/config.rs, plan.rs, weights.rs               configuración, presupuestos por capa y planificador VRAM/RAM
    tests/gpu_kernels.rs                             tests de integración GPU (tesela v4, LSE, DCA, tokidx d=16/32)
  raycull-bench/     micro-benchmarks de hardware (b1..b6 + summary)
py/                  cuantización int4 (`quantize_q4.py`), destilación del índice (`bigindex.py`), referencias y sondas
scripts/             baterías de evaluación (`bateria_multiaguja.ps1`, KL, diagnóstico)
results/             informes `.md`, referencias `.json` y logs de ejecución
```

## Requisitos

- CUDA Toolkit 12.x/13.x (`CUDA_PATH`) y Visual Studio Build Tools (`cl.exe`, localizado por `build.rs`).
- Rust estable (`.cargo/config.toml` compila con `target-cpu=native` para AVX2/FMA/F16C).
- Otra arquitectura GPU: definir `RAYCULL_CUDA_ARCH=sm_89` antes de compilar.
- Python (`py/.venv` con PyTorch CUDA) solo para cuantizar pesos, entrenar índices o generar prompts/referencias.

## Compilación y tests

```powershell
# Tests unitarios en CPU (rápidos, sin GPU)
cargo test --workspace

# Tests de integración en GPU (tesela v4 D=64/128, prefill multi-segmento LSE, DCA 3 regiones, tokidx d=16/32)
cargo test --workspace -- --ignored

# Compilar binario release del motor
cargo build --release -p raycull-engine
```

## Uso del CLI (`raycull`)

```powershell
# Presupuesto de VRAM/RAM y cota de tok/s
target\release\raycull.exe plan --model=models/qwen25-7b-1m-q4 --hot=8192 --top-blocks=128

# Comparar calidad (KL, ΔNLL, argmax) a 20K entre VRAM y dos niveles
target\release\raycull.exe compare --model=models/qwen25-7b-1m-q4 ^
  --index=models/raycull_tokidx_qwen25_7b_1m_d16.safetensors ^
  --ref=results/text7b_20000_5.json --a=vram:sparse --b=tier:sparse ^
  --top-blocks=128 --ptop-blocks=128 --hot=8192

# Ingesta y generación en contexto largo (hasta 1M tokens con DCA automática)
target\release\raycull.exe longctx --model=models/qwen25-7b-1m-q4 ^
  --index=models/raycull_tokidx_qwen25_7b_1m_d16.safetensors ^
  --file=py/data/long/niah_1048576_11.json --prefill=sparse --hot=8192 --cmax=1024 ^
  --top-blocks=128 --ptop-blocks=128

# Multi-aguja con una sola ingesta y rebobinado por pregunta
target\release\raycull.exe multineedle --model=models/qwen25-7b-1m-q4 ^
  --index=models/raycull_tokidx_qwen25_7b_1m_d32.safetensors ^
  --file=py/data/long/multi_524288_16_31.json --prefill=sparse --hot=8192 ^
  --top-blocks=128 --ptop-blocks=128

# Micro-benchmarks de hardware (Fase 0)
cargo run --release -p raycull-bench -- all --quick --arena-gb=2
```
