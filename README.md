# RayCull

Motor de inferencia LLM de contexto largo (**1M+ tokens**) en **Rust + CUDA (`sm_86`) + AVX2**, optimizado para una
RTX 3070 de 8 GB de VRAM y 48 GB de RAM sobre Windows WDDM.

Soporta **Qwen2.5-0.5B** (bf16), **Qwen2.5-7B-Instruct-1M** (int4 g128) y arquitecturas generalizadas con `G ∈ {4,5,6,7,8}`
(**Llama-3.1-8B** `G=4` sin sesgos QKV + RoPE `llama3`, **Qwen2.5-14B-1M** `G=5`) hasta **2M tokens (`2,097,152`)** con
atención dispersa guiada por índice por token (`d=16` o `d=32` int4, plano o jerárquico por sectores `bbox` híbrido),
**Dual Chunk Attention**, prefill con tensor cores (`mma.sync` bf16→f32) y caché KV en dos niveles:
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
    kernels/tokidx.cu        índice por token del motor (d=16/32, dp4a, top-K exacto, sectores bbox en 2 etapas)
    kernels/tokidx_bench.cu  kernels exclusivos del benchmark B6 (compilados una sola vez)
    kernels/attn.cu, ping.cu, misc.cu  kernels de micro-benchmarks Fase 0 (B2, B3, B5)
  raycull-engine/    motor de inferencia y CLI `raycull`
    src/model.rs, model/prefill.rs, model/decode.rs  forward, prefill TC con liberación de scratch, CUDA Graph
    src/model/probe.rs, model/sector_sim.rs          sonda diagnóstica por capa/cabeza y simulador de sectores
    src/tier.rs, kv.rs, pool.rs                      nivel en RAM (tesela v4/K8 AVX2), caché CLOCK y pool fijado
    src/config.rs, plan.rs, weights.rs               configuración, presupuestos por capa y planificador VRAM/RAM
    tests/gpu_kernels.rs                             tests de integración GPU (v4, LSE, DCA, tokidx, K8, sectores, G=4/5, streaming)
  raycull-bench/     micro-benchmarks de hardware (b1..b6 + summary)
py/                  cuantización int4 (`quantize_q4.py`), destilación (`bigindex.py`), puente HTTP (`raycull_serve.py`), sondas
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

# Multi-aguja a 1M con índice jerárquico híbrido (tickets bbox d=32 → bloques d=16) y K8 selectivo
target\release\raycull.exe multineedle --model=models/qwen25-7b-1m-q4 ^
  --index=models/raycull_tokidx_qwen25_7b_1m_d16.safetensors ^
  --ticket-index=models/raycull_tokidx_qwen25_7b_1m_d32.safetensors ^
  --sector-size=64 --sector-topk=512 ^
  --file=py/data/long/multi_1048576_16_31.json --prefill=sparse --hot=8192 ^
  --top-blocks=128 --layer-blocks=12-20:256 --ptop-blocks=128 --layer-pblocks=14-22:512 ^
  --k8-layers=14-22

# Micro-benchmarks de hardware (Fase 0)
cargo run --release -p raycull-bench -- all --quick --arena-gb=2
```

### Flags del índice jerárquico por sectores (`--sector-size`) y streaming de pesos (`--vram-layers`)

- `--sector-size=S`: activa la búsqueda en 2 etapas con tickets `bbox [lo, hi]` int8 (múltiplo de 16 y `>= 64`, recomendado `64` o `128`; omitido = búsqueda plana original sin overhead).
- `--sector-topk=M`: número de sectores ganadores en la Etapa 1 (por defecto `512`, `32×` menos bloques en Etapa 2 con `S=64` a 1M).
- `--ticket-index=PATH`: modo híbrido en streaming; construye y consulta los tickets `bbox` con un índice auxiliar (p. ej. `d=32`) sin reservar su tabla `[Nmax]` en VRAM, mientras la Etapa 2 refina sobre el índice primario (`--index`, p. ej. `d=16`). Ver [`results/hito_sectores_tickets.md`](results/hito_sectores_tickets.md).
- `--vram-layers=N`: mantiene las primeras `N` capas en VRAM y streamea `N..nl` desde RAM pinned mediante doble búfer DMA compatible con CUDA Graph (cero impacto si se omite). Permite ejecutar modelos pesados en 8 GiB VRAM + 48 GiB RAM, p. ej. `Qwen2.5-14B-1M` (`G=5`) a 512K (`--vram-layers=20`, `6,71 GiB` VRAM / `28,14 GiB` RAM) o `Llama-3.1-8B` (`G=4`) a 1M (`--vram-layers=20`, `6,16 GiB` VRAM / `32,77 GiB` RAM):

```powershell
# Planificación sin checkpoint local usando perfiles integrados (G ∈ {4,5,6,7,8})
target\release\raycull.exe plan --model=qwen25-14b --ctx=524288,1048576 --vram-layers=24 --sector-size=128 --sector-topk=512 --hot=2048 --top-blocks=128
target\release\raycull.exe plan --model=llama31-8b --ctx=1048576 --vram-layers=20 --sector-size=128 --sector-topk=512 --hot=2048 --top-blocks=128
```

- **Entrenamiento del índice para `NKV = 8` (`py/bigindex.py`):** `--blocks 0` (por defecto) calcula automáticamente los bloques de capas manteniendo `U = capas_bloque × NKV ≤ 32` (`7B → 4`, `Llama-3.1-8B → 8`, `Qwen2.5-14B → 12`) y propaga `rope_scaling` (`llama3`, `yarn`, `linear`) en la destilación.

## Puente HTTP OpenAI / Ollama (`py/raycull_serve.py`)

Servidor ligero en biblioteca estándar (`http.server` + `tokenizers`) sobre `target/release/raycull` que expone `/v1/models`, `/v1/chat/completions` (JSON y SSE), `/v1/completions`, `/api/tags`, `/api/show`, `/api/chat` y `/api/generate` (formato Ollama NDJSON y JSON) para conectar clientes locales como **DeepSeek Harness** o **OpenCode** sin modificar el motor en Rust:

```powershell
# Levantar en puerto 8080 (o --port 11434 como reemplazo directo de Ollama)
python py/raycull_serve.py --model models/qwen25-7b-1m-q4 `
  --index models/raycull_tokidx_qwen25_7b_1m_d16.safetensors `
  --ticket-index models/raycull_tokidx_qwen25_7b_1m_d32.safetensors `
  --sector-size 64 --sector-topk 512 --hot 8192 `
  --top-blocks 128 --layer-blocks 12-20:256 --k8-layers 14-22 `
  --port 8080 --verbose
```

- Acepta además `--vram-layers`, `--ptop-blocks`, `--layer-pblocks`, `--prefill`, `--dca`, `--max-tokens` y `--chat-template` (`auto|chatml|llama3|raw`).
- Clientes OpenAI (OpenCode / DeepSeek Harness): apuntar `OPENAI_BASE_URL=http://127.0.0.1:8080/v1` (modelo `qwen25-7b-1m-q4`).
- Clientes Ollama: apuntar `OLLAMA_HOST=http://127.0.0.1:8080` (o usar `--port 11434`).
