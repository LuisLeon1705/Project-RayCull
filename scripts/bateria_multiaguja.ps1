# Batería multi-aguja con Qwen2.5-7B-Instruct-1M (int4) en dos niveles: 16 agujas al 5–95 % de profundidad,
# una sola ingesta por longitud y una pregunta por aguja (rebobinando). Ejecutar desde la raíz del repositorio:
#   powershell -ExecutionPolicy Bypass -File scripts\bateria_multiaguja.ps1
# Duración estimada: ~7 min (512K) + ~16 min (1M), casi todo ingesta.
#
# Requisitos (ya generados en esta máquina):
#   models\qwen25-7b-1m-q4\                      (py\quantize_q4.py)
#   models\raycull_tokidx_qwen25_7b_1m_d16.safetensors  (release v0-qwen7b-tokidx)
#   py\data\long\multi_524288_16_31.json, multi_1048576_16_31.json   (py\long_multi.py ... --k=16)
#
# Configuración: tesela v3 del arena (K int8 rotada, V 3 bits rotada), caché caliente int8 rotada de 8K tokens
# por unidad (12K entra en VRAM pero WDDM empieza a paginar), trozos de prefill de 1024, 128 bloques por cabeza
# en prefill y decode, Dual Chunk Attention automática (> 253 952 tokens).

$ErrorActionPreference = "Stop"
$exe = "target\release\raycull.exe"
$common = @("--model=models/qwen25-7b-1m-q4", "--index=models/raycull_tokidx_qwen25_7b_1m_d16.safetensors",
            "--prefill=sparse", "--hot=8192", "--cmax=1024", "--top-blocks=128", "--ptop-blocks=128", "--gen=12")
$log = "results\multiaguja_7b.txt"
cargo build --release -p raycull-engine
foreach ($n in 524288, 1048576) {
    "== multiaguja $n (16 agujas) · $(Get-Date -Format s)" | Tee-Object -FilePath $log -Append
    & $exe multineedle @common "--file=py/data/long/multi_${n}_16_31.json" 2>&1 | Tee-Object -FilePath $log -Append
}
