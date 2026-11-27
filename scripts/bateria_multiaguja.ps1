# Batería multi-aguja con Qwen2.5-7B-Instruct-1M (int4) en dos niveles: 16 agujas al 5–95 % de profundidad,
# una sola ingesta por longitud y una pregunta por aguja (rebobinando). Ejecutar desde la raíz del repositorio:
#   powershell -ExecutionPolicy Bypass -File scripts\bateria_multiaguja.ps1 [log=results\multiaguja_7b.txt]
# Duración estimada: ~7 min (512K) + ~16 min (1M), casi todo ingesta.
#
# Requisitos (ya generados en esta máquina):
#   models\qwen25-7b-1m-q4\                      (py\quantize_q4.py)
#   models\raycull_tokidx_qwen25_7b_1m_d16.safetensors  (release v0-qwen7b-tokidx)
#   py\data\long\multi_524288_16_31.json, multi_1048576_16_31.json   (py\long_multi.py ... --k=16)
#
# Configuración: tesela v4 del arena (K int4 por canal, V 3 bits rotada), caché caliente int8 rotada de 8K tokens
# por unidad (12K entra en VRAM pero WDDM empieza a paginar), trozos de prefill de 1024, 128 bloques por cabeza
# en prefill y decode, Dual Chunk Attention automática (> 253 952 tokens).

# Sin "Stop": en PowerShell 5.1 cada línea de stderr de un ejecutable (el progreso del prefill) sería un error
# terminante. stderr se une a stdout dentro de cmd.
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8  # el binario escribe UTF-8
$exe = "target\release\raycull.exe"
$common = @("--model=models/qwen25-7b-1m-q4", "--index=models/raycull_tokidx_qwen25_7b_1m_d16.safetensors",
            "--prefill=sparse", "--hot=8192", "--cmax=1024", "--top-blocks=128", "--ptop-blocks=128", "--gen=12")
$log = if ($args.Count -gt 0) { $args[0] } else { "results\multiaguja_7b.txt" }
cmd /c "cargo build --release -p raycull-engine 2>&1"
if ($LASTEXITCODE -ne 0) { throw "falló la compilación" }
# La salida va directa al log desde cmd (UTF-8 tal cual la escribe el binario); para seguirla:
#   Get-Content results\multiaguja_7b.txt -Wait
foreach ($n in 524288, 1048576) {
    "== multiaguja $n (16 agujas) · $(Get-Date -Format s)" | Out-File -FilePath $log -Append -Encoding utf8
    cmd /c "$exe multineedle $($common -join ' ') --file=py/data/long/multi_${n}_16_31.json >> $log 2>&1"
}
