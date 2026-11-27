#!/bin/sh
# ¿Los fallos de la multi-aguja son de selección o del modelo? 16 agujas a 128K con distintos presupuestos.
exe=target/release/raycull.exe
f=${1:-py/data/long/multi_131072_16_31.json}
base="--model=models/qwen25-7b-1m-q4 --index=models/raycull_tokidx_qwen25_7b_1m_d16.safetensors --hot=8192 --cmax=1024 --gen=12 --file=$f"
for cfg in "--prefill=sparse --top-blocks=128 --ptop-blocks=128" "--prefill=dense --top-blocks=128" "--prefill=sparse --top-blocks=512 --ptop-blocks=512" "--prefill=dense --top-blocks=1024"; do
  echo "== $cfg"
  $exe multineedle $base $cfg 2>&1 | grep -aE "tokens ·|profundidad|aciertos [0-9]|error|panic"
done
