#!/bin/sh
# 16 agujas a 512K: presupuesto del decode 256 y 512 bloques (prefill en 128).
exe=target/release/raycull.exe
base="--model=models/qwen25-7b-1m-q4 --index=models/raycull_tokidx_qwen25_7b_1m_d16.safetensors --hot=8192 --cmax=1024 --gen=12 --prefill=sparse --ptop-blocks=128 --file=py/data/long/multi_524288_16_31.json"
for tb in 256 512; do
  echo "== --top-blocks=$tb --ptop-blocks=128"
  $exe multineedle $base --top-blocks=$tb 2>&1 | grep -aE "tokens ·|profundidad|aciertos [0-9]|error|panic"
done
