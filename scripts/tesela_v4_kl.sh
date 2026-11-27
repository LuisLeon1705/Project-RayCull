#!/bin/sh
# KL a 20K sobre 256 tokens de texto real: tesela v4 (este árbol) frente a v3 (binario de ../rc_v3, si existe).
# Uso: sh scripts/tesela_v4_kl.sh [binario=target/release/raycull.exe]
exe=${1:-target/release/raycull.exe}
M=$(pwd)/models
for ref in text7b_20000_5 text7b_20000_6; do
  for pair in "vram:sparse tier:sparse" "vram:fp32:full tier:sparse"; do
    set -- $pair
    echo "== $ref · A=$1 B=$2 · 128 bloques"
    $exe compare --model=$M/qwen25-7b-1m-q4 --index=$M/raycull_tokidx_qwen25_7b_1m_d16.safetensors --ref=$(pwd)/results/$ref.json \
      --a=$1 --b=$2 --top-blocks=128 --ptop-blocks=128 --hot=8192 2>&1 | grep -E "KL\(|argmax|tier:sparse +prefill|error|panic"
  done
done
