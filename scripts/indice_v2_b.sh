#!/bin/sh
# KL por paso a 20K (todo en VRAM) y multi-aguja a 64K (dos niveles): índice v1 frente a v2.
exe=target/release/raycull.exe
for ix in raycull_tokidx_qwen25_7b_1m_d16 raycull_tokidx_qwen25_7b_1m_d16_v2; do
  for bud in "--keep=0.05" "--top-blocks=128 --ptop-blocks=128"; do
    echo "== KL $ix · $bud"
    $exe compare --model=models/qwen25-7b-1m-q4 --index=models/$ix.safetensors --ref=results/ref7b_q4_20000.json \
      --a=vram:fp32:full --b=vram:sparse $bud 2>&1 | grep -E "KL|argmax|error"
  done
  echo "== multiaguja 64K $ix"
  $exe multineedle --model=models/qwen25-7b-1m-q4 --index=models/$ix.safetensors --prefill=sparse --hot=8192 --cmax=1024 \
    --top-blocks=128 --ptop-blocks=128 --gen=12 --file=py/data/long/multi_65536_6_31.json 2>&1 | grep -vE "^\s*$"
done
