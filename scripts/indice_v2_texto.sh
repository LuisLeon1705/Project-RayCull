#!/bin/sh
# KL a 20K sobre 256 tokens de continuación de texto real (todo en VRAM): índice v1 frente a v2.
exe=target/release/raycull.exe
for ref in text7b_20000_5 text7b_20000_6; do
  for ix in raycull_tokidx_qwen25_7b_1m_d16 raycull_tokidx_qwen25_7b_1m_d16_v2; do
    for bud in "--keep=0.05" "--top-blocks=128 --ptop-blocks=128"; do
      echo "== $ref · $ix · $bud"
      $exe compare --model=models/qwen25-7b-1m-q4 --index=models/$ix.safetensors --ref=results/$ref.json \
        --a=vram:fp32:full --b=vram:sparse $bud 2>&1 | grep -E "KL\(|argmax|error"
    done
  done
done
