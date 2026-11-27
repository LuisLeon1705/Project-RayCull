#!/bin/sh
# KL a 20K frente a atención completa (mismo modelo int4): índice v1 frente a v2, con 5 % y 128 bloques.
exe=target/release/raycull.exe
for ix in raycull_tokidx_qwen25_7b_1m_d16 raycull_tokidx_qwen25_7b_1m_d16_v2; do
  for bud in "--keep=0.05" "--top-blocks=128 --ptop-blocks=128"; do
    for b in vram:sparse tier:sparse; do
      echo "== $ix · $bud · $b"
      $exe compare --model=models/qwen25-7b-1m-q4 --index=models/$ix.safetensors --ref=results/ref7b_q4_20000.json \
        --a=vram:fp32:full --b=$b $bud 2>&1 | grep -E "KL|argmax|lejano|error"
    done
  done
done
