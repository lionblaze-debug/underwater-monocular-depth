#!/bin/bash
PY=/root/miniconda3/bin/python
echo "=== P5 三切分评估（tail / uniform / block，以 tail 为主要排序）==="

for d in ckpt_P4_3_swa ckpt_P5_1_ms_swa ckpt_P5_2_dense_swa \
         ckpt_P5_3_long_swa ckpt_P5_4_blocktrain_swa; do
    f="/root/autodl-tmp/$d/best.pt"
    [ -f "$f" ] || continue
    echo ""
    echo "===== $d ====="
    $PY eval_ckpt.py \
        --ckpt "$f" \
        --scenes rock_garden1 \
        --use model 2>&1 | grep -E "use :|tail|uniform|block"
done