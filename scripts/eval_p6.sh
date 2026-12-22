#!/bin/bash
PY=/root/miniconda3/bin/python
echo "=== P6 三切分评估（以 tail 为主）==="

for d in ckpt_P5_3_long_swa ckpt_P6_1_long120 ckpt_P6_2_near2 \
         ckpt_P6_3_convnext ckpt_P6_4_convnext_ms; do
    f="/root/autodl-tmp/$d/best.pt"
    [ -f "$f" ] || continue
    echo ""
    echo "===== $d ====="
    $PY eval_ckpt.py --ckpt "$f" --scenes rock_garden1 --use model 2>&1 \
        | grep -E "use :|tail|uniform|block"
done