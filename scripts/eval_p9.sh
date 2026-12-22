#!/bin/bash
PY=/root/miniconda3/bin/python
SCENES="rock_garden1 rock_garden2 canyon1 canyon2"

for ckpt in \
    /root/autodl-tmp/ckpt_P8_1_4scene_d13/best.pt \
    /root/autodl-tmp/ckpt_P9_1_bilinear/best.pt \
    /root/autodl-tmp/ckpt_P9_2_edge01/best.pt; do
    [ -f "$ckpt" ] || continue
    echo ""
    echo "============================================================"
    echo "Eval: $ckpt"
    echo "============================================================"
    $PY eval_multi_scene.py \
        --ckpt "$ckpt" \
        --scenes $SCENES --use swa \
        2>&1 | tee /root/autodl-tmp/eval_$(basename $(dirname "$ckpt")).log \
        | grep -E "AbsRel=|Traceback|Error"
done