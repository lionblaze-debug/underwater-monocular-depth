#!/bin/bash
PY=/root/miniconda3/bin/python
SCENES="rock_garden1 rock_garden2 canyon1 canyon2"

for ckpt in \
    /root/autodl-tmp/ckpt_P7_1_ms_colornorm/best.pt \
    /root/autodl-tmp/ckpt_P8_1_4scene_d13/best.pt \
    /root/autodl-tmp/ckpt_P8_2_4scene_balance/best.pt; do
    [ -f "$ckpt" ] || continue
    echo ""
    echo "============================================================"
    echo "Eval: $ckpt"
    echo "============================================================"
    $PY eval_multi_scene.py \
        --ckpt "$ckpt" \
        --scenes $SCENES --use swa \
        2>&1 | grep -E "^\s+(rock_garden1|rock_garden2|canyon1|canyon2):"
done