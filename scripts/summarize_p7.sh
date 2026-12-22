#!/bin/bash
PY=/root/miniconda3/bin/python
echo "=== P7 汇总（分场景）==="
echo ""
echo "--- 训练汇总 ---"
printf "%-32s %10s %10s %10s\n" "exp" "AbsRel" "d1" "epoch"
for d in ckpt_P6_2_near2 ckpt_P7_1_ms_colornorm; do
    f="/root/autodl-tmp/$d/best.pt"
    [ -f "$f" ] || continue
    $PY -c "
import torch
c = torch.load('$f', map_location='cpu', weights_only=False)
m = c['val_metrics']
print(f'{\"$d\":<32s} {m[\"abs_rel\"]:>10.4f} {m[\"d1\"]:>10.4f} {str(c[\"epoch\"]):>10s}')
"
done

echo ""
echo "--- P7-1 分场景评估 ---"
/root/miniconda3/bin/python eval_multi_scene.py \
    --ckpt /root/autodl-tmp/ckpt_P7_1_ms_colornorm/best.pt \
    --scenes rock_garden1 rock_garden2 --use swa \
    --color-norm --color-norm-target rock_garden1

echo ""
echo "--- P7-2 TTA g2 分场景评估 ---"
for d in ckpt_P7_2_tta_g2 ckpt_P7_2b_tta_g2_allhead; do
    [ -f "/root/autodl-tmp/$d/best.pt" ] || continue
    echo "== $d =="
    /root/miniconda3/bin/python eval_multi_scene.py \
        --ckpt /root/autodl-tmp/$d/best.pt \
        --scenes rock_garden1 rock_garden2 --use model \
        --color-norm --color-norm-target rock_garden1
done