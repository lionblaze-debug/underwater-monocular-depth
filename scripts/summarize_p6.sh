#!/bin/bash
PY=/root/miniconda3/bin/python
echo "=== P6 训练汇总 ==="
printf "%-30s %10s %10s %10s %10s %8s\n" \
       "exp" "AbsRel" "RMSE" "d1" "d2" "epoch"

for d in ckpt_P5_3_long_swa ckpt_P6_1_long120 ckpt_P6_2_near2 \
         ckpt_P6_3_convnext ckpt_P6_4_convnext_ms; do
    p="/root/autodl-tmp/$d/best.pt"
    [ -f "$p" ] || continue
    $PY -c "
import torch
c = torch.load('$p', map_location='cpu', weights_only=False)
m = c['val_metrics']
print(f'{\"$d\":<30s} {m[\"abs_rel\"]:>10.4f} {m[\"rmse\"]:>10.4f} '
      f'{m[\"d1\"]:>10.4f} {m[\"d2\"]:>10.4f} {str(c[\"epoch\"]):>8s}')
"
done