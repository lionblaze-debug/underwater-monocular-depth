#!/bin/bash
PY=/root/miniconda3/bin/python
echo "=== P1 + P2 汇总 ==="
printf "%-38s %10s %10s %10s %10s %8s\n" "exp" "AbsRel" "RMSE" "d1" "d2" "epoch"

for d in ckpt_P0_1_base \
         ckpt_P1_1_gn_d9p5 ckpt_P1_2_gn_d5 ckpt_P1_3_gn_d5_ema \
         ckpt_P2_1_ms_d5_ema ckpt_P2_2_ms_d6_ema ckpt_P2_3_ms_d6_ema_unfreeze; do
    f="/root/autodl-tmp/$d/best.pt"
    if [ -f "$f" ]; then
        $PY -c "
import torch
c = torch.load('$f', map_location='cpu', weights_only=False)
m = c['val_metrics']
print(f'{\"$d\":<38s} {m[\"abs_rel\"]:>10.4f} {m[\"rmse\"]:>10.4f} '
      f'{m[\"d1\"]:>10.4f} {m[\"d2\"]:>10.4f} {c[\"epoch\"]:>8d}')
"
    fi
done