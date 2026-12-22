#!/bin/bash
PY=/root/miniconda3/bin/python
echo "=== P4 汇总（基线 P1_1: AbsRel=0.1989, δ1=0.6761, ep1=假最优）==="
printf "%-30s %10s %10s %10s %10s %10s %8s\n" \
       "exp" "AbsRel" "RMSE" "d1" "d2" "d3" "epoch"

for d in ckpt_P1_1_gn_d9p5 \
         ckpt_P4_1_fixsplit ckpt_P4_2_segfreeze \
         ckpt_P4_3_swa ckpt_P4_4_ms; do
    for f in best.pt swa.pt; do
        p="/root/autodl-tmp/$d/$f"
        [ -f "$p" ] || continue
        $PY -c "
import torch
c = torch.load('$p', map_location='cpu', weights_only=False)
m = c['val_metrics']
tag = '$d' + ('/swa' if '$f'=='swa.pt' else '')
print(f'{tag:<30s} {m[\"abs_rel\"]:>10.4f} {m[\"rmse\"]:>10.4f} '
      f'{m[\"d1\"]:>10.4f} {m[\"d2\"]:>10.4f} {m[\"d3\"]:>10.4f} {str(c[\"epoch\"]):>8s}')
"
    done
done