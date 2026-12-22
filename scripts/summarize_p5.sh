#!/bin/bash
PY=/root/miniconda3/bin/python
echo "=== P5 训练汇总（取训练时的 val AbsRel）==="
printf "%-32s %10s %10s %10s %10s %8s\n" \
       "exp" "AbsRel" "RMSE" "d1" "d2" "epoch"

for d in ckpt_P4_3_swa ckpt_P4_4_ms \
         ckpt_P5_1_ms_swa ckpt_P5_2_dense_swa \
         ckpt_P5_3_long_swa ckpt_P5_4_blocktrain_swa; do
    for f in best.pt swa.pt; do
        p="/root/autodl-tmp/$d/$f"
        [ -f "$p" ] || continue
        $PY -c "
import torch
c = torch.load('$p', map_location='cpu', weights_only=False)
m = c['val_metrics']
tag = '$d' + ('/swa' if '$f'=='swa.pt' else '')
print(f'{tag:<32s} {m[\"abs_rel\"]:>10.4f} {m[\"rmse\"]:>10.4f} '
      f'{m[\"d1\"]:>10.4f} {m[\"d2\"]:>10.4f} {str(c[\"epoch\"]):>8s}')
"
    done
done