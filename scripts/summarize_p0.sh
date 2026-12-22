#!/bin/bash
echo "=== P0 实验 best AbsRel 汇总 ==="
PY=/root/miniconda3/bin/python

for d in ckpt_P0_1_base ckpt_P0_2_lr3e4 ckpt_P0_3_reliab ckpt_P0_4_unfreeze; do
    if [ -f "/root/autodl-tmp/$d/best.pt" ]; then
        $PY -c "
import torch
c = torch.load('/root/autodl-tmp/$d/best.pt', map_location='cpu', weights_only=False)
m = c['val_metrics']
print(f'$d: AbsRel={m[\"abs_rel\"]:.4f}, RMSE={m[\"rmse\"]:.4f}, '
      f'δ1={m[\"d1\"]:.4f}, δ2={m[\"d2\"]:.4f}, epoch={c[\"epoch\"]}')
"
    fi
done

echo ""
echo "=== 与旧版 R18_A 对比 ==="
$PY -c "
import torch
c = torch.load('/root/autodl-tmp/ckpt_depth_R18_A_freeze/best.pt',
               map_location='cpu', weights_only=False)
m = c['val_metrics']
print(f'旧版 R18_A_freeze: AbsRel={m[\"abs_rel\"]:.4f}, RMSE={m[\"rmse\"]:.4f}, '
      f'δ1={m[\"d1\"]:.4f}, epoch={c[\"epoch\"]}')
" 2>/dev/null || echo "旧版 ckpt 不存在，跳过"