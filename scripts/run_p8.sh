#!/bin/bash
cd /root/autodl-tmp || exit 1
PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/FLSea

run_exp() {
    local name=$1
    shift
    echo ""
    echo "============================================================"
    echo "Running: $name  start=$(date)"
    echo "============================================================"
    $PY train_depth.py \
        --root $ROOT \
        --output /root/autodl-tmp/$name \
        --crop-size 320 640 --batch-size 4 \
        --workers 4 --amp \
        --grad-clip 1.0 --norm gn \
        --depth-min 0.3 --depth-max 13.0 \
        --freeze-backbone --output-only-until 10 \
        --lr 3e-4 --warmup-epochs 10 \
        --use-ema --ema-decay 0.9999 \
        "$@" \
        > /root/autodl-tmp/${name}.log 2>&1
    echo "[$name] done at: $(date)"
    grep "Best AbsRel" /root/autodl-tmp/${name}.log || true
}

# P8-1：4 场景 + d_max=13 + 无 color_norm + 自然比例
run_exp ckpt_P8_1_4scene_d13 \
    --scenes rock_garden1 rock_garden2 canyon1 canyon2 \
    --epochs 200 \
    --use-swa --swa-start 100 --swa-every 2 \
    --near-weight 2.0

# P8-2：4 场景 + d_max=13 + scene_balance（兜底）
run_exp ckpt_P8_2_4scene_balance \
    --scenes rock_garden1 rock_garden2 canyon1 canyon2 \
    --epochs 150 \
    --use-swa --swa-start 75 --swa-every 2 \
    --near-weight 2.0 --scene-balance

echo ""
echo "All P8 done at: $(date)"