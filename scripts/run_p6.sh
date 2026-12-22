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
        --depth-min 0.3 --depth-max 9.5 \
        --freeze-backbone --output-only-until 10 \
        --lr 3e-4 --warmup-epochs 10 \
        --use-ema --ema-decay 0.9999 \
        "$@" \
        > /root/autodl-tmp/${name}.log 2>&1
    echo "[$name] done at: $(date)"
    grep "Best AbsRel" /root/autodl-tmp/${name}.log || true
}

# P6-1: P5_3 延长到 120 ep
run_exp ckpt_P6_1_long120 \
    --scenes rock_garden1 --epochs 120 \
    --use-swa --swa-start 50 --swa-every 2 \
    --backbone resnet18

# P6-2: P6-1 + 近处加权 x2
run_exp ckpt_P6_2_near2 \
    --scenes rock_garden1 --epochs 120 \
    --use-swa --swa-start 50 --swa-every 2 \
    --backbone resnet18 \
    --near-weight 2.0

# P6-3: P6-2 + ConvNeXt-T
run_exp ckpt_P6_3_convnext \
    --scenes rock_garden1 --epochs 120 \
    --use-swa --swa-start 50 --swa-every 2 \
    --backbone convnext_tiny \
    --near-weight 2.0

# P6-4: P6-3 + 双场景 + 均衡采样
run_exp ckpt_P6_4_convnext_ms \
    --scenes rock_garden1 rock_garden2 --epochs 120 \
    --use-swa --swa-start 50 --swa-every 2 \
    --backbone convnext_tiny \
    --near-weight 2.0 --scene-balance

echo ""
echo "All P6 done at: $(date)"