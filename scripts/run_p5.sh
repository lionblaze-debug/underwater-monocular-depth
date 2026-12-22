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
        --backbone resnet18 --workers 4 --amp \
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

# P5-1: P4_3 + 多场景
run_exp ckpt_P5_1_ms_swa \
    --scenes rock_garden1 rock_garden2 --epochs 50 \
    --use-swa --swa-start 20 --swa-every 2

# P5-2: P4_3 + 更密 SWA
run_exp ckpt_P5_2_dense_swa \
    --scenes rock_garden1 --epochs 50 \
    --use-swa --swa-start 15 --swa-every 1

# P5-3: P4_3 + 80 epoch
run_exp ckpt_P5_3_long_swa \
    --scenes rock_garden1 --epochs 80 \
    --use-swa --swa-start 30 --swa-every 2

# P5-4: P4_3 + block 切分训练（最严格）
run_exp ckpt_P5_4_blocktrain_swa \
    --scenes rock_garden1 --epochs 50 \
    --val-mode block --block-size 30 \
    --use-swa --swa-start 20 --swa-every 2

echo ""
echo "All P5 done at: $(date)"