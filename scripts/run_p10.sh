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
        --root $ROOT --output /root/autodl-tmp/$name \
        --crop-size 320 640 --batch-size 4 \
        --workers 4 --amp \
        --grad-clip 1.0 --norm gn \
        --depth-min 0.3 --depth-max 13.0 \
        --backbone resnet18 \
        --freeze-backbone --output-only-until 10 \
        --lr 3e-4 --warmup-epochs 10 \
        --use-ema --ema-decay 0.9999 \
        --near-weight 2.0 \
        --scenes rock_garden1 rock_garden2 canyon1 canyon2 \
        --epochs 200 \
        --use-swa --swa-start 100 --swa-every 2 \
        "$@" \
        > /root/autodl-tmp/${name}.log 2>&1
    echo "[$name] done at: $(date)"
    grep "Best AbsRel" /root/autodl-tmp/${name}.log || true
}

# P10-1: 多尺度监督（backbone 全冻结）—— 单变量
run_exp ckpt_P10_1_ms

# P10-2: 多尺度监督 + 解冻最后 1 stage —— 完整方案
run_exp ckpt_P10_2_ms_unfreeze \
    --unfreeze-last-stage

echo ""
echo "All P10 done at: $(date)"