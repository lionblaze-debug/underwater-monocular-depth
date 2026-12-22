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
        --freeze-backbone \
        "$@" \
        > /root/autodl-tmp/${name}.log 2>&1
    echo "[$name] done at: $(date)"
    grep "Best AbsRel" /root/autodl-tmp/${name}.log || true
}

# P4-1：核心修复（切分 + 慢训 + EMA 0.9999）
run_exp ckpt_P4_1_fixsplit \
    --scenes rock_garden1 \
    --lr 3e-4 --warmup-epochs 10 --epochs 50 \
    --use-ema --ema-decay 0.9999

# P4-2：+ 分段冻结（前 10ep 只训输出层）
run_exp ckpt_P4_2_segfreeze \
    --scenes rock_garden1 \
    --lr 3e-4 --warmup-epochs 10 --epochs 50 \
    --output-only-until 10 \
    --use-ema --ema-decay 0.9999

# P4-3：+ SWA（后 20ep 平均）
run_exp ckpt_P4_3_swa \
    --scenes rock_garden1 \
    --lr 3e-4 --warmup-epochs 10 --epochs 50 \
    --use-ema --ema-decay 0.9999 \
    --use-swa --swa-start 20 --swa-every 2

# P4-4：P4-1 + 多场景（现在切分公平了，可以重新验证多场景）
run_exp ckpt_P4_4_ms \
    --scenes rock_garden1 rock_garden2 \
    --lr 3e-4 --warmup-epochs 10 --epochs 50 \
    --use-ema --ema-decay 0.9999

echo ""
echo "All P4 done at: $(date)"