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
        --crop-size 320 640 --batch-size 4 --epochs 30 \
        --backbone resnet18 --workers 4 --amp \
        --lr 5e-4 --warmup-epochs 3 --grad-clip 1.0 \
        "$@" \
        > /root/autodl-tmp/${name}.log 2>&1
    echo "[$name] done at: $(date)"
    grep "Best AbsRel" /root/autodl-tmp/${name}.log || true
}

# ---------- P1：单场景，隔离 GN / d_max / EMA ----------
run_exp ckpt_P1_1_gn_d9p5 \
    --scenes rock_garden1 --norm gn --depth-min 0.3 --depth-max 9.5 \
    --freeze-backbone

run_exp ckpt_P1_2_gn_d5 \
    --scenes rock_garden1 --norm gn --depth-min 0.3 --depth-max 5.0 \
    --freeze-backbone

run_exp ckpt_P1_3_gn_d5_ema \
    --scenes rock_garden1 --norm gn --depth-min 0.3 --depth-max 5.0 \
    --freeze-backbone --use-ema --ema-decay 0.999

# ---------- P2：双场景 ----------
run_exp ckpt_P2_1_ms_d5_ema \
    --scenes rock_garden1 rock_garden2 --norm gn --depth-min 0.3 --depth-max 5.0 \
    --freeze-backbone --use-ema --ema-decay 0.999

run_exp ckpt_P2_2_ms_d6_ema \
    --scenes rock_garden1 rock_garden2 --norm gn --depth-min 0.3 --depth-max 6.0 \
    --freeze-backbone --use-ema --ema-decay 0.999

run_exp ckpt_P2_3_ms_d6_ema_unfreeze \
    --scenes rock_garden1 rock_garden2 --norm gn --depth-min 0.3 --depth-max 6.0 \
    --freeze-backbone --unfreeze-after 15 --backbone-lr-scale 0.1 \
    --use-ema --ema-decay 0.999

echo ""
echo "All P1+P2 done at: $(date)"