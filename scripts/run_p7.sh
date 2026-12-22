#!/bin/bash
cd /root/autodl-tmp || exit 1
PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/FLSea
P6_2=/root/autodl-tmp/ckpt_P6_2_near2/best.pt

run_train() {
    local name=$1
    shift
    echo ""
    echo "============================================================"
    echo "Train: $name  start=$(date)"
    echo "============================================================"
    $PY train_depth.py --root $ROOT --output /root/autodl-tmp/$name \
        --crop-size 320 640 --batch-size 4 --workers 4 --amp \
        --grad-clip 1.0 --norm gn --depth-min 0.3 --depth-max 9.5 \
        --freeze-backbone --output-only-until 10 \
        --lr 3e-4 --warmup-epochs 10 \
        --use-ema --ema-decay 0.9999 \
        "$@" > /root/autodl-tmp/${name}.log 2>&1
    echo "[$name] done at: $(date)"
    grep "Best AbsRel" /root/autodl-tmp/${name}.log || true
}

run_tta() {
    local name=$1
    shift
    echo ""
    echo "============================================================"
    echo "TTA: $name  start=$(date)"
    echo "============================================================"
    $PY finetune_tta.py --ckpt $P6_2 --root $ROOT \
        --output /root/autodl-tmp/$name \
        --crop-size 320 640 --batch-size 4 --workers 4 --amp \
        "$@" > /root/autodl-tmp/${name}.log 2>&1
    echo "[$name] done at: $(date)"
    grep "Best AbsRel" /root/autodl-tmp/${name}.log || true
}

# ============================================================
# P7-0：颜色归一化诊断（不训练，只评估）
# ============================================================
echo ""
echo "============================================================"
echo "P7-0: 颜色归一化 zero-shot 诊断"
echo "============================================================"
$PY eval_multi_scene.py --ckpt $P6_2 \
    --scenes rock_garden1 rock_garden2 --use swa 2>&1 | tee /root/autodl-tmp/p7_0_raw.log
echo ""
$PY eval_multi_scene.py --ckpt $P6_2 \
    --scenes rock_garden1 rock_garden2 --use swa \
    --color-norm --color-norm-target rock_garden1 2>&1 | tee /root/autodl-tmp/p7_0_colornorm.log

# ============================================================
# P7-1：颜色归一化 + 多场景混训（主方法）
# ============================================================
run_train ckpt_P7_1_ms_colornorm \
    --scenes rock_garden1 rock_garden2 \
    --epochs 150 \
    --use-swa --swa-start 60 --swa-every 2 \
    --near-weight 2.0 --scene-balance \
    --color-norm --color-norm-target rock_garden1

# ============================================================
# P7-2：TTA 微调（兜底）
# ============================================================
run_tta ckpt_P7_2_tta_g2 \
    --target-scene rock_garden2 \
    --mode head_low --lr 1e-4 --epochs 30 \
    --near-weight 2.0 \
    --color-norm --color-norm-target rock_garden1

# 更激进的 TTA：训整个 head（可选，如果上面 head_low 不够）
run_tta ckpt_P7_2b_tta_g2_allhead \
    --target-scene rock_garden2 \
    --mode all_head --lr 5e-5 --epochs 30 \
    --near-weight 2.0 \
    --color-norm --color-norm-target rock_garden1

echo ""
echo "All P7 done at: $(date)"