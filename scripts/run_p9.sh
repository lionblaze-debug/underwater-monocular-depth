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

# 【历史实验，需旧版代码】P9 的关键变量已从当前代码删除：
#   - bilinear 上采样：DepthHead 现固定使用 ConvTranspose2d（P9 的结论已固化）
#   - 边缘损失：--edge-weight / --edge-grad-thresh 已删除
# 下面的命令在当前 train_depth.py 上会报 unrecognized arguments，故注释掉；
# 仅当切回旧版代码时才可复现。
# P9-1: bilinear 上采样，不加边缘损失（消网格伪影）
# run_exp ckpt_P9_1_bilinear

# P9-2: bilinear + 边缘损失 0.1（边界改善）
# run_exp ckpt_P9_2_edge01 \
#     --edge-weight 0.1 --edge-grad-thresh 0.01

echo ""
echo "All P9 done at: $(date)"