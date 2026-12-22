#!/bin/bash

cd /root/autodl-tmp || exit 1
PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/FLSea

run_exp() {
    local name=$1
    shift
    echo ""
    echo "============================================================"
    echo "Running: $name"
    echo "Started at: $(date)"
    echo "============================================================"

    $PY train_depth.py \
        --root $ROOT \
        --scenes rock_garden1 \
        --output /root/autodl-tmp/$name \
        --crop-size 320 640 \
        --batch-size 4 \
        --epochs 30 \
        --lr 1e-3 \
        --backbone resnet18 \
        --depth-min 0.1 \
        --depth-max 20.0 \
        --workers 4 \
        --amp \
        "$@" \
        > /root/autodl-tmp/${name}.log 2>&1

    echo "[$name] done at: $(date)"
    grep "Best AbsRel" /root/autodl-tmp/${name}.log
}

# ResNet18 实验 A：只冻结
run_exp ckpt_depth_R18_A_freeze \
    --freeze-backbone

# ResNet18 实验 B：冻结 + 可靠性
# 【历史实验，需旧版代码】--use-reliability 已从 train_depth.py 删除，
# 当前参数解析会直接报 unrecognized arguments，故不再重跑。
# run_exp ckpt_depth_R18_B_reliability \
#     --freeze-backbone --use-reliability

# ResNet18 实验 C：冻结 + 可靠性 + 增强
# 【历史实验，需旧版代码】--use-reliability / --strong-aug 均已删除。
# run_exp ckpt_depth_R18_C_full \
#     --freeze-backbone --use-reliability --strong-aug

echo ""
echo "============================================================"
echo "All ResNet18 experiments done at: $(date)"
echo "============================================================"