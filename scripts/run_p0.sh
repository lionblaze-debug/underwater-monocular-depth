#!/bin/bash
# 串行跑 4 组 P0 实验，保存每个实验的日志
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
        --backbone resnet18 \
        --depth-min 0.3 \
        --depth-max 9.5 \
        --workers 4 \
        --amp \
        "$@" \
        > /root/autodl-tmp/${name}.log 2>&1

    echo "[$name] done at: $(date)"
    grep "Best AbsRel" /root/autodl-tmp/${name}.log || true
}

# P0-1：核心修复基线
run_exp ckpt_P0_1_base \
    --lr 5e-4 --warmup-epochs 3 --grad-clip 1.0 \
    --freeze-backbone

# P0-2：更保守 lr
run_exp ckpt_P0_2_lr3e4 \
    --lr 3e-4 --warmup-epochs 3 --grad-clip 1.0 \
    --freeze-backbone

# P0-3：加 reliability（下限 0.3）
# 【历史实验，需旧版代码】可靠性加权（--use-reliability / --reliab-floor）已从
# train_depth.py 删除，当前参数解析会直接报 unrecognized arguments，故不再重跑。
# 若要复现，请切换到含 reliability 分支的旧版 train_depth.py。
# run_exp ckpt_P0_3_reliab \
#     --lr 5e-4 --warmup-epochs 3 --grad-clip 1.0 \
#     --freeze-backbone \
#     --use-reliability --reliab-floor 0.3

# P0-4：分层 lr 解冻 backbone
run_exp ckpt_P0_4_unfreeze \
    --lr 5e-4 --warmup-epochs 3 --grad-clip 1.0 \
    --freeze-backbone --unfreeze-after 5 --backbone-lr-scale 0.1

echo ""
echo "============================================================"
echo "All P0 experiments done at: $(date)"
echo "============================================================"