#!/bin/bash
set -e # 遇到错误立即停止，防止无效的评估

# 1. 获取传入的参数
EXP_ID=$1
MANUAL_CKPT=$2 # 获取第二个参数作为手动指定的 checkpoint 路径

# 检查是否接收到了必需的 EXP_ID 参数
if [ -z "$EXP_ID" ]; then
    echo "Error: EXP_ID is empty."
    echo "Usage: bash run_one_exp.sh <ID> [OPTIONAL_CHECKPOINT_PATH]"
    exit 1
fi

ROOT_DIR="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp"
EXP_NAME="${EXP_ID}"


# 3. 获取 Checkpoint 路径
# 修改逻辑：检查是否传入了第二个参数
if [ -n "$MANUAL_CKPT" ]; then
    # 如果传入了第二个参数，直接使用它
    CKPT="$MANUAL_CKPT"
    echo "Using manually specified checkpoint: $CKPT"
else
    # 如果没有传入第二个参数，则自动寻找
    echo "No manual checkpoint provided. Auto-detecting..."
    # 注意：确保 scripts 文件夹在您执行此命令的目录下
    CKPT=$(python scripts/training/get_checkpoint_path.py --root "${ROOT_DIR}" --exp "${EXP_NAME}")
fi

# 检查最终 CKPT 是否为空
if [ -z "$CKPT" ]; then
    echo "Error: Could not find checkpoint for $EXP_NAME (or provided path is empty)"
    exit 1
fi

echo "Checkpoint used: $CKPT"

EVAL_EXP_NAME="${EXP_NAME}_eval"

# 4. 运行评估

EVAL=1 accelerate launch $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_fast.py \
        train_test_split=navtest \
        agent=$EXP_NAME \
        worker=ray_distributed \
        agent.checkpoint_path="'$CKPT'" \
        experiment_name=$EVAL_EXP_NAME \
        +feature_cache_path=/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp/testing_cache_4lidar_gv