#!/bin/bash
set -e # 遇到错误立即停止，防止无效的评估

# 1. 获取传入的参数 (即 run_exp.sh 传过来的 0_0 等)
EXP_ID=$1

# 检查是否接收到了参数
if [ -z "$EXP_ID" ]; then
    echo "Error: EXP_ID is empty. Usage: bash run_one_exp.sh <ID>"
    exit 1
fi

ROOT_DIR="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp"
EXP_NAME="${EXP_ID}"

echo "Starting Training for: $EXP_NAME"

# 2. 运行训练
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py \
        agent=$EXP_NAME \
        experiment_name=$EXP_NAME  \
        train_test_split=navtrain  \
        split=trainval   \
        # cache_path="${NAVSIM_EXP_ROOT}/training_cache/" \
        use_cache_without_dataset=True  \
        force_cache_computation=False

bash scripts/evaluation/run_single_eval_multitraj.sh $EXP_NAME

# 3. 获取 Checkpoint 路径
# 注意：确保 scripts 文件夹在您执行此命令的目录下
# CKPT=$(python scripts/training/get_checkpoint_path.py --root "${ROOT_DIR}" --exp "${EXP_NAME}")

# if [ -z "$CKPT" ]; then
#     echo "Error: Could not find checkpoint for $EXP_NAME"
#     exit 1
# fi

# echo "Checkpoint found: $CKPT"

# EVAL_EXP_NAME="${EXP_NAME}_eval"

# # 4. 运行评估

# EVAL=1 python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
#         train_test_split=navtest \
#         agent=$EXP_NAME \
#         worker=ray_distributed \
#         agent.checkpoint_path="'$CKPT'" \
#         experiment_name=$EVAL_EXP_NAME