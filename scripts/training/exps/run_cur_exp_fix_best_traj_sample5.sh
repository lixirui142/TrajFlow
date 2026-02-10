#!/bin/bash

# PROCESS_PATTERN="run_cur_exp.sh"

# echo "waiting '$PROCESS_PATTERN'"

# # -f 选项告诉 pgrep 搜索整个命令行，而不只是进程名
# # > /dev/null 是为了丢弃pgrep的标准输出（即PID列表）
# while pgrep -f "$PROCESS_PATTERN" > /dev/null; do
#     # 进程仍在运行，等待10秒后再次检查
#     sleep 10
# done

# echo "'$PROCESS_PATTERN' ended"
# echo "-----------------------------------"


set -e # 遇到错误立即停止，防止无效的评估

export TRAIN_CONFIG=default_training_bs16

# 1. 获取传入的参数 (即 run_exp.sh 传过来的 0_0 等)
EXP_ID="fix_best_traj_sample5"

ROOT_DIR="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp"
EXP_NAME="reward_dp_agent_v3_ep_${EXP_ID}"

echo "Starting Training for: $EXP_NAME"

# 2. 运行训练
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py \
        agent=$EXP_NAME \
        experiment_name=$EXP_NAME  \
        train_test_split=navtrain  \
        split=trainval   \
        cache_path="${NAVSIM_EXP_ROOT}/training_cache/" \
        use_cache_without_dataset=True  \
        force_cache_computation=False

# 3. 获取 Checkpoint 路径
# 注意：确保 scripts 文件夹在您执行此命令的目录下
CKPT=$(python scripts/training/get_checkpoint_path.py --root "${ROOT_DIR}" --exp "${EXP_NAME}")

if [ -z "$CKPT" ]; then
    echo "Error: Could not find checkpoint for $EXP_NAME"
    exit 1
fi

echo "Checkpoint found: $CKPT"

EVAL_EXP_NAME="${EXP_NAME}_eval"

# 4. 运行评估

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
        train_test_split=navtest \
        agent=$EXP_NAME \
        worker=ray_distributed \
        agent.checkpoint_path="'$CKPT'" \
        experiment_name=$EVAL_EXP_NAME