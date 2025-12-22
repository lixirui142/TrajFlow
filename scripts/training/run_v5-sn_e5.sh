PROCESS_PATTERN="run_v5-sn_e4.sh"

echo "waiting '$PROCESS_PATTERN'"

# -f 选项告诉 pgrep 搜索整个命令行，而不只是进程名
# > /dev/null 是为了丢弃pgrep的标准输出（即PID列表）
while pgrep -f "$PROCESS_PATTERN" > /dev/null; do
    # 进程仍在运行，等待10秒后再次检查
    sleep 10
done

echo "'$PROCESS_PATTERN' ended"
echo "-----------------------------------"

export TRAIN_CONFIG=default_training_4lidar_gv
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v5-sn5"
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v5-sn6"
