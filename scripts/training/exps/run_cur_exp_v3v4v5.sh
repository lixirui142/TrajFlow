# PROCESS_PATTERN="run_cur_exp_all.sh"

# echo "waiting '$PROCESS_PATTERN'"

# # -f 选项告诉 pgrep 搜索整个命令行，而不只是进程名
# # > /dev/null 是为了丢弃pgrep的标准输出（即PID列表）
# while pgrep -f "$PROCESS_PATTERN" > /dev/null; do
#     # 进程仍在运行，等待10秒后再次检查
#     sleep 10
# done

# echo "'$PROCESS_PATTERN' ended"
# echo "-----------------------------------"


export TRAIN_CONFIG=default_training_bs16_ep100
CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v5"
export TRAIN_CONFIG=default_training_2lidar_bs16_ep100
CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v4"
# export TRAIN_CONFIG=default_training_bs16_ep100
# CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v3_ep_0_0_fix2"
# bash scripts/training/run_cur_exp_fix_best_traj_sample5.sh
# bash scripts/training/reward_dp_agent_v3_ep_fix_best_minlr1e-4.sh


# bash scripts/training/reward_dp_agent_v3_ep_fix_best_loss_weight_clean.sh
