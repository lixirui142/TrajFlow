# PROCESS_PATTERN="run_v7_e1-6.sh"

# echo "waiting '$PROCESS_PATTERN'"

# # -f 选项告诉 pgrep 搜索整个命令行，而不只是进程名
# # > /dev/null 是为了丢弃pgrep的标准输出（即PID列表）
# while pgrep -f "$PROCESS_PATTERN" > /dev/null; do
#     # 进程仍在运行，等待10秒后再次检查
#     sleep 10
# done

# echo "'$PROCESS_PATTERN' ended"
# echo "-----------------------------------"
export TRAIN_CONFIG=default_training_4lidar_gv_bs32_ep20
bash scripts/training/run_single_train.sh "reward_dp_agent_v7-2_v3_fix3"
# bash scripts/training/run_single_train.sh "reward_dp_agent_v7-2_v2_safety_score"
# bash scripts/training/run_single_train.sh "reward_dp_agent_v7-2_v1_fix3_normemb"
# export TRAIN_CONFIG=default_training_4lidar_gv_bs64_ep20
# bash scripts/training/run_single_train.sh "reward_dp_agent_v7-2_v1_base"
# bash scripts/training/run_single_train.sh "reward_dp_agent_v7-2_v1_safety_score"
# bash scripts/training/run_single_train.sh "reward_dp_agent_v7-2_v1_fix3"
# bash scripts/training/run_single_train.sh "reward_dp_agent_v7-2_v1_fix3_safety_sigma3"



# bash scripts/training/run_single_train.sh "reward_dp_agent_v7-2_no_topk_safety_score"
# bash scripts/training/run_single_train.sh "reward_dp_agent_v7-2_no_noise_aug"

