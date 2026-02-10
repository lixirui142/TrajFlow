PROCESS_PATTERN="run_v7-2_2.sh"

echo "waiting '$PROCESS_PATTERN'"

# -f 选项告诉 pgrep 搜索整个命令行，而不只是进程名
# > /dev/null 是为了丢弃pgrep的标准输出（即PID列表）
while pgrep -f "$PROCESS_PATTERN" > /dev/null; do
    # 进程仍在运行，等待10秒后再次检查
    sleep 10
done

echo "'$PROCESS_PATTERN' ended"
echo "-----------------------------------"
export TRAIN_CONFIG=default_training_4lidar_gv_bs16_ep40
CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix3_decoder_only"
export TRAIN_CONFIG=default_training_4lidar_gv
CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix3_normv2"
CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix3_noise002"
# CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix3_tf_dropout"
# CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix3_scorer_sample_64"
# CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix_normv2"
# CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix_discep05"
# export TRAIN_CONFIG=default_training_4lidar_gv_bs32_ep20
# bash scripts/training/run_single_train.sh "reward_dp_agent_v7-2_inf_change"
# CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix_featv5"
# CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v6_1_add_ttc_sample_dropout"
# CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v6_1_gt_score5"
# CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v6_1_add_dropout"
# export TRAIN_CONFIG=default_training_4lidar_gv_ep20
# CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_scorer_only"