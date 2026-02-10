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
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix3_decoder_only_v2"
export TRAIN_CONFIG=default_training_4lidar_gv
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix3_encv8_v2"
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix4"
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix3_scorer_dropout_fix"
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix3_trajs10"
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix_lidarcat_bevlast"
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix_noise02"
# export TRAIN_CONFIG=default_training_4lidar_gv_bs16_ep200

# bash scripts/training/run_single_train.sh "reward_dp_agent_v6_1_ad"

# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v6_1_ad_conti_nc_abl2"
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v6_1_ad_conti_nc_abl4"
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v6_1_ad_16384"
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_fix_conti_nc"

# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v6_1_gt_score4_recompute_score"
# export TRAIN_CONFIG=default_training_4lidar_gv_ep20
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_scorer_only2"
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v6_1_sample_sigma04"
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v6_1_add_ttc_sample"
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v7-1_normfix2_add_ttc_sample"

