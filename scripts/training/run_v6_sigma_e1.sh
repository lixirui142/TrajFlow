export TRAIN_CONFIG=default_training_4lidar_gv
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v6_sigma2_0_sn"
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v6_sigma2-5_0"
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v6_sigma3_0"

