export TRAIN_CONFIG=default_training_4lidar_gv
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v5-sn4"
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v6"
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/run_single_train.sh "reward_dp_agent_v5-sn0-1"