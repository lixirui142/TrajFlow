export TRAIN_CONFIG=default_training_4lidar_gv
CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v5-sn2"
CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v5-sn3-1"
CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/training/run_single_train.sh "reward_dp_agent_v5-sn1-1"

