
# ROOT_DIR="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp"
# EXP_NAME="reward_dp_agent_v3_ep_fix_best_traj_sample5"

# # CKPT=$(python scripts/evaluation/get_checkpoint_path.py --root "${ROOT_DIR}" --exp "${EXP_NAME}")

# CKPT="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp/reward_dp_agent_v3_ep_fix_best_traj_sample5/ep75.ckpt"

# python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
#         train_test_split=navtest \
#         agent=reward_dp_agent_v3_ep_fix_best_traj_sample5 \
#         worker=ray_distributed \
#         agent.checkpoint_path=$CKPT \
#         experiment_name=$EXP_NAME


bash scripts/evaluation/run_single_eval_v3_exp.sh "reward_dp_agent_v3_ep_1_0"
bash scripts/evaluation/run_single_eval_v3_exp.sh "reward_dp_agent_v3_ep_1_1"
bash scripts/evaluation/run_single_eval_v3_exp.sh "reward_dp_agent_v3_ep_0_0"
bash scripts/evaluation/run_single_eval_v3_exp.sh "reward_dp_agent_v3_ep_0_1"
bash scripts/evaluation/run_single_eval_v3_exp.sh "reward_dp_agent_v3_ep_1_2"
bash scripts/evaluation/run_single_eval_v3_exp.sh "reward_dp_agent_v3_ep_0_2"
bash scripts/evaluation/run_single_eval_v3_exp.sh "reward_dp_agent_v3_ep_0_0_fix3"
bash scripts/evaluation/run_single_eval_v3_exp.sh "reward_dp_agent_v3_ep_0_0_fix4"
bash scripts/evaluation/run_single_eval_v3_exp.sh "reward_dp_agent_v3_ep_0_1_fix2"
bash scripts/evaluation/run_single_eval_v3_exp.sh "reward_dp_agent_v3_ep_fix_best"
bash scripts/evaluation/run_single_eval_v3_exp.sh "reward_dp_agent_v3_ep_fix_best_traj_sample5"
bash scripts/evaluation/run_single_eval_v3_exp.sh "reward_dp_agent_v3_ep_fix_best_minlr1e-4"
bash scripts/evaluation/run_single_eval_v3_exp.sh "reward_dp_agent_v3_ep_fix_best_loss_weight_clean"