
ROOT_DIR="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp"
EXP_NAME="reward_dp_agent_v3_ep_0_0_fix_eval"

# CKPT=$(python scripts/evaluation/get_checkpoint_path.py --root "${ROOT_DIR}" --exp "${EXP_NAME}")

CKPT="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp/transfuser_reward_dp_v3/agent_v1.pt"

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
        train_test_split=navtest \
        agent=reward_dp_agent_v3 \
        worker=ray_distributed \
        agent.checkpoint_path=$CKPT \
        experiment_name=$EXP_NAME