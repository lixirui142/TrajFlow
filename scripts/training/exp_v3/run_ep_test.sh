echo "Start"

ROOT_DIR="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp"
EXP_NAME="transfuser_reward_dp_v3"

CKPT=$(python scripts/training/get_checkpoint_path.py --root "${ROOT_DIR}" --exp "${EXP_NAME}")

echo $CKPT
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
        train_test_split=navtest \
        agent=reward_dp_agent_v3 \
        worker=ray_distributed \
        agent.checkpoint_path="'$CKPT'" \
        experiment_name=tmp