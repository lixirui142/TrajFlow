ROOT_DIR="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp"
EXP_NAME="reward_dp_agent_v3_ep_0_0"

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py \
        agent=$EXP_NAME \
        experiment_name=$EXP_NAME  \
        train_test_split=navtrain  \
        split=trainval   \
        trainer.params.max_epochs=200 \
        cache_path="${NAVSIM_EXP_ROOT}/training_cache/" \
        use_cache_without_dataset=True  \
        force_cache_computation=False

CKPT=$(python scripts/training/get_checkpoint_path.py --root "${ROOT_DIR}" --exp "${EXP_NAME}")

EVAL_EXP_NAME="${EXP_NAME}_eval"

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
        train_test_split=navtest \
        agent=$EXP_NAME \
        worker=ray_distributed \
        agent.checkpoint_path="'$CKPT'" \
        experiment_name=$EVAL_EXP_NAME