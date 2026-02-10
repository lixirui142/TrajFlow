export TRAIN_CONFIG=default_training

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py \
        agent=reward_dp_agent_v3 \
        experiment_name=transfuser_reward_dp_v3  \
        train_test_split=navtrain  \
        split=trainval   \
        trainer.params.max_epochs=100 \
        cache_path="${NAVSIM_EXP_ROOT}/training_cache/" \
        use_cache_without_dataset=True  \
        force_cache_computation=False

CKPT="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp/transfuser_reward_dp_v3/agent_v3.pt"

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
        train_test_split=navtest \
        agent=reward_dp_agent_v3 \
        worker=ray_distributed \
        agent.checkpoint_path=$CKPT \
        experiment_name=$EXP_NAME