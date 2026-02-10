CKPT="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp/training_dp_agent/dp_agent_v0"

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
        train_test_split=navtest \
        agent=diffusiondrive_agent \
        worker=ray_distributed \
        agent.checkpoint_path=$CKPT \
        experiment_name=dp_agent_eval