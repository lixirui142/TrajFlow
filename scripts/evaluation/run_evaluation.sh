CKPT="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp/transfuser_reward_dp_v2/agent_v0.pt"

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
        train_test_split=navtest \
        agent=reward_dp_agent \
        worker=ray_distributed \
        agent.checkpoint_path=$CKPT \
        experiment_name=reward_dp_agent_eval