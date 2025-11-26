export TRAIN_CONFIG=default_training

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py \
        agent=diffusiondrive_agent \
        experiment_name=transfuser_reward_vad  \
        train_test_split=navtrain  \
        split=trainval   \
        trainer.params.max_epochs=100 \
        cache_path="${NAVSIM_EXP_ROOT}/training_cache/" \
        use_cache_without_dataset=True  \
        force_cache_computation=False

# export TRAIN_CONFIG=default_training_v2

# python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py \
#         agent=dp_agent \
#         experiment_name=transfuser_my_dphead_v2  \
#         train_test_split=navtrain  \
#         split=trainval   \
#         trainer.params.max_epochs=100 \
#         cache_path="${NAVSIM_EXP_ROOT}/training_cache/" \
#         use_cache_without_dataset=True  \
#         force_cache_computation=False