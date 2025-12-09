# PROCESS_PATTERN="run_cur_exp_all.sh"

# echo "waiting '$PROCESS_PATTERN'"

# # -f 选项告诉 pgrep 搜索整个命令行，而不只是进程名
# # > /dev/null 是为了丢弃pgrep的标准输出（即PID列表）
# while pgrep -f "$PROCESS_PATTERN" > /dev/null; do
#     # 进程仍在运行，等待10秒后再次检查
#     sleep 10
# done

# echo "'$PROCESS_PATTERN' ended"
# echo "-----------------------------------"

export TRAIN_CONFIG=default_training_bs32_ep200

CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/exp_v3/run_one_exp.sh "fix_best_debug"
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/exp_v3/run_one_exp.sh "fix_best_loss_weight_clean"
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/training/exp_v3/run_one_exp.sh "fix_best"
# bash scripts/training/run_cur_exp_fix_best_traj_sample5.sh
# bash scripts/training/reward_dp_agent_v3_ep_fix_best_minlr1e-4.sh


# bash scripts/training/reward_dp_agent_v3_ep_fix_best_loss_weight_clean.sh
