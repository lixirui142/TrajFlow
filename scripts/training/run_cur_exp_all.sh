# PROCESS_PATTERN="run_cur_exp.sh"

# echo "waiting '$PROCESS_PATTERN'"

# # -f 选项告诉 pgrep 搜索整个命令行，而不只是进程名
# # > /dev/null 是为了丢弃pgrep的标准输出（即PID列表）
# while pgrep -f "$PROCESS_PATTERN" > /dev/null; do
#     # 进程仍在运行，等待10秒后再次检查
#     sleep 10
# done

# echo "'$PROCESS_PATTERN' ended"
# echo "-----------------------------------"
bash scripts/training/run_cur_exp_fix2.sh
bash scripts/training/run_cur_exp_fix3.sh
bash scripts/training/run_cur_exp_fix4.sh
bash scripts/training/run_cur_exp_0_1_fix2.sh

bash scripts/training/run_cur_exp_fix2_bs32.sh
bash scripts/training/run_cur_exp_fix2_bs16_ep400.sh


