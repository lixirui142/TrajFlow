#!/bin/bash

# 定义路径变量
ROOT_DIR="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp"
EXP_NAME="transfuser_reward_dp_v3"

echo "Finding latest checkpoint for ${EXP_NAME}..."

# 调用 Python 脚本并获取输出
# 假设 get_latest_ckpt.py 和这个脚本在同一目录
LATEST_CKPT=$(python scripts/evaluation/get_checkpoint_path.py --root "${ROOT_DIR}" --exp "${EXP_NAME}")


# 检查是否成功获取
if [ -z "$LATEST_CKPT" ]; then
    echo "Error: Could not find a valid checkpoint."
    exit 1
fi

# Export 到环境变量 CKPT
export CKPT="$LATEST_CKPT"

# --- 验证结果 ---
echo "----------------------------------------"
echo "Successfully exported CKPT variable:"
echo "$CKPT"
echo "----------------------------------------"

# 你可以在下面继续写你的后续逻辑，例如：
# python evaluation.py --checkpoint "$CKPT" ...