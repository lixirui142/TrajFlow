#!/bin/bash

export TRAIN_CONFIG=default_training_v2

echo "=== Epochs: 200 ==="

# 错误修正：Bash 循环不使用 [ ] 和 :，且必须以 do / done 结尾
for i in 0 1; do
    for j in 0 1 2; do
        # 构建 ID，例如 "0_0", "0_1"
        CURRENT_ID="${i}_${j}"
        
        echo "=== Launching Experiment ID: ${CURRENT_ID} ==="
        
        # 错误修正：必须把 CURRENT_ID 传给脚本，否则 $1 是空的
        bash scripts/training/exp_v3/run_one_exp.sh "$CURRENT_ID"
    done
done

export TRAIN_CONFIG=default_training

echo "=== Epochs: 100 ==="

for i in 0 1; do
    for j in 0 1 2; do
        # 构建 ID，例如 "0_0", "0_1"
        CURRENT_ID="${i}_${j}"
        
        echo "=== Launching Experiment ID: ${CURRENT_ID} ==="
        
        # 错误修正：必须把 CURRENT_ID 传给脚本，否则 $1 是空的
        bash scripts/training/exp_v3/run_one_exp.sh "$CURRENT_ID"
    done
done
