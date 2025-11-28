import os
import glob
import argparse
import sys
import re

def filter_timestamp_dirs(dir_list):
    """
    过滤列表，只保留格式为 YYYY.MM.DD.HH.mm.ss 的目录名
    例如: 2025.11.27.10.01.25
    """
    # 定义正则模式: ^ 开始, \d 数字, {n} 重复n次, \. 转义点号, $ 结束
    pattern = re.compile(r'^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$')
    
    # 返回匹配成功的目录列表
    return [d for d in dir_list if pattern.match(d)]

def get_latest_checkpoint(root_path, exp_name):
    # 1. 拼接实验根目录
    base_dir = os.path.join(root_path, exp_name)
    
    if not os.path.exists(base_dir):
        sys.stderr.write(f"Error: Experiment directory not found: {base_dir}\n")
        return None

    cand_dirs = filter_timestamp_dirs(os.listdir(base_dir))
    # print("filtered_dirs", cand_dirs)
    # 2. 获取该实验下的所有运行目录 (即时间戳目录)
    # 过滤掉非目录文件，并进行排序
    # 因为时间格式是 YYYY.MM.DD...，字符串排序等同于时间排序
    runs = sorted([d for d in cand_dirs if os.path.isdir(os.path.join(base_dir, d))])
    
    if not runs:
        sys.stderr.write(f"Error: No run directories found in {base_dir}\n")
        return None
    
    # 取最后一个，即最新的时间戳
    latest_run = runs[-1]
    
    # 3. 拼接 Checkpoint 目录
    # 注意：这里假设路径结构固定为 lightning_logs/version_0/checkpoints
    # 如果 version 可能是 version_1, version_2，这里需要额外写逻辑去动态获取 version
    ckpt_dir = os.path.join(base_dir, latest_run, "lightning_logs", "version_0", "checkpoints")
    
    if not os.path.exists(ckpt_dir):
        sys.stderr.write(f"Error: Checkpoint directory not found: {ckpt_dir}\n")
        return None

    # 4. 获取目录下所有的 .ckpt 文件
    ckpt_files = glob.glob(os.path.join(ckpt_dir, "*.ckpt"))
    
    if not ckpt_files:
        sys.stderr.write(f"Error: No .ckpt files found in {ckpt_dir}\n")
        return None

    # 5. 找到最新的模型文件
    # 使用 os.path.getmtime (最后修改时间) 来选最新的，或者是根据 epoch 数值排序
    # 这里使用修改时间最为稳妥，可以兼容 best.ckpt 或 last.ckpt
    latest_ckpt_file = max(ckpt_files, key=os.path.getmtime)
    
    return latest_ckpt_file

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp", help="Root experiment path")
    parser.add_argument("--exp", type=str, required=True, help="Experiment name (e.g., transfuser_reward_dp_v3)")
    
    args = parser.parse_args()
    
    ckpt_path = get_latest_checkpoint(args.root, args.exp)
    
    if ckpt_path:
        # 直接打印路径，方便 shell 脚本捕获
        print(ckpt_path)
    else:
        sys.exit(1)