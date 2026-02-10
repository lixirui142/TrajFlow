import argparse
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm

# ==============================================================================
# 配置区域 (Configuration)
# ==============================================================================

# 默认需要分析的 Metric
DEFAULT_METRICS = [
    'no_at_fault_collisions',
    'drivable_area_compliance',
    'ego_progress',
    'time_to_collision_within_bound',
    'comfort',
    'driving_direction_compliance',
    'score'
]

# 每组轨迹的数量 (生成参数组)
GROUP_SIZE = 20

# 定义需要分析的组组合 (Group Split)
# 格式: 元组列表，每个元组包含要合并计算的组索引。
# 索引 k (0 <= k < K) 对应第 k 组生成的20条轨迹。
# 索引 -1 对应最后一条 Anchor 轨迹。
# 例如: [(0,), (0, -1)] 复现了之前的 (No Anchor, With Anchor) 逻辑
# 如果你有 K=2 组生成数据，想对比 "组0", "组1", "组0+组1+Anchor"，可以配置:
# GROUP_SPLIT = [(0,), (1,), (0, 1, -1)]
GROUP_SPLIT = [
    (0,),
    (1,),
    (-1,),
    (0,1),
    (0,-1),
    (1,-1),
    (0,1,-1)
]

# ==============================================================================
# 核心逻辑
# ==============================================================================

def analyze_results_grouped(full_results, metrics, group_splits):
    """
    基于 Group Split 的核心分析逻辑
    """
    num_params = GROUP_SIZE
    params = np.linspace(0.9, 1.0, num_params)
    param_labels = [f"{p:.3f}" for p in params]
    
    # 结果容器
    # 结构: results[metric][split_name] = DataFrame
    final_tables = {}
    for m in metrics:
        final_tables[m] = {}

    # 初始化累加器
    # 结构: accumulators[metric][split_index] = np.zeros((20, 20))
    # 使用 split 的字符串形式或索引作为 key
    split_keys = [str(split) for split in group_splits]
    
    score_sums = {m: {k: np.zeros((num_params, num_params)) for k in split_keys} for m in metrics}
    score_counts = {m: {k: np.zeros((num_params, num_params)) for k in split_keys} for m in metrics}

    print("Analyzing scenarios...")
    for scenario in tqdm(full_results, desc="Processing Scenarios"):
        traj_list = scenario["traj_score_list"]
        
        # 1. 解析数据
        # 假设总长度是 20*K + 1
        total_trajs = len(traj_list) - 1 # 减去最后的 score dict
        
        # GT 数据列表 (所有轨迹)
        gt_data_list = traj_list[:-1] 
        
        # 模型打分
        last_item = traj_list[-1]
        if isinstance(last_item, dict) and "score" in last_item:
            pred_scores = last_item["score"] # List of floats
        else:
            continue
            
        if len(pred_scores) != total_trajs:
            # 简单的长度校验，如果不匹配可能数据有问题，跳过
            # print(f"Warning: Score length {len(pred_scores)} != Traj length {total_trajs}")
            # continue 
            pass # 暂时容忍，只要索引不越界即可

        pred_scores_np = np.array(pred_scores)

        # 2. 预先计算每组的索引范围
        # K 是生成组的数量
        K = (total_trajs - 1) // GROUP_SIZE 
        
        # 构建组索引映射: group_idx -> list of real indices
        group_indices_map = {}
        for k in range(K):
            start = k * GROUP_SIZE
            end = (k + 1) * GROUP_SIZE
            group_indices_map[k] = list(range(start, end))
        
        # Anchor (index -1 or total_trajs-1)
        anchor_real_idx = total_trajs - 1
        group_indices_map[-1] = [anchor_real_idx] # 负数索引映射到实际位置

        # --- 遍历每一种 Group Split 配置 ---
        for split_cfg in group_splits:
            split_key = str(split_cfg)
            
            # 确定当前 Split 包含哪些组
            # 例如 split_cfg = (0, -1) -> groups = [0, -1]
            groups_in_split = split_cfg
            
            # 优化：我们不需要在最内层循环里反复做这件事
            # 我们只需要知道，对于当前的 split，在给定的 range_min(j) 和 range_max(i) 下
            # 哪些 轨迹索引 是有效的候选者。
            
            # 参数范围循环
            for j in range(num_params): # Min Index (对应参数 0.9...1.0)
                for i in range(j, num_params): # Max Index
                    
                    candidate_indices = []
                    candidate_scores = []
                    
                    # 遍历配置中的每个组
                    for g_idx in groups_in_split:
                        if g_idx == -1:
                            # Anchor 不受参数范围限制，总是被包含
                            real_idx = group_indices_map[-1][0]
                            if real_idx < len(pred_scores_np):
                                candidate_indices.append(real_idx)
                                candidate_scores.append(pred_scores_np[real_idx])
                        else:
                            # 普通生成组 (如第0组)，受参数范围限制
                            # 第 g_idx 组的第 x 个参数对应的索引是: g_idx * 20 + x
                            # 我们只取参数索引在 [j, i] 范围内的
                            base = g_idx * GROUP_SIZE
                            # 局部切片 [j : i+1]
                            # 全局索引范围 [base+j : base+i+1]
                            start_global = base + j
                            end_global = base + i + 1
                            
                            # 边界检查
                            if start_global < len(pred_scores_np):
                                # 这里的切片处理比逐个append快
                                # 但为了混合不同组，我们需要把 score 和 index 都记下来
                                valid_len = min(end_global, len(pred_scores_np)) - start_global
                                if valid_len > 0:
                                    indices = np.arange(start_global, start_global + valid_len)
                                    scores = pred_scores_np[start_global : start_global + valid_len]
                                    
                                    candidate_indices.extend(indices)
                                    candidate_scores.extend(scores)
                    
                    # 在候选池中找最佳
                    if not candidate_indices:
                        continue
                        
                    # argmax
                    best_local_idx = np.argmax(candidate_scores)
                    best_global_idx = candidate_indices[best_local_idx]
                    
                    # 记录数据
                    for metric in metrics:
                        val = gt_data_list[best_global_idx].get(metric, 0.0)
                        score_sums[metric][split_key][i, j] += val
                        score_counts[metric][split_key][i, j] += 1

    # 计算平均值
    for m in metrics:
        for split_cfg in group_splits:
            split_key = str(split_cfg)
            with np.errstate(divide='ignore', invalid='ignore'):
                avg_matrix = score_sums[m][split_key] / score_counts[m][split_key]
            
            df = pd.DataFrame(avg_matrix, index=param_labels, columns=param_labels)
            final_tables[m][split_key] = df
            
    return final_tables

def analyze(traj_path, group_splits=GROUP_SPLIT):
    # 路径检查
    if not os.path.exists(traj_path):
        print(f"Error: File not found at {traj_path}")
        return

    print(f"Loading data from {traj_path}...")
    with open(traj_path, "rb") as f:
        full_results = pickle.load(f)

    # 执行核心计算
    analysis_results = analyze_results_grouped(full_results, DEFAULT_METRICS, group_splits)

    # --------------------------------------------------------------------------------
    # 保存结果与绘图
    # --------------------------------------------------------------------------------
    output_dir = os.path.dirname(os.path.abspath(traj_path))
    output_dir = os.path.join(output_dir, "analysis_grouped") # 改个名字区分一下
    os.makedirs(output_dir, exist_ok=True)
    
    output_filename = os.path.join(output_dir, "metric_analysis_grouped.xlsx")

    if os.path.exists(output_filename):
        try:
            os.remove(output_filename)
        except PermissionError:
            print(f"Error: Permission denied when deleting {output_filename}.")
            return

    print(f"Generating plots to {output_dir} and saving Excel...")
    
    with pd.ExcelWriter(output_filename, engine='openpyxl') as writer:
        for metric in DEFAULT_METRICS:
            
            # --- 1. 计算全局动态范围 (所有 Split 配置的数据合在一起算) ---
            all_vals = []
            for split_cfg in group_splits:
                key = str(split_cfg)
                df = analysis_results[metric][key]
                vals = df.values.flatten()
                all_vals.append(vals[~np.isnan(vals)])
            
            if all_vals:
                all_vals = np.concatenate(all_vals)
            else:
                all_vals = np.array([])

            # 计算 vmin, vmax
            if metric == "score":
                vmin_dynamic = 0.88
                vmax_dynamic = 0.91
            elif len(all_vals) > 0:
                vmin_dynamic = np.percentile(all_vals, 2)
                vmax_dynamic = np.percentile(all_vals, 98)
                if vmax_dynamic - vmin_dynamic < 0.02:
                    v_mean = (vmax_dynamic + vmin_dynamic) / 2
                    vmin_dynamic = max(0, v_mean - 0.01)
                    vmax_dynamic = min(1, v_mean + 0.01)
            else:
                vmin_dynamic, vmax_dynamic = 0.0, 1.0

            print(f"Metric: {metric:30} | Range: [{vmin_dynamic:.4f}, {vmax_dynamic:.4f}]")

            # --- 2. 保存 Excel (同一个 Metric 在一个 Sheet，不同 Split 上下排列) ---
            # 为了美观，我们需要在一个 Sheet 里不断 append
            # Pandas 的 ExcelWriter 不支持 append 模式写入同一个 Sheet
            # 所以我们需要先把所有 dataframe 拼成一个大的 dataframe，中间加空行
            
            combined_rows = []
            
            for split_cfg in group_splits:
                key = str(split_cfg)
                df = analysis_results[metric][key]
                
                # 添加标题行 (使用 MultiIndex 或者简单的字符串占位)
                # 这里为了简单，构造一个只有标题的 Series 插入
                header_row = pd.DataFrame({df.columns[0]: [f"Config: {key}"]}, index=["Header"])
                
                # 实际上直接在 df 上方加个标题比较麻烦，我们采用简单的策略：
                # 把 df 写入 writer 时指定 startrow
                pass # 逻辑移到下面写入阶段

            # Excel 写入逻辑 (使用 startrow 控制位置)
            sheet_name = metric[:31] # Excel 限制
            row_pointer = 0
            
            for split_cfg in group_splits:
                key = str(split_cfg)
                df = analysis_results[metric][key]
                
                # 写标题
                writer.book.create_sheet(sheet_name) if sheet_name not in writer.book.sheetnames else None
                worksheet = writer.sheets[sheet_name]
                worksheet.cell(row=row_pointer + 1, column=1, value=f"Configuration: {key}")
                
                # 写数据
                df.to_excel(writer, sheet_name=sheet_name, startrow=row_pointer + 1)
                
                # 更新指针 (数据行数 + Header + 索引 + 空行间隔)
                row_pointer += len(df) + 2 + 2 

            # --- 3. 绘制热力图 (每个 Split 一张图) ---
            for split_cfg in group_splits:
                key = str(split_cfg)
                df = analysis_results[metric][key]
                
                plt.figure(figsize=(10, 8))
                
                ax = sns.heatmap(df, 
                                cmap="RdYlGn", 
                                vmin=vmin_dynamic, 
                                vmax=vmax_dynamic, 
                                annot=False,  
                                cbar_kws={'label': 'Metric Score'})
                
                # 文件名安全处理 (把元组的特殊字符换掉)
                safe_key_str = key.replace(' ', '').replace('(', '').replace(')', '').replace(',', '_').strip('_')
                if safe_key_str == '0_': safe_key_str = '0' # (0,) case
                
                title_str = f"Metric: {metric}\nSplit Config: {key}\n"
                title_str += f"Range: [{vmin_dynamic:.3f} - {vmax_dynamic:.3f}]"
                plt.title(title_str)
                plt.xlabel("Param Range Min")
                plt.ylabel("Param Range Max")
                
                plt.tight_layout()
                
                img_name = os.path.join(output_dir, f"heatmap_{metric}_{safe_key_str}.png")
                
                plt.savefig(img_name)
                plt.close()

    print(f"分析完成！")
    print(f"表格已保存为: {output_filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_path", type=str, required=True, help="Path to the full_results.pkl file")
    # 可以在命令行扩展 group split 配置，这里暂时用默认
    
    args = parser.parse_args()
    
    analyze(args.result_path)