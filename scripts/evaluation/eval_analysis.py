import argparse
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm

# 定义默认需要分析的 metric 列表
DEFAULT_METRICS = [
    'no_at_fault_collisions',
    'drivable_area_compliance',
    'ego_progress',
    'time_to_collision_within_bound',
    'comfort',
    'driving_direction_compliance',
    'score'
]

def analyze_results_optimized(full_results, metrics):
    """
    核心计算逻辑：计算不同参数范围下的 Metric 平均值
    """
    num_params = 20
    params = np.linspace(0.9, 1.0, num_params)
    param_labels = [f"{p:.3f}" for p in params]
    
    # 初始化累加器
    score_sums = {m: {False: np.zeros((num_params, num_params)), True: np.zeros((num_params, num_params))} for m in metrics}
    score_counts = {m: {False: np.zeros((num_params, num_params)), True: np.zeros((num_params, num_params))} for m in metrics}

    # --- 最外层循环：遍历所有场景 ---
    print("Analyzing scenarios...")
    for scenario in tqdm(full_results, desc="Processing Scenarios"):
        traj_list = scenario["traj_score_list"]
        
        # GT 数据是前 21 个
        gt_data_list = traj_list[:-1] 
        
        # 模型打分
        last_item = traj_list[-1]
        if isinstance(last_item, dict) and "score" in last_item:
            pred_scores = last_item["score"]
        else:
            continue
            
        if len(pred_scores) < 21:
            continue
            
        pred_scores_np = np.array(pred_scores) 
        anchor_score = pred_scores_np[20]
        anchor_idx = 20

        # --- 内层循环 ---
        for j in range(num_params): # Min Index
            for i in range(j, num_params): # Max Index
                
                # 情况 A: No Anchor
                current_slice = pred_scores_np[j : i+1]
                best_rel_idx = np.argmax(current_slice)
                best_idx_no_anchor = j + best_rel_idx
                
                # 情况 B: With Anchor
                if anchor_score > pred_scores_np[best_idx_no_anchor]:
                    best_idx_with_anchor = anchor_idx
                else:
                    best_idx_with_anchor = best_idx_no_anchor
                
                # 更新所有 Metric
                for metric in metrics:
                    val_no = gt_data_list[best_idx_no_anchor].get(metric, 0.0)
                    val_with = gt_data_list[best_idx_with_anchor].get(metric, 0.0)
                    
                    score_sums[metric][False][i, j] += val_no
                    score_sums[metric][True][i, j] += val_with
                    score_counts[metric][False][i, j] += 1
                    score_counts[metric][True][i, j] += 1

    # --- 生成 DataFrame ---
    final_tables = {}
    for metric in metrics:
        final_tables[metric] = {}
        for use_anchor in [False, True]:
            with np.errstate(divide='ignore', invalid='ignore'):
                avg_matrix = score_sums[metric][use_anchor] / score_counts[metric][use_anchor]
            
            df = pd.DataFrame(avg_matrix, index=param_labels, columns=param_labels)
            final_tables[metric][use_anchor] = df
            
    return final_tables

def analyze(traj_path):
    # 路径检查
    if not os.path.exists(traj_path):
        print(f"Error: File not found at {traj_path}")
        return

    print(f"Loading data from {traj_path}...")
    with open(traj_path, "rb") as f:
        full_results = pickle.load(f)

    # 执行核心计算
    analysis_results = analyze_results_optimized(full_results, DEFAULT_METRICS)

    # --------------------------------------------------------------------------------
    # 保存结果与绘图
    # --------------------------------------------------------------------------------
    output_dir = os.path.dirname(os.path.abspath(traj_path))
    output_dir = os.path.join(output_dir, "analysis")
    os.makedirs(output_dir, exist_ok=True)
    
    output_filename = os.path.join(output_dir, "metric_analysis_results.xlsx")

    # 如果存在旧文件则删除，防止写入冲突
    if os.path.exists(output_filename):
        try:
            os.remove(output_filename)
        except PermissionError:
            print(f"Error: Permission denied when deleting {output_filename}. Is the file open?")
            return

    print(f"Generating plots to {output_dir} and saving Excel...")
    
    with pd.ExcelWriter(output_filename, engine='openpyxl') as writer:
        for metric in DEFAULT_METRICS:
            
            # --- 步骤 A: 计算当前 Metric 的全局动态范围 (Robust Range) ---
            df_no = analysis_results[metric][False]
            df_with = analysis_results[metric][True]
            
            # 提取有效数值 (去除 NaN)
            vals_no = df_no.values.flatten()
            vals_with = df_with.values.flatten()
            all_vals = np.concatenate([vals_no, vals_with])
            all_vals = all_vals[~np.isnan(all_vals)] 

            # 计算 vmin, vmax
            if metric == "score":
                # 特殊处理 score
                vmin_dynamic = 0.88
                vmax_dynamic = 0.91
            elif len(all_vals) > 0:
                # 2% - 98% 分位数
                vmin_dynamic = np.percentile(all_vals, 2)
                vmax_dynamic = np.percentile(all_vals, 98)
                
                # 防止范围过小
                if vmax_dynamic - vmin_dynamic < 0.02:
                    v_mean = (vmax_dynamic + vmin_dynamic) / 2
                    vmin_dynamic = max(0, v_mean - 0.01)
                    vmax_dynamic = min(1, v_mean + 0.01)
            else:
                vmin_dynamic, vmax_dynamic = 0.0, 1.0

            print(f"Metric: {metric:30} | Range: [{vmin_dynamic:.4f}, {vmax_dynamic:.4f}]")

            # --- 步骤 B: 绘图 ---
            for use_anchor in [False, True]:
                df = analysis_results[metric][use_anchor]
                
                anchor_str = "With_Anchor" if use_anchor else "No_Anchor"
                # Sheet name 限制 31 字符
                sheet_name = f"{metric[:15]}_{anchor_str[:10]}"
                
                # 1. 保存 Excel
                df.to_excel(writer, sheet_name=sheet_name)
                
                # 2. 绘制热力图
                plt.figure(figsize=(10, 8))
                
                ax = sns.heatmap(df, 
                                cmap="RdYlGn", 
                                vmin=vmin_dynamic, 
                                vmax=vmax_dynamic, 
                                annot=False,  
                                cbar_kws={'label': 'Metric Score'})
                
                title_str = f"Metric: {metric} ({anchor_str.replace('_', ' ')})\n"
                title_str += f"Range: [{vmin_dynamic:.3f} - {vmax_dynamic:.3f}]"
                plt.title(title_str)
                plt.xlabel("Param Range Min")
                plt.ylabel("Param Range Max")
                
                plt.tight_layout()
                
                # ★★★ 修复了这里的文件名逻辑 ★★★
                # 之前缺少 f-string，导致文件名无法解析变量
                img_name = os.path.join(output_dir, f"heatmap_{metric}_{anchor_str}.png")
                
                plt.savefig(img_name)
                plt.close()

    print(f"分析完成！")
    print(f"表格已保存为: {output_filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_path", type=str, required=True, help="Path to the full_results.pkl file")
    
    args = parser.parse_args()
    
    analyze(args.result_path)