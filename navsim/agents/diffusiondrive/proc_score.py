import numpy as np
import torch
import pickle
from scipy.spatial.distance import cdist
from tqdm import tqdm

# --- 保持工具函数不变 ---
def calculate_distance_matrix(trajectories):
    N, k, d = trajectories.shape
    flat_trajs = trajectories[:,:,:2].reshape(N, -1)
    dists = cdist(flat_trajs, flat_trajs, metric='euclidean')
    return dists

def get_weight_matrix_torch(dists, sigma, device):
    dists_tensor = torch.tensor(dists, dtype=torch.float32, device=device)
    if sigma <= 0: raise ValueError("Sigma must be positive.")
    weights = torch.exp(-(dists_tensor ** 2) / (2 * (sigma ** 2)))
    row_sums = weights.sum(dim=1, keepdim=True)
    row_sums[row_sums == 0] = 1e-10
    normalized_weights = weights / row_sums
    return normalized_weights


def calculate_expected_nc_batch(reward_pack, trajectories, sigma=2.0, p=0.5, device='cuda', take_min = False):
    """
    计算分数的期望值 (Expectation).
    Model: Score = (1-p) * original + p * weighted_neighbor_average
    """
    print(f"1. Pre-calculating Distance and Weights on {device}...")
    # 1. 计算距离 (CPU)
    dists = calculate_distance_matrix(trajectories)
    
    # 2. 计算权重矩阵 (GPU) -> Shape: (8192, 8192)
    # weights[i, j] 表示如果轨迹 i 发生跳变，它变成轨迹 j 的概率
    weights = get_weight_matrix_torch(dists, sigma, device)
    
    print("2. Stacking scores into a batch tensor...")
    pack_keys = list(reward_pack.keys())
    
    # 提取 pdm_score, 堆叠成 (M, N) = (100000, 8192)
    all_scores_list = [reward_pack[k]["no_at_fault_collisions"] for k in pack_keys]
    # S_original: (M, N)
    all_scores_tensor = torch.tensor(np.stack(all_scores_list), dtype=torch.float32, device=device)
    
    print(f"3. Calculating Expectations (Batch Size: {len(all_scores_list)})...")
    
    # 3. 计算“跳变”后的期望分数 (即邻域加权平均)
    # neighbor_expectations = S * W^T
    neighbor_expectations = all_scores_tensor @ weights.T
    
    # 4. 计算总期望值
    # E[S] = (1-p) * S_original + p * E[S_neighbor]
    # 这里直接利用 Tensor 的广播机制和矢量运算
    final_expected_scores = (1 - p) * all_scores_tensor + p * neighbor_expectations
    
    # 注意：这里去掉了之前的 erosion (min操作)，因为你现在求的是统计学意义上的期望。
    # 如果你仍然希望期望值“不超过原始值”（即保守估计），可以取消下面这行的注释：
    if take_min:
        final_expected_scores = torch.min(final_expected_scores, all_scores_tensor)

    print("4. Writing results back to dictionary...")
    final_scores_np = final_expected_scores.cpu().numpy()
    
    # 构造新 Key，建议清晰标记参数
    new_key_name = "no_at_fault_collisions"
    
    for i, k in enumerate(tqdm(pack_keys)):
        reward_pack[k][new_key_name] = final_scores_np[i]
        
    return reward_pack

# --- 修改后的核心处理函数 ---

def calculate_expected_scores_batch(reward_pack, trajectories, sigma=2.0, p=0.5, device='cuda', take_min = False):
    """
    计算分数的期望值 (Expectation).
    Model: Score = (1-p) * original + p * weighted_neighbor_average
    """
    print(f"1. Pre-calculating Distance and Weights on {device}...")
    # 1. 计算距离 (CPU)
    dists = calculate_distance_matrix(trajectories)
    
    # 2. 计算权重矩阵 (GPU) -> Shape: (8192, 8192)
    # weights[i, j] 表示如果轨迹 i 发生跳变，它变成轨迹 j 的概率
    weights = get_weight_matrix_torch(dists, sigma, device)
    
    print("2. Stacking scores into a batch tensor...")
    pack_keys = list(reward_pack.keys())
    
    # 提取 pdm_score, 堆叠成 (M, N) = (100000, 8192)
    all_scores_list = [reward_pack[k]["pdm_score"] for k in pack_keys]
    # S_original: (M, N)
    all_scores_tensor = torch.tensor(np.stack(all_scores_list), dtype=torch.float32, device=device)
    
    print(f"3. Calculating Expectations (Batch Size: {len(all_scores_list)})...")
    
    # 3. 计算“跳变”后的期望分数 (即邻域加权平均)
    # neighbor_expectations = S * W^T
    neighbor_expectations = all_scores_tensor @ weights.T
    
    # 4. 计算总期望值
    # E[S] = (1-p) * S_original + p * E[S_neighbor]
    # 这里直接利用 Tensor 的广播机制和矢量运算
    final_expected_scores = (1 - p) * all_scores_tensor + p * neighbor_expectations
    
    # 注意：这里去掉了之前的 erosion (min操作)，因为你现在求的是统计学意义上的期望。
    # 如果你仍然希望期望值“不超过原始值”（即保守估计），可以取消下面这行的注释：
    if take_min:
        final_expected_scores = torch.min(final_expected_scores, all_scores_tensor)

    print("4. Writing results back to dictionary...")
    final_scores_np = final_expected_scores.cpu().numpy()
    
    # 构造新 Key，建议清晰标记参数
    new_key_name = f"pdm_score_expected_p{p}_sigma{sigma}"
    new_key_name = new_key_name.replace(".", "d")
    
    for i, k in enumerate(tqdm(pack_keys)):
        reward_pack[k][new_key_name] = final_scores_np[i]
        
    return reward_pack

def compute_optimal(rewards, optimal_thresh = 0.3):
    # 获取原始数据 (假设是 numpy array)
    pdm_scores = rewards["pdm_score"]
    ttc_scores = rewards["time_to_collision_within_bound"]
    
    # 初始化 optimal 数组，默认全为 0
    # shape 应该为 (8192,)
    optimal_result = np.zeros_like(pdm_scores)
    
    # --- 步骤 1: 筛选 ---
    # 条件: pdm_score != 0 且 time_to_collision_within_bound != 0
    valid_mask = (pdm_scores != 0) & (ttc_scores != 0)
    
    # 获取满足条件的轨迹的索引 (全局索引)
    valid_indices = np.where(valid_mask)[0]
    
    # 只有当存在有效轨迹时才进行 Top 30% 计算
    if len(valid_indices) > 0:
        # 获取有效轨迹对应的 pdm 分数用于排序
        valid_pdm_values = pdm_scores[valid_indices]
        
        # --- 步骤 2: 计算 Top 30% ---
        # 计算需要选取的数量 (向下取整)
        k = int(len(valid_indices) * optimal_thresh)
        
        if k > 0:
            # np.argsort 返回的是从小到大的索引
            # 我们需要 Top (分数最高的)，所以取最后 k 个
            sorted_local_args = np.argsort(valid_pdm_values)
            top_local_args = sorted_local_args[-k:] 
            
            # --- 步骤 3: 映射回全局索引并赋值 ---
            # 找到这些 Top 轨迹在原始数组中的位置
            top_global_indices = valid_indices[top_local_args]
            
            # 标记为 1
            optimal_result[top_global_indices] = 1
    rewards["optimal"] = optimal_result

def proc_reward(self, reward_pack, safe_ep_norm = False, score_norm = False, score_above = None, score_smooth_p = 0., score_smooth_sigma = 2.0, score_smooth_min = False, ttc_to_nc = False, compute_v1_score = False, nc_smooth_p = 0.0, nc_smooth_sigma = 2.0, nc_smooth_min = False, disc_ep_thresh = None, optimal_thresh = None):
    print("Processing Reward Dict!")
    if score_smooth_p > 0.:
        reward_pack = calculate_expected_scores_batch(
            reward_pack, 
            self.raw_traj_list, 
            sigma=score_smooth_sigma, 
            p=score_smooth_p,
            take_min = score_smooth_min
        )
    if compute_v1_score:
        assert self.pdm_score_key == "pdm_score_v1", "v1 score computed but not used"
    for reward_dict in tqdm(reward_pack.values()):
        if compute_v1_score:
            nscore = (
                reward_dict["no_at_fault_collisions"]  * reward_dict["drivable_area_compliance"] *
                (5 * reward_dict["time_to_collision_within_bound"] +        # 权重 5
                5 * reward_dict["ego_progress"]  +        # 权重 5
                2 * reward_dict["history_comfort"] )          # 权重 2
            ) / 12
            reward_dict["pdm_score_v1"] = nscore
        score = reward_dict[self.pdm_score_key]
        if score_above is not None:
            reward_dict["traj_mask"] = reward_dict[self.pdm_score_key] > score_above
        if score_norm:
            reward_dict[self.pdm_score_key] = score / score.max()
        if safe_ep_norm:
            ep = reward_dict["ego_progress"]
            ttc = reward_dict["time_to_collision_within_bound"]
            ep[ttc == 0] = 0.
            reward_dict["safe_ego_progress_normed"] = ep / ep.max()
        if disc_ep_thresh is not None:
            ep = reward_dict["ego_progress"] * reward_dict["time_to_collision_within_bound"]
            reward_dict["ego_progress_disc"] = ep > disc_ep_thresh
        if ttc_to_nc:
            nc = reward_dict["no_at_fault_collisions"]
            nc[nc == 0.5] = 0.0
            ttc = reward_dict["time_to_collision_within_bound"]
            ttc_mask = np.logical_and(nc == 1.0, ttc == 0.0)
            nc[ttc_mask] = 0.5
        if optimal_thresh is not None:
            compute_optimal(reward_dict, optimal_thresh=optimal_thresh)

    if nc_smooth_p > 0.:
        reward_pack = calculate_expected_nc_batch(
            reward_pack, 
            self.raw_traj_list, 
            sigma=nc_smooth_sigma, 
            p=nc_smooth_p,
            take_min = nc_smooth_min
        )
    return reward_pack

# import numpy as np
# import pickle
# from scipy.spatial.distance import cdist
# from tqdm import tqdm

# def calculate_distance_matrix(trajectories):
#     N, k, d = trajectories.shape
#     flat_trajs = trajectories[:,:,:2].reshape(N, -1)
#     dists = cdist(flat_trajs, flat_trajs, metric='euclidean')
#     return dists

# def batch_process_safety_scores(all_scores, dists, sigma=2.0, batch_size=10):
#     """
#     Batch 处理函数。
    
#     Args:
#         all_scores: (Total, N) 所有场景的初始分数矩阵
#         dists: (N, N) 距离矩阵
#         sigma: 高斯带宽
#         batch_size: 每次处理多少个场景（显存/内存允许的情况下越大越快，建议 10-50 之间）
    
#     Returns:
#         all_new_scores: (Total, N) 计算后的分数
#     """
#     num_samples, N = all_scores.shape
    
#     # 1. 预计算基础高斯权重 (N, N)
#     # 这是一个固定的矩阵，不需要在循环里重复算
#     base_weights = np.exp(-(dists ** 2) / (2 * (sigma ** 2)))
    
#     # 准备输出容器
#     all_new_scores = np.zeros_like(all_scores)
    
#     # 预先创建一个单位矩阵掩码 (N, N)，用于广播
#     eye_mask = np.eye(N, dtype=bool)
    
#     # 2. 按 Batch 循环处理
#     # 相比原来的 Python 循环 10万次，这里只循环 100000/batch_size 次
#     for i in tqdm(range(0, num_samples, batch_size), desc="Batch Processing"):
#         # 获取当前 batch 的分数: (B, N)
#         batch_scores = all_scores[i : i + batch_size]
#         current_bs = batch_scores.shape[0] # 处理最后一个 batch 可能不足 batch_size
        
#         # --- 核心向量化逻辑 ---
        
#         # A. 生成条件 Mask: (B, N, N)
#         # 逻辑: scores[j] < scores[i]
#         # batch_scores[:, None, :] 是 (B, 1, N) -> 代表 j (列)
#         # batch_scores[:, :, None] 是 (B, N, 1) -> 代表 i (行)
#         # 结果广播为 (B, N, N)
#         mask = batch_scores[:, None, :] < batch_scores[:, :, None]
        
#         # B. 强制包含自己 (单位矩阵)
#         # 将 (N, N) 的 eye_mask 广播到 (B, N, N) 并进行 OR 运算
#         mask = mask | eye_mask[None, :, :]
        
#         # C. 应用 Mask 到权重
#         # base_weights (1, N, N) * mask (B, N, N) -> (B, N, N)
#         masked_weights = base_weights[None, :, :] * mask
        
#         # D. 计算加权平均
#         # 分母: 对 j 求和 -> (B, N)
#         denom = masked_weights.sum(axis=2)
        
#         # 分子: sum(w_ij * s_j) -> (B, N)
#         # 利用矩阵乘法加速: (B, N, N) @ (B, N, 1) -> (B, N, 1)
#         numer = (masked_weights @ batch_scores[:, :, None]).squeeze(-1)
        
#         new_scores = numer / denom
        
#         # E. 归一化 (Max Normalization)
#         # max_val: (B, 1)
#         max_vals = new_scores.max(axis=1, keepdims=True)
#         max_vals = np.maximum(max_vals, 0.5) # 限制最小值为 0.5
        
#         all_new_scores[i : i + batch_size] = new_scores / max_vals
        
#     return all_new_scores

# if __name__ == "__main__":
    
#     reward_pack_path = "/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/dataset/traj_pdm_v2/ori/navtrain_8192_density_score_normed.pkl"
#     traj_list_path = "/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/gtrs/traj_final/8192.npy"

#     print("Loading data...")
#     with open(reward_pack_path, "rb") as f:
#         reward_pack = pickle.load(f)

#     traj_list = np.load(traj_list_path)
    
#     # 1. 计算距离矩阵 (N, N)
#     print("Calculating distance matrix...")
#     dists = calculate_distance_matrix(traj_list)

#     # 2. 数据准备：将字典转换为 Numpy 矩阵
#     print("Preparing data tensors...")
#     keys = list(reward_pack.keys())
#     num_samples = len(keys)
#     N = traj_list.shape[0] # 8192
    
#     # 预分配大矩阵 (M, N)
#     all_nc = np.zeros((num_samples, N), dtype=np.float32)
#     all_ttc = np.zeros((num_samples, N), dtype=np.float32)
    
#     # 快速填充矩阵 (这一步依然需要遍历一次字典，但只是简单的赋值，很快)
#     for idx, token in enumerate(keys):
#         all_nc[idx] = reward_pack[token]["no_at_fault_collisions"]
#         all_ttc[idx] = reward_pack[token]["time_to_collision_within_bound"]

#     # 3. 向量化预处理逻辑 (替换原来的逐个处理)
#     print("Preprocessing scores...")
#     # nc[nc == 0.5] = 0.0
#     all_nc[all_nc == 0.5] = 0.0
    
#     # nc[ttc_mask] = 0.5
#     ttc_mask = (all_nc == 1.0) & (all_ttc == 0.0)
#     all_nc[ttc_mask] = 0.5
    
#     # 4. 执行 Batch 计算
#     # batch_size=20 是一个保守且高效的值。
#     # 对于 N=8192, batch=20 大约占用 1-2GB 临时内存
#     print("Running batch processing...")
#     all_smoothed_scores = batch_process_safety_scores(
#         all_scores=all_nc, 
#         dists=dists, 
#         sigma=2.0, 
#         batch_size=20 
#     )
    
#     # 5. 将结果写回字典
#     print("Saving results back to dictionary...")
#     for idx, token in enumerate(tqdm(keys)):
#         reward_pack[token]["safety_scores_sigma2"] = all_smoothed_scores[idx]

#     # 保存文件
#     print("Saving to disk...")
#     with open(reward_pack_path, "wb") as f:
#         pickle.dump(reward_pack, f)
#     print("Done.")