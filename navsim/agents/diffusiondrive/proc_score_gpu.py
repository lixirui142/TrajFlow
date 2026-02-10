import numpy as np
import pickle
import torch
import torch.multiprocessing as mp
from scipy.spatial.distance import cdist
from tqdm import tqdm
import os

# ================= 配置参数 =================
GPUS_TO_USE = [0, 1, 2, 3, 4, 5, 6, 7] # 使用的 GPU ID 列表
BATCH_SIZE_PER_GPU = 64               # 80G 显存可以尝试 256 甚至 512
SIGMA = 3.0
# ===========================================

def calculate_distance_matrix(trajectories):
    """预计算距离矩阵 (CPU或GPU均可，这里只算一次，量不大)"""
    N, k, d = trajectories.shape
    flat_trajs = trajectories[:,:,:2].reshape(N, -1)
    dists = cdist(flat_trajs, flat_trajs, metric='euclidean')
    return dists

def worker_process(rank, gpu_id, subset_indices, all_scores_shared, dists_tensor, return_dict):
    """
    每个 GPU 独立运行的工作进程
    """
    # 1. 设置当前进程的 GPU
    device = torch.device(f"cuda:{gpu_id}")
    
    # 2. 将公共数据移入显存 (Distance Matrix)
    # dists_tensor 只需要传一次
    dists_gpu = dists_tensor.to(device)
    
    # 3. 计算基础高斯权重 (N, N)
    # weights = exp(-d^2 / 2sigma^2)
    base_weights = torch.exp(-(dists_gpu ** 2) / (2 * (SIGMA ** 2)))
    
    # 准备单位矩阵 Mask
    N = dists_gpu.shape[0]
    eye_mask = torch.eye(N, dtype=torch.bool, device=device)
    
    # 4. 获取当前进程需要处理的数据子集
    # 注意: 为了节省显存传输开销，我们只把当前 batch 需要的数据搬运到 GPU
    subset_indices_list = list(subset_indices)
    num_samples = len(subset_indices_list)
    
    results = np.zeros((num_samples, N), dtype=np.float32)
    
    # 5. Batch 循环
    # 使用 tqdm 显示进度 (只在 rank 0 显示详细进度，避免刷屏，或者每个卡都显示)
    iterator = range(0, num_samples, BATCH_SIZE_PER_GPU)
    if rank == 0:
        iterator = tqdm(iterator, desc=f"GPU {gpu_id} Processing", total=len(list(iterator)))
        
    for start_idx in iterator:
        end_idx = min(start_idx + BATCH_SIZE_PER_GPU, num_samples)
        
        # 获取 batch 在全局数据中的索引
        batch_global_indices = subset_indices_list[start_idx : end_idx]
        
        # 从共享内存/主内存中读取数据 -> 转为 Tensor -> 放入 GPU
        # all_scores_shared 是 numpy array
        batch_scores_cpu = all_scores_shared[batch_global_indices] 
        batch_scores = torch.from_numpy(batch_scores_cpu).to(device) # (B, N)
        
        # --- 核心计算 (PyTorch CUDA) ---
        
        # A. 生成条件 Mask: (B, N, N)
        # 逻辑: scores[j] < scores[i]
        # (B, 1, N) < (B, N, 1) -> (B, N, N)
        mask = batch_scores.unsqueeze(1) < batch_scores.unsqueeze(2)
        
        # B. 强制包含自己 (OR 运算)
        mask = mask | eye_mask.unsqueeze(0)
        
        # C. 应用 Mask 到权重
        # (1, N, N) * (B, N, N) -> (B, N, N)
        masked_weights = base_weights.unsqueeze(0) * mask # bool -> float
        
        # D. 计算加权平均
        # 分母: (B, N)
        denom = masked_weights.sum(dim=2)
        
        # 分子: (B, N, N) @ (B, N, 1) -> (B, N, 1)
        numer = torch.bmm(masked_weights, batch_scores.unsqueeze(2)).squeeze(2)
        
        new_scores = numer / denom
        
        # E. 归一化
        max_vals, _ = new_scores.max(dim=1, keepdim=True)
        max_vals = torch.clamp(max_vals, min=0.5)
        normalized_scores = new_scores / max_vals
        
        # 6. 将结果转回 CPU 并存入本地结果数组
        results[start_idx : end_idx] = normalized_scores.cpu().numpy()
        
    # 将结果存入共享字典，方便主进程合并
    return_dict[rank] = results

if __name__ == "__main__":
    # 设置启动方式为 spawn (CUDA 多进程必须)
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    reward_pack_path = "/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/dataset/traj_pdm_v2/ori/navtrain_8192_density_score_normed.pkl"
    traj_list_path = "/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/gtrs/traj_final/8192.npy"

    print("Loading data...")
    with open(reward_pack_path, "rb") as f:
        reward_pack = pickle.load(f)

    traj_list = np.load(traj_list_path)

    # 1. 预计算距离矩阵 (CPU)
    print("Calculating distance matrix...")
    dists = calculate_distance_matrix(traj_list)
    # 转为 Tensor 放在共享内存中 (此时还在 CPU)
    dists_tensor = torch.from_numpy(dists).float()

    # 2. 数据准备：构建大矩阵
    print("Preparing data tensors...")
    keys = list(reward_pack.keys())
    num_samples = len(keys)
    N = traj_list.shape[0]
    
    # 同样使用 Numpy 数组，因为 multiprocessing 会自动处理共享
    all_nc = np.zeros((num_samples, N), dtype=np.float32)
    all_ttc = np.zeros((num_samples, N), dtype=np.float32)
    
    for idx, token in enumerate(keys):
        all_nc[idx] = reward_pack[token]["no_at_fault_collisions"]
        all_ttc[idx] = reward_pack[token]["time_to_collision_within_bound"]

    # 3. 预处理 (CPU 向量化)
    print("Preprocessing scores...")
    all_nc[all_nc == 0.5] = 0.0
    ttc_mask = (all_nc == 1.0) & (all_ttc == 0.0)
    all_nc[ttc_mask] = 0.5
    
    # 4. 分发任务
    print(f"Distributing {num_samples} samples across {len(GPUS_TO_USE)} GPUs...")
    
    # 计算每个 GPU 处理的索引范围
    indices = np.arange(num_samples)
    chunks = np.array_split(indices, len(GPUS_TO_USE))
    
    manager = mp.Manager()
    return_dict = manager.dict()
    processes = []
    
    for rank, gpu_id in enumerate(GPUS_TO_USE):
        p = mp.Process(
            target=worker_process,
            args=(rank, gpu_id, chunks[rank], all_nc, dists_tensor, return_dict)
        )
        p.start()
        processes.append(p)
    
    # 等待所有进程结束
    for p in processes:
        p.join()
        
    print("All GPUs finished. Merging results...")
    
    # 5. 合并结果
    # 按照 rank 顺序拼接
    final_results = []
    for rank in range(len(GPUS_TO_USE)):
        final_results.append(return_dict[rank])
        
    all_smoothed_scores = np.concatenate(final_results, axis=0)
    
    # 6. 写回字典
    print("Saving results back to dictionary...")
    for idx, token in enumerate(tqdm(keys)):
        reward_pack[token]["safety_scores_sigma3"] = all_smoothed_scores[idx]

    # 保存文件
    save_path = reward_pack_path
    print(f"Saving to {save_path}...")
    with open(save_path, "wb") as f:
        pickle.dump(reward_pack, f)
        
    print("Done!")