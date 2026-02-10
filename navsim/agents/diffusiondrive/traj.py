import os
import numpy as np
import torch

class TrajectoryScaler:
    def __init__(self):
        self.mean = None
        self.std = None
        self.epsilon = 1e-8

    def fit_transform(self, raw_data):
        """
        读取原始系数并进行归一化处理
        Args:
            coeffs_raw_path: .npy 文件路径，shape [N, 10] (前5位x系数，后5位y系数)
        Returns:
            normalized_coeffs: shape [N, 5, 2]
        """
        # 1. 加载数据 [N, 10]
        # 假设之前的保存顺序是: x的5个系数(5次到1次), y的5个系数(5次到1次)
        # raw_data = np.load(coeffs_raw_path).astype(np.float32)
        N = raw_data.shape[0]

        # 2. Reshape to [N, 5, 2]
        # split x and y
        coeffs_x = raw_data[:, 0:5] # [N, 5]
        coeffs_y = raw_data[:, 5:10] # [N, 5]
        
        # Stack 变成 [N, 5, 2]
        # dim 1 (5): 对应 t^5, t^4, t^3, t^2, t^1
        # dim 2 (2): 对应 x, y
        coeffs_reshaped = np.stack([coeffs_x, coeffs_y], axis=-1)
        
        # 3. 计算统计量 (沿 batch 维度计算)
        # mean shape: [1, 5, 2], std shape: [1, 5, 2]
        self.mean = np.mean(coeffs_reshaped, axis=0, keepdims=True)
        self.std = np.std(coeffs_reshaped, axis=0, keepdims=True)
        
        # 4. 归一化 (Standard Scaling)
        normalized_coeffs = (coeffs_reshaped - self.mean) / (self.std + self.epsilon)
        
        print(f"Data Preprocessing Report:")
        print(f"Original Shape: {raw_data.shape}")
        print(f"Transformed Shape: {normalized_coeffs.shape}")
        print(f"Mean shape: {self.mean.shape}")
        
        return normalized_coeffs

    def denormalize(self, normalized_coeffs):
        """
        将模型预测出的归一化系数还原为真实系数
        Args:
            normalized_coeffs: [Batch, 5, 2] (numpy or torch tensor)
        """
        # 支持 Torch Tensor，方便在训练/验证循环中使用
        if isinstance(normalized_coeffs, torch.Tensor):
            device = normalized_coeffs.device
            mean_t = torch.tensor(self.mean, device=device)
            std_t = torch.tensor(self.std, device=device)
            return normalized_coeffs * (std_t + self.epsilon) + mean_t
        
        # Numpy
        return normalized_coeffs * (self.std + self.epsilon) + self.mean

    def save_stats(self, save_dir='.'):
        """保存统计量，以便推理时使用"""
        np.save(f'{save_dir}/traj_mean.npy', self.mean)
        np.save(f'{save_dir}/traj_std.npy', self.std)
        print(f"Scaler stats saved to {save_dir}")

    def load_stats(self, save_dir='.'):
        if os.path.exists(f'{save_dir}/traj_mean.npy') and os.path.exists(f'{save_dir}/traj_std.npy'):
            self.mean = np.load(f'{save_dir}/traj_mean.npy')
            self.std = np.load(f'{save_dir}/traj_std.npy')
            print(f"Scaler stats loaded from {save_dir}")
        else:
            print(f"Scaler stats not found from {save_dir}")

def decode_trajectories(coeffs, time_steps):
    """
    解码函数：给定系数和时间步，生成轨迹点 (纯数学计算，不包含反归一化)
    
    Args:
        coeffs: 轨迹参数 [Batch, 5 (degrees), 2 (x,y)]
                注意：这里输入的应该是真实物理意义的系数（即反归一化后的）
        time_steps: 时间步数组 [N_steps] (e.g., np.linspace(0, 1, 41))
                    
    Returns:
        trajectories: [Batch, N_steps, 2 (x,y)]
    """
    is_torch = torch.is_tensor(coeffs)
    
    # 1. 构建时间矩阵 T_matrix
    # 系数对应幂次: 5, 4, 3, 2, 1
    # 我们需要构建一个矩阵 [5, N_steps] 或 [N_steps, 5]
    # T = [t^5, t^4, t^3, t^2, t^1]
    
    powers = [5, 4, 3, 2, 1]
    
    if is_torch:
        device = coeffs.device
        # Ensure time_steps is tensor
        if not torch.is_tensor(time_steps):
            t = torch.tensor(time_steps, device=device, dtype=coeffs.dtype)
        else:
            t = time_steps.to(device)
            
        # T_mat shape: [N_steps, 5]
        # t.unsqueeze(1) -> [N, 1], powers -> [1, 5] -> broadcast power
        T_mat = t.unsqueeze(1).pow(torch.tensor(powers, device=device))
        
        # 2. 矩阵乘法求解
        # coeffs: [B, 5, 2]
        # T_mat:  [N, 5]
        # 我们希望得到 [B, N, 2]
        # 公式: Pos = Coeffs * T.T
        
        # 拆分 x 和 y 进行计算更直观，或者使用 einsum
        # 使用 einsum: 'b d c, n d -> b n c' 
        # b=batch, d=degree(5), c=coord(2), n=num_steps
        trajs = torch.einsum('bdc, nd -> bnc', coeffs, T_mat)
        
    else:
        # Numpy 实现
        t = np.array(time_steps)
        # T_mat shape: [N_steps, 5]
        T_mat = t[:, np.newaxis] ** np.array(powers)
        
        # Einsum for numpy
        trajs = np.einsum('bdc, nd -> bnc', coeffs, T_mat)
        
    return trajs


def decode_trajectories_with_heading(coeffs, time_steps):
    """
    输入: 
        coeffs: [B, 5, 2] (反归一化后的真实系数)
        time_steps: [N] (e.g. 8个时间步)
    输出:
        traj_full: [B, N, 3] (x, y, heading)
    """
    device = coeffs.device
    t = torch.as_tensor(time_steps, device=device, dtype=coeffs.dtype)
    
    # --- 1. 计算位置 (Pos) ---
    powers = torch.tensor([5, 4, 3, 2, 1], device=device)
    # T_mat: [N, 5] -> t^5, t^4 ...
    T_mat = t.unsqueeze(1).pow(powers)
    pos = torch.einsum('bdc, nd -> bnc', coeffs, T_mat) # [B, N, 2]
    
    # --- 2. 计算速度向量 (Vel) 用于 Heading ---
    # 导数系数: [5, 4, 3, 2, 1]
    deriv_scale = torch.tensor([5, 4, 3, 2, 1], device=device, dtype=coeffs.dtype)
    
    # 导数的时间幂次: [4, 3, 2, 1, 0]
    deriv_powers = torch.tensor([4, 3, 2, 1, 0], device=device)
    
    # T_deriv: [N, 5] -> 5t^4, 4t^3 ...
    # 这里有点技巧: T_deriv 的列需要包含系数乘数 (5,4,3,2,1)
    # t^4, t^3...
    T_pow_deriv = t.unsqueeze(1).pow(deriv_powers) 
    # 乘上对应的系数因子
    T_deriv_mat = T_pow_deriv * deriv_scale.unsqueeze(0) 
    
    # 计算切线向量 (dx/dt, dy/dt)
    vel_vector = torch.einsum('bdc, nd -> bnc', coeffs, T_deriv_mat) # [B, N, 2]
    
    # --- 3. 计算精确 Heading ---
    headings = torch.atan2(vel_vector[..., 1], vel_vector[..., 0]) # [B, N]
    
    # --- 4. 合并 ---
    # [B, N, 2] cat [B, N, 1] -> [B, N, 3]
    traj_full = torch.cat([pos, headings.unsqueeze(-1)], dim=-1)
    
    return traj_full

# ================= 使用示例 =================
if __name__ == "__main__":
    # 1. 预处理阶段 (数据准备)
    scaler = TrajectoryScaler()
    # 假设你的文件在这个路径
    path = "quintic_coeffs.npy" 

    # 生成 [8192, 5, 2] 的归一化数据，用于 DataLoader
    try:
        train_data = scaler.fit_transform(path)
        # 保存 scaler 以备后用
        scaler.save_stats()
    except FileNotFoundError:
        print("示例文件未找到，生成随机数据演示...")
        # 模拟数据
        mock_data = np.random.randn(8192, 10)
        np.save("mock_coeffs.npy", mock_data)
        train_data = scaler.fit_transform("mock_coeffs.npy")

    # 2. 训练/推理循环中的解码演示
    # 假设 model_output 是网络输出的归一化系数 [Batch=16, 5, 2]
    batch_size = 16
    model_output_normalized = torch.randn(batch_size, 5, 2) # 模拟输出

    # 步骤 A: 反归一化 (得到真实的物理系数)
    coeffs_real = scaler.denormalize(model_output_normalized)

    # 步骤 B: 定义要采样的时间步 (比如 0 到 1秒，共 41 个点)
    # 注意：不需要手动跳过 0，因为模型强制过零点，t=0 时 decode 结果自然是 0
    t_steps = np.linspace(0, 1, 41) 

    # 步骤 C: 解码成轨迹点
    predicted_trajs = decode_trajectories(coeffs_real, t_steps)

    print(f"\nDecoding Test:")
    print(f"Input Coeffs Shape: {coeffs_real.shape}")     # [16, 5, 2]
    print(f"Time Steps: {len(t_steps)}")                 # 41
    print(f"Output Trajs Shape: {predicted_trajs.shape}") # [16, 41, 2]

    # 验证一下 t=0 是否为 (0,0)
    print(f"Origin Point Check (Batch 0, t=0): {predicted_trajs[0, 0]}")