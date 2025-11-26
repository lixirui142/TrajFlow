import torch
import torch.nn as nn
import pickle
import numpy as np
import math

NUM_REWARDS = 9
REWARD_KEYS = ['no_at_fault_collisions', 'driving_direction_compliance', 'drivable_area_compliance', 'traffic_light_compliance', 'ego_progress', 'time_to_collision_within_bound', 'lane_keeping', 'history_comfort', 'pdm_score']

# -----------------------------------------------------------------------------
# 1. 核心组件：正弦位置编码 (用于连续变量 EP, PDM Score)
# -----------------------------------------------------------------------------
class SinusoidalPosEmb(nn.Module):
    """
    将连续的标量 (scalar) 映射为高维向量，类似于 Transformer 的 Time Embedding。
    这能帮助模型捕捉连续数值(如 0.85 vs 0.95)的细微差异。
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # x shape: [Batch_Size, 1]
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

# -----------------------------------------------------------------------------
# 2. 核心组件：Rewards 编码器
# -----------------------------------------------------------------------------
class RewardConditionEncoder(nn.Module):
    def __init__(self, embed_dim=256, condition_dim=64):
        """
        embed_dim: 最终输出的 Condition Vector 维度 (例如输入到 CrossAttn 或 AdaLN)
        condition_dim: 每个独立子 Reward 的 Embedding 维度
        """
        super().__init__()
        
        self.condition_dim = condition_dim
        self.num_rewards = NUM_REWARDS

        # --- A. 离散变量 (Discrete) Embeddings ---
        # 0, 1 类型的二值指标 (DAC, TLC, TTC, LK, HC)
        # 使用 padding_idx=0 是为了处理 mask 或者空数据的情况，这里假设 0/1 映射到 index 0/1
        self.binary_embedder = nn.Embedding(num_embeddings=2, embedding_dim=condition_dim)
        
        # 0, 0.5, 1 类型的三值指标 (NC, DDC)
        # 我们需要将 0 -> 0, 0.5 -> 1, 1 -> 2 进行映射
        self.ternary_embedder = nn.Embedding(num_embeddings=3, embedding_dim=condition_dim)

        # --- B. 连续变量 (Continuous) Embeddings ---
        # Ego Progress (EP), PDM Score
        self.continuous_embedder = nn.Sequential(
            SinusoidalPosEmb(condition_dim),
            nn.Linear(condition_dim, condition_dim),
            nn.SiLU(),
            nn.Linear(condition_dim, condition_dim),
        )

        # --- 2. 核心改进：独立的 Null Embeddings ---
        # 为每一个 metric 定义一个独立的、可学习的 Null 向量
        # 使用 ParameterList 或 ParameterDict 方便管理
        # 顺序: 0:NC, 1:DAC, 2:DDC, 3:TLC, 4:EP, 5:TTC, 6:LK, 7:HC, 8:PDM
        self.null_embeddings = nn.Parameter(torch.randn(NUM_REWARDS, condition_dim))

        # --- C. 融合层 (Fusion) ---
        # 输入共有 9 个信号: NC, DAC, DDC, TLC, EP, TTC, LK, HC, PDM
        total_concat_dim = condition_dim * self.num_rewards
        
        self.output_mlp = nn.Sequential(
            nn.Linear(total_concat_dim, total_concat_dim),
            nn.SiLU(),
            nn.Linear(total_concat_dim, embed_dim),
            nn.LayerNorm(embed_dim) # 保证输出分布稳定
        )

    def _map_ternary_to_index(self, x):
        """辅助函数：将 {0, 0.5, 1} 映射为 indices {0, 1, 2}"""
        # 乘以 2 并取整: 0->0, 0.5->1, 1.0->2
        return (x * 2).long().clamp(0, 2)

    def forward(self, rewards_dict, drop_mask=None):
        """
        rewards_dict: 包含 batch 数据的字典
        """
        # 取任意一个存在的 key 获取 batch_size 和 device
        batch_size = rewards_dict['no_at_fault_collisions'].shape[0]
        device = rewards_dict['no_at_fault_collisions'].device
        
        if drop_mask is None:
            drop_mask = torch.zeros((batch_size, self.num_rewards), dtype=torch.bool, device=device)
        else:
            drop_mask = drop_mask.bool().to(device)
            
        # --- 1. 获取 Embeddings (注意 Key 和 Embedder 的对应关系) ---

        # [Ternary] NC, DDC (Driving Direction)
        # 注意：确保 _map_ternary_to_index 能处理 shape [B] -> [B]
        nc_emb = self.ternary_embedder(self._map_ternary_to_index(rewards_dict['no_at_fault_collisions']))
        ddc_emb = self.ternary_embedder(self._map_ternary_to_index(rewards_dict['driving_direction_compliance']))

        # [Binary] DAC (Drivable Area), TLC, TTC, LK, HC
        dac_emb = self.binary_embedder(rewards_dict['drivable_area_compliance'].long())
        tlc_emb = self.binary_embedder(rewards_dict['traffic_light_compliance'].long())
        ttc_emb = self.binary_embedder(rewards_dict['time_to_collision_within_bound'].long())
        lk_emb  = self.binary_embedder(rewards_dict['lane_keeping'].long())
        hc_emb  = self.binary_embedder(rewards_dict['history_comfort'].long())

        # [Continuous] EP, PDM
        ep_emb  = self.continuous_embedder(rewards_dict['ego_progress'].view(-1, 1))
        pdm_emb = self.continuous_embedder(rewards_dict['pdm_score'].view(-1, 1))
        
        # --- 2. 堆叠 (Stack) ---
        # 假设顺序: 0:NC, 1:DAC, 2:DDC, 3:TLC, 4:EP, 5:TTC, 6:LK, 7:HC, 8:PDM
        embs = [
            nc_emb, dac_emb, ddc_emb, tlc_emb, ep_emb, ttc_emb, lk_emb, hc_emb, pdm_emb
        ]
        
        # Shape: [B, 9, condition_dim]
        stack_features = torch.stack(embs, dim=1) 

        # --- 3. Mask 替换 (Vectorized) ---
        
        # [9, dim] -> [1, 9, dim] -> [B, 9, dim]
        null_features = self.null_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        
        # drop_mask: [B, 9] -> [B, 9, 1] -> [B, 9, dim] (为了广播)
        mask_expanded = drop_mask.unsqueeze(-1).expand(-1, -1, self.condition_dim)
        
        # mask为True时选null，mask为False时选stack(real)
        dropd_features = torch.where(mask_expanded, null_features, stack_features)

        # --- 4. 融合输出 ---
        flattened_features = dropd_features.reshape(batch_size, -1)
        
        global_cond_vector = self.output_mlp(flattened_features)
        
        return global_cond_vector
    


# -----------------------------------------------------------------------------
# 4. Main Execution Block (Example)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # 设置路径
    reward_pack_path = "/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/dataset/traj_pdm_v2/ori/navtrain_8192.pkl"
    
    # 模拟几个 token
    token = "72823aea37f95b80"
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # A. 实例化模型
    encoder = RewardConditionEncoder(embed_dim=512).to(device)
    
    with open(reward_pack_path, "rb") as f:
        reward_pack = pickle.load(f)
    # B. 加载数据
    rewards_batch = reward_pack[token]
    for k, v in rewards_batch.items():
        rewards_batch[k] = torch.tensor(v, dtype=torch.float32).to(device)
    
    # C. 前向传播
    with torch.no_grad():
        condition_embedding = encoder(rewards_batch)
    
    print("\n--- Output Summary ---")
    print(f"Batch Keys: {rewards_batch.keys()}")
    print(f"Input NC batch: {rewards_batch['no_at_fault_collisions']}")
    print(f"Input EP batch: {rewards_batch['ego_progress']}")
    print("-" * 30)
    print(f"Final Condition Embedding Shape: {condition_embedding.shape}") 
    # 预期输出: [4, 512] -> 可以直接作为 AdaLN 的输入 c
    print("Ready for diffusion model conditioning.")