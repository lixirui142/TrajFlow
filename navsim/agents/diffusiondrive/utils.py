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
    def __init__(self, embed_dim=256, condition_dim=64, merge_tokens = True):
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

        self.merge_tokens = merge_tokens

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
        if self.merge_tokens:
            global_cond_vector = self.output_mlp(flattened_features)
        
        return global_cond_vector
class RewardEncoderV2(nn.Module):
    def __init__(self, embed_dim=256, condition_dim=64, merge_tokens=False):
        """
        Args:
            embed_dim: merge模式下，最终输出的单一向量维度
            condition_dim: 每个独立 Metric 的 Embedding 维度 (也是如果不merge时的输出维度)
            merge_tokens: Bool. 
                          True -> 输出 [B, embed_dim] (融合为一个向量)
                          False -> 输出 [B, 9, condition_dim] (保持序列独立)
        """
        super().__init__()
        
        self.condition_dim = condition_dim
        self.merge_tokens = merge_tokens
        
        # 定义 Reward 的配置
        # 格式: (Name, Type, Param)
        # Type 'discrete': Param = num_embeddings (2 or 3)
        # Type 'continuous': Param = 1 (input dimension)
        self.reward_specs = [
            ('no_at_fault_collisions', 'discrete', 3),       # 0: NC {0, 0.5, 1}
            ('drivable_area_compliance', 'discrete', 2),     # 1: DAC {0, 1}
            ('driving_direction_compliance', 'discrete', 3), # 2: DDC {0, 0.5, 1}
            ('traffic_light_compliance', 'discrete', 2),     # 3: TLC {0, 1}
            ('ego_progress', 'continuous', 1),               # 4: EP [0, 1]
            ('time_to_collision_within_bound', 'discrete', 2),# 5: TTC {0, 1}
            ('lane_keeping', 'discrete', 2),                 # 6: LK {0, 1}
            ('history_comfort', 'discrete', 2),              # 7: HC {0, 1}
            ('pdm_score', 'continuous', 1)                   # 8: PDM [0, 1]
        ]
        self.reward_keys = [v[0] for v in self.reward_specs]
        self.num_rewards = len(self.reward_specs)

        # --- 1. 构建独立的 Embedders ---
        # 使用 ModuleDict，根据名字索引，互不干扰
        self.embedders = nn.ModuleDict()
        
        for name, r_type, param in self.reward_specs:
            if r_type == 'discrete':
                # 离散变量: 独立的 Embedding 表
                self.embedders[name] = nn.Embedding(param, condition_dim)
            elif r_type == 'continuous':
                # 连续变量: 线性层充当 Soft Embedding
                # y = xW + b. 
                # x=0 -> 输出 b (Embedding A)
                # x=1 -> 输出 W+b (Embedding B)
                # 相当于在 A 和 B 之间插值
                self.embedders[name] = nn.Linear(1, condition_dim)

        # --- 2. 独立的 Null Embeddings ---
        # 为每一个 metric 定义一个独立的、可学习的 Null 向量
        self.null_embeddings = nn.Parameter(torch.randn(self.num_rewards, condition_dim) * 0.02)

        # --- 3. 融合层 (仅在 merge_tokens=True 时使用) ---
        if self.merge_tokens:
            total_concat_dim = condition_dim * self.num_rewards
            self.output_mlp = nn.Sequential(
                nn.Linear(total_concat_dim, total_concat_dim),
                nn.SiLU(),
                nn.Linear(total_concat_dim, embed_dim),
                nn.LayerNorm(embed_dim)
            )

    def _map_ternary_to_index(self, x):
        """辅助函数：将 {0, 0.5, 1} 映射为 indices {0, 1, 2}"""
        return (x * 2).long().clamp(0, 2)

    def forward(self, rewards_dict, drop_mask=None):
        """
        rewards_dict: 包含数据的字典，Key 必须与 self.reward_specs 中的 name 对应
        drop_mask: [B, 9] Boolean Tensor. True 代表丢弃 (使用 Null)。
        """
        # 随便取一个 tensor 获取 batch 信息
        batch_size = rewards_dict['pdm_score'].shape[0]
        device = rewards_dict['pdm_score'].device
        
        if drop_mask is None:
            drop_mask = torch.zeros((batch_size, self.num_rewards), dtype=torch.bool, device=device)
        else:
            drop_mask = drop_mask.bool().to(device)

        # --- 1. 遍历 Specs 处理每个 Reward ---
        embs_list = []
        
        for i, (name, r_type, _) in enumerate(self.reward_specs):
            data = rewards_dict[name]
            encoder = self.embedders[name]
            
            if r_type == 'discrete':
                # 处理 Ternary / Binary
                # 只要 num_embeddings=3 就是 Ternary，否则 Binary
                # 这种判断方式依赖于配置的正确性
                if encoder.num_embeddings == 3:
                    indices = self._map_ternary_to_index(data)
                else:
                    indices = data.long()
                
                # [B, dim]
                feat = encoder(indices)
                
            elif r_type == 'continuous':
                # [B] -> [B, 1] -> Linear -> [B, dim]
                feat = encoder(data.view(-1, 1))
            
            embs_list.append(feat)

        # --- 2. 堆叠 (Stack) ---
        # Shape: [B, 9, dim]
        stack_features = torch.stack(embs_list, dim=1)

        # --- 3. Mask 替换 (Vectorized) ---
        # 扩展 Null Embeddings: [9, dim] -> [B, 9, dim]
        null_features = self.null_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        
        # 扩展 Mask: [B, 9] -> [B, 9, 1] -> [B, 9, dim]
        mask_expanded = drop_mask.unsqueeze(-1).expand(-1, -1, self.condition_dim)
        
        # Apply Mask: True -> Null, False -> Real
        dropd_features = torch.where(mask_expanded, null_features, stack_features)

        # --- 4. 输出分歧 ---
        if self.merge_tokens:
            # 模式 A: 融合为一个 Global Vector
            # [B, 9, dim] -> [B, 9*dim]
            flattened_features = dropd_features.reshape(batch_size, -1)
            output = self.output_mlp(flattened_features)
        else:
            # 模式 B: 输出独立的 Tokens 序列
            # [B, 9, dim]
            output = dropd_features
            
        return output

class RewardEncoderV3(nn.Module):
    def __init__(self, embed_dim=256, condition_dim=64, merge_tokens=False):
        """
        Args:
            embed_dim: merge模式下，最终输出的单一向量维度
            condition_dim: 每个独立 Metric 的 Embedding 维度 (也是如果不merge时的输出维度)
            merge_tokens: Bool. 
                          True -> 输出 [B, embed_dim] (融合为一个向量)
                          False -> 输出 [B, 9, condition_dim] (保持序列独立)
        """
        super().__init__()
        
        self.condition_dim = condition_dim
        self.merge_tokens = merge_tokens
        
        # 定义 Reward 的配置
        # 格式: (Name, Type, Param)
        # Type 'discrete': Param = num_embeddings (2 or 3)
        # Type 'continuous': Param = 1 (input dimension)
        self.reward_specs = [
            ('ego_progress', 'continuous', 1),               # 4: EP [0, 1]
            ('time_to_collision_within_bound', 'discrete', 2),# 5: TTC {0, 1}
            ('lane_keeping', 'discrete', 2),                 # 6: LK {0, 1}
            ('history_comfort', 'discrete', 2),              # 7: HC {0, 1}
            ('pdm_score', 'continuous', 1)                   # 8: PDM [0, 1]
        ]
        self.reward_keys = [v[0] for v in self.reward_specs]
        
        self.num_rewards = len(self.reward_specs)

        # --- 1. 构建独立的 Embedders ---
        # 使用 ModuleDict，根据名字索引，互不干扰
        self.embedders = nn.ModuleDict()
        
        for name, r_type, param in self.reward_specs:
            if r_type == 'discrete':
                # 离散变量: 独立的 Embedding 表
                self.embedders[name] = nn.Embedding(param, condition_dim)
            elif r_type == 'continuous':
                # 连续变量: 线性层充当 Soft Embedding
                # y = xW + b. 
                # x=0 -> 输出 b (Embedding A)
                # x=1 -> 输出 W+b (Embedding B)
                # 相当于在 A 和 B 之间插值
                self.embedders[name] = nn.Linear(1, condition_dim)

        # --- 2. 独立的 Null Embeddings ---
        # 为每一个 metric 定义一个独立的、可学习的 Null 向量
        self.null_embeddings = nn.Parameter(torch.randn(self.num_rewards, condition_dim) * 0.02)

        # --- 3. 融合层 (仅在 merge_tokens=True 时使用) ---
        if self.merge_tokens:
            total_concat_dim = condition_dim * self.num_rewards
            self.output_mlp = nn.Sequential(
                nn.Linear(total_concat_dim, total_concat_dim),
                nn.SiLU(),
                nn.Linear(total_concat_dim, embed_dim),
                nn.LayerNorm(embed_dim)
            )

    def _map_ternary_to_index(self, x):
        """辅助函数：将 {0, 0.5, 1} 映射为 indices {0, 1, 2}"""
        return (x * 2).long().clamp(0, 2)

    def forward(self, rewards_dict, drop_mask=None):
        """
        rewards_dict: 包含数据的字典，Key 必须与 self.reward_specs 中的 name 对应
        drop_mask: [B, 9] Boolean Tensor. True 代表丢弃 (使用 Null)。
        """
        # 随便取一个 tensor 获取 batch 信息
        batch_size = rewards_dict['pdm_score'].shape[0]
        device = rewards_dict['pdm_score'].device
        
        if drop_mask is None:
            drop_mask = torch.zeros((batch_size, self.num_rewards), dtype=torch.bool, device=device)
        else:
            drop_mask = drop_mask.bool().to(device)

        # --- 1. 遍历 Specs 处理每个 Reward ---
        embs_list = []
        
        for i, (name, r_type, _) in enumerate(self.reward_specs):
            data = rewards_dict[name]
            encoder = self.embedders[name]
            
            if r_type == 'discrete':
                # 处理 Ternary / Binary
                # 只要 num_embeddings=3 就是 Ternary，否则 Binary
                # 这种判断方式依赖于配置的正确性
                if encoder.num_embeddings == 3:
                    indices = self._map_ternary_to_index(data)
                else:
                    indices = data.long()
                
                # [B, dim]
                feat = encoder(indices)
                
            elif r_type == 'continuous':
                # [B] -> [B, 1] -> Linear -> [B, dim]
                feat = encoder(data.view(-1, 1))
            
            embs_list.append(feat)

        # --- 2. 堆叠 (Stack) ---
        # Shape: [B, 9, dim]
        stack_features = torch.stack(embs_list, dim=1)

        # --- 3. Mask 替换 (Vectorized) ---
        # 扩展 Null Embeddings: [9, dim] -> [B, 9, dim]
        null_features = self.null_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        
        # 扩展 Mask: [B, 9] -> [B, 9, 1] -> [B, 9, dim]
        mask_expanded = drop_mask.unsqueeze(-1).expand(-1, -1, self.condition_dim)
        
        # Apply Mask: True -> Null, False -> Real
        dropd_features = torch.where(mask_expanded, null_features, stack_features)

        # --- 4. 输出分歧 ---
        if self.merge_tokens:
            # 模式 A: 融合为一个 Global Vector
            # [B, 9, dim] -> [B, 9*dim]
            flattened_features = dropd_features.reshape(batch_size, -1)
            output = self.output_mlp(flattened_features)
        else:
            # 模式 B: 输出独立的 Tokens 序列
            # [B, 9, dim]
            output = dropd_features
            
        return output
    
class RewardEncoderV4(nn.Module):
    def __init__(self, embed_dim=256,
                 condition_dim=64,
                 merge_tokens=False,
                 return_both = False,
                 noisy_score = False,
                 noise_scale = 0.02,
                 ego_progress_key = "safe_ego_progress_normed",
                 pdm_score_key="pdm_score",
                 reward_keys = None):
        """
        Args:
            embed_dim: merge模式下，最终输出的单一向量维度
            condition_dim: 每个独立 Metric 的 Embedding 维度 (也是如果不merge时的输出维度)
            merge_tokens: Bool. 
                          True -> 输出 [B, embed_dim] (融合为一个向量)
                          False -> 输出 [B, 9, condition_dim] (保持序列独立)
        """
        super().__init__()
        
        self.condition_dim = condition_dim
        self.merge_tokens = merge_tokens
        
        # 定义 Reward 的配置
        # 格式: (Name, Type, Param)
        # Type 'discrete': Param = num_embeddings (2 or 3)
        # Type 'continuous': Param = 1 (input dimension)
        self.reward_specs = [
            ('no_at_fault_collisions', 'discrete', 3),       # 0: NC {0, 0.5, 1}
            ('drivable_area_compliance', 'discrete', 2),     # 1: DAC {0, 1}
            ('driving_direction_compliance', 'discrete', 3), # 2: DDC {0, 0.5, 1}
            ('traffic_light_compliance', 'discrete', 2),     # 3: TLC {0, 1}
            (ego_progress_key, 'continuous', 1),               # 4: EP [0, 1]
            ('time_to_collision_within_bound', 'discrete', 2),# 5: TTC {0, 1}
            ('lane_keeping', 'discrete', 2),                 # 6: LK {0, 1}
            ('history_comfort', 'discrete', 2),              # 7: HC {0, 1}
            (pdm_score_key, 'continuous', 1)                   # 8: PDM [0, 1]
        ]
        if reward_keys is not None:
            self.reward_specs = [rw for rw in self.reward_specs if rw[0] in reward_keys]
        self.pdm_score_key = pdm_score_key
        self.reward_keys = [v[0] for v in self.reward_specs]
        self.num_rewards = len(self.reward_specs)

        # --- 1. 构建独立的 Embedders ---
        # 使用 ModuleDict，根据名字索引，互不干扰
        self.embedders = nn.ModuleDict()
        
        for name, r_type, param in self.reward_specs:
            if r_type == 'discrete':
                # 离散变量: 独立的 Embedding 表
                self.embedders[name] = nn.Embedding(param, condition_dim)
            elif r_type == 'continuous':
                # 连续变量: 线性层充当 Soft Embedding
                # y = xW + b. 
                # x=0 -> 输出 b (Embedding A)
                # x=1 -> 输出 W+b (Embedding B)
                # 相当于在 A 和 B 之间插值
                self.embedders[name] = nn.Linear(1, condition_dim)

        # --- 2. 独立的 Null Embeddings ---
        # 为每一个 metric 定义一个独立的、可学习的 Null 向量
        self.null_embeddings = nn.Parameter(torch.randn(self.num_rewards, condition_dim) * 0.02)

        # --- 3. 融合层 (仅在 merge_tokens=True 时使用) ---
        if self.merge_tokens:
            total_concat_dim = condition_dim * self.num_rewards
            self.output_mlp = nn.Sequential(
                nn.Linear(total_concat_dim, total_concat_dim),
                nn.SiLU(),
                nn.Linear(total_concat_dim, embed_dim),
                nn.LayerNorm(embed_dim)
            )
        
        self.noisy_score = noisy_score
        self.noise_scale = noise_scale
        self.return_both = return_both

    def _map_ternary_to_index(self, x):
        """辅助函数：将 {0, 0.5, 1} 映射为 indices {0, 1, 2}"""
        return (x * 2).long().clamp(0, 2)

    def forward(self, rewards_dict, drop_mask=None, eval = False):
        """
        rewards_dict: 包含数据的字典，Key 必须与 self.reward_specs 中的 name 对应
        drop_mask: [B, 9] Boolean Tensor. True 代表丢弃 (使用 Null)。
        """
        # 随便取一个 tensor 获取 batch 信息
        batch_size = rewards_dict[self.pdm_score_key].shape[0]
        device = rewards_dict[self.pdm_score_key].device
        
        if drop_mask is None:
            drop_mask = torch.zeros((batch_size, self.num_rewards), dtype=torch.bool, device=device)
        else:
            drop_mask = drop_mask.bool().to(device)

        # --- 1. 遍历 Specs 处理每个 Reward ---
        embs_list = []
        
        for i, (name, r_type, _) in enumerate(self.reward_specs):
            data = rewards_dict[name]
            encoder = self.embedders[name]
            
            if r_type == 'discrete':
                # 处理 Ternary / Binary
                # 只要 num_embeddings=3 就是 Ternary，否则 Binary
                # 这种判断方式依赖于配置的正确性
                if encoder.num_embeddings == 3:
                    indices = self._map_ternary_to_index(data)
                else:
                    indices = data.long()
                
                # [B, dim]
                feat = encoder(indices)
                
            elif r_type == 'continuous':
                if self.noisy_score and not eval:
                    data = data + torch.randn_like(data) * self.noise_scale
                # [B] -> [B, 1] -> Linear -> [B, dim]
                feat = encoder(data.view(-1, 1))
            
            embs_list.append(feat)

        # --- 2. 堆叠 (Stack) ---
        # Shape: [B, 9, dim]
        stack_features = torch.stack(embs_list, dim=1)

        # --- 3. Mask 替换 (Vectorized) ---
        # 扩展 Null Embeddings: [9, dim] -> [B, 9, dim]
        null_features = self.null_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        
        # 扩展 Mask: [B, 9] -> [B, 9, 1] -> [B, 9, dim]
        mask_expanded = drop_mask.unsqueeze(-1).expand(-1, -1, self.condition_dim)
        
        # Apply Mask: True -> Null, False -> Real
        dropd_features = torch.where(mask_expanded, null_features, stack_features)

        # --- 4. 输出分歧 ---
        if self.merge_tokens:
            # 模式 A: 融合为一个 Global Vector
            # [B, 9, dim] -> [B, 9*dim]
            flattened_features = dropd_features.reshape(batch_size, -1)
            if self.return_both:
                output = self.output_mlp(flattened_features), dropd_features
            else:
                output = self.output_mlp(flattened_features)
        else:
            # 模式 B: 输出独立的 Tokens 序列
            # [B, 9, dim]
            output = dropd_features
            
        return output

class RewardEncoderV5(nn.Module):
    def __init__(self, embed_dim=256, condition_dim=64, 
                 merge_tokens=False, return_both = False, 
                 noisy_score = False, noise_scale = 0.02, 
                 ego_progress_key = "safe_ego_progress_normed", 
                 pdm_score_key = "pdm_score",
                 score_bins = 1,
                 hard_disc_margin = None,
                 reward_keys = None,
                 value_disc = False):
        """
        Args:
            embed_dim: merge模式下，最终输出的单一向量维度
            condition_dim: 每个独立 Metric 的 Embedding 维度 (也是如果不merge时的输出维度)
            merge_tokens: Bool. 
                          True -> 输出 [B, embed_dim] (融合为一个向量)
                          False -> 输出 [B, 9, condition_dim] (保持序列独立)
        """
        super().__init__()
        
        self.condition_dim = condition_dim
        self.merge_tokens = merge_tokens

        pdm_score_type = "continuous" if score_bins == 1 else "discrete"
        if hard_disc_margin is not None:
            pdm_score_type = "discrete_max"
            self.hard_disc_margin = hard_disc_margin
        if value_disc:
            pdm_score_type = "discrete_value"            
        
        # 定义 Reward 的配置
        # 格式: (Name, Type, Param)
        # Type 'discrete': Param = num_embeddings (2 or 3)
        # Type 'continuous': Param = 1 (input dimension)
        self.reward_specs = [
            ('no_at_fault_collisions', 'discrete', 3),       # 0: NC {0, 0.5, 1}
            ('drivable_area_compliance', 'discrete', 2),     # 1: DAC {0, 1}
            ('driving_direction_compliance', 'discrete', 3), # 2: DDC {0, 0.5, 1}
            ('traffic_light_compliance', 'discrete', 2),     # 3: TLC {0, 1}
            (ego_progress_key, 'continuous', 1),               # 4: EP [0, 1]
            ('time_to_collision_within_bound', 'discrete', 2),# 5: TTC {0, 1}
            ('lane_keeping', 'discrete', 2),                 # 6: LK {0, 1}
            ('history_comfort', 'discrete', 2),              # 7: HC {0, 1}
            (pdm_score_key, pdm_score_type, score_bins)                   # 8: PDM [0, 1]
        ]
        if reward_keys is not None:
            self.reward_specs = [rw for rw in self.reward_specs if rw[0] in reward_keys]
        

        self.pdm_score_key = pdm_score_key
        self.reward_keys = [v[0] for v in self.reward_specs]
        self.num_rewards = len(self.reward_specs)

        # --- 1. 构建独立的 Embedders ---
        # 使用 ModuleDict，根据名字索引，互不干扰
        self.embedders = nn.ModuleDict()
        
        for name, r_type, param in self.reward_specs:
            if 'discrete' in r_type:
                # 离散变量: 独立的 Embedding 表
                self.embedders[name] = nn.Embedding(param, condition_dim)
            elif r_type == 'continuous':
                # 连续变量: 线性层充当 Soft Embedding
                # y = xW + b. 
                # x=0 -> 输出 b (Embedding A)
                # x=1 -> 输出 W+b (Embedding B)
                # 相当于在 A 和 B 之间插值
                self.embedders[name] = nn.Linear(1, condition_dim)

        # --- 2. 独立的 Null Embeddings ---
        # 为每一个 metric 定义一个独立的、可学习的 Null 向量
        self.null_embeddings = nn.Parameter(torch.randn(self.num_rewards, condition_dim) * 0.02)

        # --- 3. 融合层 (仅在 merge_tokens=True 时使用) ---
        if self.merge_tokens:
            total_concat_dim = condition_dim * self.num_rewards
            self.output_mlp = nn.Sequential(
                nn.Linear(total_concat_dim, total_concat_dim),
                nn.SiLU(),
                nn.Linear(total_concat_dim, embed_dim),
                nn.LayerNorm(embed_dim)
            )
        
        self.noisy_score = noisy_score
        self.noise_scale = noise_scale
        self.return_both = return_both

    def _map_ternary_to_index(self, x):
        """辅助函数：将 {0, 0.5, 1} 映射为 indices {0, 1, 2}"""
        return (x * 2).long().clamp(0, 2)

    def forward(self, rewards_dict, drop_mask=None, eval = False):
        """
        rewards_dict: 包含数据的字典，Key 必须与 self.reward_specs 中的 name 对应
        drop_mask: [B, 9] Boolean Tensor. True 代表丢弃 (使用 Null)。
        """
        # 随便取一个 tensor 获取 batch 信息
        batch_size = rewards_dict[self.pdm_score_key].shape[0]
        device = rewards_dict[self.pdm_score_key].device
        
        if drop_mask is None:
            drop_mask = torch.zeros((batch_size, self.num_rewards), dtype=torch.bool, device=device)
        else:
            drop_mask = drop_mask.bool().to(device)

        # --- 1. 遍历 Specs 处理每个 Reward ---
        embs_list = []
        
        for i, (name, r_type, n_bins) in enumerate(self.reward_specs):
            data = rewards_dict[name]
            encoder = self.embedders[name]
            
            if r_type == 'discrete':
                # 处理 Ternary / Binary
                # 只要 num_embeddings=3 就是 Ternary，否则 Binary
                # 这种判断方式依赖于配置的正确性
                if encoder.num_embeddings == 3:
                    indices = self._map_ternary_to_index(data)
                else:
                    indices = data.long()
                
                # [B, dim]
                feat = encoder(indices)
                
            elif r_type == 'continuous':
                if self.noisy_score and not eval:
                    data = data + torch.randn_like(data) * self.noise_scale
                # [B] -> [B, 1] -> Linear -> [B, dim]
                feat = encoder(data.view(-1, 1))
            elif r_type == 'discrete_max':
                if not eval:
                    score_margin = rewards_dict["max_score"] - self.hard_disc_margin
                    if self.noisy_score:
                        data = data + torch.randn_like(data) * self.noise_scale
                    data = data >= score_margin
                indices = data.long()
                feat = encoder(indices)
            elif r_type == 'discrete_value':
                if self.noisy_score and not eval:
                    data = data + torch.randn_like(data) * self.noise_scale
                indices = (data * n_bins).long()
                indices = torch.clip(indices, max = n_bins - 1, min = 0)
                feat = encoder(indices)
                
            
            embs_list.append(feat)

        # --- 2. 堆叠 (Stack) ---
        # Shape: [B, 9, dim]
        stack_features = torch.stack(embs_list, dim=1)

        # --- 3. Mask 替换 (Vectorized) ---
        # 扩展 Null Embeddings: [9, dim] -> [B, 9, dim]
        null_features = self.null_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        
        # 扩展 Mask: [B, 9] -> [B, 9, 1] -> [B, 9, dim]
        mask_expanded = drop_mask.unsqueeze(-1).expand(-1, -1, self.condition_dim)
        
        # Apply Mask: True -> Null, False -> Real
        dropd_features = torch.where(mask_expanded, null_features, stack_features)

        # --- 4. 输出分歧 ---
        if self.merge_tokens:
            # 模式 A: 融合为一个 Global Vector
            # [B, 9, dim] -> [B, 9*dim]
            flattened_features = dropd_features.reshape(batch_size, -1)
            if self.return_both:
                output = self.output_mlp(flattened_features), dropd_features
            else:
                output = self.output_mlp(flattened_features)
        else:
            # 模式 B: 输出独立的 Tokens 序列
            # [B, 9, dim]
            output = dropd_features
            
        return output

class RewardEncoderV6(nn.Module):
    def __init__(self, embed_dim=256, condition_dim=64, merge_tokens=False, return_both = False, noisy_score = False, noise_scale = 0.02, ego_progress_key = "safe_ego_progress_normed", pdm_score_key="pdm_score"):
        """
        Args:
            embed_dim: merge模式下，最终输出的单一向量维度
            condition_dim: 每个独立 Metric 的 Embedding 维度 (也是如果不merge时的输出维度)
            merge_tokens: Bool. 
                          True -> 输出 [B, embed_dim] (融合为一个向量)
                          False -> 输出 [B, 9, condition_dim] (保持序列独立)
        """
        super().__init__()
        
        self.condition_dim = condition_dim
        self.merge_tokens = merge_tokens
        
        # 定义 Reward 的配置
        # 格式: (Name, Type, Param)
        # Type 'discrete': Param = num_embeddings (2 or 3)
        # Type 'continuous': Param = 1 (input dimension)
        self.reward_specs = [
            ('no_at_fault_collisions', 'discrete', 3),       # 0: NC {0, 0.5, 1}
            ('drivable_area_compliance', 'discrete', 2),     # 1: DAC {0, 1}
            ('driving_direction_compliance', 'discrete', 3), # 2: DDC {0, 0.5, 1}
            ('traffic_light_compliance', 'discrete', 2),     # 3: TLC {0, 1}
            (ego_progress_key, 'continuous', 1),               # 4: EP [0, 1]
            ('time_to_collision_within_bound', 'discrete', 2),# 5: TTC {0, 1}
            ('lane_keeping', 'discrete', 2),                 # 6: LK {0, 1}
            ('history_comfort', 'discrete', 2),              # 7: HC {0, 1}
            (pdm_score_key, 'continuous', 1)                   # 8: PDM [0, 1]
        ]
        self.pdm_score_key = pdm_score_key
        self.reward_keys = [v[0] for v in self.reward_specs]
        self.num_rewards = len(self.reward_specs)

        # --- 1. 构建独立的 Embedders ---
        # 使用 ModuleDict，根据名字索引，互不干扰
        self.embedders = nn.ModuleDict()
        
        for name, r_type, param in self.reward_specs:
            if r_type == 'discrete':
                # 离散变量: 独立的 Embedding 表
                self.embedders[name] = nn.Embedding(param, condition_dim)
            elif r_type == 'continuous':
                # 连续变量: 线性层充当 Soft Embedding
                # y = xW + b. 
                # x=0 -> 输出 b (Embedding A)
                # x=1 -> 输出 W+b (Embedding B)
                # 相当于在 A 和 B 之间插值
                self.embedders[name] = nn.Linear(1, condition_dim)

        # --- 2. 独立的 Null Embeddings ---
        # 为每一个 metric 定义一个独立的、可学习的 Null 向量
        # self.null_embeddings = nn.Parameter(torch.randn(self.num_rewards, condition_dim) * 0.02)
        
        self.signal_gates = nn.Parameter(torch.zeros([1, self.num_rewards, 1]))

        # --- 3. 融合层 (仅在 merge_tokens=True 时使用) ---
        if self.merge_tokens:
            total_concat_dim = condition_dim * self.num_rewards
            self.output_mlp = nn.Sequential(
                nn.Linear(total_concat_dim, total_concat_dim),
                nn.SiLU(),
                nn.Linear(total_concat_dim, embed_dim),
                nn.LayerNorm(embed_dim)
            )
        
        self.noisy_score = noisy_score
        self.noise_scale = noise_scale
        self.return_both = return_both

    def _map_ternary_to_index(self, x):
        """辅助函数：将 {0, 0.5, 1} 映射为 indices {0, 1, 2}"""
        return (x * 2).long().clamp(0, 2)

    def forward(self, rewards_dict, drop_mask=None, eval = False):
        """
        rewards_dict: 包含数据的字典，Key 必须与 self.reward_specs 中的 name 对应
        drop_mask: [B, 9] Boolean Tensor. True 代表丢弃 (使用 Null)。
        """
        # 随便取一个 tensor 获取 batch 信息
        batch_size = rewards_dict[self.pdm_score_key].shape[0]
        device = rewards_dict[self.pdm_score_key].device
        
        if drop_mask is None:
            drop_mask = torch.zeros((batch_size, self.num_rewards), dtype=torch.bool, device=device)
        else:
            drop_mask = drop_mask.bool().to(device)

        # --- 1. 遍历 Specs 处理每个 Reward ---
        embs_list = []
        
        for i, (name, r_type, _) in enumerate(self.reward_specs):
            data = rewards_dict[name]
            encoder = self.embedders[name]
            
            if r_type == 'discrete':
                # 处理 Ternary / Binary
                # 只要 num_embeddings=3 就是 Ternary，否则 Binary
                # 这种判断方式依赖于配置的正确性
                if encoder.num_embeddings == 3:
                    indices = self._map_ternary_to_index(data)
                else:
                    indices = data.long()
                
                # [B, dim]
                feat = encoder(indices)
                
            elif r_type == 'continuous':
                if self.noisy_score and not eval:
                    data = data + torch.randn_like(data) * self.noise_scale
                # [B] -> [B, 1] -> Linear -> [B, dim]
                feat = encoder(data.view(-1, 1))
            
            embs_list.append(feat)

        # --- 2. 堆叠 (Stack) ---
        # Shape: [B, 9, dim]
        stack_features = torch.stack(embs_list, dim=1)

        # --- 3. Mask 替换 (Vectorized) ---
        # 扩展 Null Embeddings: [9, dim] -> [B, 9, dim]
        # null_features = self.null_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        
        # 扩展 Mask: [B, 9] -> [B, 9, 1] -> [B, 9, dim]
        mask_expanded = drop_mask.unsqueeze(-1).expand(-1, -1, self.condition_dim)
        
        # Apply Mask: True -> Null, False -> Real
        # dropd_features = torch.where(mask_expanded, null_features, stack_features)
        dropd_features = stack_features * (~mask_expanded) * self.signal_gates



        # --- 4. 输出分歧 ---
        if self.merge_tokens:
            # 模式 A: 融合为一个 Global Vector
            # [B, 9, dim] -> [B, 9*dim]
            flattened_features = dropd_features.reshape(batch_size, -1)
            if self.return_both:
                output = self.output_mlp(flattened_features), dropd_features
            else:
                output = self.output_mlp(flattened_features)
        else:
            # 模式 B: 输出独立的 Tokens 序列
            # [B, 9, dim]
            output = dropd_features
            
        return output

class RewardEncoderV7(nn.Module):
    def __init__(self, embed_dim=256,
                 condition_dim=64,
                 merge_tokens=False,
                 return_both = False,
                 noisy_score = False,
                 noise_scale = 0.02,
                 ego_progress_key = "safe_ego_progress_normed",
                 pdm_score_key="pdm_score",
                 reward_keys = None):
        """
        Args:
            embed_dim: merge模式下，最终输出的单一向量维度
            condition_dim: 每个独立 Metric 的 Embedding 维度 (也是如果不merge时的输出维度)
            merge_tokens: Bool. 
                          True -> 输出 [B, embed_dim] (融合为一个向量)
                          False -> 输出 [B, 9, condition_dim] (保持序列独立)
        """
        super().__init__()
        
        self.condition_dim = condition_dim
        self.merge_tokens = merge_tokens
        
        # 定义 Reward 的配置
        # 格式: (Name, Type, Param)
        # Type 'discrete': Param = num_embeddings (2 or 3)
        # Type 'continuous': Param = 1 (input dimension)
        self.reward_specs = [
            ('no_at_fault_collisions', 'discrete', 3),       # 0: NC {0, 0.5, 1}
            ('drivable_area_compliance', 'discrete', 2),     # 1: DAC {0, 1}
            ('driving_direction_compliance', 'discrete', 3), # 2: DDC {0, 0.5, 1}
            ('traffic_light_compliance', 'discrete', 2),     # 3: TLC {0, 1}
            (ego_progress_key, 'continuous', 1),               # 4: EP [0, 1]
            ('time_to_collision_within_bound', 'discrete', 2),# 5: TTC {0, 1}
            ('lane_keeping', 'discrete', 2),                 # 6: LK {0, 1}
            ('history_comfort', 'discrete', 2),              # 7: HC {0, 1}
            (pdm_score_key, 'continuous', 1)                   # 8: PDM [0, 1]
        ]
        if reward_keys is not None:
            self.reward_specs = [rw for rw in self.reward_specs if rw[0] in reward_keys]
        self.pdm_score_key = pdm_score_key
        self.reward_keys = [v[0] for v in self.reward_specs]
        self.num_rewards = len(self.reward_specs)

        # --- 1. 构建独立的 Embedders ---
        # 使用 ModuleDict，根据名字索引，互不干扰
        self.embedders = nn.ModuleDict()
        
        for name, r_type, param in self.reward_specs:
            if r_type == 'discrete':
                # 离散变量: 独立的 Embedding 表
                self.embedders[name] = nn.Embedding(param, condition_dim)
            elif r_type == 'continuous':
                # 连续变量
                self.embedders[name] = nn.Sequential(
                    SinusoidalPosEmb(condition_dim),
                    nn.Linear(condition_dim, condition_dim * 4),
                    nn.Mish(),
                    nn.Linear(condition_dim * 4, condition_dim),
                )

        # --- 2. 独立的 Null Embeddings ---
        # 为每一个 metric 定义一个独立的、可学习的 Null 向量
        self.null_embeddings = nn.Parameter(torch.randn(self.num_rewards, condition_dim) * 0.02)

        # --- 3. 融合层 (仅在 merge_tokens=True 时使用) ---
        if self.merge_tokens:
            total_concat_dim = condition_dim * self.num_rewards
            self.output_mlp = nn.Sequential(
                nn.Linear(total_concat_dim, total_concat_dim),
                nn.SiLU(),
                nn.Linear(total_concat_dim, embed_dim),
                nn.LayerNorm(embed_dim)
            )
        
        self.noisy_score = noisy_score
        self.noise_scale = noise_scale
        self.return_both = return_both

    def _map_ternary_to_index(self, x):
        """辅助函数：将 {0, 0.5, 1} 映射为 indices {0, 1, 2}"""
        return (x * 2).long().clamp(0, 2)

    def forward(self, rewards_dict, drop_mask=None, eval = False):
        """
        rewards_dict: 包含数据的字典，Key 必须与 self.reward_specs 中的 name 对应
        drop_mask: [B, 9] Boolean Tensor. True 代表丢弃 (使用 Null)。
        """
        # 随便取一个 tensor 获取 batch 信息
        batch_size = rewards_dict[self.pdm_score_key].shape[0]
        device = rewards_dict[self.pdm_score_key].device
        
        if drop_mask is None:
            drop_mask = torch.zeros((batch_size, self.num_rewards), dtype=torch.bool, device=device)
        else:
            drop_mask = drop_mask.bool().to(device)

        # --- 1. 遍历 Specs 处理每个 Reward ---
        embs_list = []
        
        for i, (name, r_type, _) in enumerate(self.reward_specs):
            data = rewards_dict[name]
            encoder = self.embedders[name]
            
            if r_type == 'discrete':
                # 处理 Ternary / Binary
                # 只要 num_embeddings=3 就是 Ternary，否则 Binary
                # 这种判断方式依赖于配置的正确性
                if encoder.num_embeddings == 3:
                    indices = self._map_ternary_to_index(data)
                else:
                    indices = data.long()
                
                # [B, dim]
                feat = encoder(indices)
                
            elif r_type == 'continuous':
                if self.noisy_score and not eval:
                    data = data + torch.randn_like(data) * self.noise_scale
                # [B] -> [B, 1] -> Linear -> [B, dim]
                feat = encoder(data.view(-1, 1))
            
            embs_list.append(feat)

        # --- 2. 堆叠 (Stack) ---
        # Shape: [B, 9, dim]
        stack_features = torch.stack(embs_list, dim=1)

        # --- 3. Mask 替换 (Vectorized) ---
        # 扩展 Null Embeddings: [9, dim] -> [B, 9, dim]
        null_features = self.null_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        
        # 扩展 Mask: [B, 9] -> [B, 9, 1] -> [B, 9, dim]
        mask_expanded = drop_mask.unsqueeze(-1).expand(-1, -1, self.condition_dim)
        
        # Apply Mask: True -> Null, False -> Real
        dropd_features = torch.where(mask_expanded, null_features, stack_features)

        # --- 4. 输出分歧 ---
        if self.merge_tokens:
            # 模式 A: 融合为一个 Global Vector
            # [B, 9, dim] -> [B, 9*dim]
            flattened_features = dropd_features.reshape(batch_size, -1)
            if self.return_both:
                output = self.output_mlp(flattened_features), dropd_features
            else:
                output = self.output_mlp(flattened_features)
        else:
            # 模式 B: 输出独立的 Tokens 序列
            # [B, 9, dim]
            output = dropd_features
            
        return output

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