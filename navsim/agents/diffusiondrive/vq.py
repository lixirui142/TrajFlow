import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        """
        Args:
            num_embeddings (int): Codebook 的大小 (比如 512, 1024)。
            embedding_dim (int): 嵌入向量的维度 (对应输入数据的 channel 数)。
            commitment_cost (float): 承诺损失的权重 (beta)，通常设为 0.25 到 1.0 之间。
        """
        super(VectorQuantizer, self).__init__()
        
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        
        # 初始化 Codebook
        self.embedding = nn.Embedding(self.num_embeddings, self.embedding_dim)
        
        # 权重初始化通常很重要，这里使用均匀分布以确保初始覆盖
        self.embedding.weight.data.uniform_(-1.0 / self.num_embeddings, 1.0 / self.num_embeddings)

    def forward(self, inputs):
        """
        Args:
            inputs: 输入张量，形状为 [batch_size, channel] (也就是 embedding_dim)
        Returns:
            quantized: 量化后的张量 (梯度可传导)，形状 [batch_size, channel]
            loss: VQ 损失 (Codebook loss + Commitment loss)
            perplexity: 用于监控 Codebook 利用率的指标
            encodings: One-hot 编码形式
        """
        # 1. 计算距离 (Squared Euclidean Distance)
        # 公式: (x - y)^2 = x^2 + y^2 - 2xy
        # inputs shape: [B, C]
        # embedding weight shape: [K, C]
        
        # 计算输入向量的平方和: [B, 1]
        distances = (torch.sum(inputs**2, dim=1, keepdim=True) 
                    # 计算 Codebook 向量的平方和: [1, K]
                    + torch.sum(self.embedding.weight**2, dim=1)
                    # 减去 2 * 输入 * Codebook (矩阵乘法): [B, K]
                    - 2 * torch.matmul(inputs, self.embedding.weight.t()))
            
        # 2. 找到最近的 Codebook 索引
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1) # [B, 1]
        
        # 生成 One-hot 编码 (可选，用于可视化或调试)
        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)
        
        # 3. 量化 (根据索引取回向量)
        quantized = self.embedding(encoding_indices).squeeze(1) # [B, C]
        
        # 4. 计算损失
        # Loss = Codebook Loss + beta * Commitment Loss
        # Codebook Loss: 让 Codebook 向量向 Encoder 输出靠近
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        # Commitment Loss: 让 Encoder 输出不至于波动太大，向 Codebook 靠近
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        
        loss = q_latent_loss + self.commitment_cost * e_latent_loss
        
        # 5. Straight-Through Estimator (STE)
        # 前向传播时：我们希望输出是 quantized
        # 反向传播时：quantized 的梯度是断的(因为 argmin)，我们希望梯度直接流回 inputs
        # 技巧: quantized = inputs + (quantized - inputs).detach()
        # 这样在前向时值是 quantized，在反向时 (quantized - inputs) 这一项梯度为0，梯度直接即为 inputs 的梯度
        quantized = inputs + (quantized - inputs).detach()
        
        # 6. 计算 Perplexity (困惑度)
        # 这是一个很有用的 metric，用来观察多少个 codebook 向量被实际使用了
        # 如果 perplexity 很低，说明发生了 "Codebook Collapse" (大部分 input 都映射到了同一个 code)
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
        
        return quantized, loss, perplexity, encoding_indices