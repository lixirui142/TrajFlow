import math
import pickle
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import copy

from tqdm import tqdm
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
from navsim.agents.diffusiondrive.transfuser_backbone import TransfuserBackbone
from navsim.agents.diffusiondrive.transfuser_features import BoundingBox2DIndex
from navsim.common.enums import StateSE2Index
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler, FlowMatchHeunDiscreteScheduler
from navsim.agents.diffusiondrive.modules.conditional_unet1d import ConditionalUnet1D,SinusoidalPosEmb
import torch.nn.functional as F
from navsim.agents.diffusiondrive.modules.blocks import linear_relu_ln,bias_init_with_prob, gen_sineembed_for_position, GridSampleCrossBEVAttention
from navsim.agents.diffusiondrive.modules.multimodal_loss import DiffLossComputer, LossComputer
from torch.nn import TransformerDecoder,TransformerDecoderLayer
from typing import Any, List, Dict, Optional, Union
from torch.utils.data import default_collate
from scipy.stats import gaussian_kde
from navsim.agents.diffusiondrive.utils import RewardConditionEncoder, REWARD_KEYS, RewardEncoderV2, RewardEncoderV3, RewardEncoderV4, RewardEncoderV5, RewardEncoderV6, RewardEncoderV7
from navsim.agents.transfuser.transfuser_model import TrajectoryHead as TransfuserTrajectoryHead
from navsim.agents.diffusiondrive.proc_score import calculate_expected_scores_batch, proc_reward
import os
EVAL = bool(int(os.environ["EVAL"])) if "EVAL" in os.environ else False
DEBUG = bool(int(os.environ["DEBUG"])) if "DEBUG" in os.environ else False
RETURN_HORIZON = 8
HORIZON = 8
TIME_INTERVAL = 0.5
ACTION_DIM_IN = 4
ACTION_DIM_OUT = 4
ACTION_DIM_ORI = 3
REWARD_DIM_IN = 64
STATUS_LEM = 11
NORM_RANGE = 2
# V2: use keyval instead of upscaled bev feature map for scene cross attention

class V2TransfuserModel(nn.Module):
    """Torch module for Transfuser."""

    def __init__(self, config: TransfuserConfig):
        """
        Initializes TransFuser torch module.
        :param config: global config dataclass of TransFuser.
        """

        super().__init__()

        self._query_splits = [
            1,
            config.num_bounding_boxes,
        ]

        self._config = config
        self._backbone = TransfuserBackbone(config)

        self._keyval_embedding = nn.Embedding(8**2 + 1, config.tf_d_model)  # 8x8 feature grid + trajectory
        self._query_embedding = nn.Embedding(sum(self._query_splits), config.tf_d_model)

        # usually, the BEV features are variable in size.
        self._bev_downscale = nn.Conv2d(512, config.tf_d_model, kernel_size=1)
        self._status_encoding = nn.Linear(config.status_len, config.tf_d_model)

        self._bev_semantic_head = nn.Sequential(
            nn.Conv2d(
                config.bev_features_channels,
                config.bev_features_channels,
                kernel_size=(3, 3),
                stride=1,
                padding=(1, 1),
                bias=True,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                config.bev_features_channels,
                config.num_bev_classes,
                kernel_size=(1, 1),
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.Upsample(
                size=(config.lidar_resolution_height // 2, config.lidar_resolution_width),
                mode="bilinear",
                align_corners=False,
            ),
        )

        tf_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )

        self._tf_decoder = nn.TransformerDecoder(tf_decoder_layer, config.tf_num_layers)
        self._agent_head = AgentHead(
            num_agents=config.num_bounding_boxes,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
        )

        self.cross_bev_attention_type = self._config.cross_bev_attention_type

        if self.cross_bev_attention_type != "keyval":
            self.bev_proj = nn.Sequential(
                *linear_relu_ln(config.tf_d_ffn, 1, 1,320),
            )

        self._transfuser_trajectory_head = TransfuserTrajectoryHead(
            num_poses=config.trajectory_sampling.num_poses,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
        )
        
        # if hasattr(config, "reward_dp_d_model"):
        #     config.tf_d_model = config.reward_dp_d_model
        self.without_dp_head = config.without_dp_head if hasattr(config, "without_dp_head") else False
        if not self.without_dp_head:
            self._trajectory_head = TrajectoryHead(
                num_poses=config.trajectory_sampling.num_poses,
                d_ffn=config.tf_d_ffn,
                d_model=config.tf_d_model,
                n_layers=config.transformer_n_layers,
                config=config,
                reward_encoder=config.reward_encoder,
                reward_injection=config.reward_injection
            )

    def forward(self, features: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]=None, multi_return=False) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""

        camera_feature: torch.Tensor = features["camera_feature"]
        lidar_feature: torch.Tensor = features["lidar_feature"]
        status_feature: torch.Tensor = features["status_feature"]
        
        tokens: torch.Tensor = features["token"] if "token" in features else None

        batch_size = status_feature.shape[0]

        bev_feature_upscale, bev_feature, _ = self._backbone(camera_feature, lidar_feature)
        cross_bev_feature = bev_feature_upscale
        bev_spatial_shape = bev_feature_upscale.shape[2:]
        concat_cross_bev_shape = bev_feature.shape[2:]
        bev_feature = self._bev_downscale(bev_feature).flatten(-2, -1)
        bev_feature = bev_feature.permute(0, 2, 1)
        status_encoding = self._status_encoding(status_feature)
        # not sure whether concat ego status to scene feature is good
        keyval = torch.concatenate([bev_feature, status_encoding[:, None]], dim=1)
        keyval += self._keyval_embedding.weight[None, ...]

        query = self._query_embedding.weight[None, ...].repeat(batch_size, 1, 1)
        query_out = self._tf_decoder(query, keyval)

        bev_semantic_map = self._bev_semantic_head(bev_feature_upscale)
        trajectory_query, agents_query = query_out.split(self._query_splits, dim=1)

        output: Dict[str, torch.Tensor] = {"bev_semantic_map": bev_semantic_map}

        transfuser_trajectory = self._transfuser_trajectory_head(trajectory_query)["trajectory"]
        output["transfuser_trajectory"] = transfuser_trajectory


        agents = self._agent_head(agents_query)
        output.update(agents)

        if self.without_dp_head:
            output.update({"trajectory": transfuser_trajectory,"trajectory_loss":0})
            return output

        if self.cross_bev_attention_type == "keyval":
            trajectory = self._trajectory_head(query_out, keyval, targets=targets, token = tokens, anchor_trajectory = transfuser_trajectory, multi_return = multi_return)
        else:
            concat_cross_bev = keyval[:,:-1].permute(0,2,1).contiguous().view(batch_size, -1, concat_cross_bev_shape[0], concat_cross_bev_shape[1])
            # upsample to the same shape as bev_feature_upscale
            concat_cross_bev = F.interpolate(concat_cross_bev, size=bev_spatial_shape, mode='bilinear', align_corners=False)
            # concat concat_cross_bev and cross_bev_feature
            cross_bev_feature = torch.cat([concat_cross_bev, cross_bev_feature], dim=1)

            cross_bev_feature = self.bev_proj(cross_bev_feature.flatten(-2,-1).permute(0,2,1))
            if self.cross_bev_attention_type == "grid":
                cross_bev_feature = cross_bev_feature.permute(0,2,1).contiguous().view(batch_size, -1, bev_spatial_shape[0], bev_spatial_shape[1])

            trajectory = self._trajectory_head(query_out, cross_bev_feature, targets=targets, token = tokens, bev_spatial_shape=bev_spatial_shape, anchor_trajectory = transfuser_trajectory, multi_return = multi_return)
        output.update(trajectory)


        return output

class AgentHead(nn.Module):
    """Bounding box prediction head."""

    def __init__(
        self,
        num_agents: int,
        d_ffn: int,
        d_model: int,
    ):
        """
        Initializes prediction head.
        :param num_agents: maximum number of agents to predict
        :param d_ffn: dimensionality of feed-forward network
        :param d_model: input dimensionality
        """
        super(AgentHead, self).__init__()

        self._num_objects = num_agents
        self._d_model = d_model
        self._d_ffn = d_ffn

        self._mlp_states = nn.Sequential(
            nn.Linear(self._d_model, self._d_ffn),
            nn.ReLU(),
            nn.Linear(self._d_ffn, BoundingBox2DIndex.size() + 2), # add vx,vy
        )

        self._mlp_label = nn.Sequential(
            nn.Linear(self._d_model, 1),
        )

    def forward(self, agent_queries) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""

        agent_states = self._mlp_states(agent_queries)
        agent_states[..., BoundingBox2DIndex.POINT] = agent_states[..., BoundingBox2DIndex.POINT].tanh() * 32
        agent_states[..., BoundingBox2DIndex.HEADING] = agent_states[..., BoundingBox2DIndex.HEADING].tanh() * np.pi

        agent_labels = self._mlp_label(agent_queries).squeeze(dim=-1)

        return {"agent_states": agent_states, "agent_labels": agent_labels}

class DiffMotionPlanningRefinementModule(nn.Module):
    def __init__(
        self,
        embed_dims=256,
        ego_fut_ts=8,
        ego_fut_mode=20,
        if_zeroinit_reg=True,
    ):
        super(DiffMotionPlanningRefinementModule, self).__init__()
        self.embed_dims = embed_dims
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.plan_cls_branch = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2),
            nn.Linear(embed_dims, 1),
        )
        self.plan_reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, ego_fut_ts * 3),
        )
        self.if_zeroinit_reg = False

        self.init_weight()

    def init_weight(self):
        if self.if_zeroinit_reg:
            nn.init.constant_(self.plan_reg_branch[-1].weight, 0)
            nn.init.constant_(self.plan_reg_branch[-1].bias, 0)

        bias_init = bias_init_with_prob(0.01)
        nn.init.constant_(self.plan_cls_branch[-1].bias, bias_init)
    def forward(
        self,
        traj_feature,
    ):
        bs, ego_fut_mode, _ = traj_feature.shape

        # 6. get final prediction
        traj_feature = traj_feature.view(bs, ego_fut_mode,-1)
        plan_cls = self.plan_cls_branch(traj_feature).squeeze(-1)
        traj_delta = self.plan_reg_branch(traj_feature)
        plan_reg = traj_delta.reshape(bs,ego_fut_mode, self.ego_fut_ts, 3)

        return plan_reg, plan_cls
class ModulationLayer(nn.Module):

    def __init__(self, embed_dims: int, condition_dims: int):
        super(ModulationLayer, self).__init__()
        self.if_zeroinit_scale=False
        self.embed_dims = embed_dims
        self.scale_shift_mlp = nn.Sequential(
            nn.Mish(),
            nn.Linear(condition_dims, embed_dims*2),
        )
        self.init_weight()

    def init_weight(self):
        if self.if_zeroinit_scale:
            nn.init.constant_(self.scale_shift_mlp[-1].weight, 0)
            nn.init.constant_(self.scale_shift_mlp[-1].bias, 0)

    def forward(
        self,
        traj_feature,
        time_embed,
        global_cond=None,
        global_img=None,
    ):
        if global_cond is not None:
            global_feature = torch.cat([
                    global_cond, time_embed
                ], axis=-1)
        else:
            global_feature = time_embed
        if global_img is not None:
            global_img = global_img.flatten(2,3).permute(0,2,1).contiguous()
            global_feature = torch.cat([
                    global_img, global_feature
                ], axis=-1)
        
        scale_shift = self.scale_shift_mlp(global_feature)
        scale,shift = scale_shift.chunk(2,dim=-1)
        traj_feature = traj_feature * (1 + scale) + shift
        return traj_feature


# class CustomTransformerDecoderLayer(nn.Module):
#     def __init__(self, 
#                  num_poses,
#                  d_model,
#                  d_ffn,
#                  config,
#                  ):
#         super().__init__()
#         self.dropout = nn.Dropout(0.1)
#         self.dropout1 = nn.Dropout(0.1)
#         self.cross_bev_attention = GridSampleCrossBEVAttention(
#             config.tf_d_model,
#             config.tf_num_head,
#             num_points=num_poses,
#             config=config,
#             in_bev_dims=256,
#         )
#         self.cross_agent_attention = nn.MultiheadAttention(
#             config.tf_d_model,
#             config.tf_num_head,
#             dropout=config.tf_dropout,
#             batch_first=True,
#         )
#         self.cross_ego_attention = nn.MultiheadAttention(
#             config.tf_d_model,
#             config.tf_num_head,
#             dropout=config.tf_dropout,
#             batch_first=True,
#         )
#         self.ffn = nn.Sequential(
#             nn.Linear(config.tf_d_model, config.tf_d_ffn),
#             nn.ReLU(),
#             nn.Linear(config.tf_d_ffn, config.tf_d_model),
#         )
#         self.norm1 = nn.LayerNorm(config.tf_d_model)
#         self.norm2 = nn.LayerNorm(config.tf_d_model)
#         self.norm3 = nn.LayerNorm(config.tf_d_model)
#         self.time_modulation = ModulationLayer(config.tf_d_model,256)
#         self.task_decoder = DiffMotionPlanningRefinementModule(
#             embed_dims=config.tf_d_model,
#             ego_fut_ts=num_poses,
#             ego_fut_mode=20,
#         )

#     def forward(self, 
#                 traj_feature, 
#                 noisy_traj_points, 
#                 bev_feature, 
#                 bev_spatial_shape, 
#                 agents_query, 
#                 ego_query, 
#                 time_embed, 
#                 status_encoding,
#                 global_img=None):
#         traj_feature = self.cross_bev_attention(traj_feature,noisy_traj_points,bev_feature,bev_spatial_shape)
#         traj_feature = traj_feature + self.dropout(self.cross_agent_attention(traj_feature, agents_query,agents_query)[0])
#         traj_feature = self.norm1(traj_feature)
        
#         # traj_feature = traj_feature + self.dropout(self.self_attn(traj_feature, traj_feature, traj_feature)[0])

#         # 4.5 cross attention with  ego query
#         traj_feature = traj_feature + self.dropout1(self.cross_ego_attention(traj_feature, ego_query,ego_query)[0])
#         traj_feature = self.norm2(traj_feature)
        
#         # 4.6 feedforward network
#         traj_feature = self.norm3(self.ffn(traj_feature))
#         # 4.8 modulate with time steps
#         traj_feature = self.time_modulation(traj_feature, time_embed,global_cond=None,global_img=global_img)
        
#         # 4.9 predict the offset & heading
#         poses_reg, poses_cls = self.task_decoder(traj_feature) #bs,20,8,3; bs,20
#         poses_reg[...,:2] = poses_reg[...,:2] + noisy_traj_points
#         poses_reg[..., StateSE2Index.HEADING] = poses_reg[..., StateSE2Index.HEADING].tanh() * np.pi

#         return poses_reg, poses_cls
# def _get_clones(module, N):
#     # FIXME: copy.deepcopy() is not defined on nn.module
#     return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


# class CustomTransformerDecoder(nn.Module):
#     def __init__(
#         self, 
#         decoder_layer, 
#         num_layers,
#         norm=None,
#     ):
#         super().__init__()
#         torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")
#         self.layers = _get_clones(decoder_layer, num_layers)
#         self.num_layers = num_layers
    
#     def forward(self, 
#                 traj_feature, 
#                 noisy_traj_points, 
#                 bev_feature, 
#                 bev_spatial_shape, 
#                 agents_query, 
#                 ego_query, 
#                 time_embed, 
#                 status_encoding,
#                 global_img=None):
#         poses_reg_list = []
#         poses_cls_list = []
#         traj_points = noisy_traj_points
#         for mod in self.layers:
#             poses_reg, poses_cls = mod(traj_feature, traj_points, bev_feature, bev_spatial_shape, agents_query, ego_query, time_embed, status_encoding,global_img)
#             poses_reg_list.append(poses_reg)
#             poses_cls_list.append(poses_cls)
#             traj_points = poses_reg[...,:2].clone().detach()
#         return poses_reg_list, poses_cls_list

class AdaLayerNormContinuous(nn.Module):
    r"""
    Adaptive normalization layer with a norm layer (layer_norm or rms_norm).

    Args:
        embedding_dim (`int`): Embedding dimension to use during projection.
        conditioning_embedding_dim (`int`): Dimension of the input condition.
        elementwise_affine (`bool`, defaults to `True`):
            Boolean flag to denote if affine transformation should be applied.
        eps (`float`, defaults to 1e-5): Epsilon factor.
        bias (`bias`, defaults to `True`): Boolean flag to denote if bias should be use.
        norm_type (`str`, defaults to `"layer_norm"`):
            Normalization layer to use. Values supported: "layer_norm", "rms_norm".
    """

    def __init__(
        self,
        embedding_dim: int,
        conditioning_embedding_dim: int,
        # NOTE: It is a bit weird that the norm layer can be configured to have scale and shift parameters
        # because the output is immediately scaled and shifted by the projected conditioning embeddings.
        # Note that AdaLayerNorm does not let the norm layer have scale and shift parameters.
        # However, this is how it was implemented in the original code, and it's rather likely you should
        # set `elementwise_affine` to False.
        elementwise_affine=True,
        eps=1e-5,
        bias=True,
    ):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(conditioning_embedding_dim, embedding_dim * 2, bias=bias)
        self.norm = nn.LayerNorm(embedding_dim, eps, elementwise_affine, bias)


    def forward(self, x: torch.Tensor, conditioning_embedding: torch.Tensor) -> torch.Tensor:
        # convert back to the original dtype in case `conditioning_embedding`` is upcasted to float32 (needed for hunyuanDiT)
        emb = self.linear(self.silu(conditioning_embedding).to(x.dtype))
        scale, shift = torch.chunk(emb, 2, dim=1)
        x = self.norm(x) * (1 + scale)[:, None, :] + shift[:, None, :]
        return x

class GEGLU(nn.Module):
    r"""
    A [variant](https://huggingface.co/papers/2002.05202) of the gated linear unit activation function.

    Parameters:
        dim_in (`int`): The number of channels in the input.
        dim_out (`int`): The number of channels in the output.
        bias (`bool`, defaults to True): Whether to use a bias in the linear layer.
    """

    def __init__(self, dim_in: int, dim_out: int, bias: bool = True):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2, bias=bias)

    def gelu(self, gate: torch.Tensor) -> torch.Tensor:
        return F.gelu(gate)

    def forward(self, hidden_states):
        hidden_states = self.proj(hidden_states)
        hidden_states, gate = hidden_states.chunk(2, dim=-1)
        return hidden_states * self.gelu(gate)

class CustomTransformerDecoderLayer(nn.Module):
    def __init__(self, 
                 num_poses,
                 d_model,
                 d_ffn,
                 config,
                 ada_dim = None,
                 add_agent_dropout = False
                 ):
        super().__init__()

        self.self_attention = nn.MultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )

        self.cross_bev_attention_type = config.cross_bev_attention_type
        if config.cross_bev_attention_type == "grid":
            self.cross_bev_attention = GridSampleCrossBEVAttention(
                config.tf_d_model,
                config.tf_num_head,
                num_points=num_poses,
                config=config,
                in_bev_dims=config.tf_d_model,
            )
        else:
            self.cross_bev_attention = nn.MultiheadAttention(
                config.tf_d_model,
                config.tf_num_head,
                dropout=config.tf_dropout,
                batch_first=True,
            )

        self.with_agent = config.with_agent
        if self.with_agent:
            self.cross_agent_attention = nn.MultiheadAttention(
                config.tf_d_model,
                config.tf_num_head,
                dropout=config.tf_dropout,
                batch_first=True,
            )
            self.norm3 = AdaLayerNormContinuous(config.tf_d_model, ada_dim)
        
        self.ffn = nn.Sequential(
            GEGLU(config.tf_d_model, config.tf_d_ffn),
            nn.Linear(config.tf_d_ffn, config.tf_d_model),
        )
        ada_dim = config.tf_d_model if ada_dim is None else ada_dim
        self.norm1 = AdaLayerNormContinuous(config.tf_d_model, ada_dim)
        self.norm2 = AdaLayerNormContinuous(config.tf_d_model, ada_dim)

        self.norm4 = nn.LayerNorm(config.tf_d_model)
        
        self.add_agent_dropout = add_agent_dropout
        if add_agent_dropout:
            self.agent_drop_out = nn.Dropout(0.1)


    def forward(self, 
                traj_feature,
                bev_feature,
                agents_feature,
                time_embed,
                noisy_traj_points = None,
                bev_spatial_shape = None):
        traj_feature = self.norm1(traj_feature, time_embed)
        traj_feature = traj_feature + self.self_attention(traj_feature, traj_feature, traj_feature)[0]
        
        traj_feature = self.norm2(traj_feature, time_embed)
        if self.cross_bev_attention_type == "grid":
            traj_feature = traj_feature + self.cross_bev_attention(traj_feature,noisy_traj_points,bev_feature,bev_spatial_shape)
        else:
            traj_feature = traj_feature + self.cross_bev_attention(traj_feature, bev_feature, bev_feature)[0]
        if self.with_agent:
            traj_feature = self.norm3(traj_feature, time_embed)
            if self.add_agent_dropout:
                traj_feature = traj_feature + self.agent_drop_out(self.cross_agent_attention(traj_feature, agents_feature, agents_feature)[0])
            else:
                traj_feature = traj_feature + self.cross_agent_attention(traj_feature, agents_feature, agents_feature)[0]
        
        traj_feature = self.norm4(traj_feature)
        traj_feature = traj_feature + self.ffn(traj_feature)

        return traj_feature

def _get_clones(module, N):
    # FIXME: copy.deepcopy() is not defined on nn.module
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


# V2
class SeqPosEmb(nn.Module):
    def __init__(self, dim, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0)) # [1, Max_Len, Dim]

    def forward(self, x):
        # x shape: [1, seq_len] or scalar
        # 这里传入 indices 或者直接截取
        seq_len = x.shape[1]
        return self.pe[:, :seq_len, :]


class CustomTransformerDecoder(nn.Module):
    def __init__(
        self, 
        decoder_layer, 
        num_layers,
        d_model,
        reward_injection = "concat",
        num_rewards = 9,
        pred_reward = False,
        sin_dim = None,
        proj_in = "linear",
        merge_points = False,
        proj_out = "single",
        keyval_pos_emb_len = None
    ):
        super().__init__()
        torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.sin_dim = sin_dim
        
        self.merge_points = merge_points

        if sin_dim is not None:
            dim_in = sin_dim + 2
        else:
            dim_in = ACTION_DIM_IN
        
        if merge_points:
            dim_in = dim_in * HORIZON
        
        if proj_in == "linear":
            self.proj_in_traj = nn.Linear(dim_in, d_model)
        elif proj_in == "linear_relu_ln":
            self.proj_in_traj = nn.Sequential(
                *linear_relu_ln(d_model, 1, 1,dim_in),
                nn.Linear(d_model, d_model),
            )
        dim_out = ACTION_DIM_OUT
        if self.merge_points:
            dim_out = HORIZON * dim_out
        if proj_out == "single":
            self.proj_out_traj = nn.Linear(d_model, dim_out) # to x,y,heading_sin,heading_cos
        elif proj_out == "multi":
            self.proj_out_traj = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, dim_out),
            )
        self.proj_out_traj = nn.Linear(d_model, dim_out) # to x,y,heading_sin,heading_cos
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.Mish(),
            nn.Linear(d_model * 4, d_model),
        )
        if not self.merge_points:
            self.traj_pos_emb = SeqPosEmb(d_model, max_len=HORIZON)
        if "concat" in reward_injection or "cross" in reward_injection:
            self.reward_pos_emb = nn.Parameter(torch.randn(1, num_rewards, d_model) * 0.02)
            self.type_emb_reward = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            self.type_emb_traj = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.input_norm = nn.LayerNorm(d_model)
        self.reward_injection = reward_injection
        self.pred_reward = pred_reward
        if pred_reward:
            self.proj_out_reward = nn.Linear(d_model, 1)
        self.keyval_pos_emb_len = keyval_pos_emb_len
        if keyval_pos_emb_len is not None:
            self.keyval_pos_emb = nn.Parameter(
                torch.zeros(
                    1,
                    keyval_pos_emb_len,
                    d_model,
                )
            )

    
    def traj_encoding(self, raw_traj):
        traj_len = raw_traj.shape[1]
        device = raw_traj.device
        if self.sin_dim is not None:
            traj_pos_emb = gen_sineembed_for_position(raw_traj,hidden_dim=self.sin_dim)
            traj_emb = torch.cat([traj_pos_emb, raw_traj[...,2:]], dim = -1)
        else:
            traj_emb = raw_traj
        
        if self.merge_points:
            traj_emb = traj_emb.flatten(-2)
            traj_emb = traj_emb.unsqueeze(1)
            traj_emb = self.proj_in_traj(traj_emb)
        else:
            traj_emb = self.proj_in_traj(traj_emb)
            pos_ids = torch.arange(traj_len, device=device).unsqueeze(0)
            t_pos_emb = self.traj_pos_emb(pos_ids)
            traj_emb = traj_emb + t_pos_emb

        return traj_emb

    def forward(self, 
                sample, 
                bev_feature, 
                agents_feature, 
                timestep,
                reward_cond_emb,
                noisy_traj_points = None,
                bev_spatial_shape = None):

        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(sample.shape[0])

        # scale from [0-1] to [0-1000]
        timesteps = timesteps * 1000
        time_embed = self.time_mlp(timesteps)

        traj_len = sample.shape[1]
        traj_emb = self.traj_encoding(sample)
        

        input_tokens = traj_emb
        cross_tokens = bev_feature
        cond_embed = time_embed

        if isinstance(reward_cond_emb, tuple):
            reward_cond_emb_merged, reward_cond_emb = reward_cond_emb
        else:
            reward_cond_emb_merged = reward_cond_emb
        
        if "adaln" in self.reward_injection:
            cond_embed = torch.cat([time_embed, reward_cond_emb_merged], dim = -1)

        if "concat" in self.reward_injection:
            reward_emb = reward_cond_emb + self.reward_pos_emb + self.type_emb_reward
            traj_emb = traj_emb + self.type_emb_traj
            input_tokens = torch.cat([reward_emb, traj_emb], dim=1)
        elif "cross" in self.reward_injection:
            reward_emb = reward_cond_emb + self.reward_pos_emb + self.type_emb_reward
            bev_feature = bev_feature + self.type_emb_traj
            cross_tokens = torch.cat([reward_emb, bev_feature], dim=1)

        if self.keyval_pos_emb_len is not None:
            cross_tokens = cross_tokens + self.keyval_pos_emb
        input_tokens = self.input_norm(input_tokens)

        for mod in self.layers:
            input_tokens = mod(input_tokens,cross_tokens, agents_feature, cond_embed, noisy_traj_points = noisy_traj_points, bev_spatial_shape = bev_spatial_shape)
        
        s_tokens, x_tokens = input_tokens[:,:-traj_len,:], input_tokens[:,-traj_len:,:]
        x_pred = self.proj_out_traj(x_tokens)
        if self.pred_reward:
            s_pred = self.proj_out_reward(s_tokens)
        else:
            s_pred = None
        
        if self.merge_points:
            x_pred = x_pred.view(x_pred.shape[0], traj_len, -1)
        
        return s_pred, x_pred


class TrajectoryHead(nn.Module):
    """Trajectory prediction head."""

    def __init__(self, num_poses: int, d_ffn: int, d_model: int, n_layers: str, config: TransfuserConfig,
                 reward_encoder = "v2",
                 reward_injection = "concat"):
        """
        Initializes trajectory head.
        :param num_poses: number of (x,y,θ) poses to predict
        :param d_ffn: dimensionality of feed-forward network
        :param d_model: input dimensionality
        """
        super(TrajectoryHead, self).__init__()

        self._num_poses = num_poses
        self._d_model = d_model
        self._d_ffn = d_ffn
        self._n_layers = n_layers
        self.diff_loss_weight = 2.0
        self.ego_fut_mode = 20
        self.sampling_alpha = config.sampling_alpha if hasattr(config, "sampling_alpha") else 0.6
        self.num_traj_sample = config.num_traj_sample
        #suppose x,y has the same range
        self.lidar_max = config.lidar_max_x
        self.lidar_min = config.lidar_min_x

        self.diffusion_scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000,
        )

        # reward_pack_path = "/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/dataset/traj_pdm_v2/ori/navtrain_8192_density.pkl"
        # with open(reward_pack_path, "rb") as f:
        #     self.reward_pack = pickle.load(f)
        
        self.reward_pack = None
        self.reward_pack_path = config.reward_pack_path
        
        traj_list_path = config.traj_list_path
        traj_list = np.load(traj_list_path)
        self.raw_traj_list = traj_list

        self.traj_list = nn.Parameter(
            torch.tensor(traj_list[:,4::5,:], dtype=torch.float32),
            requires_grad=False,
        )
        global HORIZON
        HORIZON = self.traj_list.shape[1]

        # plan_anchor = np.load(plan_anchor_path)

        # self.plan_anchor = nn.Parameter(
        #     torch.tensor(plan_anchor, dtype=torch.float32),
        #     requires_grad=False,
        # ) # 20,8,2
        # self.plan_anchor_encoder = nn.Sequential(
        #     *linear_relu_ln(d_model, 1, 1,512),
        #     nn.Linear(d_model, d_model),
        # )

        self.pred_reward = config.pred_reward
        ada_dim = config.tf_d_model * 2 if "adaln" in reward_injection else config.tf_d_model
        add_agent_dropout = config.add_agent_dropout if hasattr(config, "add_agent_dropout") else False
        diff_decoder_layer = CustomTransformerDecoderLayer(
            num_poses=num_poses,
            d_model=d_model,
            d_ffn=d_ffn,
            config=config,
            ada_dim = ada_dim,
            add_agent_dropout = add_agent_dropout
        )
        
        encoder_kwargs = {
            "merge_tokens": ("adaln" in reward_injection),
            "condition_dim": d_model
        }
        if hasattr(config, "encoder_config"):
            encoder_kwargs.update(config.encoder_config)
        # encoder_kwargs = config.encoder_config if hasattr(config, "encoder_config") else dict()
        if reward_encoder == "v2":
            self.reward_cond_encoder = RewardEncoderV2(**encoder_kwargs)
        elif reward_encoder == "v3":
            self.reward_cond_encoder = RewardEncoderV3(**encoder_kwargs)
        elif reward_encoder == "v4":
            self.reward_cond_encoder = RewardEncoderV4(**encoder_kwargs)
        elif reward_encoder == "v5":
            self.reward_cond_encoder = RewardEncoderV5(**encoder_kwargs)
        elif reward_encoder == "v6":
            self.reward_cond_encoder = RewardEncoderV6(**encoder_kwargs)
        elif reward_encoder == "v7":
            self.reward_cond_encoder = RewardEncoderV7(**encoder_kwargs)
        self.num_rewards = self.reward_cond_encoder.num_rewards
        # if "score_bins" in encoder_kwargs and encoder_kwargs["score_bins"] > 1:
        self.inference_pdm_score = config.inference_pdm_score if hasattr(config, "inference_pdm_score") else 0.95
        self.pdm_score_key = encoder_kwargs["pdm_score_key"] if "pdm_score_key" in encoder_kwargs else "pdm_score"
        self.ego_progress_key = encoder_kwargs["ego_progress_key"] if "ego_progress_key" in encoder_kwargs else "ego_progress"
        print("Inference", self.pdm_score_key, "set to", self.inference_pdm_score)
        
        # self.reward_encoder = reward_encoder

        decoder_kwargs = config.decoder_config if hasattr(config, "decoder_config") else dict()
        self.reward_injection = reward_injection
        self.diff_decoder = CustomTransformerDecoder(diff_decoder_layer, n_layers, d_model, reward_injection = reward_injection, num_rewards=self.num_rewards, pred_reward = config.pred_reward, **decoder_kwargs)
        # num_reward = 5 if reward_encoder == "v3" else 9



        # self.loss_computer = DiffLossComputer(config)

        self.inference_num_timesteps = config.inference_num_timesteps

        self.reward_target_keys = [
            'no_at_fault_collisions',
            'drivable_area_compliance',
            'driving_direction_compliance',
            'traffic_light_compliance',
            'ego_progress',
            'time_to_collision_within_bound',
            'lane_keeping',
            'history_comfort',
            'pdm_score'                 # 8: PDM [0, 1]
        ]

        self.traj_weight_key = config.traj_weight_key if hasattr(config, "traj_weight_key") else "prob_density"
        self.density_weight = self.traj_weight_key == "prob_density"

        if hasattr(config, "reward_config"):
            reward_proc_kwargs = config.reward_config
        else:
            reward_proc_kwargs = dict()
        if hasattr(config, "score_norm"):
            reward_proc_kwargs["score_norm"] = config.score_norm
        if hasattr(config, "score_above"):
            reward_proc_kwargs["score_above"] = config.score_above
        
        self.reward_proc_kwargs = reward_proc_kwargs
        self.add_optimal_sample = config.add_optimal_sample if hasattr(config, "add_optimal_sample") else False
        timestep_min, timestep_max = config.timestep_range if hasattr(config, "timestep_range") else (0,1)
        self.timestep_min = timestep_min
        self.timestep_scale = timestep_max - timestep_min
        self.inference_init_step = config.inference_init_step if hasattr(config, "inference_init_step") else 0
        self.quantize_reward_emb = self.reward_cond_encoder.quantize if hasattr(self.reward_cond_encoder, "quantize") else False
        self.gt_score_scale = config.gt_score_scale if hasattr(config, "gt_score_scale") else False
        self.add_ttc_sample = config.add_ttc_sample if hasattr(config, "add_ttc_sample") else None
        self.add_gt_score = self.reward_cond_encoder.add_gt_score
        self.recomptue_score_with_gt = config.recomptue_score_with_gt if hasattr(config, "recomptue_score_with_gt") else False
        self.gt_score_sigma = config.gt_score_sigma if hasattr(config, "gt_score_sigma") else None
        self.reward_to_drop = None
        self.batch_ts = config.batch_ts if hasattr(config, "batch_ts") else False

    def load_rewards(self):
        reward_pack_path = self.reward_pack_path
        with open(reward_pack_path, "rb") as f:
            self.reward_pack = pickle.load(f)
        
        self.reward_pack = proc_reward(self, self.reward_pack, **self.reward_proc_kwargs)

    def norm_odo(self, odo_info_fut):
        # Norm the trajs to [-2,2]
        x = odo_info_fut[..., 0:1]
        y = odo_info_fut[..., 1:2]
        sin = odo_info_fut[..., 2:3].sin()
        cos = odo_info_fut[..., 2:3].cos()

        x = 2 * NORM_RANGE * (x + 1.2) / 56.9 - NORM_RANGE
        y = 2 * NORM_RANGE * (y + 20) / 46 - NORM_RANGE
        
        return torch.cat([x, y, sin, cos], dim=-1)

    def denorm_odo(self, odo_info_fut):
        x = odo_info_fut[..., 0:1]
        y = odo_info_fut[..., 1:2]
        sin = odo_info_fut[..., 2:3]
        cos = odo_info_fut[..., 3:4]

        x = (x + NORM_RANGE) / (2 * NORM_RANGE) * 56.9 - 1.2
        y = (y + NORM_RANGE) / (2 * NORM_RANGE) * 46 - 20
        heading = torch.atan2(sin, cos)
        return torch.cat([x, y, heading], dim=-1)

        


    def forward(self, agents_query, keyval, targets=None, token = None, bev_spatial_shape = None, anchor_trajectory = None, multi_return = False) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""


        if self.training:
            return self.forward_train(agents_query, keyval, targets = targets, token = token, bev_spatial_shape = bev_spatial_shape)
        else:
            return self.forward_test(agents_query, keyval, targets = targets, bev_spatial_shape = bev_spatial_shape, anchor_trajectory = anchor_trajectory, multi_return = multi_return)

    def proc_reward(self, reward_pack, score_norm = False, score_above = None, score_smooth_p = 0., score_smooth_sigma = 2.0, score_smooth_min = False, score_mul_ttc = False):
        print("Processing Reward Dict!")
        if score_smooth_p > 0.:
            reward_pack = calculate_expected_scores_batch(
                reward_pack, 
                self.raw_traj_list, 
                sigma=score_smooth_sigma, 
                p=score_smooth_p,
                take_min = score_smooth_min
            )
        for reward_dict in tqdm(reward_pack.values()):
            score = reward_dict[self.pdm_score_key]
            if score_above is not None:
                reward_dict["traj_mask"] = reward_dict[self.pdm_score_key] > self.score_above
            if score_norm:
                reward_dict[self.pdm_score_key] = score / score.max()
            if score_mul_ttc:
                reward_dict[self.pdm_score_key] = reward_dict[self.pdm_score_key] * reward_dict["time_to_collision_within_bound"]
        return reward_pack

    def compute_score(self, rew, version = "navsim_v2"):
        if version == "navsim_v2":
            return rew['no_at_fault_collisions'] * rew['drivable_area_compliance'] * rew['driving_direction_compliance'] * rew['traffic_light_compliance'] * (rew['ego_progress'] * 5 + rew['time_to_collision_within_bound'] * 5 + rew['history_comfort'] * 2 + rew['lane_keeping'] * 2) / 14
        elif version == "add_gt":
            return rew['no_at_fault_collisions'] * rew['drivable_area_compliance'] * rew['driving_direction_compliance'] * rew['time_to_collision_within_bound'] * rew['traffic_light_compliance'] * (rew['ego_progress'] * 5 + rew['gt_score'] * 5 + rew['history_comfort'] * 2 + rew['lane_keeping'] * 2) / 14

    def traj_sampling(self, traj_list, reward_list):
        sampled_rewards = []
        sampled_trajs = []
        for reward in reward_list:

            # if "prob_density" not in reward:
            #     scores = reward["pdm_score"]
            #     jittered_scores = scores + np.random.normal(0, 1e-4, size=len(scores))
        
            #     try:
            #         kde = gaussian_kde(jittered_scores)
            #         density = kde(jittered_scores)
            #     except:
            #         density = np.ones_like(scores) # Fallback
            # else:
            #     # --- 1. 计算权重 (保持原有逻辑) ---
            if self.density_weight:
                density = reward[self.traj_weight_key]
                epsilon = 1e-8
                inverse_density = 1.0 / (density + epsilon)
                
                # 应用 alpha 并归一化
                weights = np.power(inverse_density, self.sampling_alpha)
            else:
                weights = reward[self.traj_weight_key]

            
            if "traj_mask" in reward:
                traj_mask = torch.from_numpy(reward["traj_mask"]).to(torch.bool)
                # cur_traj_list = traj_list[traj_mask]
                weights[~traj_mask] = 0.
            # else:
            #     cur_traj_list = traj_list

            weights = weights / np.sum(weights)

            # --- 2. 获取采样索引 ---
            resampled_indices = np.random.choice(
                np.arange(len(weights)), 
                size=self.num_traj_sample, 
                p=weights
            )

            if self.add_optimal_sample:
                score_max = reward[self.pdm_score_key].max()
                optimal_mask = reward[self.pdm_score_key] > (score_max - 0.05)
                weights[:] = 0
                weights[optimal_mask] = 1
                weights = weights / np.sum(weights)
                resampled_indices_optimal = np.random.choice(
                    np.arange(len(weights)), 
                    size=self.num_traj_sample // 10, 
                    p=weights
                )
                optimal_len = len(resampled_indices_optimal)
                resampled_indices[:optimal_len] = resampled_indices_optimal
            
            if self.add_ttc_sample is not None:
                nc = reward["no_at_fault_collisions"]
                ttc = reward["time_to_collision_within_bound"]
                ttc_mask = np.logical_and(nc == 1.0, ttc == 0.0)
                if ttc_mask.sum() > 0:
                    weights[:] = 0
                    weights[ttc_mask] = 1
                    weights = weights / np.sum(weights)
                    resampled_indices_ttc = np.random.choice(
                        np.arange(len(weights)), 
                        size=self.add_ttc_sample, 
                        p=weights
                    )
                    
                    resampled_indices[:self.add_ttc_sample] = resampled_indices_ttc

            sampled_trajs.append(traj_list[torch.from_numpy(resampled_indices)])
            
            # --- 3. 字典切片 ---
            # 创建一个新的单样本字典，包含所有 key 切片后的数据
            # 这一步替代了你原来的 ret_reward_list[key].append(...)
            single_sampled_dict = {
                key: value[resampled_indices] 
                for key, value in reward.items() if key != "traj_mask"
            }
            
            sampled_rewards.append(single_sampled_dict)

        # --- 4. 一键合并 (List of Dicts -> Dict of Stacked Tensors) ---
        # default_collate 会自动将 numpy 数组转换为 Tensor 并进行 stack
        return default_collate(sampled_trajs), default_collate(sampled_rewards)

    def generate_drop_mask(
        self,
        batch_size, 
        num_rewards, 
        p_uncond=0.10,    # 模式1: Unconditional (全扔) 的概率
        p_partial=0.40,   # 模式2: Partial/Independent (随机扔) 的概率
        indep_prob=0.5,   # 在模式2中，每个 metric 被扔掉的概率 (通常为 0.5)
        device='cpu'
    ):
        """
        生成用于 Classifier-Free Guidance 训练的 Drop Mask。
        
        模式分布:
        1. Unconditional (p_uncond): 所有 mask = True
        2. Partial (p_partial): 每个 metric 独立以 indep_prob 概率设为 True
        3. Full Conditional (剩余概率): 所有 mask = False
        """
        
        # 1. 为每个样本随机生成一个 [0, 1] 的概率值，决定它属于哪种模式
        # shape: [B]
        mode_probs = torch.rand(batch_size, device=device)
        
        # 2. 初始化 Mask，默认为 False (即 Full Conditional 模式)
        # 这样我们只需要处理 Uncond 和 Partial 两种情况，剩下的自动就是 Full Cond
        drop_mask = torch.zeros((batch_size, num_rewards), dtype=torch.bool, device=device)
        
        # -------------------------------------------------------
        # 模式 1: Unconditional (全丢弃)
        # -------------------------------------------------------
        # 判定条件: random_val < p_uncond
        is_uncond = mode_probs < p_uncond
        # 将满足条件的样本的所有 metric (除了PDM Score)设为 True
        # drop_mask[is_uncond, :-1] = True
        # 将满足条件的样本的所有 metric 设为 True
        drop_mask[is_uncond, :] = True
        
        # -------------------------------------------------------
        # 模式 2: Partial / Independent Drop (部分随机丢弃)
        # -------------------------------------------------------
        # 判定条件: p_uncond <= random_val < (p_uncond + p_partial)
        is_partial = (mode_probs >= p_uncond) & (mode_probs < (p_uncond + p_partial))
        
        # 只有当存在样本落入 Partial 模式时才计算，节省计算资源
        if is_partial.any():
            # 生成一个独立的伯努利分布 mask，shape [B, N]
            # 这里的 indep_prob 控制“混乱程度”，0.5 表示平均扔掉一半 metric
            random_drop_matrix = torch.rand((batch_size, num_rewards), device=device) < indep_prob
            
            # 只更新那些被选中为 Partial 模式的行
            # 注意：使用 boolean indexing 更新
            drop_mask[is_partial, :] = random_drop_matrix[is_partial, :]
            
        # -------------------------------------------------------
        # 模式 3: Full Conditional (全保留)
        # -------------------------------------------------------
        # 隐式处理：既不满足 Uncond 也不满足 Partial 的行，保持初始化的全是 False
        
        return drop_mask

    # def get_partial_max_drop_mask(self, device, batch_size):
    #     if self.num_rewards == 5:
    #         drop_mask = [True, False, True, False, False]
    #     elif self.num_rewards == 9:
    #         drop_mask = [False, False, True, True, True, False, True, False, False]
    #     drop_mask = torch.tensor([drop_mask], dtype=torch.bool, device = device).expand(batch_size, -1)
    #     return drop_mask
    def get_partial_max_drop_mask(self, device, batch_size, drop_ep = True, reward_to_drop = None):
        if reward_to_drop is None:
            reward_to_drop = ['driving_direction_compliance', 'traffic_light_compliance', 'lane_keeping']
            if drop_ep:
                reward_to_drop.append(self.ego_progress_key)
        reward_specs = self.reward_cond_encoder.reward_specs
        if self.reward_to_drop is None:
            self.reward_to_drop = reward_to_drop
            print("Dropped reward:", reward_to_drop)
        drop_mask = torch.zeros([batch_size, self.num_rewards], dtype = torch.bool)
        for i, (rw, _, _) in enumerate(reward_specs):
            if rw in reward_to_drop:
                drop_mask[:, i] = True

        return drop_mask

    def get_partial_keep_drop_mask(self, device, batch_size, reward_to_keep):
        reward_specs = self.reward_cond_encoder.reward_specs
        drop_mask = torch.ones([batch_size, self.num_rewards], dtype = torch.bool)
        for i, (rw, _, _) in enumerate(reward_specs):
            if rw in reward_to_keep:
                drop_mask[:, i] = False

        return drop_mask

    def rescale_scores_with_gt_guidance(
        self,
        scores: torch.Tensor, 
        target_traj: torch.Tensor, 
        gt_traj: torch.Tensor, 
        sigma: float = 2.0
    ) -> torch.Tensor:
        """
        根据轨迹与GT的距离对score进行rescale。
        
        Args:
            scores: [batch_size], 原始分数 (resampled_rewards[self.pdm_score_key])
            target_traj: [batch_size, HORIZON, ACTION_DIM_ORI]
            gt_traj: [batch_size, HORIZON, ACTION_DIM_ORI]
            sigma: 高斯核的带宽参数，控制对距离的敏感度。
                sigma越小，只有非常接近GT的轨迹才会获得显著加成。
                
        Returns:
            new_scores: [batch_size], rescale后的分数
        """
        
        # 1. 计算距离 (Distance Calculation)
        # 这里计算每条轨迹与GT的均方误差 (MSE) 或者 欧几里得距离
        # 维度变化: [B, H, D] -> [B, H, D] -> [B]
        diff = target_traj - gt_traj
        
        # 这里的距离度量方式可以根据需要调整：
        # 方式 A: Mean Squared Error (对异常值更敏感)
        # dist_metric = (diff ** 2).mean(dim=(1, 2))
        
        # 方式 B: Average L2 Distance (更符合物理距离直觉)
        dist_metric = torch.norm(diff, p=2, dim=-1).mean(dim=-1)

        # 2. 计算高斯系数 (Gaussian Coefficient)
        # 公式: weight = exp( - dist^2 / (2 * sigma^2) )
        # 距离越近 (dist -> 0)，weight -> 1
        # 距离越远 (dist -> inf)，weight -> 0
        gaussian_weight = torch.exp(-(dist_metric ** 2) / (2 * sigma ** 2))

        # 3. 计算缩放因子 (Scaling Factor)
        # 目标：最大 scale 为 1.1，最小为 1.0
        # 公式: scale = 1.0 + (0.1 * gaussian_weight)
        max_boost = 0.1
        scale_factor = 1.0 + (max_boost * gaussian_weight)

        # 4. 应用缩放
        new_scores = scores * scale_factor
        
        return new_scores
    
    def rescale_scores_with_gt_guidance(
        self,
        scores: torch.Tensor, 
        target_traj: torch.Tensor, 
        gt_traj: torch.Tensor, 
        sigma: float = 2.0
    ) -> torch.Tensor:
        """
        根据轨迹与GT的距离对score进行rescale。
        
        Args:
            scores: [batch_size], 原始分数 (resampled_rewards[self.pdm_score_key])
            target_traj: [batch_size, HORIZON, ACTION_DIM_ORI]
            gt_traj: [batch_size, HORIZON, ACTION_DIM_ORI]
            sigma: 高斯核的带宽参数，控制对距离的敏感度。
                sigma越小，只有非常接近GT的轨迹才会获得显著加成。
                
        Returns:
            new_scores: [batch_size], rescale后的分数
        """
        
        # 1. 计算距离 (Distance Calculation)
        # 这里计算每条轨迹与GT的均方误差 (MSE) 或者 欧几里得距离
        # 维度变化: [B, H, D] -> [B, H, D] -> [B]
        diff = target_traj - gt_traj
        
        # 这里的距离度量方式可以根据需要调整：
        # 方式 A: Mean Squared Error (对异常值更敏感)
        # dist_metric = (diff ** 2).mean(dim=(1, 2))
        
        # 方式 B: Average L2 Distance (更符合物理距离直觉)
        dist_metric = torch.norm(diff, p=2, dim=-1).mean(dim=-1)

        # 2. 计算高斯系数 (Gaussian Coefficient)
        # 公式: weight = exp( - dist^2 / (2 * sigma^2) )
        # 距离越近 (dist -> 0)，weight -> 1
        # 距离越远 (dist -> inf)，weight -> 0
        gaussian_weight = torch.exp(-(dist_metric ** 2) / (2 * sigma ** 2))

        # 3. 计算缩放因子 (Scaling Factor)
        # 目标：最大 scale 为 1.1，最小为 1.0
        # 公式: scale = 1.0 + (0.1 * gaussian_weight)
        max_boost = 0.1
        scale_factor = 1.0 + (max_boost * gaussian_weight)

        # 4. 应用缩放
        new_scores = scores * scale_factor
        
        return new_scores

    def get_gt_score(
        self,
        target_traj: torch.Tensor, 
        gt_traj: torch.Tensor
    ) -> torch.Tensor:
        """
        根据轨迹与GT的距离对score进行rescale。
        
        Args:
            scores: [batch_size], 原始分数 (resampled_rewards[self.pdm_score_key])
            target_traj: [batch_size, HORIZON, ACTION_DIM_ORI]
            gt_traj: [batch_size, HORIZON, ACTION_DIM_ORI]
            sigma: 高斯核的带宽参数，控制对距离的敏感度。
                sigma越小，只有非常接近GT的轨迹才会获得显著加成。
                
        Returns:
            new_scores: [batch_size], rescale后的分数
        """
        
        # 1. 计算距离 (Distance Calculation)
        # 这里计算每条轨迹与GT的均方误差 (MSE) 或者 欧几里得距离
        # 维度变化: [B, H, D] -> [B, H, D] -> [B]
        diff = target_traj - gt_traj
        
        # 这里的距离度量方式可以根据需要调整：
        # 方式 A: Mean Squared Error (对异常值更敏感)
        # dist_metric = (diff ** 2).mean(dim=(1, 2))
        
        # 方式 B: Average L2 Distance (更符合物理距离直觉)
        dist_metric = torch.norm(diff, p=2, dim=-1).mean(dim=-1)

        # 2. 计算高斯系数 (Gaussian Coefficient)
        # 公式: weight = exp( - dist^2 / (2 * sigma^2) )
        # 距离越近 (dist -> 0)，weight -> 1
        # 距离越远 (dist -> inf)，weight -> 0
        gaussian_weight = torch.exp(-(dist_metric ** 2) / (2 * self.gt_score_sigma ** 2))

        new_scores = gaussian_weight
        
        return new_scores

    def forward_train(self, agents_query, keyval, targets=None, token = None, bev_spatial_shape = None) -> Dict[str, torch.Tensor]:
        
        if self.reward_pack is None:
            self.load_rewards()

        device = agents_query.device
        reward_list = [self.reward_pack[tk] for tk in token]
        resampled_trajs, resampled_rewards_ori = self.traj_sampling(self.traj_list, reward_list)
        num_traj_sample = resampled_trajs.shape[1]
        target_traj = resampled_trajs.view(-1, HORIZON, ACTION_DIM_ORI)
        drop_mask = self.generate_drop_mask(target_traj.shape[0], self.num_rewards)
        resampled_rewards = {k: v.view(-1).to(device) for k, v in resampled_rewards_ori.items()}
        
        target_traj = resampled_trajs.view(-1, HORIZON, ACTION_DIM_ORI)
        #correct
        # if self.gt_score_scale:
        #     GT_traj = targets["trajectory"].repeat_interleave(num_traj_sample, dim = 0)
        #     scores = resampled_rewards[self.pdm_score_key]
        #     resampled_rewards[self.pdm_score_key] = self.rescale_scores_with_gt_guidance(scores, target_traj, GT_traj).to(scores)

        if self.add_gt_score:
            GT_traj = targets["trajectory"].repeat_interleave(num_traj_sample, dim = 0)
            resampled_rewards['gt_score'] = self.get_gt_score(target_traj, GT_traj).to(target_traj)
            if self.recomptue_score_with_gt:
                resampled_rewards[self.pdm_score_key] = self.compute_score(resampled_rewards, version = "add_gt")

        reward_cond_output = self.reward_cond_encoder(resampled_rewards, drop_mask)

        if self.quantize_reward_emb:
            reward_cond_emb, vq_loss, perplexity, encoding_indices = reward_cond_output
        else:
            reward_cond_emb = reward_cond_output

        #bug version GT scale
        if self.gt_score_scale:
            GT_traj = targets["trajectory"].repeat_interleave(num_traj_sample, dim = 0)
            scores = resampled_rewards[self.pdm_score_key]
            resampled_rewards[self.pdm_score_key] = self.rescale_scores_with_gt_guidance(scores, target_traj, GT_traj).to(scores)

        if self.batch_ts:
        # 1.22 change to one scene the same noise
            timesteps = torch.rand(
                (keyval.shape[0]), device=device
            ) * self.timestep_scale + self.timestep_min
            timesteps = timesteps.repeat_interleave(num_traj_sample, dim = 0)
            t = timesteps.view(-1, 1, 1)
        else:
            timesteps = torch.rand(
                (keyval.shape[0] * num_traj_sample), device=device
            ) * self.timestep_scale + self.timestep_min
            t = timesteps.view(-1, 1, 1)            

        agents_query = agents_query.repeat_interleave(num_traj_sample, dim = 0)
        keyval = keyval.repeat_interleave(num_traj_sample, dim = 0)
        # bs = keyval.shape[0]

        # 1. add truncated noise to the plan anchor
        # plan_anchor = self.plan_anchor.unsqueeze(0).repeat(bs,1,1,1)
        # target_traj = targets["trajectory"]
        

        x_0 = self.norm_odo(target_traj)


        noise = torch.randn(x_0.shape, device=device)

        # https://github.com/huggingface/diffusers/blob/94c9613f9993bddbb427e10b7a98ae0072d1c023/examples/flux-control/train_control_flux.py#L42
        x_t = t * x_0 + (1 - t) * noise
        noisy_traj_points = self.denorm_odo(x_t)

        noisy_traj_points = torch.clamp(noisy_traj_points, min=self.lidar_min, max=self.lidar_max).unsqueeze(1)
        v_target = (x_0 - x_t) / torch.clip(1 - t, min = 0.05)


        # 4. begin the stacked decoder
        s_pred, x_pred = self.diff_decoder(x_t, keyval, agents_query, timesteps, reward_cond_emb, bev_spatial_shape = bev_spatial_shape, noisy_traj_points = noisy_traj_points)

        v_pred = (x_pred - x_t) / torch.clip(1 - t, min = 0.05)
        # trajectory_loss_dict = {}
        ret_traj_loss = 0
        trajectory_loss = F.mse_loss(v_pred, v_target)
        # trajectory_loss_dict[f"trajectory_loss"] = trajectory_loss
        ret_traj_loss += trajectory_loss

        ret_dict = {"trajectory": x_pred,"trajectory_loss":ret_traj_loss}

        if self.pred_reward:
            s_target = torch.stack([resampled_rewards[key] for key in self.reward_target_keys], dim = -1).unsqueeze(-1)
            score_loss = F.l1_loss(s_pred, s_target)
            ret_dict["score_loss"] = score_loss
        
        if self.quantize_reward_emb:
            ret_dict["vq_loss"] = vq_loss
            ret_dict["vq_perplexity"] = perplexity
        return ret_dict

    def extend_trajectory_with_ttc_method(self, traj, future_horizon=1.0, future_dt=0.5, input_dt=0.5):
        """
        Args:
            traj: [batch_size, 40, 3] (x, y, heading)
            future_horizon: 未来预测总时长 (1.0s)
            future_dt: 采样间隔 (0.1s)
            input_dt: 输入轨迹的时间间隔，用于计算当前速度 (0.1s)
        Returns:
            extended_traj: [batch_size, 50, 3]
        """
        
        # 1. 获取最后两帧的信息
        # shape: [batch_size, 3]
        current_state = traj[:, -1, :]  
        prev_state = traj[:, -2, :]
        
        # 2. 计算标量速度 (Speed)
        # 注意：TTC代码是直接从State里拿的速度，这里我们需要通过坐标差分反推
        # diff shape: [batch_size, 2] (只取 x, y)
        diff = current_state[:, :2] - prev_state[:, :2]
        dist = torch.norm(diff, dim=-1) # [batch_size]
        current_speed = dist / input_dt # [batch_size]
        
        # 3. 获取当前朝向 (Heading)
        # 假设第3维 (index 2) 是 heading (弧度制)
        current_heading = current_state[:, 2] # [batch_size]
        
        # 4. 构建沿当前朝向的速度向量 (核心 TTC 逻辑)
        # 对应原代码: dxy_per_s = [cos(heading)*speed, sin(heading)*speed]
        # shape: [batch_size, 1]
        vx = (torch.cos(current_heading) * current_speed).unsqueeze(-1)
        vy = (torch.sin(current_heading) * current_speed).unsqueeze(-1)
        
        # 5. 生成未来的时间步 delta_t
        # 比如 [0.1, 0.2, ..., 1.0]
        num_future_steps = int(future_horizon / future_dt)
        # shape: [1, 10]
        time_steps = torch.arange(future_dt, future_horizon + 1e-6, future_dt, device=traj.device).unsqueeze(0)
        
        # 6. 计算未来的偏移量 (Delta XY)
        # 利用广播机制: [batch, 1] * [1, 10] -> [batch, 10]
        future_delta_x = vx * time_steps
        future_delta_y = vy * time_steps
        
        # 7. 叠加到当前坐标上
        # current_state x/y shape: [batch, 1]
        current_x = current_state[:, 0].unsqueeze(-1)
        current_y = current_state[:, 1].unsqueeze(-1)
        
        pred_x = current_x + future_delta_x # [batch, 10]
        pred_y = current_y + future_delta_y # [batch, 10]
        
        # 8. 处理 Heading (TTC 假设短时内朝向不变)
        # shape: [batch, 10]
        pred_heading = current_heading.unsqueeze(-1).repeat(1, num_future_steps)
        
        # 9. 堆叠成 [batch, 10, 3]
        # future_traj shape: [batch, 10, 3]
        future_traj = torch.stack([pred_x, pred_y, pred_heading], dim=-1)
        
        # 10. 拼接回原轨迹
        # [batch, 40, 3] cat [batch, 10, 3] -> [batch, 50, 3]
        extended_traj = torch.cat([traj, future_traj], dim=1)
        
        return extended_traj

    def forward_test(self, agents_query, keyval, targets = None, bev_spatial_shape = None, anchor_trajectory = None, multi_return=False) -> Dict[str, torch.Tensor]:
        # return {"trajectory": anchor_trajectory}
        if not EVAL:
            return {"trajectory": anchor_trajectory}
        
        if multi_return:
            num_traj_sampling = 20
            agents_query = agents_query.repeat_interleave(num_traj_sampling, dim = 0)
            keyval = keyval.repeat_interleave(num_traj_sampling, dim = 0)
            anchor_trajectory = anchor_trajectory.repeat_interleave(num_traj_sampling, dim = 0)

        node_num = HORIZON
        if anchor_trajectory.shape[1] < node_num:
            anchor_trajectory = self.extend_trajectory_with_ttc_method(anchor_trajectory)

        bs = agents_query.shape[0]
        device = agents_query.device
        self.diffusion_scheduler.set_timesteps(self.inference_num_timesteps, device)

        
        noise = torch.randn([bs, node_num, ACTION_DIM_OUT], device=device)
        
        init_step = self.inference_init_step
        roll_timesteps = self.diffusion_scheduler.timesteps[init_step:]
        # roll_timesteps = torch.tensor([50, 25, 0]).long()

        t_init = (1 - (roll_timesteps[0] / 1000))
        x_0 = self.norm_odo(anchor_trajectory)
        
        x_t = t_init * x_0 + (1 - t_init) * noise
        # x_t = noise


        keys = self.reward_cond_encoder.reward_keys
        max_rewards = {key: torch.ones([bs]).to(device) for key in keys}

        cfg = False

        # ABL: all max
        # drop_mask = torch.zeros((bs, self.num_rewards), dtype=torch.bool, device=device)

        # ABL: min pdm score
        # max_rewards = {key: torch.zeros([bs]).to(device) for key in keys}
        # drop_mask = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
        # drop_mask[:,-1] = False
        
        # max NC   
        # drop_mask = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
        # drop_mask[:, 0] = False

        # max EP
        # drop_mask = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
        # drop_mask[:, 4] = False

        # max ep_and_pdm_score
        # drop_mask = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
        # drop_mask[:, 4] = False
        # drop_mask[:, -1] = False

        # ABL: max pdm score
        # drop_mask = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
        # drop_mask[:,-1] = False
        
        # ABL: partial max
        # drop_mask = torch.tensor([[False, False, True, True, True, False, True, False, False]], dtype=torch.bool, device = device).expand(bs, -1)
        # drop_mask = self.get_partial_max_drop_mask(device, bs)

        # ABL: parital ep max
        # drop_mask = torch.tensor([[False, False, True, True, False, False, True, False, False]], dtype=torch.bool, device = device).expand(bs, -1)
        
        cfg = True
        cfg_scale = 5.0
        rescale_phi = 0.7
        max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device) * 1.0
        
        # max_rewards[self.ego_progress_key] = torch.ones([bs]).to(device) * 0.9
        
        # reward_to_drop = []
        
        if self.add_gt_score and not self.recomptue_score_with_gt:
            # reward_to_drop = [self.pdm_score_key]
            reward_to_drop = []
            max_rewards["gt_score"] = torch.ones([bs]).to(device) * 1.0
            drop_mask = self.get_partial_max_drop_mask(device, bs, drop_ep = True, reward_to_drop = reward_to_drop)
        else:
            # reward_to_drop = [self.pdm_score_key]
            # max_rewards[self.ego_progress_key] = torch.ones([bs]).to(device) * 0.0
            reward_to_drop = []
            drop_mask = self.get_partial_max_drop_mask(device, bs, drop_ep = True)
        # max_rewards["gt_score"] = torch.ones([bs]).to(device) * 1.0
        # drop_mask = torch.zeros((bs, self.num_rewards), dtype=torch.bool, device=device)
        # drop_mask[:,-2] = True
        # drop_mask[:,-1] = False
        drop_mask_neg = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
        reward_cond_emb_neg = self.reward_cond_encoder(max_rewards, drop_mask_neg, eval=True)

        # ABL: cfg
        # cfg = True
        # cfg_scale = 5.0
        # drop_mask = self.get_partial_max_drop_mask(device, bs)
        # drop_mask_neg = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
        # reward_cond_emb_neg = self.reward_cond_encoder(max_rewards, drop_mask_neg, eval=True)

        # cfg ego 08
        # cfg = True
        # cfg_scale = 5.0
        # max_rewards["ego_progress"] = torch.ones([bs]).to(device) * 0.9
        # drop_mask = [False, False, True, True, False, False, True, False, True]
        # drop_mask = torch.tensor([drop_mask], dtype=torch.bool, device = device).expand(bs, -1)
        # drop_mask_neg = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
        # reward_cond_emb_neg = self.reward_cond_encoder(max_rewards, drop_mask_neg, eval=True)

        # ABL cfg all max
        # cfg = True
        # cfg_scale = 5.0
        # drop_mask = torch.zeros((bs, self.num_rewards), dtype=torch.bool, device=device)
        # drop_mask_neg = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
        # reward_cond_emb_neg = self.reward_cond_encoder(max_rewards, drop_mask_neg, eval=True)

        # ABL: cfg neg prompt
        # cfg = True
        # cfg_scale = 5.0
        # drop_mask = torch.tensor([[False, False, True, True, True, False, True, False, False]], dtype=torch.bool, device = device).expand(bs, -1)
        # min_rewards = {key: torch.zeros([bs]).to(device) for key in keys}
        # drop_mask_neg = torch.zeros((bs, self.num_rewards), dtype=torch.bool, device=device)
        # reward_cond_emb_neg = self.reward_cond_encoder(max_rewards, drop_mask, eval=True)


        # ABL: cfg v2
        # cfg = True
        # cfg_scale = 5.0
        # drop_mask = torch.tensor([[False, False, True, True, True, False, True, False, False]], dtype=torch.bool, device = device).expand(bs, -1)
        # min_rewards = {key: torch.zeros([bs]).to(device) for key in keys}
        # # drop_mask_neg = torch.zeros((bs, self.num_rewards), dtype=torch.bool, device=device)
        # reward_cond_emb_neg = self.reward_cond_encoder(min_rewards, drop_mask)


        # ABL: cfg v3
        # cfg = True
        # cfg_scale = 5.0
        # drop_mask = torch.tensor([[False, False, True, True, True, False, True, False, False]], dtype=torch.bool, device = device).expand(bs, -1)
        # min_rewards = {key: torch.zeros([bs]).to(device) for key in keys}
        # drop_mask_neg = torch.tensor([[False, False, True, True, True, False, True, True, True]], dtype=torch.bool, device = device).expand(bs, -1)
        # reward_cond_emb_neg = self.reward_cond_encoder(max_rewards, drop_mask, eval=True)
    

        reward_cond_emb = self.reward_cond_encoder(max_rewards, drop_mask, eval=True)

        if cfg:
            keyval = torch.cat([keyval, keyval], dim = 0)
            agents_query = torch.cat([agents_query, agents_query], dim = 0)
            if isinstance(reward_cond_emb, tuple):
                reward_cond_emb_merged = torch.cat([reward_cond_emb_neg[0], reward_cond_emb[0]], dim = 0)
                reward_cond_emb = torch.cat([reward_cond_emb_neg[1], reward_cond_emb[1]], dim = 0)
                reward_cond_emb = (reward_cond_emb_merged, reward_cond_emb) 
            else:
                reward_cond_emb = torch.cat([reward_cond_emb_neg, reward_cond_emb], dim = 0)

    
        for i, k in enumerate(roll_timesteps[:], start = init_step):
            
            # traj_feature = traj_feature.view(bs,ego_fut_mode,-1)

            # 4. begin the stacked decoder
            ts = (1 - (k / 1000))
            if cfg:
                x_t = torch.cat([x_t, x_t], dim = 0)
            
            noisy_traj_points = self.denorm_odo(x_t)
            noisy_traj_points = torch.clamp(noisy_traj_points, min=self.lidar_min, max=self.lidar_max).unsqueeze(1)
            s_pred, x_pred = self.diff_decoder(x_t, keyval, agents_query, ts, reward_cond_emb, bev_spatial_shape = bev_spatial_shape, noisy_traj_points = noisy_traj_points)
            # x_start = self.norm_odo(x_start)
            # Issue: https://github.com/hustvl/DiffusionDrive/issues/43
            # x_pred = ts * x_pred + (1 - ts) * x_0

            v_pred = (x_pred - x_t) / (1 - ts)

            if cfg:
                v_pred_neg, v_pred_pos = v_pred.chunk(2, dim = 0)
                v_pred = v_pred_neg + cfg_scale * (v_pred_pos - v_pred_neg)

                if rescale_phi > 0.:
                    std_pos = v_pred_pos.std(dim=(1, 2), keepdim=True)
                    # 计算 CFG 后的标准差
                    std_cfg = v_pred.std(dim=(1, 2), keepdim=True)
                    
                    # 计算重缩放后的向量
                    v_rescaled = v_pred * (std_pos / (std_cfg + 1e-6))
                    
                    # 4. 混合原始 CFG 结果和重缩放后的结果 (防止过度修正)
                    v_pred = rescale_phi * v_rescaled + (1 - rescale_phi) * v_pred
                
                x_t = x_t.chunk(2, dim = 0)[0]

            sample = x_t
            
            timesteps = 1 - self.diffusion_scheduler.sigmas
            timestep = timesteps[i]
            timestep_next = timesteps[i + 1]
            prev_sample = sample + (timestep_next - timestep) * v_pred
            x_t = prev_sample
            pred_original_sample = x_pred
        # x_t = pred_original_sample[bs:]
        ret_traj = self.denorm_odo(x_t)[...,:RETURN_HORIZON, :]
        return {"trajectory": ret_traj}


    # def forward_test(self, agents_query, keyval, targets = None, bev_spatial_shape = None) -> Dict[str, torch.Tensor]:

    #     num_traj_sampling = 10
    #     agents_query = agents_query.repeat_interleave(num_traj_sampling, dim = 0)
    #     keyval = keyval.repeat_interleave(num_traj_sampling, dim = 0)
        
    #     bs = agents_query.shape[0]
    #     device = agents_query.device
    #     self.diffusion_scheduler.set_timesteps(self.inference_num_timesteps, device)

    #     roll_timesteps = self.diffusion_scheduler.timesteps
    #     node_num = HORIZON
    #     noise = torch.randn([bs, node_num, ACTION_DIM_OUT], device=device)
    #     x_t = noise

    #     keys = self.reward_cond_encoder.reward_keys
    #     max_rewards = {key: torch.ones([bs]).to(device) for key in keys}

    #     cfg = False

    #     cfg = True
    #     cfg_scale = 5.0
    #     max_rewards["pdm_score"] = torch.ones([bs]).to(device) * 0.95
    #     drop_mask = self.get_partial_max_drop_mask(device, bs)
    #     drop_mask_neg = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
    #     reward_cond_emb_neg = self.reward_cond_encoder(max_rewards, drop_mask_neg, eval=True)

    #     reward_cond_emb = self.reward_cond_encoder(max_rewards, drop_mask, eval=True)

    #     if cfg:
    #         keyval = torch.cat([keyval, keyval], dim = 0)
    #         agents_query = torch.cat([agents_query, agents_query], dim = 0)
    #         if isinstance(reward_cond_emb, tuple):
    #             reward_cond_emb_merged = torch.cat([reward_cond_emb_neg[0], reward_cond_emb[0]], dim = 0)
    #             reward_cond_emb = torch.cat([reward_cond_emb_neg[1], reward_cond_emb[1]], dim = 0)
    #             reward_cond_emb = (reward_cond_emb_merged, reward_cond_emb) 
    #         else:
    #             reward_cond_emb = torch.cat([reward_cond_emb_neg, reward_cond_emb], dim = 0)


    
    #     for i, k in enumerate(roll_timesteps[:]):
            
    #         # traj_feature = traj_feature.view(bs,ego_fut_mode,-1)

    #         # 4. begin the stacked decoder
    #         ts = (1 - (k / 1000))
    #         if cfg:
    #             x_t = torch.cat([x_t, x_t], dim = 0)
            
    #         noisy_traj_points = self.denorm_odo(x_t)
    #         noisy_traj_points = torch.clamp(noisy_traj_points, min=self.lidar_min, max=self.lidar_max)
    #         s_pred, x_pred = self.diff_decoder(x_t, keyval, agents_query, ts, reward_cond_emb, bev_spatial_shape = bev_spatial_shape, noisy_traj_points = noisy_traj_points)
    #         # x_start = self.norm_odo(x_start)
    #         # Issue: https://github.com/hustvl/DiffusionDrive/issues/43

    #         v_pred = (x_pred - x_t) / torch.clip(1 - ts, min = 0.05)

    #         if cfg:
    #             v_pred_neg, v_pred = v_pred.chunk(2, dim = 0)
    #             v_pred = v_pred_neg + cfg_scale * (v_pred - v_pred_neg)
    #             x_t = x_t.chunk(2, dim = 0)[0]

    #         sample = x_t
            
    #         timesteps = 1 - self.diffusion_scheduler.sigmas
    #         timestep = timesteps[i]
    #         timestep_next = timesteps[i + 1]
    #         prev_sample = sample + (timestep_next - timestep) * v_pred
    #         x_t = prev_sample
    #         pred_original_sample = x_pred


    #     s_pred = s_pred[:bs, :, 0].view(-1, num_traj_sampling, s_pred.shape[1])
    #     scores = self.compute_score_v3(s_pred)
    #     max_idx = scores.argmax(dim = 1)
    #     top_traj = x_t[max_idx]

    #     ret_traj = self.denorm_odo(top_traj)
    #     return {"trajectory": ret_traj}

    # def compute_score_v0(self, metrics):
    #     return metrics[...,-1]

    # def compute_score(self, metrics):
    #     return metrics[...,0] * metrics[...,1] * (5 * metrics[...,5] + 5 * metrics[...,4])

    # def compute_score_v2(self, metrics):
    #     return metrics[...,0] * metrics[...,1]

    # def compute_score_v3(self, metrics):
    #     return metrics[...,0] * metrics[...,1] * (5 * metrics[...,5] + 5 * metrics[...,4] + 2 * metrics[...,7])


    def forward_test_v2(self, agents_query, keyval, targets = None, bev_spatial_shape = None, anchor_trajectory = None, multi_return=False, bev_feature = None) -> Dict[str, torch.Tensor]:
        # return {"trajectory": anchor_trajectory}

        original_bs = agents_query.shape[0]

        num_traj_sampling = 1
        agents_query = agents_query.repeat_interleave(num_traj_sampling, dim = 0)
        keyval = keyval.repeat_interleave(num_traj_sampling, dim = 0)
        anchor_trajectory = anchor_trajectory.repeat_interleave(num_traj_sampling, dim = 0)

        bs = agents_query.shape[0]
        device = agents_query.device
        self.diffusion_scheduler.set_timesteps(self.inference_num_timesteps, device)

        node_num = HORIZON
        noise = torch.randn([bs, node_num, ACTION_DIM_OUT], device=device)
        
        init_step = self.inference_init_step
        roll_timesteps = self.diffusion_scheduler.timesteps[init_step:]
        # roll_timesteps = torch.tensor([50, 25, 0]).long()

        t_init = (1 - (roll_timesteps[0] / 1000))
        x_0 = self.norm_odo(anchor_trajectory)
        
        x_t = t_init * x_0 + (1 - t_init) * noise
        # x_t = noise

        keys = self.reward_cond_encoder.reward_keys
        max_rewards = {key: torch.ones([bs]).to(device) for key in keys}
        cfg = True
        cfg_scale = 9.0
        cfg_scale_ttc = 5.0
        rescale_phi = 0.7
        # max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device) * self.inference_pdm_score
        # max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device)
        # max_rewards[self.pdm_score_key][:original_bs * 12] = 0.95
        # max_rewards[self.pdm_score_key][original_bs * 16:] = 0.9
        # max_rewards[self.pdm_score_key][original_bs * 22:] = 1.0

        # safety_drop = ['driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping', self.pdm_score_key]
        # safety_ep_drop = ['driving_direction_compliance',  'traffic_light_compliance', 'lane_keeping', self.pdm_score_key]
        # drop_mask_cfg1 = self.get_partial_max_drop_mask(device, bs, reward_to_drop = safety_drop)
        # drop_mask_cfg2 = self.get_partial_max_drop_mask(device, bs, reward_to_drop = safety_ep_drop)

        safety_drop = ['history_comfort', 'drivable_area_compliance', 'driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping', self.pdm_score_key]
        # safety_drop = ['driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping', self.pdm_score_key]
        safety_score_drop = ['driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping']
        drop_mask_cfg1 = self.get_partial_max_drop_mask(device, bs, reward_to_drop = safety_drop)
        drop_mask_cfg2 = self.get_partial_max_drop_mask(device, bs, reward_to_drop = safety_score_drop)

        # score_keep = [self.pdm_score_key]
        # safety_score_drop = ['driving_direction_compliance',  'traffic_light_compliance', 'lane_keeping', self.ego_progress_key]
        # drop_mask_cfg1 = self.get_partial_keep_drop_mask(device, bs, reward_to_keep = score_keep)
        # drop_mask_cfg2 = self.get_partial_max_drop_mask(device, bs, reward_to_drop = safety_score_drop)        

        # ep_keep = [self.ego_progress_key]
        # safety_ep_drop = ['driving_direction_compliance',  'traffic_light_compliance', 'lane_keeping', self.pdm_score_key]
        # drop_mask_cfg1 = self.get_partial_keep_drop_mask(device, bs, reward_to_keep = ep_keep)
        # drop_mask_cfg2 = self.get_partial_max_drop_mask(device, bs, reward_to_drop = safety_ep_drop)

        # max_rewards[self.ego_progress_key] = torch.ones([bs]).to(device) * 0.9
        max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device) * self.inference_pdm_score


        drop_mask_neg = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
        # neg_drop = ['no_at_fault_collisions', 'history_comfort', 'drivable_area_compliance', 'driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping', self.pdm_score_key]
        # neg_drop = ['history_comfort', 'drivable_area_compliance', 'driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping', self.pdm_score_key]
        # drop_mask_neg = self.get_partial_max_drop_mask(device, bs, reward_to_drop = neg_drop)
        min_rewards = {key: torch.zeros([bs]).to(device) for key in keys}
        # min_rewards['no_at_fault_collisions'][:] = 1.0
        reward_cond_emb_neg = self.reward_cond_encoder(min_rewards, drop_mask_neg, eval=True)

        reward_cond_emb = self.reward_cond_encoder(max_rewards, drop_mask_cfg1, eval=True)
        reward_cond_emb_ttc = self.reward_cond_encoder(max_rewards, drop_mask_cfg2, eval=True)

        if cfg:
            keyval = torch.cat([keyval] * 3, dim = 0)
            agents_query = torch.cat([agents_query] * 3, dim = 0)
            reward_cond_emb = torch.cat([reward_cond_emb_neg, reward_cond_emb, reward_cond_emb_ttc], dim = 0)

    
        for i, k in enumerate(roll_timesteps[:], start = init_step):
            
            # traj_feature = traj_feature.view(bs,ego_fut_mode,-1)

            # 4. begin the stacked decoder
            ts = (1 - (k / 1000))
            if cfg:
                x_t = torch.cat([x_t] * 3, dim = 0)
            
            noisy_traj_points = self.denorm_odo(x_t)
            noisy_traj_points = torch.clamp(noisy_traj_points, min=self.lidar_min, max=self.lidar_max).unsqueeze(1)
            s_token, x_pred = self.diff_decoder(x_t, keyval, agents_query, ts, reward_cond_emb, bev_spatial_shape = bev_spatial_shape, noisy_traj_points = noisy_traj_points)
            # x_start = self.norm_odo(x_start)
            # Issue: https://github.com/hustvl/DiffusionDrive/issues/43
            # x_pred = ts * x_pred + (1 - ts) * x_0

            # v_pred = (x_pred - x_t) / torch.clip(1 - ts, min = 0.05)
            v_pred = (x_pred - x_t) / (1 - ts)

            if cfg:
                v_pred_neg, v_pred, v_pred_ttc = v_pred.chunk(3, dim = 0)
                v_pred = v_pred_neg + cfg_scale * (v_pred - v_pred_neg) + cfg_scale_ttc * (v_pred_ttc - v_pred)
                
                std_pos = v_pred_ttc.std(dim=(1, 2), keepdim=True)
                # 计算 CFG 后的标准差
                std_cfg = v_pred.std(dim=(1, 2), keepdim=True)
                
                # 计算重缩放后的向量
                v_rescaled = v_pred * (std_pos / (std_cfg + 1e-6))
                
                # 4. 混合原始 CFG 结果和重缩放后的结果 (防止过度修正)
                v_pred = rescale_phi * v_rescaled + (1 - rescale_phi) * v_pred
                x_t = x_t.chunk(3, dim = 0)[0]

            sample = x_t
            
            timesteps = 1 - self.diffusion_scheduler.sigmas
            timestep = timesteps[i]
            timestep_next = timesteps[i + 1]
            prev_sample = sample + (timestep_next - timestep) * v_pred
            x_t = prev_sample
            pred_original_sample = x_pred
        
        if cfg:
            pred_original_sample = pred_original_sample[-bs:]
            keyval = keyval[-bs:]
            agents_query = agents_query[-bs:]
        x_t = pred_original_sample
        ret_traj = self.denorm_odo(x_t)
        return {"trajectory": ret_traj}