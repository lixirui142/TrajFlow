import math
import pickle
import random
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import copy

from tqdm import tqdm
from navsim.agents.diffusiondrive.proc_score import calculate_expected_scores_batch
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
from navsim.agents.diffusiondrive.transfuser_backbone import TransfuserBackbone
from navsim.agents.diffusiondrive.transfuser_features import BoundingBox2DIndex
from navsim.common.enums import StateSE2Index
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler, FlowMatchHeunDiscreteScheduler
from navsim.agents.diffusiondrive.modules.conditional_unet1d import ConditionalUnet1D,SinusoidalPosEmb
import torch.nn.functional as F
from navsim.agents.diffusiondrive.modules.blocks import GridSampleCrossBEVAttentionScorer, gen_sineembed_for_position_1d, linear_relu_ln,bias_init_with_prob, gen_sineembed_for_position, GridSampleCrossBEVAttention
from navsim.agents.diffusiondrive.modules.multimodal_loss import DiffLossComputer, LossComputer
from torch.nn import TransformerDecoder,TransformerDecoderLayer
from typing import Any, List, Dict, Optional, Union
from torch.utils.data import default_collate
from scipy.stats import gaussian_kde
from navsim.agents.diffusiondrive.utils import RewardConditionEncoder, REWARD_KEYS, RewardEncoderV2, RewardEncoderV3, RewardEncoderV4, RewardEncoderV5, RewardEncoderV6, RewardEncoderV7, RewardEncoderV8, vector_projection
from navsim.agents.transfuser.transfuser_model import TrajectoryHead as TransfuserTrajectoryHead
from diffusers.utils.torch_utils import randn_tensor
import os

from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    WeightedMetricIndex as WIdx,
)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex, WeightedMetricIndex
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.evaluate.pdm_score import pdm_score, pdm_score_para
from hydra.utils import instantiate
import lzma
from omegaconf import OmegaConf
import concurrent.futures as cf
import multiprocessing as mp

DEBUG = bool(int(os.environ["DEBUG"])) if "DEBUG" in os.environ else False
EVAL = bool(int(os.environ["EVAL"])) if "EVAL" in os.environ else False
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

def _pairwise_subscores(scorer):
    """
    从已调用过 score_proposals 的 PDMScorer 中
    拆出 7 个子指标和最终分数，全部 shape=(G,)，顺序与 proposal id 对齐
    返回 dict[str, np.ndarray]
    """
    mm   = scorer._multi_metrics                # (3, N)
    wm   = scorer._weighted_metrics.copy()      # <<< 一定要 copy !
    prod = mm.prod(axis=0)                      # (N,)

    wcoef  = scorer._config.weighted_metrics_array
    thresh = scorer._config.progress_distance_threshold
    prog_raw = scorer._progress_raw             # (N,)

    # ---------- progress 归一化（与 _pairwise_scores 完全一致） ----------
    raw_prog    = prog_raw * prod
    raw_prog_gt = raw_prog[0]
    max_pair    = np.maximum(raw_prog_gt, raw_prog[1:])
    norm_prog   = np.where(
        max_pair > thresh,
        raw_prog[1:] / (max_pair + 1e-6),
        np.where(prod[1:] == 0.0, 0.0, 1.0),
    ).astype(np.float64)
    wm[WeightedMetricIndex.PROGRESS, 1:] = norm_prog

    # ---------- 加权指标 ----------
    wscore = (wm * wcoef[:, None]).sum(axis=0) / wcoef.sum()

    return {
        "no_at_fault_collisions"  : mm[MultiMetricIndex.NO_COLLISION,        1:].copy(),
        "drivable_area_compliance" : mm[MultiMetricIndex.DRIVABLE_AREA,       1:].copy(), # 乘法版
        "ego_progress"      : wm[WeightedMetricIndex.PROGRESS,         1:].copy(),
        "time_to_collision_within_bound"           : wm[WeightedMetricIndex.TTC,              1:].copy(),
        "history_comfort"       : wm[WeightedMetricIndex.COMFORTABLE,      1:].copy(),
        "driving_direction_compliance"  : wm[WeightedMetricIndex.DRIVING_DIRECTION,1:].copy(),
        "pdm_score"         : prod[1:] * wscore[1:],                               # 总分
    }

def _pairwise_scores(scorer) -> np.ndarray:
    """
    使用 scorer 在 batch 模式下缓存的中间结果，
    重新计算“GT (索引0) vs 每条候选”的得分。
    返回 shape = (N-1,)  float32。
    """
    # --- 取中间量 ---------------------------------------------------
    mm   = scorer._multi_metrics            # (M_mul, N)
    wm   = scorer._weighted_metrics.copy()  # (M_wgt, N)  (复制以便我们改进程)
    prog_raw = scorer._progress_raw         # (N,)
    weight_coef = scorer._config.weighted_metrics_array  # (M_wgt,)

    N = mm.shape[1]                         # proposals = 1(GT) + G
    assert N >= 2, "Need at least GT + 1 proposal"

    # --- 计算乘法指标乘积 ------------------------------------------
    multi_prod = mm.prod(axis=0)            # (N,)

    # --- 重新归一化 progress，每条候选只与 GT 对标 ------------------
    raw_prog    = prog_raw * multi_prod     # (N,)
    raw_prog_gt = raw_prog[0]

    max_pair    = np.maximum(raw_prog_gt, raw_prog[1:])           # (G,)
    thresh      = scorer._config.progress_distance_threshold

    # 若 max_pair > thresh → 按比例归一；否则看 collision 情况
    norm_prog   = np.where(
        max_pair > thresh,
        raw_prog[1:] / (max_pair + 1e-6),
        np.where(multi_prod[1:] == 0.0, 0.0, 1.0),
    ).astype(np.float64)                                         # (G,)

    # 把 progress 行（WeightedMetricIndex.PROGRESS）替换成新的
    wm[WIdx.PROGRESS, 1:] = norm_prog

    # --- 计算 weighted_metric_scores（与 _aggregate_scores 同式） ----
    weighted_scores = (wm[:, 1:] * weight_coef[:, None]).sum(axis=0)
    weighted_scores /= weight_coef.sum()                         # (G,)

    # --- 最终得分 = 乘法指标 × 加权指标 -----------------------------
    final_scores = multi_prod[1:] * weighted_scores              # (G,)

    return final_scores.astype(np.float32)                       # (G,)


def _pdm_worker(args):
    cache, traj_np = args
    # if isinstance(cache, str): 
    with lzma.open(cache, "rb") as f:
        metric_cache = pickle.load(f)
    # else:
    #     metric_cache = cache
    results, sim_traj = pdm_score_para(
        metric_cache=metric_cache,
        model_trajectory=traj_np,                # (G, T, C)
        future_sampling=SIMULATOR.proposal_sampling,
        simulator=SIMULATOR,                    # 全局对象，见 initializer
        scorer=SCORER,
    )
    scores = _pairwise_scores(SCORER)
    subscores  = _pairwise_subscores(SCORER)
    return scores.astype(np.float32), metric_cache, subscores, sim_traj.astype(np.float32)  # (G,)

def _init_pool(sim_cfg, scorer_cfg):
    global SIMULATOR, SCORER
    SIMULATOR = instantiate(sim_cfg)
    SCORER    = instantiate(scorer_cfg)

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

        self.cross_bev_attention_type = self._config.cross_bev_attention_type

        # if self.cross_bev_attention_type != "keyval":
        self.bev_proj = nn.Sequential(
            *linear_relu_ln(256, 1, 1,320),
        )

        self._transfuser_trajectory_head = TransfuserTrajectoryHead(
            num_poses=config.trajectory_sampling.num_poses,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
        )

    def forward(self, features: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]=None, multi_return=False) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""

        camera_feature: torch.Tensor = features["camera_feature"]
        lidar_feature: torch.Tensor = features["lidar_feature"]
        status_feature: torch.Tensor = features["status_feature"]
        current_velocity = status_feature[:, -4:-2]
        
        tokens: torch.Tensor = features["token"] if "token" in features else None
        reward_list = features["reward"] if "reward" in features else None
        token_paths = features["token_path"] if "token_path" in features else None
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

        concat_cross_bev = keyval[:,:-1].permute(0,2,1).contiguous().view(batch_size, -1, concat_cross_bev_shape[0], concat_cross_bev_shape[1])
        # upsample to the same shape as bev_feature_upscale
        concat_cross_bev = F.interpolate(concat_cross_bev, size=bev_spatial_shape, mode='bilinear', align_corners=False)
        # concat concat_cross_bev and cross_bev_feature
        cross_bev_feature = torch.cat([concat_cross_bev, cross_bev_feature], dim=1)

        cross_bev_feature_bnc = self.bev_proj(cross_bev_feature.flatten(-2,-1).permute(0,2,1))
        # if self.cross_bev_attention_type == "grid":
        cross_bev_feature_bchw = cross_bev_feature_bnc.permute(0,2,1).contiguous().view(batch_size, -1, bev_spatial_shape[0], bev_spatial_shape[1])

        if self.cross_bev_attention_type == "keyval":
            traj_keyval = keyval
        elif self.cross_bev_attention_type == "grid":
            traj_keyval = cross_bev_feature_bchw
        elif self.cross_bev_attention_type == "cross":
            traj_keyval = cross_bev_feature_bnc
        
        trajectory_output = self._trajectory_head(query_out, traj_keyval, targets=targets, token = tokens, bev_spatial_shape=bev_spatial_shape, anchor_trajectory = transfuser_trajectory, multi_return = multi_return, bev_feature = cross_bev_feature_bchw, current_velocity = current_velocity, token_paths = token_paths, reward_list = reward_list)
        output.update(trajectory_output)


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
                in_bev_dims=256,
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
        add_reward_dropout = False,
        keyval_pos_emb_len = None
    ):
        super().__init__()
        torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.sin_dim = sin_dim
        if sin_dim is not None:
            dim_in = sin_dim + 2
        else:
            dim_in = ACTION_DIM_IN
        
        if proj_in == "linear":
            self.proj_in_traj = nn.Linear(dim_in, d_model)
        elif proj_in == "linear_relu_ln":
            self.proj_in_traj = nn.Sequential(
                *linear_relu_ln(d_model, 1, 1,dim_in),
                nn.Linear(d_model, d_model),
            )
        self.proj_out_traj = nn.Linear(d_model, ACTION_DIM_OUT) # to x,y,heading_sin,heading_cos
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.Mish(),
            nn.Linear(d_model * 4, d_model),
        )

        self.traj_pos_emb = SeqPosEmb(d_model, max_len=HORIZON)
        if "concat" in reward_injection or "cross" in reward_injection:
            self.reward_pos_emb = nn.Parameter(torch.randn(1, num_rewards, d_model) * 0.02)
            self.type_emb_reward = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            self.type_emb_traj = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.input_norm = nn.LayerNorm(d_model)
        self.reward_injection = reward_injection
        self.pred_reward = pred_reward
        # if pred_reward:
        #     self.proj_out_reward = nn.Linear(d_model, 1)
        self.add_reward_dropout = add_reward_dropout
        if self.add_reward_dropout:
            self.reward_drop_out = nn.Dropout(0.1)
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
        
        if self.add_reward_dropout:
            reward_cond_emb_merged = self.reward_drop_out(reward_cond_emb_merged)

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
        # if self.pred_reward:
        #     s_pred = self.proj_out_reward(s_tokens)
        # else:
        #     s_pred = None
        
        return s_tokens, x_pred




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

        self._d_model = d_model
        self._d_ffn = d_ffn
        self._n_layers = n_layers
        self.diff_loss_weight = 2.0
        self.ego_fut_mode = 20
        self.sampling_alpha = 0.6
        self.num_traj_sample = config.num_traj_sample
        self.num_scorer_traj_sample = config.num_scorer_traj_sample if hasattr(config, "num_scorer_traj_sample") else self.num_traj_sample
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
        num_poses = HORIZON
        self._num_poses = num_poses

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
        elif reward_encoder == "v8":
            self.reward_cond_encoder = RewardEncoderV8(**encoder_kwargs)
        self.num_rewards = self.reward_cond_encoder.num_rewards
        # if "score_bins" in encoder_kwargs and encoder_kwargs["score_bins"] > 1:
        self.inference_pdm_score = config.inference_pdm_score if hasattr(config, "inference_pdm_score") else 0.95
        self.inference_ep_score = config.inference_ep_score if hasattr(config, "inference_ep_score") else None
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
        self.score_norm = config.score_norm if hasattr(config, "score_norm") else False
        self.score_above = config.score_above if hasattr(config, "score_above") else None
        self.skip_fine_scorer = config.skip_fine_scorer if hasattr(config, "skip_fine_scorer") else False
        if config.pred_reward:
            self.init_score_head(config = config)

        if hasattr(config, "reward_config"):
            reward_proc_kwargs = config.reward_config
        else:
            reward_proc_kwargs = dict()
        if hasattr(config, "score_norm"):
            reward_proc_kwargs["score_norm"] = config.score_norm
        if hasattr(config, "score_above"):
            reward_proc_kwargs["score_above"] = config.score_above
        self.reward_proc_kwargs = reward_proc_kwargs
        
        timestep_min, timestep_max = config.timestep_range if hasattr(config, "timestep_range") else (0,1)
        self.timestep_min = timestep_min
        self.timestep_scale = timestep_max - timestep_min
        self.inference_init_step = config.inference_init_step if hasattr(config, "inference_init_step") else 0
        self.p_partial = config.drop_p_partial if hasattr(config, "drop_p_partial") else 0.4
        self.gt_score_scale = config.gt_score_scale if hasattr(config, "gt_score_scale") else False
        self.v7_fix = config.v7_fix if hasattr(config, "v7_fix") else 0
        self.add_ttc_sample = config.add_ttc_sample if hasattr(config, "add_ttc_sample") else None
        self.scorer_only = config.scorer_only if hasattr(config, "scorer_only") else False
        print(f"Evaluation Mode: {EVAL}")
        self.fine_score_only_last_feature = config.fine_score_only_last_feature if hasattr(config, "fine_score_only_last_feature") else False
        self.add_gt_score = self.reward_cond_encoder.add_gt_score
        self.gt_score_sigma = config.gt_score_sigma if hasattr(config, "gt_score_sigma") else None
        self.recomptue_score_with_gt = config.recomptue_score_with_gt if hasattr(config, "recomptue_score_with_gt") else False
        self.reward_to_drop = None
        
        # pdm score
        pdm_cfg = OmegaConf.load('/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/DiffusionDrive/navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml')
        self.simulator_cfg = pdm_cfg.simulator
        self.scorer_cfg = pdm_cfg.scorer

        self._pdm_pool = cf.ProcessPoolExecutor(
            max_workers=4,
            mp_context=mp.get_context("spawn"),
            initializer=_init_pool,
            initargs=(self.simulator_cfg, self.scorer_cfg),
        )
        self.metric_caches = {}
        self.simulator: PDMSimulator = instantiate(self.simulator_cfg)
        self.scorer: PDMScorer = instantiate(self.scorer_cfg)
        self.noise_aug = config.noise_aug if hasattr(config, "noise_aug") else False
        self.inference_version = config.inference_version if hasattr(config, "inference_version") else "v1"
        if self.inference_version == "v1":
            self.inference = self.inference_v1
        elif self.inference_version == "v2":
            self.inference = self.inference_v2
        elif self.inference_version == "v3":
            self.inference = self.inference_v3
        self.test_version = config.test_version if hasattr(config, "test_version") else "v1"
        if self.test_version == "v1":
            self.forward_test = self.forward_test_v1
        elif self.test_version == "v2":
            self.forward_test = self.forward_test_v2
        
        self.train_add_gt = config.train_add_gt if hasattr(config, "train_add_gt") else True
        self.fine_topk = config.fine_topk if hasattr(config, "fine_topk") else 32
        self.score_rank = config.score_rank if hasattr(config, "score_rank") else "ep"          
        self.skip_fine = config.skip_fine if hasattr(config, "skip_fine") else self.skip_fine_scorer          
        self.train_inference_init_steps = config.train_inference_init_steps if hasattr(config, "train_inference_init_steps") else [10]
        self.inference_num_traj_sampline = config.inference_num_traj_sampline if hasattr(config, "inference_num_traj_sampline") else 20
    
    def get_pdm_score_para(self, trajectory, metric_cache_path):
        B, G = trajectory.shape[:2]
        traj_np = trajectory.detach().cpu().numpy()
        futures = [
            self._pdm_pool.submit(
                _pdm_worker,
                (metric_cache_path[b], traj_np[b]),
            )
            for b in range(B)
        ]
        scores_np = np.vstack([f.result()[0] for f in futures])    # (B,G)
        metric_cache = [f.result()[1] for f in futures]
        sub_scores  = [f.result()[2] for f in futures]
        sim_traj = [f.result()[3] for f in futures]
        sim_traj = np.stack(sim_traj, axis=0)
        return torch.from_numpy(scores_np).to(trajectory.device), metric_cache, sub_scores, sim_traj

    def load_rewards(self):
        reward_pack_path = self.reward_pack_path
        with open(reward_pack_path, "rb") as f:
            self.reward_pack = pickle.load(f)
        
        self.reward_pack = self.proc_reward(self.reward_pack, **self.reward_proc_kwargs)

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

        


    def forward(self, agents_query, keyval, targets=None, token = None, bev_spatial_shape = None, anchor_trajectory = None, multi_return = False, bev_feature = None, current_velocity = None, token_paths = None, reward_list = None) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""


        if self.training:
            return self.forward_train(agents_query, keyval, targets = targets, token = token, bev_spatial_shape = bev_spatial_shape, bev_feature = bev_feature)
        elif hasattr(self, "EP_head") and self.EP_head.training:
            return self.forward_train_scorer(agents_query, keyval, targets = targets, token = token, bev_spatial_shape = bev_spatial_shape, bev_feature = bev_feature, anchor_trajectory = anchor_trajectory, current_velocity = current_velocity, token_paths = token_paths, reward_list = reward_list)
        else:
            return self.forward_test(agents_query, keyval, targets = targets, bev_spatial_shape = bev_spatial_shape, anchor_trajectory = anchor_trajectory, multi_return = multi_return, bev_feature = bev_feature, current_velocity = current_velocity)

    def proc_reward(self, reward_pack, score_norm = False, score_above = None, score_smooth_p = 0., score_smooth_sigma = 2.0, score_smooth_min = False, ttc_to_nc = False, compute_v1_score = False):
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
                reward_dict["traj_mask"] = reward_dict[self.pdm_score_key] > self.score_above
            if score_norm:
                reward_dict[self.pdm_score_key] = score / score.max()
            if ttc_to_nc:
                nc = reward_dict["no_at_fault_collisions"]
                nc[nc == 0.5] = 0.0
                ttc = reward_dict["time_to_collision_within_bound"]
                ttc_mask = np.logical_and(nc == 1.0, ttc == 0.0)
                nc[ttc_mask] = 0.5

                
        return reward_pack

    def compute_score(self, rew, version = "navsim_v2"):
        if version == "navsim_v2":
            return rew['no_at_fault_collisions'] * rew['drivable_area_compliance'] * rew['driving_direction_compliance'] * rew['traffic_light_compliance'] * (rew['ego_progress'] * 5 + rew['time_to_collision_within_bound'] * 5 + rew['history_comfort'] * 2 + rew['lane_keeping'] * 2) / 14
        elif version == "add_gt":
            return rew['no_at_fault_collisions'] * rew['drivable_area_compliance'] * rew['driving_direction_compliance'] * rew['time_to_collision_within_bound'] * rew['traffic_light_compliance'] * (rew['ego_progress'] * 5 + rew['gt_score'] * 5 + rew['history_comfort'] * 2 + rew['lane_keeping'] * 2) / 14 

    # def traj_sampling(self, traj_list, reward_list, device = "cuda", sampling_num = None):
    #     sampled_rewards = []
    #     sampled_trajs = []
    #     for reward in reward_list:

    #         # if "prob_density" not in reward:
    #         #     scores = reward["pdm_score"]
    #         #     jittered_scores = scores + np.random.normal(0, 1e-4, size=len(scores))
        
    #         #     try:
    #         #         kde = gaussian_kde(jittered_scores)
    #         #         density = kde(jittered_scores)
    #         #     except:
    #         #         density = np.ones_like(scores) # Fallback
    #         # else:
    #         #     # --- 1. 计算权重 (保持原有逻辑) ---
    #         if self.density_weight:
    #             density = reward[self.traj_weight_key]
    #             epsilon = 1e-8
    #             inverse_density = 1.0 / (density + epsilon)
                
    #             # 应用 alpha 并归一化
    #             weights = np.power(inverse_density, self.sampling_alpha)
    #         else:
    #             weights = reward[self.traj_weight_key]

            
    #         if "traj_mask" in reward:
    #             traj_mask = torch.from_numpy(reward["traj_mask"]).to(torch.bool)
    #             # cur_traj_list = traj_list[traj_mask]
    #             weights[~traj_mask] = 0.
    #         # else:
    #         #     cur_traj_list = traj_list

    #         weights = weights / np.sum(weights)

    #         # --- 2. 获取采样索引 ---
    #         if sampling_num is None:
    #             sampling_num = self.num_traj_sample
    #         resampled_indices = np.random.choice(
    #             np.arange(len(weights)), 
    #             size=sampling_num, 
    #             p=weights
    #         )

    #         if self.add_ttc_sample is not None:
    #             nc = reward["no_at_fault_collisions"]
    #             ttc = reward["time_to_collision_within_bound"]
    #             ttc_mask = np.logical_and(nc == 1.0, ttc == 0.0)
    #             if ttc_mask.sum() > 0:
    #                 weights[:] = 0
    #                 weights[ttc_mask] = 1
    #                 weights = weights / np.sum(weights)
    #                 resampled_indices_ttc = np.random.choice(
    #                     np.arange(len(weights)), 
    #                     size=self.add_ttc_sample, 
    #                     p=weights
    #                 )
                    
    #                 resampled_indices[:self.add_ttc_sample] = resampled_indices_ttc

    #         sampled_trajs.append(traj_list[torch.from_numpy(resampled_indices)])
            
    #         # --- 3. 字典切片 ---
    #         # 创建一个新的单样本字典，包含所有 key 切片后的数据
    #         # 这一步替代了你原来的 ret_reward_list[key].append(...)
    #         single_sampled_dict = {
    #             key: value[resampled_indices]
    #             for key, value in reward.items() if key != "traj_mask"
    #         }
            
    #         sampled_rewards.append(single_sampled_dict)

    #     # --- 4. 一键合并 (List of Dicts -> Dict of Stacked Tensors) ---
    #     # default_collate 会自动将 numpy 数组转换为 Tensor 并进行 stack
    #     return default_collate(sampled_trajs), default_collate(sampled_rewards)
    def traj_sampling(self, traj_list, reward_dict, device="cuda", sampling_num=None):
        """
        Args:
            traj_list: 候选轨迹库，Shape [N, 8, 3] (假设所有 Batch 共享同一套候选轨迹)
                    如果是 [B, N, 8, 3]，处理方式略有不同，下方有说明。
            reward_dict: 包含各指标的字典，Value Shape [B, N]
            device: 计算设备
            sampling_num: 每个 Batch 采样的数量 (K)
        Returns:
            sampled_trajs: [B, sampling_num, 8, 3]
            sampled_rewards: Dict, Value Shape [B, sampling_num]
        """
        
        # 1. 准备数据
        if sampling_num is None:
            sampling_num = self.num_traj_sample

        # 确保 traj_list 是 Tensor 并在正确设备上
        # if not torch.is_tensor(traj_list):
        #     traj_list = torch.tensor(traj_list, device=device)
        # else:
            # traj_list = traj_list.to(device)

        # 获取密度值 [B, N]
        density = reward_dict[self.traj_weight_key].to(device)
        # if not torch.is_tensor(density):
        #     density = torch.tensor(density, device=device)
        # else:
        # density = density.to(device)

        # 2. 计算权重 (Vectorized)
        epsilon = 1e-8
        inverse_density = 1.0 / (density + epsilon)
        
        # 应用 alpha
        weights = torch.pow(inverse_density, self.sampling_alpha)
        
        # 归一化 (在 N 维度上，即 dim=1)
        # [B, N] / [B, 1] -> [B, N]
        weights = weights / weights.sum(dim=1, keepdim=True)

        # 3. 获取采样索引 (Vectorized)
        # torch.multinomial 可以直接处理 [B, N] 的权重矩阵
        # 返回 resampled_indices shape: [B, sampling_num]
        # replacement=True 对应 np.random.choice 的默认行为 (允许重复采样)
        resampled_indices = torch.multinomial(weights, sampling_num, replacement=True)

        # 4. 获取采样后的轨迹
        # 情况 A: traj_list 是共享的，Shape [N, 8, 3]
        # resampled_indices 是 [B, K]，直接索引会利用广播机制生成 [B, K, 8, 3]
        sampled_trajs = traj_list[resampled_indices]
        
        # (如果 traj_list 是 [B, N, 8, 3]，则需要用 gather 稍微复杂一点，见下文注释)

        sampled_rewards = {}
        B, K = resampled_indices.shape
        # 构造 Batch 索引 [B, 1]
        batch_indices = torch.arange(B, device=device).unsqueeze(1)
        for key, value in reward_dict.items():
            sampled_rewards[key] = value[batch_indices, resampled_indices]

        # 此时已经直接得到 Tensor 格式，不需要 default_collate
        return sampled_trajs, sampled_rewards

    def generate_drop_mask(
        self,
        batch_size, 
        num_rewards, 
        p_uncond=0.10,    # 模式1: Unconditional (全扔) 的概率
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
        p_partial = self.p_partial
        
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
        
        if p_partial == 0:
            return drop_mask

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

    # def get_partial_max_drop_mask(self, device, batch_size, drop_ttc = False, drop_ep = True, drop_lane = True):
    #     reward_to_drop = ['driving_direction_compliance',  'traffic_light_compliance']
    #     if drop_ep:
    #         reward_to_drop.append(self.ego_progress_key)
    #     if drop_ttc:
    #         reward_to_drop.append("time_to_collision_within_bound")
    #     if drop_lane:
    #         reward_to_drop.append("lane_keeping")
    #     reward_specs = self.reward_cond_encoder.reward_specs
    #     drop_mask = torch.zeros([batch_size, self.num_rewards], dtype = torch.bool)
    #     for i, (rw, _, _) in enumerate(reward_specs):
    #         if rw in reward_to_drop:
    #             drop_mask[:, i] = True

    #     return drop_mask

    def get_partial_max_drop_mask(self, device, batch_size, drop_ep = True, reward_to_drop = None, drop_ttc=False, drop_lane = True):
        if reward_to_drop is None:
            reward_to_drop = ['driving_direction_compliance',  'traffic_light_compliance']
            if drop_ep:
                reward_to_drop.append(self.ego_progress_key)
            if drop_ttc:
                reward_to_drop.append("time_to_collision_within_bound")
            if drop_lane:
                reward_to_drop.append("lane_keeping")
        if self.reward_to_drop is None:
            self.reward_to_drop = reward_to_drop
            print("Dropped reward:", reward_to_drop)
        reward_specs = self.reward_cond_encoder.reward_specs
        drop_mask = torch.zeros([batch_size, self.num_rewards], dtype = torch.bool)
        for i, (rw, _, _) in enumerate(reward_specs):
            if rw in reward_to_drop:
                drop_mask[:, i] = True

        return drop_mask

    def init_score_head(self, config):
        d_model = self._d_model
        self.plan_anchor_scorer_encoder = nn.Sequential(
            *linear_relu_ln(d_model, 1, 1,2*64*HORIZON),
            nn.Linear(d_model, 512),
        )
        add_scorer_sa = config.add_scorer_sa if hasattr(config, "add_scorer_sa") else True
        n_coarse_layers = config.n_coarse_layers if hasattr(config, "n_coarse_layers") else 1
        scorer_decoder_layer = ScorerTransformerDecoderLayer(
            num_poses=self._num_poses,
            d_model=self._d_model,
            d_ffn=self._d_ffn,
            config=config,
            add_scorer_sa = add_scorer_sa
        )
        self.scorer_decoder = ScorerTransformerDecoder(scorer_decoder_layer, n_coarse_layers)
        self.NC_head = nn.Sequential(
            *linear_relu_ln(512, 1, 2),
            nn.Linear(512, 1),
        )
        self.EP_head = nn.Sequential(
            *linear_relu_ln(512, 2, 2),
            nn.Linear(512, 1),
        )
        self.DAC_head = nn.Sequential(
            *linear_relu_ln(512, 1, 2),
            nn.Linear(512, 1),
        )
        self.TTC_head = nn.Sequential(
            *linear_relu_ln(512, 1, 2),
            nn.Linear(512, 1),
        )
        self.C_head = nn.Sequential(
            *linear_relu_ln(512, 1, 2),
            nn.Linear(512, 1),
        )

        if not self.skip_fine_scorer:
            # fine scorer
            fine_scorer_decoder_layer = ScorerTransformerDecoderLayer(
                num_poses=self._num_poses,
                d_model=self._d_model,
                d_ffn=self._d_ffn,
                config=config,
                add_scorer_sa = add_scorer_sa
            )
            self.fine_scorer_decoder = ScorerTransformerDecoder(fine_scorer_decoder_layer, 3)
            self.fine_NC_head = nn.Sequential(
                *linear_relu_ln(512, 1, 2),
                nn.Linear(512, 1),
            )
            self.fine_EP_head = nn.Sequential(
                *linear_relu_ln(512, 2, 2),
                nn.Linear(512, 1),
            )
            self.fine_DAC_head = nn.Sequential(
                *linear_relu_ln(512, 1, 2),
                nn.Linear(512, 1),
            )
            self.fine_TTC_head = nn.Sequential(
                *linear_relu_ln(512, 1, 2),
                nn.Linear(512, 1),
            )
            self.fine_C_head = nn.Sequential(
                *linear_relu_ln(512, 1, 2),
                nn.Linear(512, 1),
            )
                


        self.rank_loss = torch.nn.MarginRankingLoss(margin=0.05)
        self.loss_bce = nn.BCEWithLogitsLoss()
        self.loss_bce_without_reduce = nn.BCEWithLogitsLoss(reduction='none')
        self.loss_reg = nn.MSELoss()
        self.sigmoid = nn.Sigmoid()

    def _score_coarse(
        self,
        traj_feature: torch.Tensor,                 # (B, Gk, C)   k==num_groups*ego_fut_mode
        sub_rewards_group: Dict[str, torch.Tensor], # 每个 shape=(B, Gk)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回: loss_coarse, final_coarse_reward, coarse_reward"""
        bs = traj_feature.shape[0]  # batch size
        device = traj_feature.device
        NC_score  = self.NC_head(traj_feature).squeeze(-1)   # (B,Gk)
        EP_score  = self.EP_head(traj_feature).squeeze(-1)
        DAC_score = self.DAC_head(traj_feature).squeeze(-1)
        TTC_score = self.TTC_head(traj_feature).squeeze(-1)
        C_score   = self.C_head(traj_feature).squeeze(-1)
        gt_nc = sub_rewards_group["no_at_fault_collisions"].to(device)
        gt_nc[gt_nc == 0.5] = 0.0

        loss_nc = self.loss_bce(NC_score, gt_nc)
        loss_ep = self.loss_bce(EP_score, sub_rewards_group["ego_progress"].to(device))
        loss_dac = self.loss_bce(DAC_score, sub_rewards_group["drivable_area_compliance"].to(device))
        loss_ttc = self.loss_bce(TTC_score, sub_rewards_group["time_to_collision_within_bound"].to(device))
        loss_c   = self.loss_bce_without_reduce(C_score, sub_rewards_group["history_comfort"].to(device))
        mask = (sub_rewards_group["history_comfort"].to(device) != -1)
        loss_c = (loss_c * mask).sum() / (mask.sum() + 1e-6)

        if self.score_rank == "ep":
            gt_ep = sub_rewards_group["ego_progress"].to(device)           # (B, Gk)

            B, Gk = EP_score.shape
            idx_i, idx_j = torch.combinations(               # 生成两两组合索引
                torch.arange(Gk, device=EP_score.device), r=2
            ).unbind(-1)                                     # 形状 (P,)

            pred_i, pred_j = EP_score[:, idx_i], EP_score[:, idx_j]   # (B, P)
            gt_i  , gt_j   = gt_ep[:, idx_i], gt_ep[:, idx_j]   # (B, P)

            target = torch.sign(gt_i - gt_j)                          # 1 / -1 / 0
            mask   = target != 0                                      # 排除相等
            if mask.any():
                loss_rank = self.rank_loss(
                    pred_i[mask], pred_j[mask], target[mask]
                )
            else:                                                     # 全部相等时不计入
                loss_rank = torch.tensor(0., device=EP_score.device)
        if self.score_rank == "score":
            gt_score = (
                gt_nc * sub_rewards_group["drivable_area_compliance"] *
                (5 * sub_rewards_group["time_to_collision_within_bound"] +
                5 * sub_rewards_group["ego_progress"]  +
                2 * sub_rewards_group["history_comfort"]) / 12
            )       
            PDM_score = final_coarse_reward
            B, Gk = PDM_score.shape
            idx_i, idx_j = torch.combinations(               # 生成两两组合索引
                torch.arange(Gk, device=PDM_score.device), r=2
            ).unbind(-1)                                     # 形状 (P,)

            pred_i, pred_j = PDM_score[:, idx_i], PDM_score[:, idx_j]   # (B, P)
            gt_i  , gt_j   = gt_score[:, idx_i], gt_score[:, idx_j]   # (B, P)

            target = torch.sign(gt_i - gt_j)                          # 1 / -1 / 0
            mask   = target != 0                                      # 排除相等
            if mask.any():
                loss_rank = self.rank_loss(
                    pred_i[mask], pred_j[mask], target[mask]
                )
            else:                                                     # 全部相等时不计入
                loss_rank = torch.tensor(0., device=PDM_score.device)
        elif self.score_rank == "none":
            loss_rank = 0

        loss_coarse = loss_nc + loss_ep + loss_dac + loss_ttc + loss_c + 2*loss_rank

        loss_dict = {
            "coarse_loss_nc": loss_nc,
            "coarse_loss_ep": loss_ep,
            "coarse_loss_dac": loss_dac,
            "coarse_loss_ttc": loss_ttc,
            "coarse_loss_c": loss_c,
            "coarse_loss_rank": loss_rank,
        }

        final_coarse_reward = (
            self.sigmoid(NC_score) * self.sigmoid(DAC_score) *
            (5 * self.sigmoid(TTC_score) +
            5 * self.sigmoid(EP_score)  +
            2 * self.sigmoid(C_score)) / 12
        )                                                   # (B,Gk)

        best_idx        = torch.argmax(final_coarse_reward, dim=-1)   # (B,)
        # reward_flat     = sub_rewards_group['pdm_score'].reshape(bs, num_groups * ego_fut_mode)
        coarse_reward   = sub_rewards_group['pdm_score'].to(device)[torch.arange(bs), best_idx]     # (B,)
        return loss_coarse, final_coarse_reward, coarse_reward, loss_dict

    def _score_fine_multi(
        self,
        traj_feature_list: torch.Tensor,                 # (B, Gk, C)   k==num_groups*ego_fut_mode
        sub_rewards_group: Dict[str, torch.Tensor], # 每个 shape=(B, Gk)
        only_reward: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss_fine = 0.0
        loss_dict = {}
        fine_reward_dict = {}
        fine_reward = 0.0
        best_idx_list = []
        bs = traj_feature_list[0].shape[0]
        if sub_rewards_group is not None:
            gt_nc = sub_rewards_group["no_at_fault_collisions"]
            gt_nc[gt_nc == 0.5] = 0.0
        for i, feat in enumerate(traj_feature_list):
            EP_score = self.fine_EP_head(feat).squeeze(-1)
            NC_score = self.fine_NC_head(feat).squeeze(-1)
            DAC_score = self.fine_DAC_head(feat).squeeze(-1)
            TTC_score = self.fine_TTC_head(feat).squeeze(-1)
            C_score = self.fine_C_head(feat).squeeze(-1)
            if not only_reward:
                loss_nc = self.loss_bce(NC_score, gt_nc)
                loss_ep = self.loss_bce(EP_score, sub_rewards_group["ego_progress"])
                # loss_ep = F.smooth_l1_loss(self.sigmoid(EP_score), sub_rewards_group["ego_progress"])
                loss_dac = self.loss_bce(DAC_score, sub_rewards_group["drivable_area_compliance"])
                loss_ttc = self.loss_bce(TTC_score, sub_rewards_group["time_to_collision_within_bound"])
                loss_c   = self.loss_bce_without_reduce(C_score, sub_rewards_group["history_comfort"])
                mask = (sub_rewards_group["history_comfort"] != -1)
                loss_c = (loss_c * mask).sum() / (mask.sum() + 1e-6)

                if self.score_rank == "ep":
                    gt_ep = sub_rewards_group["ego_progress"]           # (B, Gk)

                    B, Gk = EP_score.shape
                    idx_i, idx_j = torch.combinations(               # 生成两两组合索引
                        torch.arange(Gk, device=EP_score.device), r=2
                    ).unbind(-1)                                     # 形状 (P,)

                    pred_i, pred_j = EP_score[:, idx_i], EP_score[:, idx_j]   # (B, P)
                    gt_i  , gt_j   = gt_ep[:, idx_i], gt_ep[:, idx_j]   # (B, P)

                    target = torch.sign(gt_i - gt_j)                          # 1 / -1 / 0
                    mask   = target != 0                                      # 排除相等
                    if mask.any():
                        loss_rank = self.rank_loss(
                            pred_i[mask], pred_j[mask], target[mask]
                        )
                    else:                                                     # 全部相等时不计入
                        loss_rank = torch.tensor(0., device=EP_score.device)
                elif self.score_rank == "score":
                    gt_score = (
                        gt_nc * sub_rewards_group["drivable_area_compliance"] *
                        (5 * sub_rewards_group["time_to_collision_within_bound"] +
                        5 * sub_rewards_group["ego_progress"]  +
                        2 * sub_rewards_group["history_comfort"]) / 12
                    )       
                    PDM_score = final_fine_reward
                    B, Gk = PDM_score.shape
                    idx_i, idx_j = torch.combinations(               # 生成两两组合索引
                        torch.arange(Gk, device=PDM_score.device), r=2
                    ).unbind(-1)                                     # 形状 (P,)

                    pred_i, pred_j = PDM_score[:, idx_i], PDM_score[:, idx_j]   # (B, P)
                    gt_i  , gt_j   = gt_score[:, idx_i], gt_score[:, idx_j]   # (B, P)

                    target = torch.sign(gt_i - gt_j)                          # 1 / -1 / 0
                    mask   = target != 0                                      # 排除相等
                    if mask.any():
                        loss_rank = self.rank_loss(
                            pred_i[mask], pred_j[mask], target[mask]
                        )
                    else:                                                     # 全部相等时不计入
                        loss_rank = torch.tensor(0., device=PDM_score.device)
                elif self.score_rank == "none":
                    loss_rank = 0
                loss_fine_ = loss_nc + loss_ep + loss_dac + loss_ttc + loss_c + 2*loss_rank
                loss_dict.update({
                    f"fine_loss_nc_{i}": loss_nc,
                    f"fine_loss_ep_{i}": loss_ep,
                    f"fine_loss_dac_{i}": loss_dac,
                    f"fine_loss_ttc_{i}": loss_ttc,
                    f"fine_loss_c_{i}": loss_c,
                    f"fine_loss_rank_{i}": loss_rank,
                })

                loss_fine = loss_fine + loss_fine_
            final_fine_reward = (
                self.sigmoid(NC_score) * self.sigmoid(DAC_score) *
                (5 * self.sigmoid(TTC_score) +
                2 * self.sigmoid(EP_score)  +
                2 * self.sigmoid(C_score)) / 12
            )
            # final_fine_reward = (
            #     self.sigmoid(NC_score) * self.sigmoid(DAC_score) * self.sigmoid(TTC_score) * 
            #     (5 * self.sigmoid(EP_score) + 5 + 
            #     2 * self.sigmoid(C_score)) / 12
            # )  
            best_idx        = torch.argmax(final_fine_reward, dim=-1)   # (B,)
            best_idx_list.append(best_idx)
            if not only_reward:
                fine_reward   = sub_rewards_group['pdm_score'][torch.arange(bs), best_idx]     # (B,)
                fine_reward_dict.update({
                    f"fine_reward_{i}": fine_reward.mean(),
                })

        loss_fine = loss_fine / len(traj_feature_list)       # 取平均        

        return loss_fine, final_fine_reward, fine_reward, loss_dict, fine_reward_dict, best_idx_list

    def _get_scorer_inputs(self,
                            diffusion_output: torch.Tensor,   # (B, G_all, 8, 3)  —— 已 bezier/denorm
                            bs: int,
                            ego_fut_mode: int):
        """
        返回：
            noisy_traj_points_xy, traj_feature, time_embed
        变量命名和类型都保持不变，直接在 forward 中调用：
            noisy_xy, traj_feature, time_embed = self._make_scorer_inputs(diffusion_output, bs, ego_fut_mode)
        """
        # ---------- ① 轨迹归一化 / 反归一化 ----------
        if self.v7_fix == 0:
            diffusion_output = self.norm_odo(diffusion_output)
            x_boxes = torch.clamp(diffusion_output, min=-1, max=1)
            noisy_traj_points = self.denorm_odo(x_boxes)
        elif self.v7_fix == 1:  
            noisy_traj_points = diffusion_output
        elif self.v7_fix == 2:
            noisy_traj_points = torch.clamp(diffusion_output, min=self.lidar_min, max=self.lidar_max)              # (B,G,8,3)
        # remove norm as grid sample has padding
        # noisy_traj_points = diffusion_output
        # noisy_traj_points = torch.clamp(diffusion_output, min=self.lidar_min, max=self.lidar_max)              # (B,G,8,3)

        # ---------- ② xy + heading 的位置编码 ----------
        noisy_traj_points_xy = noisy_traj_points[..., :2]
        traj_pos_embed = gen_sineembed_for_position(
                            noisy_traj_points_xy, hidden_dim=64
                        ).flatten(-2)                                # (B,G,8*64)
        traj_heading_embed = gen_sineembed_for_position_1d(
                                noisy_traj_points[..., 2], hidden_dim=32
                            ).flatten(-2)                            # (B,G,8*32)

        traj_pos_embed = torch.cat([traj_pos_embed, traj_heading_embed], dim=-1)
        traj_feature   = self.plan_anchor_scorer_encoder(traj_pos_embed)   # (B,G,C_raw)
        traj_feature   = traj_feature.view(bs, ego_fut_mode, -1)           # (B,G,C)

        return noisy_traj_points_xy, traj_feature, None

    def _select_topk(self,
                    final_coarse_reward: torch.Tensor,   # (B, G_all)
                    topk: int,
                    traj_feature: torch.Tensor,          # (B, G_all, C)
                    noisy_traj_points_xy: torch.Tensor,  # (B, G_all, 8, 2)
                    sub_rewards_group: Dict[str, torch.Tensor],  # 每个 (B, G_all)
                    ) -> Tuple[torch.Tensor, torch.Tensor,
                                Dict[str, torch.Tensor],
                                torch.Tensor, torch.Tensor]:
        """
        返回：
            traj_feature_k        (B, k, C)
            noisy_traj_points_k   (B, k, 8, 2)
            sub_rewards_topk      dict,每个 (B, k)
            topk_idx              (B, k)   —— 原始全局 idx
            topk_val              (B, k)   —— 对应 coarse 分数
        """
        bs = final_coarse_reward.size(0)

        # ---------- ① 取 Top-k 索引 ----------
        topk_val, topk_idx = torch.topk(
            final_coarse_reward, topk, dim=-1, largest=True, sorted=True
        )                                               # (B,k)

        # ---------- ② 同步裁剪特征 ----------
        idx_feat  = topk_idx.unsqueeze(-1) \
                            .expand(-1, -1, traj_feature.size(-1))        # (B,k,C)
        traj_feature_k = torch.gather(traj_feature, 1, idx_feat)          # (B,k,C)

        idx_point = topk_idx.unsqueeze(-1).unsqueeze(-1) \
                                .expand(-1, -1,
                                        noisy_traj_points_xy.size(-2),
                                        noisy_traj_points_xy.size(-1))     # (B,k,8,2)
        noisy_traj_points_k = torch.gather(noisy_traj_points_xy, 1, idx_point)

        # ---------- ③ 扁平化 / 整理 ----------
        # 这里保持 (B,k,…) 形状，后面如需再 reshape 自行处理
        if sub_rewards_group is not None:
            sub_rewards_topk = {
                name: torch.gather(val, 1, topk_idx)        # (B,k)
                for name, val in sub_rewards_group.items()
            }
        else: 
            sub_rewards_topk = None

        return (traj_feature_k, noisy_traj_points_k,
                sub_rewards_topk, topk_idx, topk_val)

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

    
    def forward_train_scorer(self, agents_query, keyval, targets=None, token = None, bev_spatial_shape = None, bev_feature = None, anchor_trajectory = None, current_velocity = None, token_paths = None, reward_list = None) -> Dict[str, torch.Tensor]:
        
        if reward_list is None:
            if self.reward_pack is None:
                self.load_rewards()
            reward_list = [self.reward_pack[tk] for tk in token]
        with torch.no_grad():
            add_gt = self.train_add_gt
            diffusion_output = self.inference(agents_query, keyval, bev_spatial_shape, anchor_trajectory, current_velocity, add_gt = add_gt)
            if self.noise_aug:
                diffusion_output = diffusion_output[...,:2]
                diffusion_output = self.norm_odo_dd(diffusion_output)
                diffusion_output = self.add_mul_noise(diffusion_output,n_aug=2,std_min=0.1,std_max=0.2)
                diffusion_output = self.denorm_odo_dd(diffusion_output)
                diffusion_output = self.get_yaw(diffusion_output) # B G*N 8 3

        batch_size = diffusion_output.shape[0]

        metric_cache = []
        for token_path in token_paths:
            pdm_token_path = str(token_path).replace("training_cache_4lidar_gv", "train_pdm_cache")
            pdm_token_path_parts = pdm_token_path.split('/')
            pdm_token_path_parts.insert(-1, 'unknown')
            pdm_token_path = '/'.join(pdm_token_path_parts) + "/metric_cache.pkl"
            metric_cache.append(pdm_token_path)


        reward_group, metric_cache, sub_rewards_group, sim_traj  = self.get_pdm_score_para(diffusion_output, metric_cache)      # (B,G)
        sub_rewards_group = default_collate(sub_rewards_group)
        device = agents_query.device
        # reward_list = [self.reward_pack[tk] for tk in token]
        vocab, vocab_sub_rewards_group = self.traj_sampling(self.traj_list, reward_list, device = device, sampling_num = self.num_scorer_traj_sample)
        sub_rewards_group = {k: torch.cat([v.to(device), vocab_sub_rewards_group[k]], dim = -1) for k, v in sub_rewards_group.items()}

        diffusion_output = torch.cat((diffusion_output, vocab), dim=1)  # (B,G_all,8,3)

        noisy_traj_points_xy, traj_feature, time_embed = self._get_scorer_inputs(diffusion_output, batch_size, diffusion_output.shape[1])
        ego_agents_query = agents_query
        ego_query, agents_query = ego_agents_query[:,:1], ego_agents_query[:,1:]
        # coarse scorer
        traj_feature_list = self.scorer_decoder(traj_feature, noisy_traj_points_xy, bev_feature, bev_spatial_shape, agents_query, ego_query)        
        traj_feature = traj_feature_list[-1]
        loss_coarse, final_coarse_reward, coarse_reward, sub_loss_dict = self._score_coarse(
            traj_feature, sub_rewards_group,
        )
        ret_dict = dict()
        if self.skip_fine == True:
            loss = loss_coarse
            # if self.pred_reward:
            #     loss_coarse, sub_loss_dict = self._score_coarse(
            #         s_token, resampled_rewards, self.num_traj_sample
            #     )
            #     ret_dict.update({"score_loss": loss_coarse, "score_loss_sub": sub_loss_dict})
            ret_dict.update({"score_loss":loss,"score_sub_loss_dict": sub_loss_dict})
            return ret_dict

        # fine scorer
        if self.fine_topk is None:
            topk = diffusion_output.shape[1]
        else:
            topk = min(self.fine_topk, diffusion_output.shape[1])
        traj_feature,noisy_traj_points_xy,sub_rewards_topk,topk_idx,topk_val = self._select_topk(
                                                                                    final_coarse_reward=final_coarse_reward,
                                                                                    topk=topk,
                                                                                    traj_feature=traj_feature,
                                                                                    noisy_traj_points_xy=noisy_traj_points_xy,
                                                                                    sub_rewards_group=sub_rewards_group)
        fine_traj_feature_list = self.fine_scorer_decoder(traj_feature, noisy_traj_points_xy, bev_feature, bev_spatial_shape, agents_query, ego_query)                
        if self.fine_score_only_last_feature:
            fine_traj_feature_list = fine_traj_feature_list[-1:]
        loss_fine, final_fine_reward, fine_reward, fine_sub_loss_dict, fine_reward_dict, fine_best_idx_list = self._score_fine_multi(
                fine_traj_feature_list, sub_rewards_topk,
        )
        sub_loss_dict.update(fine_sub_loss_dict)
        reward_dict = fine_reward_dict
        reward_dict['coarse_reward'] = coarse_reward.mean()
        loss = loss_fine + loss_coarse
        # if self.pred_reward:
        #     loss_coarse, sub_loss_dict = self._score_coarse(
        #         s_token, resampled_rewards, self.num_traj_sample
        #     )
        #     ret_dict.update({"score_loss": loss_coarse, "score_loss_sub": sub_loss_dict})
        
        ret_dict.update({"score_loss":loss,"score_sub_loss_dict": sub_loss_dict, "reward_dict": reward_dict})
        return ret_dict
    
    def get_yaw(self, xy8):
        # 假设 xy8: (B, G, 8, 2)，起点为 (0,0)
        origin = torch.zeros_like(xy8[..., :1, :])
        full_path = torch.cat([origin, xy8], dim=-2)
        
        # 计算每个点的位移向量
        vec = full_path[..., 1:, :] - full_path[..., :-1, :]
        
        # 计算角度
        yaw = torch.atan2(vec[..., 1], vec[..., 0]).unsqueeze(-1)
        
        return torch.cat([xy8, yaw], dim=-1)

    def norm_odo_dd(self, odo_info_fut):
        odo_info_fut_x = odo_info_fut[..., 0:1]
        odo_info_fut_y = odo_info_fut[..., 1:2]
        odo_info_fut_head = odo_info_fut[..., 2:3]

        odo_info_fut_x = odo_info_fut_x/50
        odo_info_fut_y = odo_info_fut_y/20
        odo_info_fut_head = odo_info_fut_head/1.57 # not used
        return torch.cat([odo_info_fut_x, odo_info_fut_y, odo_info_fut_head], dim=-1)
    def denorm_odo_dd(self, odo_info_fut):
        odo_info_fut_x = odo_info_fut[..., 0:1]
        odo_info_fut_y = odo_info_fut[..., 1:2]
        odo_info_fut_head = odo_info_fut[..., 2:3]

        odo_info_fut_x = odo_info_fut_x * 50
        odo_info_fut_y = odo_info_fut_y * 20
        odo_info_fut_head = odo_info_fut_head*1.57 # not used
        return torch.cat([odo_info_fut_x, odo_info_fut_y, odo_info_fut_head], dim=-1)

    def add_mul_noise(self, diffusion_output, n_aug=3, std_min=0.1, std_max=0.3):
        diffusion_output_aug_list = [diffusion_output]
        for _ in range(n_aug):
            std_dev_t_mul = torch.empty(1, device=diffusion_output.device).uniform_(std_min, std_max).item()
            variance_noise_horizon = randn_tensor(
                [diffusion_output.shape[0],diffusion_output.shape[1],1,1], device=diffusion_output.device, dtype=diffusion_output.dtype
            ) * std_dev_t_mul + 1.0
            variance_noise_vert = randn_tensor(
                [diffusion_output.shape[0],diffusion_output.shape[1],1,1], device=diffusion_output.device, dtype=diffusion_output.dtype
            ) * std_dev_t_mul + 1.0

            variance_noise_mul = torch.cat((variance_noise_horizon,variance_noise_vert),dim=-1)
            variance_noise_mul = variance_noise_mul.repeat(1,1,diffusion_output.shape[2],1)
            diffusion_output_aug_list.append(diffusion_output * variance_noise_mul)
        diffusion_output_aug = torch.cat(diffusion_output_aug_list, dim=1)  # (B, G_all*len(std_dev_t_muls), 8, 3)

        return diffusion_output_aug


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


    def inference_v1(self, agents_query, keyval, bev_spatial_shape = None, anchor_trajectory = None, current_velocity = None, add_gt = True, cfg = True):
        num_traj_sampling = 20
        agents_query = agents_query.repeat_interleave(num_traj_sampling, dim = 0)
        keyval = keyval.repeat_interleave(num_traj_sampling, dim = 0)
        current_velocity = current_velocity.repeat_interleave(num_traj_sampling, dim = 0)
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

        # t_init = (1 - (roll_timesteps[0] / 1000))
        # x_0 = self.norm_odo(anchor_trajectory)
        
        # x_t = t_init * x_0 + (1 - t_init) * noise
        x_t = noise



        keys = self.reward_cond_encoder.reward_keys
        max_rewards = {key: torch.ones([bs]).to(device) for key in keys}
        cfg_scale = 5.0
        # if current_velocity is not None:
        #     target_score = (torch.clip(torch.linalg.vector_norm(current_velocity, dim = 1), min = 1, max = 3) - 1) / 2 * -0.03 + 0.98
        #     max_rewards[self.pdm_score_key] = target_score
        # else:
        max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device) * self.inference_pdm_score
        # max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device) * self.inference_pdm_score
        # max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device)
        # max_rewards[self.pdm_score_key][:original_bs * 10] = 0.93
        # max_rewards[self.pdm_score_key][original_bs * 10:original_bs * 22] = 0.95
        # max_rewards[self.pdm_score_key][original_bs * 22:original_bs * 32] = 0.97
        drop_ep = True
        rescale_phi = 0.0
        if self.inference_ep_score is not None:
            drop_ep = False
            max_rewards[self.ego_progress_key] = torch.ones([bs]).to(device) * self.inference_ep_score
        
        if self.add_gt_score:
            # reward_to_drop = [self.ego_progress_key, "gt_score"]
            reward_to_drop = [self.ego_progress_key, self.pdm_score_key]
            # max_rewards[self.ego_progress_key] = torch.ones([bs]).to(device) * 0.9
            # reward_to_drop = ["gt_score", self.ego_progress_key, 'driving_direction_compliance',  'traffic_light_compliance', "lane_keeping"]
            # max_rewards["gt_score"] = torch.ones([bs]).to(device) * 1.0
            drop_mask = self.get_partial_max_drop_mask(device, bs, reward_to_drop = reward_to_drop)
        else:
            drop_mask = self.get_partial_max_drop_mask(device, bs, drop_ep = drop_ep, drop_lane = True, drop_ttc = False)
        
        # drop_mask = torch.zeros((bs, self.num_rewards), dtype=torch.bool, device=device)
        # drop_mask[:,-1] = True
        # max_rewards[self.ego_progress_key][:original_bs * 20] = 0.95
        # max_rewards[self.ego_progress_key][:original_bs * 16] = 0.95
        # max_rewards[self.ego_progress_key][original_bs * 16:] = 0.8
        drop_mask_neg = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
        reward_cond_emb_neg = self.reward_cond_encoder(max_rewards, drop_mask_neg, eval=True)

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
            s_token, x_pred = self.diff_decoder(x_t, keyval, agents_query, ts, reward_cond_emb, bev_spatial_shape = bev_spatial_shape, noisy_traj_points = noisy_traj_points)
            # x_start = self.norm_odo(x_start)
            # Issue: https://github.com/hustvl/DiffusionDrive/issues/43
            # x_pred = ts * x_pred + (1 - ts) * x_0
            v_pred = (x_pred - x_t) / (1 - ts)
            # v_pred = (x_pred - x_t) / torch.clip(1 - ts, min = 0.05)
            # 假设 cfg_scale 是你的引导强度，rescale_phi 是重缩放系数（建议取 0.7

            if cfg:
                # 1. 拆分无条件和有条件预测
                # 这里的 v_pred_pos (原代码中的 v_pred) 是模型在有条件下的输出
                v_pred_neg, v_pred_pos = v_pred.chunk(2, dim=0)
                
                # 2. 标准 CFG 计算
                v_cfg = v_pred_neg + cfg_scale * (v_pred_pos - v_pred_neg)
                
                # 3. Guidance Rescale 逻辑
                # 计算有条件预测的标准差
                std_pos = v_pred_pos.std(dim=(1, 2), keepdim=True)
                # 计算 CFG 后的标准差
                std_cfg = v_cfg.std(dim=(1, 2), keepdim=True)
                
                # 计算重缩放后的向量
                v_rescaled = v_cfg * (std_pos / (std_cfg + 1e-6))
                
                # 4. 混合原始 CFG 结果和重缩放后的结果 (防止过度修正)
                v_pred = rescale_phi * v_rescaled + (1 - rescale_phi) * v_cfg
                
                # 更新 x_t 维度以匹配 v_pred
                x_t = x_t.chunk(2, dim=0)[0]
            else:
                # 如果不开启 CFG，保持原样
                v_pred = v_pred

            # 后续的 ODE 步进逻辑保持不变
            sample = x_t
            timesteps = 1 - self.diffusion_scheduler.sigmas
            timestep = timesteps[i]
            timestep_next = timesteps[i + 1]
            prev_sample = sample + (timestep_next - timestep) * v_pred
            x_t = prev_sample
            pred_original_sample = x_pred
        if cfg:
            pred_original_sample = pred_original_sample[bs:]
            keyval = keyval[bs:]
            agents_query = agents_query[bs:]
        x_t = pred_original_sample

        diffusion_output = self.denorm_odo(x_t).view(-1, num_traj_sampling, node_num, ACTION_DIM_ORI)
        # diffusion_output = self.bezier_xyyaw(diffusion_output[...,:2])
        if add_gt:
            anchor_trajectory = anchor_trajectory.view(-1, num_traj_sampling, node_num, ACTION_DIM_ORI)[:,:1,...]
            diffusion_output = torch.cat([diffusion_output, anchor_trajectory], dim = 1)
        return diffusion_output

    def inference_v2(self, agents_query, keyval, bev_spatial_shape = None, anchor_trajectory = None, current_velocity = None, add_gt = True, cfg = True):
        num_traj_sampling = 20
        agents_query = agents_query.repeat_interleave(num_traj_sampling, dim = 0)
        keyval = keyval.repeat_interleave(num_traj_sampling, dim = 0)
        current_velocity = current_velocity.repeat_interleave(num_traj_sampling, dim = 0)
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

        # t_init = (1 - (roll_timesteps[0] / 1000))
        # x_0 = self.norm_odo(anchor_trajectory)
        
        # x_t = t_init * x_0 + (1 - t_init) * noise
        x_t = noise



        keys = self.reward_cond_encoder.reward_keys
        max_rewards = {key: torch.ones([bs]).to(device) for key in keys}
        cfg = True
        add_gt = True
        grad_cfg = True
        cfg_scale = 13.0
        cfg_scale_min = 1.0
        cfg_scale_ttc = 5.0
        cfg_scale_ttc_min = 5.0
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

        # neg_drop = ['history_comfort', 'drivable_area_compliance', 'driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping', self.pdm_score_key]
        # drop_mask_neg = self.get_partial_max_drop_mask(device, bs, reward_to_drop = neg_drop)
        # min_rewards = {key: torch.zeros([bs]).to(device) for key in keys}
        # reward_cond_emb_neg = self.reward_cond_encoder(min_rewards, drop_mask_neg, eval=True)
        drop_mask_neg = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
        reward_cond_emb_neg = self.reward_cond_encoder(max_rewards, drop_mask_neg, eval=True)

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
                if grad_cfg:
                    cfg_scale_cur = (ts) * (cfg_scale - cfg_scale_min) + cfg_scale_min
                    cfg_scale_ttc_cur = (ts) * (cfg_scale_ttc - cfg_scale_ttc_min) + cfg_scale_ttc_min
                else:
                    cfg_scale_cur = cfg_scale
                    cfg_scale_ttc_cur = cfg_scale_ttc
                v_pred_neg, v_pred, v_pred_ttc = v_pred.chunk(3, dim = 0)
                v_pred = v_pred_neg + cfg_scale_cur * (v_pred - v_pred_neg) + cfg_scale_ttc_cur * (v_pred_ttc - v_pred)
                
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

        diffusion_output = self.denorm_odo(x_t).view(-1, num_traj_sampling, node_num, ACTION_DIM_ORI)
        # diffusion_output = self.bezier_xyyaw(diffusion_output[...,:2])
        if add_gt:
            anchor_trajectory = anchor_trajectory.view(-1, num_traj_sampling, node_num, ACTION_DIM_ORI)[:,:1,...]
            diffusion_output = torch.cat([diffusion_output, anchor_trajectory], dim = 1)
        return diffusion_output

    def inference_v3(self, agents_query, keyval, bev_spatial_shape = None, anchor_trajectory = None, current_velocity = None, add_gt = True, cfg = True, init_steps = None, num_traj_sampling = None):
        num_traj_sampling = self.inference_num_traj_sampline if num_traj_sampling is None else num_traj_sampling
        original_bs = agents_query.shape[0]
        agents_query = agents_query.repeat_interleave(num_traj_sampling, dim = 0)
        keyval = keyval.repeat_interleave(num_traj_sampling, dim = 0)
        anchor_trajectory = anchor_trajectory.repeat_interleave(num_traj_sampling, dim = 0)

        node_num = HORIZON
        if anchor_trajectory.shape[1] < node_num:
            anchor_trajectory = self.extend_trajectory_with_ttc_method(anchor_trajectory)

        bs = agents_query.shape[0]
        device = agents_query.device
        self.diffusion_scheduler.set_timesteps(self.inference_num_timesteps, device)

        init_steps_o = self.train_inference_init_steps if init_steps is None else init_steps
        step_min = 0
        step_max = len(self.diffusion_scheduler.timesteps) - 1
        init_steps = []
        for i, init_step in enumerate(init_steps_o):
            if init_step == -1:
                init_steps.append(random.randint(step_min, step_max))
            else:
                init_steps.append(init_step)
        output_list = []

        cfg = True
        keys = self.reward_cond_encoder.reward_keys
        max_rewards = {key: torch.ones([bs]).to(device) for key in keys}
        score_min = 0.9
        score_max = 1.0
        scores = torch.linspace(score_min, score_max, steps = num_traj_sampling).to(device)
        max_rewards[self.pdm_score_key] = scores.repeat(original_bs)

        cfg_scale = 5.0
        rescale_phi = 0.0
        drop_mask = self.get_partial_max_drop_mask(device, bs, drop_ep = True, drop_lane = True, drop_ttc = False)
        reward_cond_emb = self.reward_cond_encoder(max_rewards, drop_mask, eval=True)

        drop_mask_neg = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
        reward_cond_emb_neg = self.reward_cond_encoder(max_rewards, drop_mask_neg, eval=True)

        if cfg:
            keyval = torch.cat([keyval, keyval], dim = 0)
            agents_query = torch.cat([agents_query, agents_query], dim = 0)
            if isinstance(reward_cond_emb, tuple):
                reward_cond_emb_merged = torch.cat([reward_cond_emb_neg[0], reward_cond_emb[0]], dim = 0)
                reward_cond_emb = torch.cat([reward_cond_emb_neg[1], reward_cond_emb[1]], dim = 0)
                reward_cond_emb = (reward_cond_emb_merged, reward_cond_emb) 
            else:
                reward_cond_emb = torch.cat([reward_cond_emb_neg, reward_cond_emb], dim = 0)

        for init_step in init_steps:
            noise = torch.randn([bs, node_num, ACTION_DIM_OUT], device=device)
            
            roll_timesteps = self.diffusion_scheduler.timesteps[init_step:]
            t_init = (1 - (roll_timesteps[0] / 1000))
            x_0 = self.norm_odo(anchor_trajectory)            
            x_t = t_init * x_0 + (1 - t_init) * noise

            for i, k in enumerate(roll_timesteps[:], start = init_step):
                
                # 4. begin the stacked decoder
                ts = (1 - (k / 1000))
                if cfg:
                    x_t = torch.cat([x_t, x_t], dim = 0)
                
                noisy_traj_points = self.denorm_odo(x_t)
                noisy_traj_points = torch.clamp(noisy_traj_points, min=self.lidar_min, max=self.lidar_max).unsqueeze(1)
                s_token, x_pred = self.diff_decoder(x_t, keyval, agents_query, ts, reward_cond_emb, bev_spatial_shape = bev_spatial_shape, noisy_traj_points = noisy_traj_points)
                # x_start = self.norm_odo(x_start)
                # Issue: https://github.com/hustvl/DiffusionDrive/issues/43
                # x_pred = ts * x_pred + (1 - ts) * x_0
                v_pred = (x_pred - x_t) / (1 - ts)
                # v_pred = (x_pred - x_t) / torch.clip(1 - ts, min = 0.05)
                # 假设 cfg_scale 是你的引导强度，rescale_phi 是重缩放系数（建议取 0.7

                if cfg:
                    # 1. 拆分无条件和有条件预测
                    # 这里的 v_pred_pos (原代码中的 v_pred) 是模型在有条件下的输出
                    v_pred_neg, v_pred_pos = v_pred.chunk(2, dim=0)
                    
                    # 2. 标准 CFG 计算
                    v_cfg = v_pred_neg + cfg_scale * (v_pred_pos - v_pred_neg)
                    
                    # 3. Guidance Rescale 逻辑
                    # 计算有条件预测的标准差
                    std_pos = v_pred_pos.std(dim=(1, 2), keepdim=True)
                    # 计算 CFG 后的标准差
                    std_cfg = v_cfg.std(dim=(1, 2), keepdim=True)
                    
                    # 计算重缩放后的向量
                    v_rescaled = v_cfg * (std_pos / (std_cfg + 1e-6))
                    
                    # 4. 混合原始 CFG 结果和重缩放后的结果 (防止过度修正)
                    v_pred = rescale_phi * v_rescaled + (1 - rescale_phi) * v_cfg
                    
                    # 更新 x_t 维度以匹配 v_pred
                    x_t = x_t.chunk(2, dim=0)[0]
                else:
                    # 如果不开启 CFG，保持原样
                    v_pred = v_pred

                # 后续的 ODE 步进逻辑保持不变
                sample = x_t
                timesteps = 1 - self.diffusion_scheduler.sigmas
                timestep = timesteps[i]
                timestep_next = timesteps[i + 1]
                prev_sample = sample + (timestep_next - timestep) * v_pred
                x_t = prev_sample
                pred_original_sample = x_pred
            if cfg:
                pred_original_sample = pred_original_sample[bs:]
            x_t = pred_original_sample
            output_list.append(self.denorm_odo(x_t).view(-1, num_traj_sampling, node_num, ACTION_DIM_ORI))
        diffusion_output = torch.cat(output_list, dim = 1)
        if add_gt:
            anchor_trajectory = anchor_trajectory.view(-1, num_traj_sampling, node_num, ACTION_DIM_ORI)[:,:1,...]
            diffusion_output = torch.cat([diffusion_output, anchor_trajectory], dim = 1)
        return diffusion_output

    def forward_test_v1(self, agents_query, keyval, targets = None, bev_spatial_shape = None, anchor_trajectory = None, multi_return=False, bev_feature = None, current_velocity = None) -> Dict[str, torch.Tensor]:
        if not EVAL:
            return {"trajectory": anchor_trajectory}
        device = agents_query.device
        init_steps = [10, 15]
        diffusion_output = self.inference_v3(agents_query, keyval, bev_spatial_shape, anchor_trajectory, current_velocity = None, add_gt = True, cfg = True, init_steps = init_steps, num_traj_sampling = 20)
        batch_size = diffusion_output.shape[0]
        group_size = diffusion_output.shape[1]
        noisy_traj_points_xy, traj_feature, time_embed = self._get_scorer_inputs(diffusion_output, batch_size, diffusion_output.shape[1])
        ego_agents_query = agents_query
        ego_query, agents_query = ego_agents_query[:,:1], ego_agents_query[:,1:]

        # coarse scorer
        traj_feature_list = self.scorer_decoder(traj_feature, noisy_traj_points_xy, bev_feature, bev_spatial_shape, agents_query, ego_query)        
        traj_feature = traj_feature_list[-1]
        NC_score = self.NC_head(traj_feature).squeeze(-1)             # (B,G)
        EP_score = self.EP_head(traj_feature).squeeze(-1)             # (B,G)
        DAC_score = self.DAC_head(traj_feature).squeeze(-1)             # (B,G)
        TTC_score = self.TTC_head(traj_feature).squeeze(-1)             # (B,G)
        C_score = self.C_head(traj_feature).squeeze(-1)             # (B,G)
        final_coarse_reward = self.sigmoid(NC_score)*self.sigmoid(DAC_score)*(5*self.sigmoid(TTC_score)+2*self.sigmoid(EP_score)+2*self.sigmoid(C_score))/12

        best_coarse_flat = torch.argmax(final_coarse_reward, dim=-1)      # (B,)
        coarse_traj = diffusion_output[
            torch.arange(batch_size, device=device), best_coarse_flat
        ].unsqueeze(1)

        # if skip_fine:
        traj_to_score = [coarse_traj]
        traj_to_score = torch.cat(traj_to_score, dim=1)
        # for official eval
        if multi_return:
            return {"trajectory": traj_to_score[:,-1], "trajs": diffusion_output, "scores": final_coarse_reward, "best_idx": best_coarse_flat}
        else:
            return {"trajectory": traj_to_score[:,-1]}

    # def forward_test_v1(self, agents_query, keyval, targets = None, bev_spatial_shape = None, anchor_trajectory = None, multi_return=False, bev_feature = None, current_velocity = None) -> Dict[str, torch.Tensor]:
    #     # return {"trajectory": anchor_trajectory}

    #     original_bs = agents_query.shape[0]

    #     num_traj_sampling = 1
    #     if EVAL:
    #         num_traj_sampling = 20
    #     agents_query = agents_query.repeat_interleave(num_traj_sampling, dim = 0)
    #     keyval = keyval.repeat_interleave(num_traj_sampling, dim = 0)
    #     current_velocity = current_velocity.repeat_interleave(num_traj_sampling, dim = 0)
    #     anchor_trajectory = anchor_trajectory.repeat_interleave(num_traj_sampling, dim = 0)

    #     node_num = HORIZON
    #     if anchor_trajectory.shape[1] < node_num:
    #         anchor_trajectory = self.extend_trajectory_with_ttc_method(anchor_trajectory)

    #     bs = agents_query.shape[0]
    #     device = agents_query.device
    #     self.diffusion_scheduler.set_timesteps(self.inference_num_timesteps, device)

        
    #     noise = torch.randn([bs, node_num, ACTION_DIM_OUT], device=device)
        
        
    #     init_step = self.inference_init_step
    #     roll_timesteps = self.diffusion_scheduler.timesteps[init_step:]
    #     # roll_timesteps = torch.tensor([50, 25, 0]).long()

    #     t_init = (1 - (roll_timesteps[0] / 1000))
    #     x_0 = self.norm_odo(anchor_trajectory)

    #     # noise = x_0
        
    #     x_t = t_init * x_0 + (1 - t_init) * noise
    #     # x_t = noise



    #     keys = self.reward_cond_encoder.reward_keys
    #     max_rewards = {key: torch.ones([bs]).to(device) for key in keys}

    #     cfg = False

    #     cfg = True
    #     cfg_scale = 5.0
    #     cfg_scale_para = 5.0
    #     cfg_scale_perp = 5.0
    #     add_gt = True
    #     add_vocab = False
    #     vocab_len = num_traj_sampling
    #     skip_fine = True
    #     # if current_velocity is not None:
    #     #     target_score = (torch.clip(torch.linalg.vector_norm(current_velocity, dim = 1), min = 1, max = 3) - 1) / 2 * -0.03 + 0.98
    #     #     max_rewards[self.pdm_score_key] = target_score
    #     # else:
        
    #     # max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device) * self.inference_pdm_score
    #     # max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device)
        
    #     score_min = 0.9
    #     score_max = 1.0
    #     scores = torch.linspace(score_min, score_max, steps = num_traj_sampling).to(device)
    #     max_rewards[self.pdm_score_key] = scores.repeat(original_bs)
    #     # max_rewards[self.pdm_score_key]
    #     # max_rewards[self.pdm_score_key][chunk_len * 5:chunk_len * 6] = 0.97
    #     # max_rewards[self.pdm_score_key][chunk_len * 6:chunk_len * 7] = 0.91
    #     # max_rewards[self.pdm_score_key][chunk_len * 7:chunk_len * 8] = 0.90
    #     # max_rewards[self.pdm_score_key][chunk_len * 8:chunk_len * 9] = 0.98

    #     drop_ep = True
    #     rescale_phi = 0.0
    #     if self.inference_ep_score is not None:
    #         drop_ep = False
    #         max_rewards[self.ego_progress_key] = torch.ones([bs]).to(device) * self.inference_ep_score
        
    #     if self.add_gt_score:
    #         # reward_to_drop = [self.ego_progress_key]
    #         # reward_to_drop = [self.pdm_score_key]
    #         # max_rewards[self.ego_progress_key] = torch.ones([bs]).to(device) * 0.9
    #         # reward_to_drop = ["gt_score", self.ego_progress_key, 'driving_direction_compliance',  'traffic_light_compliance', "lane_keeping"]
    #         max_rewards["gt_score"] = torch.ones([bs]).to(device) * 1.0
    #         drop_mask = self.get_partial_max_drop_mask(device, bs, drop_ep = drop_ep, drop_lane = True, drop_ttc = False)
    #     else:
    #         # reward_to_drop = [self.ego_progress_key]
    #         # drop_mask = self.get_partial_max_drop_mask(device, bs, reward_to_drop = reward_to_drop)
    #         # safety_score_drop = ['driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping']
    #         # self.get_partial_max_drop_mask(device, bs, reward_to_drop = safety_score_drop)
    #         drop_mask = self.get_partial_max_drop_mask(device, bs, drop_ep = drop_ep, drop_lane = True, drop_ttc = False)
        
    #     # drop_mask = torch.zeros((bs, self.num_rewards), dtype=torch.bool, device=device)
    #     # drop_mask[:,-1] = True
    #     # max_rewards[self.ego_progress_key][:original_bs * 20] = 0.95
    #     # max_rewards[self.ego_progress_key][:original_bs * 16] = 0.95
    #     # max_rewards[self.ego_progress_key][original_bs * 16:] = 0.8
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

    
    #     for i, k in enumerate(roll_timesteps[:], start = init_step):
            
    #         # traj_feature = traj_feature.view(bs,ego_fut_mode,-1)

    #         # 4. begin the stacked decoder
    #         ts = (1 - (k / 1000))
    #         if cfg:
    #             x_t = torch.cat([x_t, x_t], dim = 0)
            
    #         noisy_traj_points = self.denorm_odo(x_t)
    #         noisy_traj_points = torch.clamp(noisy_traj_points, min=self.lidar_min, max=self.lidar_max).unsqueeze(1)
    #         s_token, x_pred = self.diff_decoder(x_t, keyval, agents_query, ts, reward_cond_emb, bev_spatial_shape = bev_spatial_shape, noisy_traj_points = noisy_traj_points)
    #         # x_start = self.norm_odo(x_start)
    #         # Issue: https://github.com/hustvl/DiffusionDrive/issues/43
    #         # x_pred = ts * x_pred + (1 - ts) * x_0
    #         v_pred = (x_pred - x_t) / (1 - ts)
    #         # v_pred = (x_pred - x_t) / torch.clip(1 - ts, min = 0.05)

    #         # 假设 cfg_scale 是你的引导强度，rescale_phi 是重缩放系数（建议取 0.7

    #         if cfg:
    #             # 1. 拆分无条件和有条件预测
    #             # 这里的 v_pred_pos (原代码中的 v_pred) 是模型在有条件下的输出
    #             v_pred_neg, v_pred_pos = v_pred.chunk(2, dim=0)
                
    #             # v_cfg_para, v_cfg_perp = vector_projection(v_pred_neg.flatten(-2), (v_pred_pos - v_pred_neg).flatten(-2))
    #             # v_cfg_para = v_cfg_para.view(*v_pred_pos.shape)
    #             # v_cfg_perp = v_cfg_perp.view(*v_pred_pos.shape)
    #             # if True in ((v_cfg_perp + v_cfg_para - (v_pred_pos - v_pred_neg)).abs() > 1e-5):
    #                 # print(((v_cfg_perp + v_cfg_para - (v_pred_pos - v_pred_neg)).abs() > 1e-5).sum())
    #             # v_cfg = v_pred_neg + cfg_scale_perp * v_cfg_perp + cfg_scale_para * v_cfg_para

    #             # 2. 标准 CFG 计算
    #             # v_cfg = v_pred_neg + ((cfg_scale - 1) * (1 - ts) + 1) * (v_pred_pos - v_pred_neg)
    #             v_cfg = v_pred_neg + cfg_scale * (v_pred_pos - v_pred_neg)
                

    #             # 3. Guidance Rescale 逻辑
    #             # 计算有条件预测的标准差
    #             std_pos = v_pred_pos.std(dim=(1, 2), keepdim=True)
    #             # 计算 CFG 后的标准差
    #             std_cfg = v_cfg.std(dim=(1, 2), keepdim=True)
                
    #             # 计算重缩放后的向量
    #             v_rescaled = v_cfg * (std_pos / (std_cfg + 1e-6))
                
    #             # 4. 混合原始 CFG 结果和重缩放后的结果 (防止过度修正)
    #             v_pred = rescale_phi * v_rescaled + (1 - rescale_phi) * v_cfg
                
    #             # 更新 x_t 维度以匹配 v_pred
    #             x_t = x_t.chunk(2, dim=0)[0]
    #         else:
    #             # 如果不开启 CFG，保持原样
    #             v_pred = v_pred

    #         # 后续的 ODE 步进逻辑保持不变
    #         sample = x_t
    #         timesteps = 1 - self.diffusion_scheduler.sigmas
    #         timestep = timesteps[i]
    #         timestep_next = timesteps[i + 1]
    #         prev_sample = sample + (timestep_next - timestep) * v_pred
    #         x_t = prev_sample
    #         pred_original_sample = x_pred
    #     if cfg:
    #         pred_original_sample = pred_original_sample[-bs:]
    #         keyval = keyval[-bs:]
    #         agents_query = agents_query[-bs:]
    #     x_t = pred_original_sample




    #     diffusion_output = self.denorm_odo(x_t).view(-1, num_traj_sampling, node_num, ACTION_DIM_ORI)
    #     # diffusion_output = self.bezier_xyyaw(diffusion_output[...,:2])
    #     if add_gt:
    #         anchor_trajectory = anchor_trajectory.view(-1, num_traj_sampling, node_num, ACTION_DIM_ORI)[:,:1,...]
    #         diffusion_output = torch.cat([diffusion_output, anchor_trajectory], dim = 1)
    #     if add_vocab:
    #         vocab = self.traj_list[torch.randperm(len(self.traj_list))[:vocab_len]]
    #         vocab = vocab.unsqueeze(0).expand(diffusion_output.shape[0], -1, *diffusion_output.shape[2:])
    #         diffusion_output = torch.cat([diffusion_output, vocab], dim = 1)
    #     # diffusion_output = diffusion_output[...,:2]
    #     # diffusion_output = self.norm_odo_dd(diffusion_output)
    #     # self.add_mul_noise(diffusion_output,n_aug=2,std_min=0.1,std_max=0.2)
    #     # diffusion_output = self.denorm_odo_dd(diffusion_output)
    #     # diffusion_output = self.get_yaw(diffusion_output[...,:2])

    #     batch_size = diffusion_output.shape[0]
    #     group_size = diffusion_output.shape[1]
    #     noisy_traj_points_xy, traj_feature, time_embed = self._get_scorer_inputs(diffusion_output, batch_size, diffusion_output.shape[1])
    #     ego_agents_query = agents_query[::num_traj_sampling]
    #     ego_query, agents_query = ego_agents_query[:,:1], ego_agents_query[:,1:]

    #     # coarse scorer
    #     traj_feature_list = self.scorer_decoder(traj_feature, noisy_traj_points_xy, bev_feature, bev_spatial_shape, agents_query, ego_query)        
    #     traj_feature = traj_feature_list[-1]
    #     NC_score = self.NC_head(traj_feature).squeeze(-1)             # (B,G)
    #     EP_score = self.EP_head(traj_feature).squeeze(-1)             # (B,G)
    #     DAC_score = self.DAC_head(traj_feature).squeeze(-1)             # (B,G)
    #     TTC_score = self.TTC_head(traj_feature).squeeze(-1)             # (B,G)
    #     C_score = self.C_head(traj_feature).squeeze(-1)             # (B,G)
    #     final_coarse_reward = self.sigmoid(NC_score)*self.sigmoid(DAC_score)*(5*self.sigmoid(TTC_score)+2*self.sigmoid(EP_score)+2*self.sigmoid(C_score))/12

    #     best_coarse_flat = torch.argmax(final_coarse_reward, dim=-1)      # (B,)
    #     coarse_traj = diffusion_output[
    #         torch.arange(batch_size, device=device), best_coarse_flat
    #     ].unsqueeze(1)

    #     if skip_fine:
    #         traj_to_score = [coarse_traj]
    #         traj_to_score = torch.cat(traj_to_score, dim=1)
    #         # for official eval
    #         if multi_return:
    #             return {"trajectory": traj_to_score}
    #         else:
    #             return {"trajectory": traj_to_score[:,-1]}


    #     traj_to_score = []

    #     topk = min(33, group_size)
    #     traj_feature,noisy_traj_points_xy,sub_rewards_topk,topk_idx,topk_val = self._select_topk(
    #                                                                                 final_coarse_reward=final_coarse_reward,
    #                                                                                 topk=topk,
    #                                                                                 traj_feature=traj_feature,
    #                                                                                 noisy_traj_points_xy=noisy_traj_points_xy,
    #                                                                                 sub_rewards_group=None)

    #     fine_traj_feature_list = self.fine_scorer_decoder(traj_feature, noisy_traj_points_xy, bev_feature, bev_spatial_shape, agents_query, ego_query)
    #     if self.fine_score_only_last_feature:
    #         fine_traj_feature_list = fine_traj_feature_list[-1:]
    #     loss_fine, final_fine_reward, fine_reward, fine_sub_loss_dict, fine_reward_dict, fine_best_idx_list = self._score_fine_multi(
    #             fine_traj_feature_list, sub_rewards_topk,only_reward=True,
    #     )
    #     # for best_idx_local in fine_best_idx_list:
    #     #     global_best_idx = topk_idx[torch.arange(batch_size, device=device), best_idx_local]
    #     #     fine_traj = diffusion_output[
    #     #         torch.arange(batch_size, device=device), global_best_idx
    #     #     ].unsqueeze(1)  # (B, 1, 8, 3)
    #     #     traj_to_score.append(fine_traj)
            
    #     # traj_to_score = torch.cat(traj_to_score, dim=1)
    #     _, sorted_local_indices = torch.sort(final_fine_reward, dim=1, descending=False)

    #     # 2. 构造 Batch 维度索引，方便进行高级索引
    #     batch_indices = torch.arange(batch_size, device=device).unsqueeze(1) # (B, 1)

    #     # 3. 将局部排序索引映射回 diffusion_output 的全局索引
    #     # topk_idx 的维度是 (B, topk)
    #     global_sorted_idx = topk_idx[batch_indices, sorted_local_indices] # (B, topk)

    #     # 4. 从 diffusion_output 中提取排序后的轨迹
    #     # 假设 diffusion_output 维度是 (B, N, T, C)，N 为原始样本数
    #     # 得到的结果维度是 (B, topk, T, C)
    #     sorted_trajs = diffusion_output[batch_indices, global_sorted_idx]

    #     # 如果你需要将其拼接到 traj_to_score 列表中
    #     traj_to_score.append(sorted_trajs)

    #     # --- 修改后的逻辑结束 ---

    #     traj_to_score = torch.cat(traj_to_score, dim=1)
    #     traj_to_score = traj_to_score[...,:RETURN_HORIZON, :]
    #     # for official eval
    #     if multi_return:
    #         return {"trajectory": traj_to_score}
    #     else:
    #         return {"trajectory": traj_to_score[:,-1]}

    def forward_test_v2(self, agents_query, keyval, targets = None, bev_spatial_shape = None, anchor_trajectory = None, multi_return=False, bev_feature = None, current_velocity = None) -> Dict[str, torch.Tensor]:
        # return {"trajectory": anchor_trajectory}
        if not EVAL:
            return {"trajectory": anchor_trajectory}
        original_bs = agents_query.shape[0]

        num_traj_sampling = 20
        agents_query = agents_query.repeat_interleave(num_traj_sampling, dim = 0)
        keyval = keyval.repeat_interleave(num_traj_sampling, dim = 0)
        anchor_trajectory = anchor_trajectory.repeat_interleave(num_traj_sampling, dim = 0)

        bs = agents_query.shape[0]
        device = agents_query.device
        self.diffusion_scheduler.set_timesteps(self.inference_num_timesteps, device)

        node_num = HORIZON
        noise = torch.randn([bs, node_num, ACTION_DIM_OUT], device=device) * 0.1
        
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
        add_gt = True
        grad_cfg = False
        cfg_scale_1 = 5.0
        cfg_scale_1_min = 9.0
        cfg_scale_2 = 1.0
        cfg_scale_2_min = 5.0
        cfg_scale_int = 0.5    # cfg_scale_ttc = 5.0 / 9.0
        # cfg_scale_ttc_min = 5.0
        rescale_phi = 0.0

        max_rewards = {key: torch.ones([bs]).to(device) for key in keys}
        # chunk_len = original_bs * num_traj_sampling // 5
        # max_rewards[self.pdm_score_key][:chunk_len] = 0.95
        # max_rewards[self.pdm_score_key][chunk_len:chunk_len * 2] = 0.94
        # max_rewards[self.pdm_score_key][chunk_len * 2:chunk_len * 3] = 0.93
        # max_rewards[self.pdm_score_key][chunk_len * 3:chunk_len * 4] = 0.92
        # max_rewards[self.pdm_score_key][chunk_len * 4:chunk_len * 5] = 0.96
        # max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device) * self.inference_pdm_score
        # max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device)
        # max_rewards[self.pdm_score_key][:original_bs * 12] = 0.95
        # max_rewards[self.pdm_score_key][original_bs * 16:] = 0.9
        # max_rewards[self.pdm_score_key][original_bs * 22:] = 1.0

        # safety_drop = ['driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping', self.pdm_score_key]
        # safety_ep_drop = ['driving_direction_compliance',  'traffic_light_compliance', 'lane_keeping', self.pdm_score_key]
        # drop_mask_cfg1 = self.get_partial_max_drop_mask(device, bs, reward_to_drop = safety_drop)
        # drop_mask_cfg2 = self.get_partial_max_drop_mask(device, bs, reward_to_drop = safety_ep_drop)

        # safety_drop = ['history_comfort', 'drivable_area_compliance', 'driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping', self.pdm_score_key]
        # safety_drop = ['driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping', self.pdm_score_key]
        # safety_drop = ['time_to_collision_within_bound', 'driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping', self.pdm_score_key]
        safety_drop = ["safety_scores_sigma2", 'driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping']
        drop_mask_cfg1 = self.get_partial_max_drop_mask(device, bs, reward_to_drop = safety_drop)
        # max_rewards_1 = {key: torch.ones([bs]).to(device) for key in keys}
        # max_rewards_1['time_to_collision_within_bound'][:] = 0
        # max_rewards_1[self.pdm_score_key][:] = 9. / 14.
        # max_rewards_1[self.pdm_score_key][:] = 0.9
        max_rewards_1 = max_rewards
        reward_cond_emb_pos = self.reward_cond_encoder(max_rewards_1, drop_mask_cfg1, eval=True)
        safety_score_drop = ['driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping']
        # max_rewards_2 = {key: torch.ones([bs]).to(device) for key in keys}
        # max_rewards_2[self.pdm_score_key][:] = 0.95
        # max_rewards_2[self.ego_progress_key][:] = 0.85
        max_rewards_2 = max_rewards
        drop_mask_cfg2 = self.get_partial_max_drop_mask(device, bs, reward_to_drop = safety_score_drop)
        reward_cond_emb_ttc = self.reward_cond_encoder(max_rewards_2, drop_mask_cfg2, eval=True)
        # score_keep = [self.pdm_score_key]
        # safety_score_drop = ['driving_direction_compliance',  'traffic_light_compliance', 'lane_keeping', self.ego_progress_key]
        # drop_mask_cfg1 = self.get_partial_keep_drop_mask(device, bs, reward_to_keep = score_keep)
        # drop_mask_cfg2 = self.get_partial_max_drop_mask(device, bs, reward_to_drop = safety_score_drop)        

        # ep_keep = [self.ego_progress_key]
        # safety_ep_drop = ['driving_direction_compliance',  'traffic_light_compliance', 'lane_keeping', self.pdm_score_key]
        # drop_mask_cfg1 = self.get_partial_keep_drop_mask(device, bs, reward_to_keep = ep_keep)
        # drop_mask_cfg2 = self.get_partial_max_drop_mask(device, bs, reward_to_drop = safety_ep_drop)

        # max_rewards[self.ego_progress_key] = torch.ones([bs]).to(device) * 0.9
        # max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device) * 1.0
        # max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device) * 1.0


        # neg_drop = ['history_comfort', 'drivable_area_compliance', 'driving_direction_compliance',  'traffic_light_compliance', self.ego_progress_key, 'lane_keeping', self.pdm_score_key]
        # drop_mask_neg = self.get_partial_max_drop_mask(device, bs, reward_to_drop = neg_drop)
        # min_rewards = {key: torch.zeros([bs]).to(device) for key in keys}
        # reward_cond_emb_neg = self.reward_cond_encoder(min_rewards, drop_mask_neg, eval=True)
        neg_rewards = {key: torch.zeros([bs]).to(device) for key in keys}
        # neg_drop = ['time_to_collision_within_bound', self.ego_progress_key,'history_comfort', 'drivable_area_compliance', 'driving_direction_compliance',  'traffic_light_compliance', 'lane_keeping', self.pdm_score_key]
        # neg_rewards[self.ego_progress_key] = torch.ones([bs]).to(device) * 0.9
        # drop_mask_neg = self.get_partial_max_drop_mask(device, bs, reward_to_drop = neg_drop)
        drop_mask_neg = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
        # drop_mask_neg[:,-1] = False
        reward_cond_emb_neg = self.reward_cond_encoder(neg_rewards, drop_mask_neg, eval=True)

        
        

        if cfg:
            keyval = torch.cat([keyval] * 3, dim = 0)
            agents_query = torch.cat([agents_query] * 3, dim = 0)
            reward_cond_emb = torch.cat([reward_cond_emb_neg, reward_cond_emb_pos, reward_cond_emb_ttc], dim = 0)

    
        for i, k in enumerate(roll_timesteps[:], start = init_step):
            
            # traj_feature = traj_feature.view(bs,ego_fut_mode,-1)

            # 4. begin the stacked decoder
            ts = (1 - (k / 1000))
            if cfg:
                x_t = torch.cat([x_t] * 3, dim = 0)
            
            # k = 1. / 10.
            # # k = 0.
            # max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device) * (ts * k + (1-k))
            # reward_cond_emb_ttc = self.reward_cond_encoder(max_rewards, drop_mask_cfg2, eval=True)
            # reward_cond_emb = torch.cat([reward_cond_emb_neg, reward_cond_emb_pos, reward_cond_emb_ttc], dim = 0)

            noisy_traj_points = self.denorm_odo(x_t)
            noisy_traj_points = torch.clamp(noisy_traj_points, min=self.lidar_min, max=self.lidar_max).unsqueeze(1)
            s_token, x_pred = self.diff_decoder(x_t, keyval, agents_query, ts, reward_cond_emb, bev_spatial_shape = bev_spatial_shape, noisy_traj_points = noisy_traj_points)
            # x_start = self.norm_odo(x_start)
            # Issue: https://github.com/hustvl/DiffusionDrive/issues/43
            # x_pred = ts * x_pred + (1 - ts) * x_0

            # v_pred = (x_pred - x_t) / torch.clip(1 - ts, min = 0.05)
            v_pred = (x_pred - x_t) / (1 - ts)

            if cfg:
                if grad_cfg:
                    # if not hasattr(self, "grad_cfg"):
                    #     print("grad_cfg", grad_cfg)
                    #     self.grad_cfg = grad_cfg
                    cfg_scale_1_cur = (ts) * (cfg_scale_1 - cfg_scale_1_min) + cfg_scale_1_min
                    cfg_scale_2_cur = (ts) * (cfg_scale_2 - cfg_scale_2_min) + cfg_scale_2_min
                else:
                    cfg_scale_1_cur = cfg_scale_1
                    cfg_scale_2_cur = cfg_scale_2
                v_pred_neg, v_pred, v_pred_ttc = v_pred.chunk(3, dim = 0)

                # v_pred = (x_0 - x_t[:len(x_0)])
                # v1
                v_pred = v_pred_neg + cfg_scale_1_cur * (v_pred - v_pred_neg) + cfg_scale_2_cur * (v_pred_ttc - v_pred)
                # v2
                # v_pred = v_pred_neg + cfg_scale_1 * (v_pred - v_pred_neg)
                # v_pred2 = v_pred_neg + cfg_scale_2 * (v_pred_ttc - v_pred_neg)
                # v_pred = v_pred + cfg_scale_int * (v_pred2 - v_pred)
                # v3
                # v_pred = v_pred_ttc + cfg_scale_1 * (v_pred_ttc - v_pred_neg) + cfg_scale_2 * (v_pred_ttc - v_pred)
                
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




        diffusion_output = self.denorm_odo(x_t).view(-1, num_traj_sampling, node_num, ACTION_DIM_ORI)
        if add_gt:
            anchor_trajectory = anchor_trajectory.view(-1, num_traj_sampling, node_num, ACTION_DIM_ORI)[:,:1,...]
            diffusion_output = torch.cat([diffusion_output, anchor_trajectory], dim = 1)
        batch_size = diffusion_output.shape[0]
        group_size = diffusion_output.shape[1]
        noisy_traj_points_xy, traj_feature, time_embed = self._get_scorer_inputs(diffusion_output, batch_size, diffusion_output.shape[1])
        ego_agents_query = agents_query[::num_traj_sampling]
        ego_query, agents_query = ego_agents_query[:,:1], ego_agents_query[:,1:]

        # coarse scorer
        traj_feature_list = self.scorer_decoder(traj_feature, noisy_traj_points_xy, bev_feature, bev_spatial_shape, agents_query, ego_query)        
        traj_feature = traj_feature_list[-1]
        NC_score = self.NC_head(traj_feature).squeeze(-1)             # (B,G)
        EP_score = self.EP_head(traj_feature).squeeze(-1)             # (B,G)
        DAC_score = self.DAC_head(traj_feature).squeeze(-1)             # (B,G)
        TTC_score = self.TTC_head(traj_feature).squeeze(-1)             # (B,G)
        C_score = self.C_head(traj_feature).squeeze(-1)             # (B,G)
        final_coarse_reward = self.sigmoid(NC_score)*self.sigmoid(DAC_score)*(5*self.sigmoid(TTC_score)+2*self.sigmoid(EP_score)+2*self.sigmoid(C_score))/12

        best_coarse_flat = torch.argmax(final_coarse_reward, dim=-1)      # (B,)
        coarse_traj = diffusion_output[
            torch.arange(batch_size, device=device), best_coarse_flat
        ].unsqueeze(1)

        traj_to_score = [coarse_traj]
        traj_to_score = torch.cat(traj_to_score, dim=1)
        # for official eval
        if multi_return:
            return {"trajectory": traj_to_score}
        else:
            return {"trajectory": traj_to_score[:,-1]}



        traj_to_score = []

        topk = min(10, group_size)
        traj_feature,noisy_traj_points_xy,sub_rewards_topk,topk_idx,topk_val = self._select_topk(
                                                                                    final_coarse_reward=final_coarse_reward,
                                                                                    topk=topk,
                                                                                    traj_feature=traj_feature,
                                                                                    noisy_traj_points_xy=noisy_traj_points_xy,
                                                                                    sub_rewards_group=None)

        fine_traj_feature_list = self.fine_scorer_decoder(traj_feature, noisy_traj_points_xy, bev_feature, bev_spatial_shape, agents_query, ego_query)
        loss_fine, final_fine_reward, fine_reward, fine_sub_loss_dict, fine_reward_dict, fine_best_idx_list = self._score_fine_multi(
                fine_traj_feature_list, sub_rewards_topk,only_reward=True,
        )
        # for best_idx_local in fine_best_idx_list:
        #     global_best_idx = topk_idx[torch.arange(batch_size, device=device), best_idx_local]
        #     fine_traj = diffusion_output[
        #         torch.arange(batch_size, device=device), global_best_idx
        #     ].unsqueeze(1)  # (B, 1, 8, 3)
        #     traj_to_score.append(fine_traj)
            
        # traj_to_score = torch.cat(traj_to_score, dim=1)
        _, sorted_local_indices = torch.sort(final_fine_reward, dim=1, descending=False)

        # 2. 构造 Batch 维度索引，方便进行高级索引
        batch_indices = torch.arange(batch_size, device=device).unsqueeze(1) # (B, 1)

        # 3. 将局部排序索引映射回 diffusion_output 的全局索引
        # topk_idx 的维度是 (B, topk)
        global_sorted_idx = topk_idx[batch_indices, sorted_local_indices] # (B, topk)

        # 4. 从 diffusion_output 中提取排序后的轨迹
        # 假设 diffusion_output 维度是 (B, N, T, C)，N 为原始样本数
        # 得到的结果维度是 (B, topk, T, C)
        sorted_trajs = diffusion_output[batch_indices, global_sorted_idx]

        # 如果你需要将其拼接到 traj_to_score 列表中
        traj_to_score.append(sorted_trajs)

        # --- 修改后的逻辑结束 ---

        traj_to_score = torch.cat(traj_to_score, dim=1)
        # for official eval
        if multi_return:
            return {"trajectory": traj_to_score}
        else:
            return {"trajectory": traj_to_score[:,-1]}

    # def forward_test(self, agents_query, keyval, targets = None, bev_spatial_shape = None, anchor_trajectory = None, multi_return=False, bev_feature = None) -> Dict[str, torch.Tensor]:
    #     # return {"trajectory": anchor_trajectory}

    #     original_bs = agents_query.shape[0]

    #     num_traj_sampling = 32
    #     agents_query = agents_query.repeat_interleave(num_traj_sampling, dim = 0)
    #     keyval = keyval.repeat_interleave(num_traj_sampling, dim = 0)
    #     anchor_trajectory = anchor_trajectory.repeat_interleave(num_traj_sampling, dim = 0)

    #     bs = agents_query.shape[0]
    #     device = agents_query.device
    #     self.diffusion_scheduler.set_timesteps(self.inference_num_timesteps, device)

    #     node_num = HORIZON
    #     noise = torch.randn([bs, node_num, ACTION_DIM_OUT], device=device)
        
    #     init_step = self.inference_init_step
    #     roll_timesteps = self.diffusion_scheduler.timesteps[init_step:]
    #     # roll_timesteps = torch.tensor([50, 25, 0]).long()

    #     t_init = (1 - (roll_timesteps[0] / 1000))
    #     x_0 = self.norm_odo(anchor_trajectory)
        
    #     x_t = t_init * x_0 + (1 - t_init) * noise
    #     # x_t = noise

    #     keys = self.reward_cond_encoder.reward_keys
    #     max_rewards = {key: torch.ones([bs]).to(device) for key in keys}
    #     cfg = True
    #     cfg_scale = 5.0
    #     cfg_scale_ttc = 5.0
    #     # max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device) * self.inference_pdm_score
    #     # max_rewards[self.pdm_score_key] = torch.ones([bs]).to(device)
    #     # max_rewards[self.pdm_score_key][:original_bs * 12] = 0.95
    #     # max_rewards[self.pdm_score_key][original_bs * 16:] = 0.9
    #     # max_rewards[self.pdm_score_key][original_bs * 22:] = 1.0

    #     drop_mask = self.get_partial_max_drop_mask(device, bs, drop_ep = False, drop_ttc = True)
    #     drop_mask_ttc = self.get_partial_max_drop_mask(device, bs, drop_ep = False, drop_ttc = False)
    #     # max_rewards[self.ego_progress_key] = torch.ones([bs]).to(device) * 0.8
    #     drop_mask[:,-1] = True
    #     drop_mask_ttc[:, -1] = True
    #     max_rewards[self.ego_progress_key][:original_bs * 16] = 0.9
    #     max_rewards[self.ego_progress_key][original_bs * 16:] = 0.8
    #     drop_mask_neg = torch.ones((bs, self.num_rewards), dtype=torch.bool, device=device)
    #     reward_cond_emb_neg = self.reward_cond_encoder(max_rewards, drop_mask_neg, eval=True)

    #     reward_cond_emb = self.reward_cond_encoder(max_rewards, drop_mask, eval=True)
    #     reward_cond_emb_ttc = self.reward_cond_encoder(max_rewards, drop_mask_ttc, eval=True)

    #     if cfg:
    #         keyval = torch.cat([keyval] * 3, dim = 0)
    #         agents_query = torch.cat([agents_query] * 3, dim = 0)
    #         reward_cond_emb = torch.cat([reward_cond_emb_neg, reward_cond_emb, reward_cond_emb_ttc], dim = 0)

    
    #     for i, k in enumerate(roll_timesteps[:], start = init_step):
            
    #         # traj_feature = traj_feature.view(bs,ego_fut_mode,-1)

    #         # 4. begin the stacked decoder
    #         ts = (1 - (k / 1000))
    #         if cfg:
    #             x_t = torch.cat([x_t] * 3, dim = 0)
            
    #         noisy_traj_points = self.denorm_odo(x_t)
    #         noisy_traj_points = torch.clamp(noisy_traj_points, min=self.lidar_min, max=self.lidar_max).unsqueeze(1)
    #         s_token, x_pred = self.diff_decoder(x_t, keyval, agents_query, ts, reward_cond_emb, bev_spatial_shape = bev_spatial_shape, noisy_traj_points = noisy_traj_points)
    #         # x_start = self.norm_odo(x_start)
    #         # Issue: https://github.com/hustvl/DiffusionDrive/issues/43
    #         # x_pred = ts * x_pred + (1 - ts) * x_0

    #         # v_pred = (x_pred - x_t) / torch.clip(1 - ts, min = 0.05)
    #         v_pred = (x_pred - x_t) / (1 - ts)

    #         if cfg:
    #             v_pred_neg, v_pred, v_pred_ttc = v_pred.chunk(3, dim = 0)
    #             v_pred = v_pred_neg + cfg_scale * (v_pred - v_pred_neg) + cfg_scale_ttc * (v_pred_ttc - v_pred)
    #             x_t = x_t.chunk(3, dim = 0)[0]

    #         sample = x_t
            
    #         timesteps = 1 - self.diffusion_scheduler.sigmas
    #         timestep = timesteps[i]
    #         timestep_next = timesteps[i + 1]
    #         prev_sample = sample + (timestep_next - timestep) * v_pred
    #         x_t = prev_sample
    #         pred_original_sample = x_pred
        
    #     if cfg:
    #         pred_original_sample = pred_original_sample[-bs:]
    #         keyval = keyval[-bs:]
    #         agents_query = agents_query[-bs:]
    #     x_t = pred_original_sample




    #     diffusion_output = self.denorm_odo(x_t).view(-1, num_traj_sampling, node_num, ACTION_DIM_ORI)
    #     anchor_trajectory = anchor_trajectory.view(-1, num_traj_sampling, node_num, ACTION_DIM_ORI)[:,:1,...]
    #     diffusion_output = torch.cat([diffusion_output, anchor_trajectory], dim = 1)
    #     batch_size = diffusion_output.shape[0]
    #     group_size = diffusion_output.shape[1]
    #     noisy_traj_points_xy, traj_feature, time_embed = self._get_scorer_inputs(diffusion_output, batch_size, diffusion_output.shape[1])
    #     ego_agents_query = agents_query[::group_size]
    #     ego_query, agents_query = ego_agents_query[:,:1], ego_agents_query[:,1:]

    #     # coarse scorer
    #     traj_feature_list = self.scorer_decoder(traj_feature, noisy_traj_points_xy, bev_feature, bev_spatial_shape, agents_query, ego_query)        
    #     traj_feature = traj_feature_list[-1]
    #     NC_score = self.NC_head(traj_feature).squeeze(-1)             # (B,G)
    #     EP_score = self.EP_head(traj_feature).squeeze(-1)             # (B,G)
    #     DAC_score = self.DAC_head(traj_feature).squeeze(-1)             # (B,G)
    #     TTC_score = self.TTC_head(traj_feature).squeeze(-1)             # (B,G)
    #     C_score = self.C_head(traj_feature).squeeze(-1)             # (B,G)
    #     final_coarse_reward = self.sigmoid(NC_score)*self.sigmoid(DAC_score)*(5*self.sigmoid(TTC_score)+5*self.sigmoid(EP_score)+2*self.sigmoid(C_score))/12

    #     best_coarse_flat = torch.argmax(final_coarse_reward, dim=-1)      # (B,)
    #     coarse_traj = diffusion_output[
    #         torch.arange(batch_size, device=device), best_coarse_flat
    #     ].unsqueeze(1) 
    #     # traj_to_score = [coarse_traj]
    #     traj_to_score = []

    #     topk = min(32, group_size)
    #     traj_feature,noisy_traj_points_xy,sub_rewards_topk,topk_idx,topk_val = self._select_topk(
    #                                                                                 final_coarse_reward=final_coarse_reward,
    #                                                                                 topk=topk,
    #                                                                                 traj_feature=traj_feature,
    #                                                                                 noisy_traj_points_xy=noisy_traj_points_xy,
    #                                                                                 sub_rewards_group=None)

    #     fine_traj_feature_list = self.fine_scorer_decoder(traj_feature, noisy_traj_points_xy, bev_feature, bev_spatial_shape, agents_query, ego_query)
    #     loss_fine, final_fine_reward, fine_reward, fine_sub_loss_dict, fine_reward_dict, fine_best_idx_list = self._score_fine_multi(
    #             fine_traj_feature_list, sub_rewards_topk,only_reward=True,
    #     )
    #     # for best_idx_local in fine_best_idx_list:
    #     #     global_best_idx = topk_idx[torch.arange(batch_size, device=device), best_idx_local]
    #     #     fine_traj = diffusion_output[
    #     #         torch.arange(batch_size, device=device), global_best_idx
    #     #     ].unsqueeze(1)  # (B, 1, 8, 3)
    #     #     traj_to_score.append(fine_traj)
            
    #     # traj_to_score = torch.cat(traj_to_score, dim=1)
    #     _, sorted_local_indices = torch.sort(final_fine_reward, dim=1, descending=False)

    #     # 2. 构造 Batch 维度索引，方便进行高级索引
    #     batch_indices = torch.arange(batch_size, device=device).unsqueeze(1) # (B, 1)

    #     # 3. 将局部排序索引映射回 diffusion_output 的全局索引
    #     # topk_idx 的维度是 (B, topk)
    #     global_sorted_idx = topk_idx[batch_indices, sorted_local_indices] # (B, topk)

    #     # 4. 从 diffusion_output 中提取排序后的轨迹
    #     # 假设 diffusion_output 维度是 (B, N, T, C)，N 为原始样本数
    #     # 得到的结果维度是 (B, topk, T, C)
    #     sorted_trajs = diffusion_output[batch_indices, global_sorted_idx]

    #     # 如果你需要将其拼接到 traj_to_score 列表中
    #     traj_to_score.append(sorted_trajs)

    #     # --- 修改后的逻辑结束 ---

    #     traj_to_score = torch.cat(traj_to_score, dim=1)
    #     # for official eval
    #     if multi_return:
    #         return {"trajectory": traj_to_score}
    #     else:
    #         return {"trajectory": traj_to_score[:,-1]}


    #     reward_group, metric_cache, sub_rewards_group, _ = self.get_pdm_score_para(traj_to_score, metric_cache)
    #     reward_dict = {}
    #     reward_dict['coarse_reward'] = reward_group[:, 0].mean()
    #     for i in range(len(fine_best_idx_list)):
    #         reward_dict[f'fine_reward_{i}'] = reward_group[:, i+1].mean()


    #     bs = traj_to_score.shape[0]
    #     num_traj_types = traj_to_score.shape[1]

    #     keys = sub_rewards_group[0].keys()
        
    #     aggregated_sub_rewards = {
    #         k: np.vstack([d[k] for d in sub_rewards_group])  # 形状 (B * 4, 1)
    #         for k in keys
    #     }
        
    #     for k, v in aggregated_sub_rewards.items():
    #         v_tensor = torch.from_numpy(v).squeeze(-1).to(device)
    #         try:
    #             v_reshaped = v_tensor.reshape(bs, num_traj_types)
    #         except RuntimeError as e:
    #             print(f"Error reshaping sub_reward '{k}'. Expected {bs * num_traj_types} elements, but got {v_tensor.numel()}.")
    #             reward_dict[k] = v_tensor.mean()
    #             continue
    #         reward_dict[f'coarse_{k}'] = v_reshaped[:, 0].mean()
    #         for i in range(3):
    #             reward_dict[f'fine_{i}_{k}'] = v_reshaped[:, i+1].mean()
        
    #     return {'reward_dict': reward_dict}



class ScorerTransformerDecoderLayer(nn.Module):
    def __init__(self, 
                 num_poses,
                 d_model,
                 d_ffn,
                 config,
                 add_scorer_sa = True,
                 add_self_dropout = True
                 ):
        super().__init__()
        if add_self_dropout:
            self.dropout = nn.Dropout(0.2)
            self.dropout1 = nn.Dropout(0.2)
            self.dropout2 = nn.Dropout(0.2)
        else:
            self.dropout = nn.Identity()
            self.dropout1 = nn.Identity()
            self.dropout2 = nn.Identity()

        tf_d_model: int = 512
        tf_d_ffn: int = 2048
        tf_num_layers: int = 6
        tf_num_head: int = 16
        tf_dropout: float = 0.1

        self.cross_bev_attention = GridSampleCrossBEVAttentionScorer(
            tf_d_model,
            tf_num_head,
            num_points=num_poses,
            config=config,
            in_bev_dims=256,
        )
        self.agent_input = nn.Linear(256, tf_d_model)
        self.ego_input = nn.Linear(256, tf_d_model)
        self.cross_agent_attention = nn.MultiheadAttention(
            tf_d_model,
            tf_num_head,
            dropout=tf_dropout,
            batch_first=True,
        )
        self.cross_ego_attention = nn.MultiheadAttention(
            tf_d_model,
            tf_num_head,
            dropout=tf_dropout,
            batch_first=True,
        )
        self.add_scorer_sa = add_scorer_sa
        if add_scorer_sa:
            self.self_attn = nn.MultiheadAttention(
                tf_d_model, tf_num_head,
                dropout=tf_dropout,
                batch_first=True,
            )
            self.norm2 = nn.LayerNorm(tf_d_model)
        self.ffn = nn.Sequential(
            nn.Linear(tf_d_model, tf_d_ffn),
            nn.ReLU(),
            nn.Linear(tf_d_ffn, tf_d_model),
        )
        self.norm1 = nn.LayerNorm(tf_d_model)

        self.norm3 = nn.LayerNorm(tf_d_model)
        self.norm4 = nn.LayerNorm(tf_d_model)
        # self.time_modulation = ModulationLayer(config.tf_d_model,256)

    def forward(self, 
                traj_feature, 
                noisy_traj_points, 
                bev_feature, 
                bev_spatial_shape, 
                agents_query, 
                ego_query):
        traj_feature = self.cross_bev_attention(traj_feature,noisy_traj_points,bev_feature,bev_spatial_shape)
        agents_query = self.agent_input(agents_query)
        traj_feature = traj_feature + self.dropout(self.cross_agent_attention(traj_feature, agents_query,agents_query)[0])
        traj_feature = self.norm1(traj_feature)
        
        if self.add_scorer_sa:
            traj_feature = traj_feature + self.dropout1(self.self_attn(traj_feature, traj_feature, traj_feature)[0])
            traj_feature = self.norm2(traj_feature)

        # 4.5 cross attention with  ego query
        ego_query = self.ego_input(ego_query)
        traj_feature = traj_feature + self.dropout2(self.cross_ego_attention(traj_feature, ego_query,ego_query)[0])
        traj_feature = self.norm3(traj_feature)

        # 4.6 feedforward network
        traj_feature = self.norm4(self.ffn(traj_feature))

        return traj_feature

class ScorerTransformerDecoder(nn.Module):
    def __init__(
        self, 
        decoder_layer, 
        num_layers,
        norm=None,
    ):
        super().__init__()
        torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
    
    def forward(self, 
                traj_feature, 
                noisy_traj_points, 
                bev_feature, 
                bev_spatial_shape, 
                agents_query, 
                ego_query):
        traj_feature_list = []
        traj_points = noisy_traj_points
        for mod in self.layers:
            traj_feature = mod(traj_feature, traj_points, bev_feature, bev_spatial_shape, agents_query, ego_query)
            traj_feature_list.append(traj_feature)
        return traj_feature_list