import pickle
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import copy
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
from navsim.agents.diffusiondrive.transfuser_backbone import TransfuserBackbone
from navsim.agents.diffusiondrive.transfuser_features import BoundingBox2DIndex
from navsim.common.enums import StateSE2Index
from diffusers.schedulers import DDIMScheduler
from navsim.agents.diffusiondrive.modules.conditional_unet1d import ConditionalUnet1D,SinusoidalPosEmb
import torch.nn.functional as F
from navsim.agents.diffusiondrive.modules.blocks import linear_relu_ln,bias_init_with_prob, gen_sineembed_for_position, GridSampleCrossBEVAttention
from navsim.agents.diffusiondrive.modules.multimodal_loss import CELossComputer, DiffLossComputer, LossComputer
from torch.nn import TransformerDecoder,TransformerDecoderLayer
from typing import Any, List, Dict, Optional, Union
from torch.utils.data import default_collate
from scipy.stats import gaussian_kde
from navsim.agents.diffusiondrive.utils import RewardConditionEncoder
import os
DEBUG = bool(int(os.environ["DEBUG"])) if "DEBUG" in os.environ else False
HORIZON = 8
TIME_INTERVAL = 0.5
ACTION_DIM_IN = 5
ACTION_DIM_OUT = 4
ACTION_DIM_ORI = 3
NUM_REWARDS = 9
VOCAB_DIM = 8192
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
        self._status_encoding = nn.Linear(4 + 2 + 2, config.tf_d_model)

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

        self._trajectory_head = TrajectoryHead(
            num_poses=config.trajectory_sampling.num_poses,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
            n_layers=config.transformer_n_layers,
            config=config,
        )
        self.bev_proj = nn.Sequential(
            *linear_relu_ln(256, 1, 1,320),
        )


    def forward(self, features: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]=None) -> Dict[str, torch.Tensor]:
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

        concat_cross_bev = keyval[:,:-1].permute(0,2,1).contiguous().view(batch_size, -1, concat_cross_bev_shape[0], concat_cross_bev_shape[1])
        # upsample to the same shape as bev_feature_upscale

        concat_cross_bev = F.interpolate(concat_cross_bev, size=bev_spatial_shape, mode='bilinear', align_corners=False)
        # concat concat_cross_bev and cross_bev_feature
        cross_bev_feature = torch.cat([concat_cross_bev, cross_bev_feature], dim=1)

        cross_bev_feature = self.bev_proj(cross_bev_feature.flatten(-2,-1).permute(0,2,1))
        # cross_bev_feature = cross_bev_feature.permute(0,2,1).contiguous().view(batch_size, -1, bev_spatial_shape[0], bev_spatial_shape[1])
        query = self._query_embedding.weight[None, ...].repeat(batch_size, 1, 1)
        query_out = self._tf_decoder(query, keyval)

        bev_semantic_map = self._bev_semantic_head(bev_feature_upscale)
        _, agents_query = query_out.split(self._query_splits, dim=1)

        output: Dict[str, torch.Tensor] = {"bev_semantic_map": bev_semantic_map}

        trajectory = self._trajectory_head(query_out, cross_bev_feature, targets=targets, token = tokens)
        output.update(trajectory)

        agents = self._agent_head(agents_query)
        output.update(agents)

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
            nn.Linear(self._d_ffn, BoundingBox2DIndex.size()),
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
                 ):
        super().__init__()

        # self.self_attention = nn.MultiheadAttention(
        #     config.tf_d_model,
        #     config.tf_num_head,
        #     dropout=config.tf_dropout,
        #     batch_first=True,
        # )

        self.cross_bev_attention = nn.MultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.cross_agent_attention = nn.MultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            GEGLU(config.tf_d_model, config.tf_d_ffn),
            nn.Linear(config.tf_d_ffn, config.tf_d_model),
        )
        ada_dim = config.tf_d_model
        # self.norm1 = AdaLayerNormContinuous(config.tf_d_model, ada_dim)
        self.norm2 = AdaLayerNormContinuous(config.tf_d_model, ada_dim)
        self.norm3 = AdaLayerNormContinuous(config.tf_d_model, ada_dim)
        self.norm4 = nn.LayerNorm(config.tf_d_model)


    def forward(self, 
                traj_feature,
                bev_feature,
                agents_feature,
                time_embed):
        # traj_feature = self.norm1(traj_feature, time_embed)
        # traj_feature = traj_feature + self.self_attention(traj_feature, traj_feature, traj_feature)[0]
        
        traj_feature = self.norm2(traj_feature, time_embed)
        traj_feature = traj_feature + self.cross_bev_attention(traj_feature, bev_feature, bev_feature)[0]
        
        traj_feature = self.norm3(traj_feature, time_embed)
        traj_feature = traj_feature + self.cross_agent_attention(traj_feature, agents_feature, agents_feature)[0]
        
        traj_feature = self.norm4(traj_feature)
        traj_feature = traj_feature + self.ffn(traj_feature)

        return traj_feature

def _get_clones(module, N):
    # FIXME: copy.deepcopy() is not defined on nn.module
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class CustomTransformerDecoder(nn.Module):
    def __init__(
        self, 
        decoder_layer, 
        num_layers,
        d_model,
    ):
        super().__init__()
        torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        # self.proj_in = nn.Linear(ACTION_DIM_IN, d_model)
        self.proj_out = nn.Linear(d_model, VOCAB_DIM) # to classes

        self.input_query = nn.Parameter(torch.randn(1, 1, d_model))
    
    def forward(self, 
                bev_feature, 
                agents_feature, 
                reward_cond_emb):


        cond_embed = reward_cond_emb

        traj_feature = self.input_query.expand(bev_feature.shape[0],-1,-1)
        for mod in self.layers:
            traj_feature = mod(traj_feature,bev_feature, agents_feature, cond_embed)
        probs_logits = self.proj_out(traj_feature)
        return probs_logits


class TrajectoryHead(nn.Module):
    """Trajectory prediction head."""

    def __init__(self, num_poses: int, d_ffn: int, d_model: int, n_layers: str, config: TransfuserConfig):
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
        self.sampling_alpha = 0.6
        self.num_traj_sample = 10

        # self.diffusion_scheduler = DDIMScheduler(
        #     num_train_timesteps=1000,
        #     beta_schedule="scaled_linear",
        #     prediction_type="sample",
        #     clip_sample=False
        # )

        reward_pack_path = "/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/dataset/traj_pdm_v2/ori/navtrain_8192_density.pkl"
        with open(reward_pack_path, "rb") as f:
            self.reward_pack = pickle.load(f)
        
        traj_list_path = "/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/gtrs/traj_final/8192.npy"
        self.traj_list = torch.from_numpy(np.load(traj_list_path)[:,4::5,:])

        # self.traj_list = nn.Parameter(
        #     torch.tensor(traj_list, dtype=torch.float32),
        #     requires_grad=False,
        # )

        # plan_anchor = np.load(plan_anchor_path)

        # self.plan_anchor = nn.Parameter(
        #     torch.tensor(plan_anchor, dtype=torch.float32),
        #     requires_grad=False,
        # ) # 20,8,2
        # self.plan_anchor_encoder = nn.Sequential(
        #     *linear_relu_ln(d_model, 1, 1,512),
        #     nn.Linear(d_model, d_model),
        # )

        diff_decoder_layer = CustomTransformerDecoderLayer(
            num_poses=num_poses,
            d_model=d_model,
            d_ffn=d_ffn,
            config=config,
        )
        self.vad_decoder = CustomTransformerDecoder(diff_decoder_layer, n_layers, d_model)

        # self.reward_cond_encoder = RewardConditionEncoder(embed_dim=d_model)
        self.score_embedder = nn.Sequential(
            SinusoidalPosEmb(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )

        self.loss_computer = CELossComputer(config)

        self.inference_num_timesteps = config.inference_num_timesteps
        self.gas_sigma = 0.05

    def norm_odo(self, odo_info_fut):
        # Norm the trajs to [-2,2]
        x = odo_info_fut[..., 0:1]
        y = odo_info_fut[..., 1:2]
        sin = odo_info_fut[..., 2:3].sin()
        cos = odo_info_fut[..., 2:3].cos()

        x = 4*(x + 1.2)/56.9 -2
        y = 4*(y + 20)/40 -2
        
        return torch.cat([x, y, sin, cos], dim=-1)

    def denorm_odo(self, odo_info_fut):
        x = odo_info_fut[..., 0:1]
        y = odo_info_fut[..., 1:2]
        sin = odo_info_fut[..., 2:3]
        cos = odo_info_fut[..., 3:4]

        x = (x + 2)/4 * 56.9 - 1.2
        y = (y + 2)/4 * 40 - 20
        heading = torch.atan2(sin, cos)
        return torch.cat([x, y, heading], dim=-1)

        


    def forward(self, agents_query, keyval, targets=None, token = None) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""


        if self.training:
            return self.forward_train(agents_query, keyval, targets, token)
        else:
            return self.forward_test(agents_query, keyval)

    def traj_sampling(self, reward_list, device):
        sampled_scores = []
        sampled_probs = []
        for reward in reward_list:
            if "prob_density" not in reward:
                scores = reward["pdm_score"]
                jittered_scores = scores + np.random.normal(0, 1e-4, size=len(scores))
        
                try:
                    kde = gaussian_kde(jittered_scores)
                    density = kde(jittered_scores)
                except:
                    density = np.ones_like(scores) # Fallback
            else:
                # --- 1. 计算权重 (保持原有逻辑) ---
                density = reward["prob_density"]
            epsilon = 1e-8
            inverse_density = 1.0 / (density + epsilon)
            
            # 应用 alpha 并归一化
            weights = np.power(inverse_density, self.sampling_alpha)
            weights = weights / np.sum(weights)
            
            # --- 2. 获取采样索引 ---
            resampled_indices = np.random.choice(
                np.arange(len(density)), 
                size=self.num_traj_sample, 
                p=weights
            )

            # sampled_trajs.append(traj_list[torch.from_numpy(resampled_indices)])
            
            single_sampled_score = torch.from_numpy(reward["pdm_score"][resampled_indices])
            
            sampled_scores.append(single_sampled_score)
            scores = torch.from_numpy(reward["pdm_score"]).to(device)
            gas_mus = single_sampled_score.to(device)

            weights = torch.exp(-0.5 * ((scores[None,:] - gas_mus[:,None]) / self.gas_sigma) ** 2)
            weights = weights / (weights.sum() + 1e-10)
            sampled_probs.append(weights)

        # --- 4. 一键合并 (List of Dicts -> Dict of Stacked Tensors) ---
        # default_collate 会自动将 numpy 数组转换为 Tensor 并进行 stack
        return torch.cat(sampled_probs, dim = 0), torch.cat(sampled_scores, dim = 0)

    def forward_train(self, ego_agents_query, bev_feature, targets=None, token = None) -> Dict[str, torch.Tensor]:
        
        device = ego_agents_query.device
        reward_list = [self.reward_pack[tk] for tk in token]
        probs_gt, scores = self.traj_sampling(reward_list, device=device)
        # scores = rewards["pdm_score"].view(-1).to(device)
        # probs = probs.view(-1, )
        probs_gt = probs_gt.to(device)
        scores = scores.to(device)
        reward_cond_emb = self.score_embedder(scores)

        ego_agents_query = ego_agents_query.repeat_interleave(self.num_traj_sample, dim = 0)
        bev_feature = bev_feature.repeat_interleave(self.num_traj_sample, dim = 0)
        # bev_feature = bev_feature.flatten(-2).permute(0,2,1).repeat_interleave(self.num_traj_sample, dim = 0)
        # bs = keyval.shape[0]

        # 4. begin the stacked decoder
        probs_logits = self.vad_decoder(bev_feature, ego_agents_query, reward_cond_emb).squeeze(1)

        ret_traj_loss = 0
        trajectory_loss = self.loss_computer(probs_logits, probs_gt)
        ret_traj_loss += trajectory_loss

        return {"trajectory": probs_logits,"trajectory_loss":ret_traj_loss}

    def forward_test(self, ego_agents_query, bev_feature) -> Dict[str, torch.Tensor]:
        bs = ego_agents_query.shape[0]
        device = ego_agents_query.device

        scores = torch.ones([bs]).to(device)
        reward_cond_emb = self.score_embedder(scores)

        prob_pred = self.vad_decoder(bev_feature, ego_agents_query, reward_cond_emb).squeeze(1)

        mode_idx = prob_pred.argmax(dim=-1).to(self.traj_list.device)
        ret_traj = self.traj_list[mode_idx]
        return {"trajectory": ret_traj}
