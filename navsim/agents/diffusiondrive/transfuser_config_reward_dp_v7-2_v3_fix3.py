from dataclasses import dataclass
from typing import Tuple, List

import numpy as np
from nuplan.common.maps.abstract_map import SemanticMapLayer
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

@dataclass
class TransfuserConfig:
    """Global TransFuser config."""

    trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4, interval_length=0.5)

    image_architecture: str = "resnet34"
    lidar_architecture: str = "resnet34"
    bkb_path: str = "/mnt/pfs-am/e2e-data/lixirui/models/resnet34.a1_in1k/pytorch_model.bin"
    plan_anchor_path: str = "/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/dataset/traj_cluster_dd/kmeans_navsim_traj_20.npy"
    

    latent: bool = False
    latent_rad_thresh: float = 4 * np.pi / 9

    max_height_lidar: float = 100.0
    pixels_per_meter: float = 4.0
    hist_max_per_pixel: int = 5

    lidar_min_x: float = -32
    lidar_max_x: float = 32
    lidar_min_y: float = -32
    lidar_max_y: float = 32

    lidar_split_height: float = 0.2
    use_ground_plane: bool = True

    # new
    lidar_seq_len: int = 1

    camera_width: int = 1024
    camera_height: int = 256
    lidar_resolution_width = 256
    lidar_resolution_height = 256

    img_vert_anchors: int = 256 // 32
    img_horz_anchors: int = 1024 // 32
    lidar_vert_anchors: int = 256 // 32
    lidar_horz_anchors: int = 256 // 32

    block_exp = 4
    n_layer = 2  # Number of transformer layers used in the vision backbone
    n_head = 4
    n_scale = 4
    embd_pdrop = 0.1
    resid_pdrop = 0.1
    attn_pdrop = 0.1
    # Mean of the normal distribution initialization for linear layers in the GPT
    gpt_linear_layer_init_mean = 0.0
    # Std of the normal distribution initialization for linear layers in the GPT
    gpt_linear_layer_init_std = 0.02
    # Initial weight of the layer norms in the gpt.
    gpt_layer_norm_init_weight = 1.0

    perspective_downsample_factor = 1
    transformer_decoder_join = True
    detect_boxes = True
    use_bev_semantic = True
    use_semantic = False
    use_depth = False
    add_features = True

    # Transformer
    tf_d_model: int = 256
    tf_d_ffn: int = 1024
    tf_num_layers: int = 3
    tf_num_head: int = 8
    tf_dropout: float = 0.0

    # DP
    vadv2_head_nhead: int = 8
    vadv2_head_nlayers: int = 3
    denoising_timesteps: int = 1000
    dp_layers = 5

    #my
    inference_num_timesteps = 20
    transformer_n_layers = 4
    num_traj_sample = 20
    num_scorer_traj_sample = 64
    traj_list_path = "/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/gtrs/traj_final/8192.npy"
    reward_pack_path = "/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/dataset/traj_pdm_v2/ori/navtrain_8192_density_score_normed.pkl"
    reward_injection = "adaln"
    reward_encoder = "v7"
    cross_bev_attention_type = "keyval" # kv or grid
    pred_reward = True
    status_len = 44 # 11 * 4 frames
    lidar_seq_len = 4
    with_agent = True
    encoder_config = {
        "noisy_score" : True,
        "noise_scale" : 0.05,
        "ego_progress_key":"safe_ego_progress_normed",
        "return_both" : False,
        "reward_to_add": [("safety_scores_sigma2", 'continuous', 1)]
    }
    add_agent_dropout = True
    inference_pdm_score = 0.95
    decoder_config = {
        "sin_dim": 64,
        "keyval_pos_emb_len":65
    }
    # min_lr = 1e-4
    v7_fix = 2
    scorer_only=True
    add_scorer_sa = False
    checkpoint_path="/mnt/pfs-am/e2e-data/lixirui/navsim_workplace/exp/reward_dp_agent_v7-1_fix3/2026.02.03.13.06/lightning_logs/version_0/checkpoints/epoch=99-step=133000.ckpt"
    noise_aug = False
    inference_version = "v3"
    test_version = "v1"
    n_coarse_layers = 2
    skip_fine = True
    score_rank = "none"
    skip_fine_scorer = True
    inference_init_step = 10
    train_inference_init_steps = [-1, -1, -1]
    train_add_gt = False
    # inference_num_traj_sampline = 30
    # detection
    num_bounding_boxes: int = 30

    # loss weights
    trajectory_weight: float = 40.0
    trajectory_cls_weight: float = 10.0
    trajectory_reg_weight: float = 8.0
    diff_loss_weight: float = 20.0
    agent_class_weight: float = 10.0
    agent_box_weight: float = 1.0
    bev_semantic_weight: float = 14.0
    transfuser_trajectory_weight: float = 10.0
    score_weight = 10.0
    
    use_ema: bool = False
    # BEV mapping
    bev_semantic_classes = {
        1: ("polygon", [SemanticMapLayer.LANE, SemanticMapLayer.INTERSECTION]),  # road
        2: ("polygon", [SemanticMapLayer.WALKWAYS]),  # walkways
        3: ("linestring", [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]),  # centerline
        4: (
            "box",
            [
                TrackedObjectType.CZONE_SIGN,
                TrackedObjectType.BARRIER,
                TrackedObjectType.TRAFFIC_CONE,
                TrackedObjectType.GENERIC_OBJECT,
            ],
        ),  # static_objects
        5: ("box", [TrackedObjectType.VEHICLE]),  # vehicles
        6: ("box", [TrackedObjectType.PEDESTRIAN]),  # pedestrians
    }

    bev_pixel_width: int = lidar_resolution_width
    bev_pixel_height: int = lidar_resolution_height // 2
    bev_pixel_size: float = 0.25

    num_bev_classes = 7
    bev_features_channels: int = 64
    bev_down_sample_factor: int = 4
    bev_upsample_factor: int = 2


    # optmizer
    weight_decay: float = 1e-4
    lr_steps = [70]
    optimizer_type = "AdamW"
    scheduler_type = "MultiStepLR"
    cfg_lr_mult = 0.5
    opt_paramwise_cfg = {
        "name":{
            "image_encoder":{
                "lr_mult": cfg_lr_mult
            }
        }
    }
    # optimizer=dict(
    #     type="AdamW",
    #     lr=1e-4,
    #     weight_decay=1e-6,
    # )
    # scheduler=dict(
    #     type="MultiStepLR",
    #     milestones=[90],
    #     gamma=0.1,
    # )

    @property
    def bev_semantic_frame(self) -> Tuple[int, int]:
        return (self.bev_pixel_height, self.bev_pixel_width)

    @property
    def bev_radius(self) -> float:
        values = [self.lidar_min_x, self.lidar_max_x, self.lidar_min_y, self.lidar_max_y]
        return max([abs(value) for value in values])
