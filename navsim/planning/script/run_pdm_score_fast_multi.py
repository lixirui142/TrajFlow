from typing import Any, Dict, List, Union, Tuple
from pathlib import Path
from dataclasses import asdict
from datetime import datetime
import traceback
import logging
import lzma
import pickle
import os
import uuid
import torch
from tqdm import tqdm

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
import pandas as pd
from torch.utils.data import DataLoader

from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.utils.multithreading.worker_utils import worker_map

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataloader import SceneLoader, SceneFilter, MetricCacheLoader
from navsim.common.dataclasses import SensorConfig, Trajectory
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.script.builders.worker_pool_builder import build_worker
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.planning.training.dataset import CacheOnlyDataset
import warnings
from accelerate import Accelerator
from accelerate.utils import gather_object

# import faulthandler
# faulthandler.enable()
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"


def run_pdm_score(args):
    """
    Worker function to calculate PDM score.
    Now lighter: No agent initialization, no inference.
    Receives pre-computed trajectories.
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

    # Args now contain specific trajectories for this chunk
    # args structure: [{'cfg': cfg, 'token': token, 'trajectory': traj, 'metric_cache_path': path}, ...]
    
    # We assume all args in this chunk share the same config for simulator/scorer
    if not args:
        return []
        
    cfg: DictConfig = args[0]["cfg"]
    items = sum([split["items"] for split in args], start=[])

    # Instantiate Simulator and Scorer once per worker
    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    assert (
        simulator.proposal_sampling == scorer.proposal_sampling
    ), "Simulator and scorer proposal sampling has to be identical"

    pdm_results: List[Dict[str, Any]] = []

    for idx, item in enumerate(items):
        token = item["token"]
        trajectory = item["trajectory"]
        trajectroies, score, best_idx = trajectory["traj"], trajectory["score"], trajectory["best_idx"]
        metric_cache_path = item["metric_cache_path"]

        traj_score_list = []
        score_row: Dict[str, Any] = {"token": token, "valid": True, "traj_score_list": traj_score_list}
        
        try:
            # Load MetricCache (IO bound, good for workers)
            with lzma.open(metric_cache_path, "rb") as f:
                metric_cache: MetricCache = pickle.load(f)

            
            for i, traj in enumerate(trajectroies):
                pdm_result = pdm_score(
                    metric_cache=metric_cache,
                    model_trajectory=Trajectory(traj),
                    future_sampling=simulator.proposal_sampling,
                    simulator=simulator,
                    scorer=scorer,
                )
            # score_row.update(asdict(pdm_result))
                traj_score_list.append(asdict(pdm_result))
            score_row.update(traj_score_list[best_idx])
            traj_score_list.append(item["trajectory"])
            
        except Exception as e:
            logger.warning(f"----------- Evaluation failed for token {token}:")
            traceback.print_exc()
            score_row["valid"] = False

        pdm_results.append(score_row)
        
        if (idx + 1) % 10 == 0:
            logger.info(f"Processed {idx + 1}/{len(items)} scenarios in thread {thread_id}")

    return pdm_results

def batch_to_device(batch: Any, device: torch.device):
    """
    递归地将 batch 中的 Tensor 移动到指定设备。
    跳过非 Tensor 数据（如 list, str 等）。
    """
    if isinstance(batch, torch.Tensor):
        # non_blocking=True 配合 pin_memory=True 使用，可以实现异步传输
        return batch.to(device, non_blocking=True)
    elif isinstance(batch, dict):
        return {k: batch_to_device(v, device) for k, v in batch.items()}
    elif isinstance(batch, list):
        # 如果 list 里面全是 tensor，也可以转；如果混杂了字符串，通常保持原样
        # 这里视具体数据结构而定，最安全的做法是只转 Tensor
        return [batch_to_device(v, device) for v in batch]
    else:
        # 字符串、整数等保持不变
        return batch

@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for running PDMS evaluation.
    1. Runs Inference on GPU (Batched).
    2. Runs Scoring on CPU (Parallel Workers).
    """
    accelerator = Accelerator()
    if accelerator.is_main_process:
        build_logger(cfg)
        logger.info(f"Accelerator initialized. Device count: {accelerator.num_processes}")
        logger.info("Initializing Agent and Data Loaders...")
    # 1. Initialize Agent
    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()
    
    # Move agent to GPU if available and if it's a torch module
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # if hasattr(agent, "to"):
    #     agent.to(device)
    
    # 2. Setup Data Loading
    # We need the scene filter to know which logs to process
    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    
    # Dataset
    test_dataset = CacheOnlyDataset(
        cache_path=cfg.feature_cache_path,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        log_names=scene_filter.log_names,
        train = False
    )
    
    # Dataloader
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=8, # Ensure this is set in config, e.g., 64
        shuffle=False,
        num_workers=4,
        drop_last=False,
    )
    
    agent, test_dataloader = accelerator.prepare(agent, test_dataloader)
    if accelerator.is_main_process:
        logger.info(f"Starting Inference on {len(test_dataset)} frames...")
    
    # 3. Batch Inference Loop
    # Dictionary to store all computed trajectories: {token: Trajectory}
    global_trajectories: Dict[str, Trajectory] = {}
    
    # Assuming the agent handles the batch dict from custom_collate_fn
    # You might need to adjust strictly based on your agent's forward signature.
    # Typically navsim agents in training mode take the batch dict.
    agent.eval()
    with torch.no_grad():
        for batch in tqdm(test_dataloader, desc="Inference",disable=not accelerator.is_local_main_process):
            # if i == len(test_dataloader) - 1:
            #     print("pause")
            # Move batch to device (assuming batch is a dict of tensors/lists)
            # Note: custom_collate_fn output structure depends on implementation
            # We assume agent.forward or agent.compute_trajectory handles the batch
            
            # If your agent expects individual inputs, you can't batch easily without wrapper.
            # Assuming agent has a batch-capable forward method:
            # if hasattr(agent, "forward_batch"):
            #     # Hypothetical method for batched inference
            #     batch_trajectories = agent.forward_batch(batch) 
            # elif hasattr(agent, "forward"):
            #      # Common interface
            #      # Ensure batch is on device
            #     #  batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            # batch = batch_to_device(batch, device)
            features, targets = batch
            
            batch_return = agent.forward(features, targets, multi_return=True)
            # batch_trajectories = batch_return["trajectory"]
            batch_full_trajs = batch_return["trajs"]
            batch_scores = batch_return["scores"]
            batch_idx = batch_return["best_idx"]

            best_idxs = accelerator.gather_for_metrics(batch_idx)
            full_trajs = accelerator.gather_for_metrics(batch_full_trajs)
            scores = accelerator.gather_for_metrics(batch_scores)
            # else:
            #      raise NotImplementedError("Agent must support batch inference (e.g. forward()) for this script.")

            # Map outputs back to tokens
            # We assume batch['token'] exists and batch_trajectories is a list/tensor aligned with it
            batch_tokens = features['token'] 
            all_tokens = accelerator.gather_for_metrics(batch_tokens)
            # Post-process if necessary to get Trajectory objects
            # If agent returns raw tensors, convert them here.
            # Assuming batch_trajectories is already a list of Trajectory objects or similar
            if accelerator.is_main_process:
                # 将 gather 回来的大 Tensor 转回 CPU，防止主进程显存爆炸
                scores_cpu = scores.cpu().numpy()
                full_trajs_cpu = full_trajs.detach().cpu().numpy()
                best_idxs_cpu = best_idxs.cpu().numpy()
                
                for i, token in enumerate(all_tokens):
                    global_trajectories[token] = {
                        "traj": full_trajs_cpu[i],
                        "score": scores_cpu[i],
                        "best_idx": best_idxs_cpu[i]
                    }

    accelerator.wait_for_everyone()

    # --- Phase 2: Scoring (CPU) ---
    # 只有主进程继续执行评估，其他进程在这里就可以退出了
    if not accelerator.is_main_process:
        return

    logger.info("Inference complete. Starting PDM Scoring...")
    # --- Phase 2: Scoring (CPU / Parallel) ---

    # Identify Valid Tokens (Intersection of Inference, SceneFilter, and MetricCache)
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    available_cache_tokens = set(metric_cache_loader.tokens)
    computed_tokens = set(global_trajectories.keys())
    
    tokens_to_evaluate = list(computed_tokens & available_cache_tokens)
    
    if len(tokens_to_evaluate) < len(computed_tokens):
        logger.warning(f"Skipping {len(computed_tokens) - len(tokens_to_evaluate)} tokens due to missing MetricCache.")

    # Prepare Data Points for Workers
    # Instead of passing the whole dict, we construct specific args for each scenario
    
    all_tasks = []
    for token in tokens_to_evaluate:
        task = {
            "token": token,
            "trajectory": global_trajectories[token], # Pass the object directly
            "metric_cache_path": metric_cache_loader.metric_cache_paths[token]
        }
        all_tasks.append(task)

    # Chunking for workers
    chunk_size = 20

    chunked_tasks = [{"cfg": cfg, "items": all_tasks[i : i + chunk_size]}
                     for i in range(0, len(all_tasks), chunk_size)]
    
    worker = build_worker(cfg)
    logger.info(f"Distributing {len(all_tasks)} tasks across workers...")
    
    # Run Score
    score_rows_nested = worker_map(worker, run_pdm_score, chunked_tasks)
    
    # Flatten results (since each worker returns a list of results)
    # flat_score_rows = [item for sublist in score_rows_nested for item in sublist]
    save_path = Path(os.path.dirname(cfg.agent.checkpoint_path))
    with open(save_path / f"full_results.pkl", "wb") as f:
        pickle.dump(score_rows_nested, f)
    for row in score_rows_nested:
        row.pop("traj_score_list")

    # --- Phase 3: Aggregation & Saving ---
    pdm_score_df = pd.DataFrame(score_rows_nested)
    
    if pdm_score_df.empty:
        logger.error("No results generated.")
        return

    num_sucessful_scenarios = pdm_score_df["valid"].sum()
    num_failed_scenarios = len(pdm_score_df) - num_sucessful_scenarios
    
    # Calculate Average
    average_row = pdm_score_df.drop(columns=["token", "valid"]).mean(skipna=True)
    average_row["token"] = "average"
    average_row["valid"] = pdm_score_df["valid"].all()
    pdm_score_df.loc[len(pdm_score_df)] = average_row

    save_path = Path(cfg.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    csv_path = save_path / f"{timestamp}.csv"
    pdm_score_df.to_csv(csv_path)

    logger.info(
        f"""
        Finished running evaluation.
            Number of successful scenarios: {num_sucessful_scenarios}.
            Number of failed scenarios: {num_failed_scenarios}.
            Final average score of valid results: {pdm_score_df['score'].mean()}.
            Final average ttc of valid results: {pdm_score_df['time_to_collision_within_bound'].mean()}.
            Final average ep of valid results: {pdm_score_df['ego_progress'].mean()}.
            Results are stored in: {csv_path}.
        """
    )

if __name__ == "__main__":
    main()