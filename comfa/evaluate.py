"""Executes every trial of a suite once, for evaluation and for data collection.

Usage: python -m comfa.evaluate comfa.suite=... comfa.output_dir=... runner.ckpt_path=...
"""

import math

import hydra
import torch.multiprocessing as mp
from omegaconf import open_dict
from rlinf.config import validate_cfg
from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.env.env_worker import EnvWorker

from comfa.rl.rollout import ComfaRolloutWorker
from comfa.suite import load_suite


def set_num_envs(cfg, num_workers: int) -> None:
    """Distribute the trials over parallel environments and consecutive episodes."""
    trials = sum(condition.num_trials for condition in load_suite(cfg.comfa.suite))
    if trials < num_workers:
        raise ValueError(f"{trials} trials cannot be spread over {num_workers} workers")
    envs = min(cfg.comfa.max_envs, trials) // num_workers
    cfg.env.eval.total_num_envs = envs * num_workers
    cfg.env.eval.rollout_epoch = math.ceil(math.ceil(trials / num_workers) / envs)


@hydra.main(version_base="1.1", config_path="../configs", config_name="evaluate")
def main(cfg) -> None:
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = HybridComponentPlacement(cfg, cluster)
    with open_dict(cfg):
        set_num_envs(cfg, placement.get_world_size("env"))
    cfg = validate_cfg(cfg)

    def launch(worker_class, role, name):
        return worker_class.create_group(cfg).launch(
            cluster, name=name, placement_strategy=placement.get_strategy(role)
        )

    runner = EmbodiedEvalRunner(
        cfg=cfg,
        rollout=launch(ComfaRolloutWorker, "rollout", cfg.rollout.group_name),
        env=launch(EnvWorker, "env", cfg.env.group_name),
    )
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
