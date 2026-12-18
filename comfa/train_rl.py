"""Entry point of the RL stages.

Usage: python -m comfa.train_rl --config-name {ppo,grpo} comfa.suite=... comfa.run_dir=...
"""

import hydra
import torch.multiprocessing as mp
from rlinf.config import validate_cfg
from rlinf.runners.embodied_runner import EmbodiedRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.env.env_worker import EnvWorker

from comfa.rl.actor import ComfaActor
from comfa.rl.rollout import ComfaRolloutWorker


@hydra.main(version_base="1.1", config_path="../configs", config_name="ppo")
def main(cfg) -> None:
    cfg = validate_cfg(cfg)
    cluster = Cluster(
        cluster_cfg=cfg.cluster, distributed_log_dir=cfg.runner.per_worker_log_path
    )
    placement = HybridComponentPlacement(cfg, cluster)

    def launch(worker_class, role, name):
        return worker_class.create_group(cfg).launch(
            cluster, name=name, placement_strategy=placement.get_strategy(role)
        )

    runner = EmbodiedRunner(
        cfg=cfg,
        actor=launch(ComfaActor, "actor", cfg.actor.group_name),
        rollout=launch(ComfaRolloutWorker, "rollout", cfg.rollout.group_name),
        env=launch(EnvWorker, "env", cfg.env.group_name),
    )
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
