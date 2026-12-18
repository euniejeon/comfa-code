"""Supervised fine-tuning on relabeled self-collected episodes.

Usage: torchrun --nproc_per_node=4 -m comfa.sft.train --data DIR [DIR ...] --output DIR
"""

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir
from rlinf.models import get_model
from rlinf.models.embodiment.base_policy import ForwardType
from torch.nn.parallel import DistributedDataParallel

from comfa.sft.episodes import collate
from comfa.sft.sampler import EpisodeSampler, Mixture

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
WARMUP_FRACTION = 0.05
FINAL_LR_FRACTION = 0.1
LOG_INTERVAL = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init", help="weights to start from (default: base model)")
    parser.add_argument("--triple-share", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4, help="per GPU")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_model(init: str | None, device: torch.device) -> torch.nn.Module:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        model = get_model(compose(config_name="ppo").actor.model)
    if init:
        weights = torch.load(init, map_location="cpu", mmap=True, weights_only=True)
        keys = model.load_state_dict(weights, strict=False)
        missing = [key for key in keys.missing_keys if "value_head" not in key]
        if missing:
            raise ValueError(f"{init} lacks {len(missing)} weights, e.g. {missing[0]}")
    return model.float().to(device).train()


def learning_rate_factor(step: int, steps: int) -> float:
    warmup = min(1.0, (step + 1) / max(1, int(steps * WARMUP_FRACTION)))
    cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
    return warmup * (FINAL_LR_FRACTION + (1 - FINAL_LR_FRACTION) * cosine)


def main() -> None:
    args = parse_args()
    dist.init_process_group("nccl")
    rank, local_rank = dist.get_rank(), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    model = load_model(args.init, device)
    network = DistributedDataParallel(
        model, device_ids=[local_rank], find_unused_parameters=True
    )
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_factor(step, args.steps)
    )
    sampler = EpisodeSampler(
        args.data,
        Mixture(triple=args.triple_share),
        np.random.default_rng(args.seed + 1000 * rank),
    )
    if rank == 0:
        print(sampler, flush=True)

    horizon = int(model.config.action_horizon)
    for step in range(1, args.steps + 1):
        data = collate(model, *sampler.sample(args.batch_size, horizon))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = network(forward_type=ForwardType.SFT, data=data, per_sample=True)
        loss = losses.float().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        scheduler.step()
        if rank == 0 and (step % LOG_INTERVAL == 0 or step == 1):
            print(f"step {step}/{args.steps} loss {loss.item():.4f}", flush=True)

    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(weights, args.output / "full_weights.pt")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
