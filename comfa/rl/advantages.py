"""Advantages computed relative to rollouts from the same start state."""

import torch

EPS = 1e-6


def _group_statistics(values: torch.Tensor, groups: torch.Tensor, num_groups: int):
    """Mean and standard deviation per group over the rollouts of all ranks."""
    moments = torch.zeros(3, num_groups, dtype=torch.float64, device=values.device)
    for row, power in enumerate((torch.ones_like(values), values, values**2)):
        moments[row].index_add_(0, groups, power)
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(moments)
    count = moments[0].clamp(min=1)
    mean = moments[1] / count
    std = (moments[2] / count - mean**2).clamp(min=0).sqrt()
    return mean[groups], std[groups]


def group_advantages(
    groups: torch.Tensor, success: torch.Tensor, progress: torch.Tensor, num_groups: int
) -> torch.Tensor:
    """One advantage per rollout.

    Groups with mixed outcomes use the normalized success. Groups that failed
    entirely fall back to the normalized maximum potential, and groups without any
    contrast contribute zero.
    """
    success, progress = success.double(), progress.double()
    mean, std = _group_statistics(success, groups, num_groups)
    progress_mean, progress_std = _group_statistics(progress, groups, num_groups)
    advantages = torch.where(
        (mean < 0.5) & (progress_std > EPS),
        (progress - progress_mean) / (progress_std + EPS),
        torch.zeros_like(progress),
    )
    advantages = torch.where(std > EPS, (success - mean) / (std + EPS), advantages)
    return advantages.float()
