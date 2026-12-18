"""Actor worker with the SFT anchor and group-relative advantages."""

import torch
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.metric_utils import append_to_dict
from rlinf.workers.actor.fsdp_actor_worker import EmbodiedFSDPActor

from comfa.envs.grouping import MAX_GROUPS_PER_RANK
from comfa.rl.advantages import group_advantages
from comfa.rl.anchor import AnchorBuffer, AnchorLoss


class ComfaActor(EmbodiedFSDPActor):
    """Minimizes (1 - mu) * L_RL + mu * L_anchor."""

    def __init__(self, cfg):
        super().__init__(cfg)
        anchor = cfg.comfa.anchor
        self.anchor_weight = anchor.weight
        self.policy_loss_weight = 1.0 - anchor.weight
        self.anchor_loss = AnchorLoss(
            AnchorBuffer(
                anchor.replay_dir, anchor.batch_size, anchor.max_episodes, self._rank
            )
        )

    def accumulate_auxiliary_gradients(self, metrics):
        policy = getattr(self.model, "module", self.model)
        data = self.anchor_loss.sample(policy)
        with self.before_micro_batch(self.model, is_last_micro_batch=False):
            with self.amp_context:
                distances = self.model(
                    forward_type=ForwardType.SFT, data=data, per_sample=True
                ).float()
            loss = self.anchor_loss(distances)
            self.grad_scaler.scale(self.anchor_weight * loss).backward()
        append_to_dict(metrics, {"anchor/loss": loss.detach().item()})

    def compute_advantages_and_returns(self):
        metrics = super().compute_advantages_and_returns()
        key = self.rollout_batch["forward_inputs"].get("group_key", None)
        if key is not None:
            self._replace_by_group_advantages(key)
        return metrics

    def _replace_by_group_advantages(self, key: torch.Tensor) -> None:
        """``key`` holds the group id and the maximum potential, per chunk and env."""
        key = key.to(self.device)
        terminations = self.rollout_batch["terminations"].to(self.device)
        per_rollout = group_advantages(
            groups=key[0, :, 0].round().long(),
            success=terminations.flatten(2).any(dim=2).any(dim=0),
            progress=key[-1, :, 1],
            num_groups=self._world_size * MAX_GROUPS_PER_RANK + 1,
        )
        advantages = self.rollout_batch["advantages"]
        self.rollout_batch["advantages"] = torch.where(
            self.rollout_batch["loss_mask"].to(advantages.device),
            per_rollout.to(advantages)[None, :, None].expand_as(advantages),
            advantages,
        )
