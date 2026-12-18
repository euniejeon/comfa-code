"""Potential-based reward shaping from privileged simulator state."""

import numpy as np

from comfa.suite import StartCondition
from comfa.tasks import PROGRESS_TARGETS


class HandoffPotential:
    """Phi = w_done * [A is satisfied] + w_progress * progress(B).

    The progress of B averages how close the gripper is to the object and how close
    the object is to its destination. The shaping term of chunk k is
    gamma * Phi(s_{k+1}) - Phi(s_k), with Phi = 0 at the end of an episode.
    """

    def __init__(
        self,
        num_envs: int,
        gamma: float,
        done_weight: float,
        progress_weight: float,
        distance_scale: float,
    ):
        self.gamma = gamma
        self.done_weight = done_weight
        self.progress_weight = progress_weight
        self.distance_scale = distance_scale
        self.sites = [None] * num_envs
        self.current = np.zeros(num_envs)
        self.previous = np.zeros(num_envs)
        self.maximum = np.zeros(num_envs)
        self.ended = np.zeros(num_envs, dtype=bool)

    def _closeness(self, a: np.ndarray, b: np.ndarray) -> float:
        return max(0.0, 1.0 - float(np.linalg.norm(a - b)) / self.distance_scale)

    def _value(self, env: int, condition: StartCondition, obs: dict, subtasks) -> float:
        names = PROGRESS_TARGETS[condition.goal]
        target, destination = (
            obs[f"{name}_pos"] if f"{name}_pos" in obs else self.sites[env][name]
            for name in names
        )
        progress = 0.5 * self._closeness(obs["robot0_eef_pos"], target)
        progress += 0.5 * self._closeness(target, destination)
        value = self.progress_weight * progress
        if len(subtasks) > 1:
            value += self.done_weight * float(all(subtasks[:-1]))
        return value

    def reset(self, env: int, condition: StartCondition, obs: dict, info: dict) -> None:
        self.sites[env] = info["sites"]
        value = self._value(env, condition, obs, info["subtasks"])
        self.current[env] = self.previous[env] = self.maximum[env] = value
        self.ended[env] = False

    def update(self, conditions, observations, subtasks, within_budget) -> None:
        for env, condition in enumerate(conditions):
            self.current[env] = self._value(
                env, condition, observations[env], subtasks[env]
            )
        self.maximum = np.where(
            within_budget, np.maximum(self.maximum, self.current), self.maximum
        )

    def chunk_shaping(self, ended_now: np.ndarray) -> np.ndarray:
        following = np.where(ended_now, 0.0, self.current)
        shaping = np.where(self.ended, 0.0, self.gamma * following - self.previous)
        self.ended |= ended_now
        self.previous = following
        return shaping
