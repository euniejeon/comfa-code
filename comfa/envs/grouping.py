"""Groups of rollouts that share a start state, with success-prefix guidance."""

import dataclasses
import json
import pickle
from pathlib import Path

import numpy as np

from comfa.envs.curriculum import StartStateCurriculum
from comfa.suite import CONSTRUCTED, EXECUTED

MAX_GROUPS_PER_RANK = 64
CHUNK_STEPS = 5


@dataclasses.dataclass
class Prefix:
    """A restored point of a successful rollout from which an episode continues."""

    pair: tuple[int, int]
    step: int
    state: dict | None


class PrefixBank:
    """Successful rollouts of bottleneck transitions and their prefix lengths.

    The prefix covers a fraction of the successful rollout. The fraction is adapted
    per transition to the success rate of its groups and annealed to zero.
    """

    def __init__(
        self,
        bank: str,
        initial_fraction: float,
        fraction_step: float,
        max_fraction: float,
        anneal_rounds: int,
        low_success: float,
        high_success: float,
    ):
        self.root = Path(bank).resolve().parent
        self.rollouts = {
            tuple(int(task) for task in pair.split("_")): {
                int(state): paths for state, paths in states.items()
            }
            for pair, states in json.loads(Path(bank).read_text()).items()
        }
        self.pairs = sorted(self.rollouts)
        self.fraction = dict.fromkeys(self.pairs, initial_fraction)
        self.fraction_step = fraction_step
        self.max_fraction = max_fraction
        self.anneal_rounds = anneal_rounds
        self.low_success = low_success
        self.high_success = high_success
        self.num_assigned = 0
        self._cache = {}

    def next_pair(self) -> tuple[int, int]:
        pair = self.pairs[self.num_assigned % len(self.pairs)]
        self.num_assigned += 1
        return pair

    def _load(self, path: str) -> tuple[list, int]:
        if path not in self._cache:
            with open(self.root / path, "rb") as file:
                rollout = pickle.load(file)
            length = rollout["success_step"]
            snapshots = [
                (step, state)
                for step, state in rollout["snapshots"]
                if step <= length - CHUNK_STEPS
            ]
            self._cache[path] = (snapshots, length)
        return self._cache[path]

    def sample(self, pair, rng: np.random.Generator, round_index: int):
        """Return the start state index and the prefix to restore."""
        rollouts = self.rollouts[pair]
        states = sorted(rollouts)
        state = states[int(rng.integers(len(states)))]
        paths = rollouts[state]
        snapshots, length = self._load(paths[int(rng.integers(len(paths)))])
        annealed = self.max_fraction * max(0.0, 1.0 - round_index / self.anneal_rounds)
        fraction = min(self.fraction[pair], annealed)
        step, snapshot = [s for s in snapshots if s[0] <= fraction * length][-1]
        return state, Prefix(pair, step, snapshot if step > 0 else None)

    def adapt(self, pair, success_rate: float) -> None:
        fraction = self.fraction[pair]
        if success_rate >= self.high_success:
            self.fraction[pair] = max(0.0, fraction - self.fraction_step)
        elif success_rate <= self.low_success:
            self.fraction[pair] = min(self.max_fraction, fraction + self.fraction_step)


class HandoffGroups:
    """Assigns groups of environments to identical handoff states."""

    def __init__(
        self,
        curriculum: StartStateCurriculum,
        num_envs: int,
        size: int,
        per_rank: int,
        prefix_groups: int = 0,
        prefix_bank: PrefixBank | None = None,
    ):
        if size * per_rank != num_envs:
            raise ValueError(f"{per_rank} groups of {size} do not fill {num_envs} envs")
        self.curriculum = curriculum
        self.size = size
        self.per_rank = per_rank
        self.prefix_groups = prefix_groups if prefix_bank else 0
        self.prefix_bank = prefix_bank
        self.group_ids = np.zeros(num_envs, dtype=np.int64)
        self.prefixes: list[Prefix | None] = [None] * num_envs

        self.candidates: dict[tuple, list[int]] = {}
        self.executed: dict[tuple, int] = {}
        for index, condition in enumerate(curriculum.conditions):
            if condition.kind in (CONSTRUCTED, EXECUTED):
                self.candidates.setdefault(condition.tasks, []).append(index)
            if condition.kind == EXECUTED:
                self.executed[condition.tasks] = index
        self.pairs = sorted(self.candidates)

    def adapt_prefixes(self, success: np.ndarray) -> None:
        for group in range(self.prefix_groups):
            envs = self._envs(group)
            prefix = self.prefixes[envs.start]
            if prefix is not None:
                self.prefix_bank.adapt(prefix.pair, float(success[envs].mean()))

    def _envs(self, group: int) -> slice:
        stop = len(self.group_ids) - group * self.size
        return slice(stop - self.size, stop)

    def assign(self, rng: np.random.Generator, round_index: int):
        """Return the condition and trial index of every environment."""
        conditions = np.zeros(len(self.group_ids), dtype=np.int64)
        trials = np.zeros(len(self.group_ids), dtype=np.int64)
        for group in range(self.per_rank):
            condition, trial = self._sample_start(rng)
            prefix = None
            if group < self.prefix_groups:
                pair = self.prefix_bank.next_pair()
                condition = self.executed[pair]
                trial, prefix = self.prefix_bank.sample(pair, rng, round_index)
            envs = self._envs(group)
            conditions[envs] = condition
            trials[envs] = trial
            self.group_ids[envs] = self.curriculum.rank * MAX_GROUPS_PER_RANK + group + 1
            self.prefixes[envs] = [prefix] * self.size
        return conditions, trials

    def _sample_start(self, rng: np.random.Generator) -> tuple[int, int]:
        pair = self.pairs[int(rng.integers(len(self.pairs)))]
        candidates = self.candidates[pair]
        weights = np.array(
            [self.curriculum.weight(self.curriculum.names[i]) for i in candidates]
        )
        condition = int(rng.choice(candidates, p=weights / weights.sum()))
        num_trials = self.curriculum.conditions[condition].num_trials
        return condition, int(rng.integers(0, num_trials))
