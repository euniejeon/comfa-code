"""Batch composition of the SFT stages."""

import dataclasses

import numpy as np

from comfa.sft.episodes import EpisodeCache, find_episodes, sample_frame
from comfa.suite import (
    CONSTRUCTED,
    EXECUTED,
    ORIGINAL,
    TRIPLE_SECOND,
    TRIPLE_THIRD,
)
from comfa.tasks import INSTRUCTIONS, PAIR_TEMPLATES, TASKS, compose

SKILLS = tuple(sorted(TASKS))
CACHE_CAPACITY = 3000


@dataclasses.dataclass(frozen=True)
class Mixture:
    """Shares of the sampled frames.

    triple: share of three-task instructions; ``triple_first`` of them are
    original-scene episodes of A relabeled "A and B and C". The remainder is divided
    into handoff episodes labeled "A and B" (``second``), original-scene episodes of
    A labeled "A and B" (``first``), and episodes with their atomic instruction.
    """

    second: float = 0.4
    first: float = 0.3
    triple: float = 0.0
    triple_first: float = 0.25


class EpisodeSampler:
    def __init__(self, directories, mixture: Mixture, rng: np.random.Generator):
        self.mixture = mixture
        self.rng = rng
        self.cache = EpisodeCache(CACHE_CAPACITY)
        self.first = {task: [] for task in SKILLS}
        self.second = {}
        self.triple = {}
        for (kind, tasks), paths in find_episodes(directories).items():
            if kind == ORIGINAL and len(tasks) == 1:
                self.first[tasks[0]] += paths
            elif kind in (CONSTRUCTED, EXECUTED):
                self.second.setdefault(tasks, []).extend(paths)
            elif kind in (TRIPLE_SECOND, TRIPLE_THIRD):
                self.triple.setdefault((tasks, kind), []).extend(paths)
        self.atomic = [
            (path, tasks[-1]) for tasks, paths in self.second.items() for path in paths
        ]
        self.atomic += [
            (path, task) for task, paths in self.first.items() for path in paths
        ]

    def __repr__(self) -> str:
        counts = {
            "first": {task: len(paths) for task, paths in self.first.items()},
            "second": {pair: len(paths) for pair, paths in self.second.items()},
            "triple": {key: len(paths) for key, paths in self.triple.items()},
        }
        return f"EpisodeSampler({counts})"

    def _choice(self, options):
        return options[int(self.rng.integers(len(options)))]

    def _pair_instruction(self, a: int, b: int) -> str:
        return self._choice(PAIR_TEMPLATES).format(a=INSTRUCTIONS[a], b=INSTRUCTIONS[b])

    def _sample_triple(self):
        if self.rng.random() < self.mixture.triple_first:
            task = self._choice(SKILLS)
            path = self._choice(self.first[task])
            rest = [other for other in SKILLS if other != task]
            if self.rng.random() < 0.5:
                rest.reverse()
            return path, compose(task, *rest)
        key = self._choice(sorted(self.triple))
        return self._choice(self.triple[key]), compose(*key[0])

    def _sample_episode(self):
        if self.mixture.triple > 0 and self.rng.random() < self.mixture.triple:
            return self._sample_triple()
        draw = self.rng.random()
        if draw < self.mixture.second:
            a, b = self._choice(sorted(self.second))
            path = self._choice(self.second[(a, b)])
            return path, self._pair_instruction(a, b)
        if draw < self.mixture.second + self.mixture.first:
            a = self._choice(SKILLS)
            path = self._choice(self.first[a])
            b = self._choice([other for other in SKILLS if other != a])
            return path, self._pair_instruction(a, b)
        path, task = self._choice(self.atomic)
        return path, INSTRUCTIONS[task]

    def sample(self, batch_size: int, horizon: int) -> tuple[list[dict], list[str]]:
        frames, instructions = [], []
        for _ in range(batch_size):
            path, instruction = self._sample_episode()
            frames.append(sample_frame(self.cache.load(path), horizon, self.rng))
            instructions.append(instruction)
        return frames, instructions
