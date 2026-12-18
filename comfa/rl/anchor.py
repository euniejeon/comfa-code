"""SFT anchor: relabeled self-collected successes that regularize the RL update."""

from pathlib import Path

import numpy as np
import torch

from comfa.sft.episodes import EpisodeCache, collate, sample_frame
from comfa.suite import CONSTRUCTED, EXECUTED, ORIGINAL, parse_condition_name
from comfa.tasks import INSTRUCTIONS, PAIR_TEMPLATES, TASKS

REFRESH_INTERVAL = 4
CACHE_CAPACITY = 600
SCALE_DECAY = 0.9


class AnchorBuffer:
    """Samples frames whose instruction is rewritten to a composite one.

    Half of a batch shows the first subtask (original scenes of A, relabeled
    "A and B" with a random B), the other half the second (handoff states A -> B).
    Only the most recent ``max_episodes`` episodes are used; file names start with the
    rollout round.
    """

    def __init__(self, replay_dir: str, batch_size: int, max_episodes: int, rank: int):
        self.replay_dir = Path(replay_dir)
        self.batch_size = batch_size
        self.max_episodes = max_episodes
        self.rank = rank
        self.num_batches = 0
        self.first: dict[int, list[Path]] = {}
        self.second: dict[tuple[int, int], list[Path]] = {}
        self.cache = EpisodeCache(CACHE_CAPACITY)

    def refresh(self) -> None:
        files = sorted(self.replay_dir.glob("*/*.npz"), key=lambda path: path.name)
        self.first, self.second = {}, {}
        for path in files[-self.max_episodes :]:
            kind, tasks = parse_condition_name(path.parent.name)
            if kind == ORIGINAL:
                self.first.setdefault(tasks[0], []).append(path)
            elif kind in (CONSTRUCTED, EXECUTED):
                self.second.setdefault(tasks, []).append(path)

    def _draw(self, episodes: dict, rng: np.random.Generator, count: int) -> list:
        keys = sorted(episodes)
        draws = []
        for _ in range(count):
            key = keys[int(rng.integers(len(keys)))]
            paths = episodes[key]
            draws.append((key, paths[int(rng.integers(len(paths)))]))
        return draws

    def sample(self, horizon: int) -> tuple[list[dict], list[str]]:
        rng = np.random.default_rng(int(1e6 * (2 + self.rank)) + self.num_batches)
        if self.num_batches % REFRESH_INTERVAL == 0:
            self.refresh()
        self.num_batches += 1

        num_first = self.batch_size // 2
        draws = self._draw(self.first, rng, num_first)
        draws += self._draw(self.second, rng, self.batch_size - num_first)
        frames, instructions = [], []
        for key, path in draws:
            frames.append(sample_frame(self.cache.load(path), horizon, rng))
            if isinstance(key, tuple):
                a, b = key
            else:
                a = key
                others = [task for task in sorted(TASKS) if task != a]
                b = others[int(rng.integers(len(others)))]
            template = PAIR_TEMPLATES[int(rng.integers(len(PAIR_TEMPLATES)))]
            instructions.append(template.format(a=INSTRUCTIONS[a], b=INSTRUCTIONS[b]))
        return frames, instructions


class AnchorLoss:
    """Flow-matching loss weighted by c * (1 - c), with confidence c = exp(-d / scale)."""

    def __init__(self, buffer: AnchorBuffer):
        self.buffer = buffer
        self.scale = None

    def sample(self, model):
        frames, instructions = self.buffer.sample(int(model.config.action_horizon))
        return collate(model, frames, instructions)

    def __call__(self, distances: torch.Tensor) -> torch.Tensor:
        detached = distances.detach()
        mean = float(detached.mean())
        if self.scale is None:
            self.scale = mean
        else:
            self.scale = SCALE_DECAY * self.scale + (1 - SCALE_DECAY) * mean
        confidence = torch.exp(-detached / max(self.scale, 1e-6))
        weights = confidence * (1 - confidence)
        weights = weights / weights.mean().clamp(min=1e-8)
        return (weights * distances).mean()
