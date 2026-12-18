"""Reading and relabeling of successful episodes collected by the policy."""

from pathlib import Path

import numpy as np
import torch

from comfa.suite import parse_condition_name


def find_episodes(directories) -> dict[tuple[str, tuple[int, ...]], list[Path]]:
    """Group the episodes below ``directories`` by start kind and task sequence."""
    episodes = {}
    for directory in directories:
        for folder in sorted(Path(directory).iterdir()):
            files = sorted(folder.glob("*.npz"))
            if files:
                key = parse_condition_name(folder.name)
                episodes.setdefault(key, []).extend(files)
    return episodes


class EpisodeCache:
    """Keeps recently used episodes in memory."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._episodes = {}

    def load(self, path) -> dict:
        if path not in self._episodes:
            if len(self._episodes) >= self.capacity:
                for key in list(self._episodes)[: self.capacity // 4]:
                    del self._episodes[key]
            with np.load(path) as data:
                self._episodes[path] = {key: data[key] for key in data.files}
        return self._episodes[path]


def sample_frame(episode: dict, horizon: int, rng: np.random.Generator) -> dict:
    """Draw one observation with its action chunk, padded by the last action."""
    length = len(episode["actions"])
    start = int(rng.integers(length))
    steps = np.minimum(np.arange(start, start + horizon), length - 1)
    return {
        "observation/image": episode["image"][start],
        "observation/wrist_image": episode["wrist_image"][start],
        "observation/state": episode["state"][start],
        "actions": episode["actions"][steps],
    }


def collate(model, frames: list[dict], instructions: list[str]):
    """Convert frames to the observation and action format of the policy."""
    from openpi.models.model import Observation

    batch = {
        key: torch.from_numpy(np.stack([frame[key] for frame in frames]))
        for key in frames[0]
    }
    batch["prompt"] = instructions
    inputs = model.input_transform(batch, transpose=False)
    actions = inputs.pop("actions")
    return Observation.from_dict(inputs), actions
