"""Storage of rollouts collected by the policy."""

import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

NUM_WRITERS = 8


def write_episode(frames: list[tuple], path: Path, instruction: str) -> None:
    images, wrist_images, states, actions = map(np.stack, zip(*frames))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with open(temporary, "wb") as file:
        np.savez_compressed(
            file,
            image=images,
            wrist_image=wrist_images,
            state=states,
            actions=actions,
            instruction=instruction,
        )
    temporary.replace(path)


class FrameBuffer:
    """Observations and actions of the running episode of every environment."""

    def __init__(self, num_envs: int):
        self.frames = [[] for _ in range(num_envs)]
        self.writers = ThreadPoolExecutor(NUM_WRITERS)
        self.pending = []

    def clear(self, env_idx) -> None:
        for env in env_idx:
            self.frames[env] = []

    def append(self, obs: dict, actions: np.ndarray, active: np.ndarray) -> None:
        images = obs["main_images"].numpy()
        wrist_images = obs["wrist_images"].numpy()
        states = obs["states"].numpy()
        for env in np.flatnonzero(active):
            self.frames[env].append(
                (
                    images[env],
                    wrist_images[env],
                    states[env],
                    np.array(actions[env], dtype=np.float32),
                )
            )

    def save(self, env: int, path: Path, instruction: str) -> None:
        """Write the episode in the background; see :meth:`flush`."""
        self.pending.append(
            self.writers.submit(write_episode, self.frames[env], path, instruction)
        )

    def flush(self) -> None:
        for task in self.pending:
            task.result()
        self.pending = []


class EvaluationWriter:
    """Writes the outcome of every episode and, on request, its data.

    episodes_rank*.jsonl    one line per episode
    episodes/               frames of successful episodes
    success_states/         simulator state at the moment of success
    snapshots/              simulator states at every chunk of successful episodes
    """

    def __init__(
        self,
        output_dir: str,
        rank: int,
        save_episodes: bool = False,
        save_success_states: bool = False,
        save_snapshots: bool = False,
    ):
        self.root = Path(output_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.log = self.root / f"episodes_rank{rank}.jsonl"
        self.log.write_text("")
        self.save_episodes = save_episodes
        self.save_success_states = save_success_states
        self.save_snapshots = save_snapshots

    def _path(self, folder: str, condition: str, trial: int, suffix: str) -> Path:
        path = self.root / folder / condition / f"trial{trial:05d}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def write_outcome(self, condition, trial, success, steps, first_done) -> None:
        entry = {
            "condition": condition,
            "trial": trial,
            "success": success,
            "steps": steps,
            "first_done": first_done,
        }
        with open(self.log, "a") as file:
            file.write(json.dumps(entry) + "\n")

    def write_frames(self, frames, env, condition, trial, instruction) -> None:
        path = self._path("episodes", condition, trial, ".npz")
        frames.save(env, path, instruction)

    def write_success_state(self, condition, trial, state) -> None:
        np.save(self._path("success_states", condition, trial, ".npy"), state)

    def write_snapshots(self, condition, trial, success_step, snapshots) -> None:
        path = self._path("snapshots", condition, trial, ".pkl")
        with open(path, "wb") as file:
            pickle.dump({"success_step": success_step, "snapshots": snapshots}, file)
