"""Keeps efficient successful episodes.

An episode is dropped if it is much longer than the median of its transition or if it
opens and closes the gripper more often than most episodes of that transition.

Usage: python -m comfa.data.filter COLLECTION_DIR [COLLECTION_DIR ...] --output DIR
"""

import argparse
from pathlib import Path

import numpy as np

from comfa.sft.episodes import find_episodes

MAX_RELATIVE_LENGTH = 1.5
MIN_GRIPPER_LIMIT = 4
GRIPPER_PERCENTILE = 90


def gripper_changes(actions: np.ndarray) -> int:
    commands = np.sign(actions[:, -1])
    return int(np.count_nonzero(np.diff(commands[commands != 0])))


def select(paths: list[Path]) -> list[Path]:
    """Filter the episodes of one transition relative to each other."""
    actions = [np.load(path)["actions"] for path in paths]
    lengths = np.array([len(a) for a in actions])
    changes = np.array([gripper_changes(a) for a in actions])
    limit = max(MIN_GRIPPER_LIMIT, int(np.percentile(changes, GRIPPER_PERCENTILE)))
    keep = (lengths <= MAX_RELATIVE_LENGTH * np.median(lengths)) & (changes <= limit)
    return [path for path, kept in zip(paths, keep) if kept]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collections", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    episodes = find_episodes(c.resolve() / "episodes" for c in args.collections)
    for paths in episodes.values():
        kept = select(paths)
        folder = args.output / paths[0].parent.name
        folder.mkdir(parents=True, exist_ok=True)
        for index, path in enumerate(kept):
            (folder / f"episode{index:05d}.npz").symlink_to(path)
        print(f"{folder.name}: kept {len(kept)} of {len(paths)} episodes")


if __name__ == "__main__":
    main()
