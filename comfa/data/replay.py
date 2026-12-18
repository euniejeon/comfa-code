"""Initializes the replay buffer of an RL run with collected episodes.

The episodes are numbered in random order, so that newer episodes of the run replace
them uniformly.

Usage: python -m comfa.data.replay EPISODE_DIR [EPISODE_DIR ...] --output DIR
"""

import argparse
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = [path for d in args.episodes for path in sorted(d.resolve().glob("*/*.npz"))]
    random.Random(0).shuffle(paths)
    for index, path in enumerate(paths):
        folder = args.output / path.parent.name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"round0000_{index:06d}.npz").symlink_to(path)
    print(f"{len(paths)} episodes")


if __name__ == "__main__":
    main()
