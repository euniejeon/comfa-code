"""Prints success rates of an evaluation.

Usage: python -m comfa.summarize OUTPUT_DIR
"""

import argparse
import json
from pathlib import Path

from comfa.suite import parse_condition_name

LEVELS = {1: "atomic", 2: "two-task", 3: "three-task"}


def read_episodes(output_dir) -> list[dict]:
    return [
        json.loads(line)
        for path in sorted(Path(output_dir).glob("episodes_rank*.jsonl"))
        for line in path.read_text().splitlines()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir")
    episodes = read_episodes(parser.parse_args().output_dir)

    outcomes: dict[tuple[int, ...], list[bool]] = {}
    for episode in episodes:
        _, tasks = parse_condition_name(episode["condition"])
        outcomes.setdefault(tasks, []).append(episode["success"])

    for length, level in LEVELS.items():
        rates = []
        for tasks in sorted(key for key in outcomes if len(key) == length):
            successes = outcomes[tasks]
            rates.append(100 * sum(successes) / len(successes))
            label = " -> ".join(map(str, tasks))
            print(f"{label:<12} {sum(successes):>3}/{len(successes)}  {rates[-1]:5.1f}%")
        if rates:
            print(f"{level} average: {sum(rates) / len(rates):.1f}%\n")


if __name__ == "__main__":
    main()
