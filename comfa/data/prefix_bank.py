"""Collects the successful rollouts of the prefix search.

Usage: python -m comfa.data.prefix_bank DATA_ROOT SEARCH_DIR
"""

import argparse
import json
from pathlib import Path

from comfa.suite import load_suite


def solved_states(root: Path, search_dir: Path) -> dict[tuple[int, int], dict]:
    """Map every transition and start state to its successful rollouts."""
    solved = {}
    for output_dir in sorted(search_dir.glob("round*")):
        suite = root / f"suites/prefix_search_{output_dir.name}.json"
        for condition in load_suite(suite):
            folder = output_dir / "snapshots" / condition.name
            for path in sorted(folder.glob("*.pkl")):
                trial = int(path.stem.removeprefix("trial"))
                states = solved.setdefault(condition.tasks, {})
                rollouts = states.setdefault(condition.state_id(trial), [])
                rollouts.append(str(path.relative_to(search_dir)))
    return solved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("search_dir", type=Path)
    args = parser.parse_args()
    solved = solved_states(args.root, args.search_dir)
    bank = {f"{a}_{b}": states for (a, b), states in sorted(solved.items())}
    (args.search_dir / "bank.json").write_text(json.dumps(bank))
    for pair, states in bank.items():
        print(f"{pair}: {len(states)} states, {sum(map(len, states.values()))} rollouts")


if __name__ == "__main__":
    main()
