"""Suites for collecting successful episodes with the current policy.

relabeled       constructed handoffs and original scenes, atomic instruction of B
transitions     executed handoffs A -> B, "A and B"
triple_second   executed handoffs A -> B, "A and B and C"
triple_third    states reached by triple_second, "A and B and C"
prefix_search   executed handoffs of the bottleneck transitions

Usage: python -m comfa.data.collection NAME DATA_ROOT
"""

import argparse
import dataclasses
from pathlib import Path

import numpy as np

from comfa.data.prefix_bank import solved_states
from comfa.data.prepare import training_condition
from comfa.suite import (
    CONSTRUCTED,
    EXECUTED,
    TRIPLE_SECOND,
    TRIPLE_THIRD,
    StartCondition,
    condition_name,
    load_suite,
    save_suite,
)
from comfa.tasks import INSTRUCTIONS, TASKS, TRIPLES, bddl_path, compose

TRIALS_PER_HANDOFF = 320
TRIALS_PER_ORIGINAL = 700
TRIALS_PER_TRANSITION = 288
TRIALS_PER_TRIPLE = 144
PASSES_PER_STATE = 2
BOTTLENECK_PAIRS = ((1, 2), (2, 6), (1, 6))
SEARCH_REPEATS = (8, 16, 32)


def handoffs(root: Path, kind: str) -> list[StartCondition]:
    return [c for c in load_suite(root / "suites/grpo.json") if c.kind == kind]


def relabeled(root: Path) -> list[StartCondition]:
    suite = [training_condition(root, task, TRIALS_PER_ORIGINAL) for task in TASKS]
    for condition in handoffs(root, CONSTRUCTED):
        suite.append(
            dataclasses.replace(
                condition,
                instruction=INSTRUCTIONS[condition.goal],
                num_trials=TRIALS_PER_HANDOFF,
            )
        )
    return suite


def transitions(root: Path) -> list[StartCondition]:
    return [
        dataclasses.replace(condition, num_trials=TRIALS_PER_TRANSITION)
        for condition in handoffs(root, EXECUTED)
    ]


def triple_second(root: Path) -> list[StartCondition]:
    executed = {condition.tasks: condition for condition in handoffs(root, EXECUTED)}
    return [
        dataclasses.replace(
            executed[triple[:2]],
            name=condition_name(TRIPLE_SECOND, triple),
            kind=TRIPLE_SECOND,
            tasks=triple,
            instruction=compose(*triple),
            num_trials=TRIALS_PER_TRIPLE,
        )
        for triple in TRIPLES
    ]


def triple_third(root: Path, reached: Path) -> list[StartCondition]:
    suite = []
    for triple in TRIPLES:
        folder = reached / "success_states" / condition_name(TRIPLE_SECOND, triple)
        paths = sorted(folder.glob("*.npy"))
        if not paths:
            continue
        name = condition_name(TRIPLE_THIRD, triple)
        np.save(root / f"states/{name}.npy", np.stack([np.load(p) for p in paths]))
        suite.append(
            StartCondition(
                name=name,
                kind=TRIPLE_THIRD,
                tasks=triple,
                instruction=compose(*triple),
                bddl=bddl_path(*triple),
                states=f"states/{name}.npy",
                state_ids=tuple(range(len(paths))),
                num_trials=PASSES_PER_STATE * len(paths),
                hold_gripper=True,
            )
        )
    return suite


def prefix_search(root: Path, search_dir: Path, round_index: int):
    """Later rounds retry the states without a successful rollout more often."""
    solved = solved_states(root, search_dir)
    suite = []
    for condition in handoffs(root, EXECUTED):
        if condition.tasks not in BOTTLENECK_PAIRS:
            continue
        state_ids = tuple(
            i for i in condition.state_ids if i not in solved.get(condition.tasks, {})
        )
        if state_ids:
            trials = SEARCH_REPEATS[round_index - 1] * len(state_ids)
            suite.append(
                dataclasses.replace(condition, state_ids=state_ids, num_trials=trials)
            )
    return suite


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="name", required=True)
    for name in ("relabeled", "transitions", "triple_second"):
        subparsers.add_parser(name).add_argument("root", type=Path)
    third = subparsers.add_parser("triple_third")
    third.add_argument("root", type=Path)
    third.add_argument("reached", type=Path, help="output of the triple_second run")
    search = subparsers.add_parser("prefix_search")
    search.add_argument("root", type=Path)
    search.add_argument("search_dir", type=Path, help="parent folder of all rounds")
    search.add_argument("round_index", type=int, choices=(1, 2, 3))
    args = vars(parser.parse_args())

    name, root = args.pop("name"), args["root"]
    suite = globals()[name](**args)
    suffix = f"_round{args['round_index']}" if name == "prefix_search" else ""
    save_suite(suite, root / f"suites/{name}{suffix}.json")
    print(f"{name}: {len(suite)} conditions, {sum(c.num_trials for c in suite)} trials")


if __name__ == "__main__":
    main()
