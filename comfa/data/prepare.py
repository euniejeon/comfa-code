"""Creates task definitions, original start states and the evaluation suite.

Usage: python -m comfa.data.prepare DATA_ROOT
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
from libero.libero import get_libero_path
from libero.libero.benchmark import get_benchmark

from comfa.suite import ORIGINAL, StartCondition, condition_name, save_suite
from comfa.tasks import (
    INSTRUCTIONS,
    NUM_HELD_OUT_STATES,
    PAIRS,
    TASKS,
    TRIPLES,
    bddl_path,
    compose,
    merge_bddl,
)

STATES = Path(__file__).resolve().parents[2] / "data" / "eval_states"
NUM_ATOMIC_TRIALS = 24
NUM_COMPOSITE_TRIALS = 50
CAPTURES_PER_STATE = 2


def write_tasks(root: Path) -> None:
    benchmark = get_benchmark("libero_goal")()
    source = Path(get_libero_path("bddl_files"))
    (root / "bddl").mkdir(parents=True, exist_ok=True)
    (root / "states").mkdir(exist_ok=True)
    bddl = {}
    for task_id in TASKS:
        task = benchmark.get_task(task_id)
        bddl[task_id] = (source / task.problem_folder / task.bddl_file).read_text()
        (root / bddl_path(task_id)).write_text(bddl[task_id])
        states = np.asarray(benchmark.get_task_init_states(task_id))
        np.save(root / f"states/original_{task_id}.npy", states)
        shutil.copy(STATES / f"task{task_id}.npy", root / f"states/eval_{task_id}.npy")
    for tasks in PAIRS + TRIPLES:
        merged = merge_bddl([bddl[task] for task in tasks], compose(*tasks))
        (root / bddl_path(*tasks)).write_text(merged)


def original_condition(tasks, states: str, state_ids, num_trials: int):
    return StartCondition(
        name=condition_name(ORIGINAL, tasks),
        kind=ORIGINAL,
        tasks=tasks,
        instruction=compose(*tasks),
        bddl=bddl_path(*tasks),
        states=states,
        state_ids=tuple(state_ids),
        num_trials=num_trials,
    )


def training_condition(root: Path, task: int, num_trials: int = 0) -> StartCondition:
    """The training half of the original initial states of one task."""
    states = f"states/original_{task}.npy"
    state_ids = range(NUM_HELD_OUT_STATES, len(np.load(root / states)))
    num_trials = num_trials or len(state_ids)
    return original_condition((task,), states, state_ids, num_trials)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    write_tasks(root)

    evaluation = []
    for tasks in [(task,) for task in INSTRUCTIONS] + list(PAIRS + TRIPLES):
        trials = NUM_ATOMIC_TRIALS if len(tasks) == 1 else NUM_COMPOSITE_TRIALS
        states = f"states/eval_{tasks[0]}.npy"
        evaluation.append(original_condition(tasks, states, range(trials), trials))
    save_suite(evaluation, root / "suites/evaluation.json")

    captures = []
    for task in TASKS:
        condition = training_condition(root, task)
        trials = CAPTURES_PER_STATE * condition.num_trials
        captures.append(training_condition(root, task, trials))
    save_suite(captures, root / "suites/captures.json")


if __name__ == "__main__":
    main()
