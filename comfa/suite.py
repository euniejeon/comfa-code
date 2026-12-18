"""Suites: lists of start conditions, stored as JSON and served as a LIBERO benchmark.

All paths inside a suite are relative to the data root, which is the directory that
contains the ``suites`` folder.
"""

import dataclasses
import json
import re
from pathlib import Path

import numpy as np
from libero.libero.benchmark import BENCHMARK_MAPPING, Benchmark, Task

ORIGINAL = "original"  # original initial states of the first task
CONSTRUCTED = "constructed"  # A complete, arm interpolated by alpha, gripper open
ARM_ONLY = "arm_only"  # original scene of B, arm moved toward the end pose of A
EXECUTED = "executed"  # A complete, exactly as reached by executing A
TRIPLE_SECOND = "triple_second"  # "A and B and C" after executing A, until B is done
TRIPLE_THIRD = "triple_third"  # "A and B and C" after executing A and B


def condition_name(kind: str, tasks: tuple[int, ...], alpha: float = 0.0) -> str:
    name = f"{kind}_{'_'.join(map(str, tasks))}"
    return f"{name}_a{round(100 * alpha):03d}" if alpha else name


def parse_condition_name(name: str) -> tuple[str, tuple[int, ...]]:
    """Inverse of :func:`condition_name`, without the alpha value."""
    match = re.fullmatch(r"([a-z_]+?)((?:_\d+)+)(?:_a\d{3})?", name)
    return match.group(1), tuple(int(task) for task in match.group(2)[1:].split("_"))


@dataclasses.dataclass(frozen=True)
class StartCondition:
    """A task, an instruction and the simulator states to start from.

    ``state_ids`` selects rows of the state file. ``num_trials`` may exceed their
    number, in which case the states are reused cyclically.
    """

    name: str
    kind: str
    tasks: tuple[int, ...]
    instruction: str
    bddl: str
    states: str
    state_ids: tuple[int, ...]
    num_trials: int
    alpha: float = 0.0
    hold_gripper: bool = False

    @property
    def goal(self) -> int:
        return self.tasks[-1]

    @property
    def family(self) -> tuple:
        return (self.kind, self.tasks)

    def state_id(self, trial: int) -> int:
        return self.state_ids[trial % len(self.state_ids)]


def save_suite(conditions: list[StartCondition], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([dataclasses.asdict(c) for c in conditions]) + "\n")


def load_suite(path) -> list[StartCondition]:
    entries = json.loads(Path(path).read_text())
    for entry in entries:
        entry["tasks"] = tuple(entry["tasks"])
        entry["state_ids"] = tuple(entry["state_ids"])
    return [StartCondition(**entry) for entry in entries]


def data_root(suite_path) -> Path:
    return Path(suite_path).resolve().parent.parent


class SuiteBenchmark(Benchmark):
    """Exposes a suite through the LIBERO benchmark interface used by RLinf."""

    suite_path: str | None = None

    def __init__(self, task_order_index: int = 0):
        super().__init__(task_order_index=task_order_index)
        self.name = "comfa"
        self.root = data_root(self.suite_path)
        self.conditions = load_suite(self.suite_path)
        self.tasks = [
            Task(
                name=c.name,
                language=c.instruction,
                problem="Libero",
                problem_folder=str(self.root),
                bddl_file=c.bddl,
                init_states_file=c.states,
            )
            for c in self.conditions
        ]
        self.n_tasks = len(self.tasks)
        self._states = []
        for c in self.conditions:
            rows = [c.state_id(trial) for trial in range(c.num_trials)]
            self._states.append(np.load(self.root / c.states)[rows])

    def get_task_init_states(self, i: int) -> np.ndarray:
        return self._states[i]


def register_suite(path: str) -> str:
    """Register the suite at ``path`` and return its benchmark name."""
    name = f"comfa:{Path(path).resolve()}".lower()
    BENCHMARK_MAPPING[name] = type("Suite", (SuiteBenchmark,), {"suite_path": path})
    return name
