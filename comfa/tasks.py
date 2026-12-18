"""Atomic tasks of the LIBERO-Goal suite and the compositions built from them."""

import itertools
import re

TASKS = (1, 6, 2)
PAIRS = tuple(itertools.permutations(TASKS, 2))
TRIPLES = tuple(itertools.permutations(TASKS, 3))

INSTRUCTIONS = {
    1: "put the bowl on the stove",
    6: "put the cream cheese in the bowl",
    2: "put the wine bottle on top of the cabinet",
}

# (object to move, destination) used by the progress potential.
PROGRESS_TARGETS = {
    1: ("akita_black_bowl_1", "flat_stove_1_cook_region"),
    6: ("cream_cheese_1", "akita_black_bowl_1"),
    2: ("wine_bottle_1", "wooden_cabinet_1_top_side"),
}

PAIR_TEMPLATES = (
    "{a} and {b}",
    "{a}, then {b}",
    "first {a}, then {b}",
    "{a} and then {b}",
)

# LIBERO provides 50 initial states per task. Training and data collection only
# use the second half; evaluation states are stored in data/eval_states.
NUM_HELD_OUT_STATES = 24


def compose(*tasks: int) -> str:
    """Composite instruction in its canonical form: "A and B (and C)"."""
    return " and ".join(INSTRUCTIONS[task] for task in tasks)


def bddl_path(*tasks: int) -> str:
    return f"bddl/task_{'_'.join(map(str, tasks))}.bddl"


def _sections(bddl: str) -> tuple[str, str, str]:
    language = re.search(r"\(:language ([^\n]*)\)", bddl).group(1)
    objects = re.search(r"\(:obj_of_interest\n(.*?)\n  \)", bddl, re.S).group(1)
    goal = re.search(r"\(:goal\n\s*\(And (.*?)\)\n  \)", bddl, re.S).group(1)
    return language, objects, goal


def merge_bddl(bddls: list[str], instruction: str) -> str:
    """Compose task definitions that share one scene.

    The scene of the first task is kept; goals and objects of interest are the
    union over all tasks, with goals listed in execution order.
    """
    sections = [_sections(bddl) for bddl in bddls]
    objects = "\n".join(
        dict.fromkeys(line for section in sections for line in section[1].splitlines())
    )
    goals = " ".join(section[2] for section in sections)
    merged = bddls[0].replace(
        f"(:language {sections[0][0]})",
        f"(:language {instruction[0].upper() + instruction[1:]})",
    )
    merged = re.sub(
        r"\(:obj_of_interest\n.*?\n  \)",
        f"(:obj_of_interest\n{objects}\n  )",
        merged,
        flags=re.S,
    )
    return re.sub(
        r"\(:goal\n\s*\(And .*?\)\n  \)",
        f"(:goal\n    (And {goals})\n  )",
        merged,
        flags=re.S,
    )
