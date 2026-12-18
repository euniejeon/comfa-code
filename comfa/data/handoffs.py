"""Builds handoff start states from states captured right after executing task A.

constructed   the captured scene; the arm is interpolated between the initial pose of A
              (alpha = 0) and the captured pose (alpha = 1), and the gripper is opened
arm_only      the original scene of B with the arm moved toward the captured pose
executed      the captured state itself, including a grasped object

Usage: python -m comfa.data.handoffs DATA_ROOT CAPTURE_DIR
"""

import argparse
import dataclasses
import multiprocessing
from pathlib import Path

import numpy as np
from libero.libero.envs import OffScreenRenderEnv

from comfa.data.prepare import training_condition
from comfa.suite import (
    ARM_ONLY,
    CONSTRUCTED,
    EXECUTED,
    StartCondition,
    condition_name,
    load_suite,
    save_suite,
)
from comfa.tasks import (
    INSTRUCTIONS,
    NUM_HELD_OUT_STATES,
    PAIRS,
    TASKS,
    bddl_path,
    compose,
)

ALPHAS = (0.25, 0.5, 0.75, 1.0)
SETTLE_STEPS = 15
SETTLE_ACTION = np.array([0.0] * 6 + [-1.0])
JOINT_MARGIN = 1e-3
MAX_PENETRATION = 0.004


@dataclasses.dataclass(frozen=True)
class Capture:
    """Simulator state after task A and the initial state it was reached from."""

    initial_state: np.ndarray
    state: np.ndarray


class HandoffBuilder:
    """Edits the arm configuration of simulator states and validates the result."""

    def __init__(self, bddl_file: Path):
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_file), camera_heights=32, camera_widths=32
        )
        self.env.seed(0)
        self.env.reset()
        self.robot = self.env.robots[0]
        self.arm = list(self.robot._ref_joint_pos_indexes)
        self.arm_velocity = list(self.robot._ref_joint_vel_indexes)
        self.gripper = list(self.robot._ref_gripper_joint_pos_indexes)
        self.gripper_velocity = list(self.robot._ref_gripper_joint_vel_indexes)

    @property
    def sim(self):
        return self.env.sim

    def load(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Restore a state and return its arm and gripper joint positions."""
        self.env.reset()
        self.env.set_init_state(state)
        qpos = self.sim.data.qpos
        return qpos[self.arm].copy(), qpos[self.gripper].copy()

    def subtasks(self) -> list[bool]:
        goals = self.env.env.parsed_problem["goal_state"]
        return [bool(self.env.env._eval_predicate(goal)) for goal in goals]

    def _set_arm(self, arm: np.ndarray, gripper: np.ndarray) -> None:
        model, data = self.sim.model, self.sim.data
        joints = [model.joint_name2id(name) for name in self.robot.robot_joints]
        limits = model.jnt_range[joints]
        data.qpos[self.arm] = np.clip(
            arm, limits[:, 0] + JOINT_MARGIN, limits[:, 1] - JOINT_MARGIN
        )
        data.qpos[self.gripper] = gripper
        data.qvel[self.arm_velocity] = 0.0
        data.qvel[self.gripper_velocity] = 0.0
        self.sim.forward()

    def _robot_penetrates_scene(self) -> bool:
        model, data = self.sim.model, self.sim.data

        def is_robot(geom: int) -> bool:
            name = model.body_id2name(model.geom_bodyid[geom]) or ""
            return name.startswith(("robot0_", "gripper0_"))

        return any(
            contact.dist < -MAX_PENETRATION
            and is_robot(contact.geom1) != is_robot(contact.geom2)
            for contact in data.contact[: data.ncon]
        )

    def build(self, scene, arm, gripper, expected: list[bool]):
        """Place the arm in ``scene``; None if it collides or changes the subtasks."""
        self.load(scene)
        self._set_arm(arm, gripper)
        if self._robot_penetrates_scene():
            return None
        state = np.array(self.env.get_sim_state())
        self.load(state)
        for _ in range(SETTLE_STEPS):
            self.env.step(SETTLE_ACTION)
        return state if self.subtasks() == expected else None

    def close(self) -> None:
        self.env.close()


def load_captures(root: Path, capture_dir: Path) -> dict[int, list[Capture]]:
    captures = {}
    for condition in load_suite(root / "suites/captures.json"):
        initial_states = np.load(root / condition.states)
        folder = capture_dir / "success_states" / condition.name
        captures[condition.goal] = [
            Capture(
                initial_states[condition.state_id(int(path.stem.removeprefix("trial")))],
                np.load(path),
            )
            for path in sorted(folder.glob("*.npy"))
        ]
    return captures


def build_interpolated(root: Path, kind: str, pair, captures: list[Capture]) -> dict:
    """States for every alpha, for the transition ``pair``."""
    a, b = pair
    rng = np.random.default_rng([a, b])
    scenes = np.load(root / f"states/original_{b}.npy")[NUM_HELD_OUT_STATES:]
    constructed = kind == CONSTRUCTED
    builder = HandoffBuilder(root / (bddl_path(a, b) if constructed else bddl_path(b)))
    states = {alpha: [] for alpha in ALPHAS}
    for capture in captures:
        start_arm, open_gripper = builder.load(capture.initial_state)
        end_arm, _ = builder.load(capture.state)
        scene = capture.state
        if not constructed:
            scene = scenes[int(rng.integers(len(scenes)))]
            start_arm, _ = builder.load(scene)
        for alpha in ALPHAS:
            arm = (1 - alpha) * start_arm + alpha * end_arm
            expected = [True, False] if constructed else [False]
            state = builder.build(scene, arm, open_gripper, expected)
            if state is not None:
                states[alpha].append(state)
    builder.close()
    return states


def build_executed(root: Path, pair, captures: list[Capture]) -> dict:
    builder = HandoffBuilder(root / bddl_path(*pair))
    states = []
    for capture in captures:
        builder.load(capture.state)
        if builder.subtasks() == [True, False]:
            states.append(capture.state)
    builder.close()
    return {0.0: states}


def build_conditions(job) -> list[StartCondition]:
    root, kind, pair, captures = job
    if kind == EXECUTED:
        states = build_executed(root, pair, captures)
    else:
        states = build_interpolated(root, kind, pair, captures)
    conditions = []
    for alpha, rows in states.items():
        if not rows:
            continue
        name = condition_name(kind, pair, alpha)
        np.save(root / f"states/{name}.npy", np.stack(rows))
        conditions.append(
            StartCondition(
                name=name,
                kind=kind,
                tasks=pair,
                instruction=INSTRUCTIONS[pair[1]],
                bddl=bddl_path(pair[1]) if kind == ARM_ONLY else bddl_path(*pair),
                states=f"states/{name}.npy",
                state_ids=tuple(range(len(rows))),
                num_trials=len(rows),
                alpha=alpha,
                hold_gripper=kind == EXECUTED,
            )
        )
    return conditions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    captures = load_captures(args.root, args.capture_dir)
    jobs = [
        (args.root, kind, pair, captures[pair[0]])
        for kind in (CONSTRUCTED, ARM_ONLY, EXECUTED)
        for pair in PAIRS
    ]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        conditions = [c for result in pool.map(build_conditions, jobs, 1) for c in result]
    originals = [training_condition(args.root, task) for task in TASKS]

    # PPO explores B with its atomic instruction, GRPO with the composite one.
    ppo = originals + [c for c in conditions if c.kind != EXECUTED]
    grpo = [
        dataclasses.replace(c, instruction=compose(*c.tasks))
        for c in conditions
        if c.kind != ARM_ONLY
    ]
    save_suite(ppo, args.root / "suites/ppo.json")
    save_suite(grpo, args.root / "suites/grpo.json")
    for condition in ppo + [c for c in grpo if c.kind == EXECUTED]:
        print(f"{condition.name:<28}{condition.num_trials:>4} states")


if __name__ == "__main__":
    main()
