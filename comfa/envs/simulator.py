"""LIBERO simulator with subtask predicates and exact state restoration."""

import mujoco
import numpy as np
from libero.libero.envs import OffScreenRenderEnv

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
SITE_NAMES = ("flat_stove_1_cook_region", "wooden_cabinet_1_top_side")


class SubtaskRenderEnv(OffScreenRenderEnv):
    """Reports one predicate per subtask and the goal sites used by the potential."""

    def step(self, action):
        obs, reward, done, info = super().step(action)
        info["subtasks"] = [
            bool(self.env._eval_predicate(predicate))
            for predicate in self.env.parsed_problem["goal_state"]
        ]
        info["sites"] = {
            name: np.array(self.sim.data.get_site_xpos(name)) for name in SITE_NAMES
        }
        return obs, reward, done, info

    @property
    def _mujoco(self):
        return self.sim.model._model, self.sim.data._data

    @property
    def full_state(self) -> dict:
        """Integration state plus the gripper command accumulated by robosuite."""
        model, data = self._mujoco
        state = np.empty(mujoco.mj_stateSize(model, STATE_SPEC))
        mujoco.mj_getState(model, data, state, STATE_SPEC)
        return {
            "state": state,
            "gripper": [np.array(r.gripper.current_action) for r in self.robots],
        }

    @property
    def flat_state(self) -> np.ndarray:
        return self.get_sim_state()

    def set_init_state(self, init_state):
        """Accepts a flattened state or the output of :attr:`full_state`."""
        if not isinstance(init_state, dict):
            return super().set_init_state(init_state)
        model, data = self._mujoco
        mujoco.mj_setState(model, data, init_state["state"], STATE_SPEC)
        mujoco.mj_forward(model, data)
        for robot, command in zip(self.robots, init_state["gripper"]):
            robot.gripper.current_action = np.array(command)
            robot.controller.update(force=True)
        self.check_success()
        self._post_process()
        self._update_observables(force=True)
        return self.env._get_observations()


def make_env(seed: int, **kwargs) -> SubtaskRenderEnv:
    """Entry point of the simulator processes started by RLinf."""
    import rlinf.envs.libero.venv as venv

    # RLinf rebuilds the simulator through this name when the task changes.
    venv.OffScreenRenderEnv = SubtaskRenderEnv
    env = SubtaskRenderEnv(**kwargs)
    env.seed(seed)
    return env
