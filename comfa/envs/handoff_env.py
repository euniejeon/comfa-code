"""LIBERO environment that starts episodes from handoff states."""

import functools
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from rlinf.envs.libero.libero_env import LiberoEnv
from rlinf.envs.utils import to_tensor

from comfa.envs.curriculum import StartStateCurriculum
from comfa.envs.grouping import HandoffGroups, PrefixBank
from comfa.envs.judge import OrderedJudge
from comfa.envs.potential import HandoffPotential
from comfa.envs.recording import EvaluationWriter, FrameBuffer
from comfa.envs.simulator import make_env
from comfa.suite import load_suite, register_suite

SETTLE_STEPS = 15
GRIPPER_OPEN = -1.0
GRIPPER_CLOSED = 1.0


class HandoffEnv(LiberoEnv):
    """Training: one episode per rollout, started from curriculum or group states.
    Evaluation: every trial of the suite is executed once.
    """

    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
        settings = OmegaConf.to_container(cfg.comfa, resolve=True)
        self.conditions = load_suite(settings["suite"])
        with open_dict(cfg):
            cfg.task_suite_name = register_suite(settings["suite"])

        self.judge = OrderedJudge(num_envs)
        self.frames = None
        self.writer = None
        self.potential = None
        self.groups = None
        self.round = 0
        self._obs = None
        if cfg.is_eval:
            self.writer = EvaluationWriter(rank=seed_offset, **settings["output"])
            self.snapshots = [[] for _ in range(num_envs)]
            if self.writer.save_episodes:
                self.frames = FrameBuffer(num_envs)
        else:
            self._init_training(settings, num_envs, seed_offset)
        super().__init__(cfg, num_envs, seed_offset, total_num_processes, worker_info)

    def _init_training(self, settings: dict, num_envs: int, rank: int) -> None:
        self.replay_dir = Path(settings["replay_dir"])
        self.frames = FrameBuffer(num_envs)
        self.potential = HandoffPotential(num_envs, **settings["potential"])
        self.curriculum = StartStateCurriculum(
            self.conditions, rank, **settings["curriculum"]
        )
        if settings.get("groups"):
            prefix = settings.get("prefix")
            self.groups = HandoffGroups(
                self.curriculum,
                num_envs,
                prefix_bank=PrefixBank(**prefix) if prefix else None,
                **settings["groups"],
            )

    def get_env_fns(self):
        return [
            functools.partial(make_env, **params) for params in self.get_env_fn_params()
        ]

    def _condition(self, env: int):
        return self.conditions[self.task_ids[env]]

    def _prefix(self, env: int):
        return self.groups.prefixes[env] if self.groups else None

    # Start states

    def update_reset_state_ids(self):
        if self.is_eval:
            return super().update_reset_state_ids()
        if self.round > 0:
            self._finish_round()
        self.curriculum.update()
        if self.groups:
            conditions, trials = self.groups.assign(self._generator, self.round)
        else:
            conditions, trials = self.curriculum.sample(self._generator, self.num_envs)
        first_ids = np.concatenate([[0], self.cumsum_trial_id_bins[:-1]])
        self.reset_state_ids = first_ids[conditions] + trials
        self.round += 1

    def _finish_round(self) -> None:
        """Record outcomes and add successful episodes to the replay buffer.

        Episodes that continued from a success prefix do not reflect the success rate
        of their start state and are left out of both.
        """
        for env in range(self.num_envs):
            if self._prefix(env) is not None:
                continue
            condition = self._condition(env)
            self.curriculum.record(condition.name, self.success_once[env])
            if self.success_once[env]:
                name = f"round{self.round:04d}_rank{self.seed_offset}_env{env:03d}.npz"
                self.frames.save(
                    env, self.replay_dir / condition.name / name, condition.instruction
                )
        self.frames.flush()
        if self.groups:
            self.groups.adapt_prefixes(self.success_once)

    # Reset

    def _restart_evaluation(self) -> None:
        self._task_success_stats = {}
        self._eval_seen_trials = set()
        self.start_idx = 0
        pool = self.reset_state_ids_all[self.seed_offset]
        self._eval_reset_pool = pool[pool >= 0].copy()
        self.update_reset_state_ids()

    def _settle(self, env_idx: np.ndarray):
        """Let the scene settle, keeping grasped objects in the gripper."""
        actions = np.zeros((len(env_idx), 7))
        actions[:, -1] = GRIPPER_OPEN
        holding = np.array([self._condition(env).hold_gripper for env in env_idx])
        actions[holding, -1] = GRIPPER_CLOSED
        for _ in range(SETTLE_STEPS):
            observations, _, _, infos = self.env.step(actions, env_idx)
        if holding.any():
            envs = env_idx[holding]
            self.env.set_init_state(self._get_reset_states(envs), envs)
            observations, _, _, infos = self.env.step(actions, env_idx)
        return list(observations), infos

    def _restore_prefixes(self, env_idx: np.ndarray, observations: list) -> None:
        for index, env in enumerate(env_idx):
            prefix = self._prefix(env)
            if prefix is not None and prefix.state is not None:
                observations[index] = self.env.set_init_state([prefix.state], [env])[0]

    def reset(self, env_idx=None, reset_state_ids=None):
        env_idx = np.arange(self.num_envs) if env_idx is None else np.asarray(env_idx)
        if self.is_start:
            if self.is_eval:
                self._restart_evaluation()
            reset_state_ids = self.reset_state_ids
            self._is_start = False

        self._reconfigure(reset_state_ids, env_idx)
        observations, infos = self._settle(env_idx)
        self._restore_prefixes(env_idx, observations)

        if self.current_raw_obs is None:
            self.current_raw_obs = [None] * self.num_envs
        self.judge.reset(env_idx)
        for env, obs, info in zip(env_idx, observations, infos):
            self.current_raw_obs[env] = obs
            if self.potential:
                self.potential.reset(env, self._condition(env), obs, info)
            if self.writer:
                self.snapshots[env] = []
        if self.frames:
            self.frames.clear(env_idx)

        obs = self._wrap_obs(self.current_raw_obs)
        self._reset_metrics(env_idx)
        for env in env_idx:
            if self._prefix(env) is not None:
                self._elapsed_steps[env] = self._prefix(env).step
        return obs, {}

    # Interaction

    def _wrap_obs(self, obs_list):
        self._obs = super()._wrap_obs(obs_list)
        if self.groups:
            key = np.stack([self.groups.group_ids, self.potential.maximum], axis=1)
            self._obs["group_key"] = torch.from_numpy(key.astype(np.float32))
        return self._obs

    def step(self, actions=None, auto_reset=True):
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().numpy()
        if self.frames:
            self.frames.append(self._obs, actions, ~self.success_once)

        self._elapsed_steps += 1
        observations, _, _, infos = self.env.step(actions)
        self.current_raw_obs = observations
        subtasks = [info["subtasks"] for info in infos]
        within_budget = self.elapsed_steps <= self.cfg.max_episode_steps
        success = self.judge.update(subtasks, self.elapsed_steps) & within_budget
        truncations = self.elapsed_steps >= self.cfg.max_episode_steps

        if self.potential:
            conditions = [self._condition(env) for env in range(self.num_envs)]
            self.potential.update(conditions, observations, subtasks, within_budget)
        if self.writer and self.writer.save_success_states:
            self._write_success_states(success & ~self.success_once)

        obs = self._wrap_obs(observations)
        reward = self._calc_step_reward(success)
        infos = self._record_metrics(reward, success, {})
        if self.ignore_terminations:
            infos["episode"]["success_at_end"] = to_tensor(success)
            success = np.zeros_like(success)
        return obs, to_tensor(reward), to_tensor(success), to_tensor(truncations), infos

    def chunk_step(self, chunk_actions):
        if self.writer and self.writer.save_snapshots:
            for env, state in enumerate(self.env.get_env_attr("full_state")):
                self.snapshots[env].append((int(self.elapsed_steps[env]), state))
        obs, rewards, terminations, truncations, infos = super().chunk_step(chunk_actions)
        if self.potential:
            ended = (terminations | truncations).any(dim=1).numpy()
            shaping = self.potential.chunk_shaping(ended)
            rewards[:, -1] += torch.as_tensor(shaping, dtype=rewards.dtype)
        return obs, rewards, terminations, truncations, infos

    # Evaluation output

    def _write_success_states(self, new_success: np.ndarray) -> None:
        envs = np.flatnonzero(new_success)
        if len(envs) == 0:
            return
        for env, state in zip(envs, self.env.get_env_attr("flat_state", envs)):
            self.writer.write_success_state(
                self._condition(env).name, int(self.trial_ids[env]), state
            )

    def _handle_eval_auto_reset(self, dones, _final_obs, infos):
        for env in np.flatnonzero(dones):
            trial = (int(self.task_ids[env]), int(self.trial_ids[env]))
            if trial not in self._eval_seen_trials:
                self._write_episode(env)
        if self.frames:
            self.frames.flush()
        return super()._handle_eval_auto_reset(dones, _final_obs, infos)

    def _write_episode(self, env: int) -> None:
        condition = self._condition(env)
        trial = int(self.trial_ids[env])
        success = bool(self.success_once[env])
        steps = self.success_episode_len if success else self.elapsed_steps
        self.writer.write_outcome(
            condition.name,
            trial,
            success,
            int(steps[env]),
            self.judge.first_done[env, : len(condition.tasks)].tolist(),
        )
        if not success:
            return
        if self.writer.save_episodes:
            self.writer.write_frames(
                self.frames, env, condition.name, trial, condition.instruction
            )
        if self.writer.save_snapshots:
            self.writer.write_snapshots(
                condition.name, trial, int(steps[env]), self.snapshots[env]
            )
