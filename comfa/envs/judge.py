"""Success criterion for ordered composite tasks."""

import numpy as np

MAX_SUBTASKS = 3
NEVER = -1


class OrderedJudge:
    """Success requires all subtasks to hold, first reached in the instructed order."""

    def __init__(self, num_envs: int):
        self.first_done = np.full((num_envs, MAX_SUBTASKS), NEVER, dtype=np.int64)

    def reset(self, env_idx) -> None:
        self.first_done[env_idx] = NEVER

    def update(self, subtasks, steps: np.ndarray) -> np.ndarray:
        """Record the current predicates and return the success flag of every env."""
        success = np.zeros(len(subtasks), dtype=bool)
        for env, done in enumerate(subtasks):
            first = self.first_done[env, : len(done)]
            first[np.asarray(done) & (first == NEVER)] = steps[env]
            success[env] = all(done) and bool(np.all(np.diff(first) >= 0))
        return success
