"""Start-state curriculum over constructed handoff states."""

import json
from pathlib import Path

import numpy as np

from comfa.suite import ORIGINAL, StartCondition

MIN_EPISODES = 8


def write_json(path: Path, content) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content))
    temporary.replace(path)


class StartStateCurriculum:
    """Tracks success rates and decides which start conditions are sampled.

    Conditions of one family are ordered by alpha; each becomes available once the
    success rate of the previous one reaches ``threshold``. Available conditions are
    weighted by max(p * (1 - p), floor), and the original scenes receive a fixed share.
    Outcomes are exchanged between environment workers through ``state_dir``.
    """

    def __init__(
        self,
        conditions: list[StartCondition],
        rank: int,
        state_dir: str,
        window: int,
        threshold: float,
        floor: float,
        original_share: float,
        prior: str | None = None,
    ):
        self.conditions = conditions
        self.names = [c.name for c in conditions]
        self.rank = rank
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.window = window
        self.threshold = threshold
        self.floor = floor
        self.original_share = original_share
        prior_counts = json.loads(Path(prior).read_text()) if prior else {}
        self.prior = {n: prior_counts[n] for n in self.names if n in prior_counts}
        self.history: dict[str, list[bool]] = {}
        self.available: set[str] = set()
        self.success_rate = {name: 0.5 for name in self.names}

        self.families: dict[tuple, list[StartCondition]] = {}
        for condition in conditions:
            if condition.kind != ORIGINAL:
                self.families.setdefault(condition.family, []).append(condition)
        for family in self.families.values():
            family.sort(key=lambda c: c.alpha)

    def record(self, name: str, success: bool) -> None:
        outcomes = self.history.setdefault(name, [])
        outcomes.append(bool(success))
        del outcomes[: -self.window]

    def update(self) -> None:
        """Share the recorded outcomes and refresh rates and available conditions."""
        if self.history:
            write_json(self.state_dir / f"rank{self.rank}.json", self.history)
        successes = dict.fromkeys(self.names, 0.0)
        episodes = dict.fromkeys(self.names, 0.0)
        for name, (count, total) in self.prior.items():
            successes[name] += count
            episodes[name] += total
        for path in self.state_dir.glob("rank*.json"):
            for name, outcomes in json.loads(path.read_text()).items():
                successes[name] += sum(outcomes)
                episodes[name] += len(outcomes)
        self.success_rate = {
            name: successes[name] / episodes[name] if episodes[name] else 0.5
            for name in self.names
        }
        for family in self.families.values():
            for index, condition in enumerate(family):
                if index and condition.name not in self.available:
                    previous = family[index - 1].name
                    if (
                        episodes[previous] < MIN_EPISODES
                        or self.success_rate[previous] < self.threshold
                    ):
                        break
                self.available.add(condition.name)

    def weight(self, name: str) -> float:
        rate = self.success_rate[name]
        return max(rate * (1 - rate), self.floor)

    def probabilities(self) -> np.ndarray:
        weights = np.zeros(len(self.conditions))
        original = np.zeros(len(self.conditions))
        for index, condition in enumerate(self.conditions):
            if condition.kind == ORIGINAL:
                original[index] = 1.0
            elif condition.name in self.available:
                weights[index] = self.weight(condition.name)
        probabilities = (1 - self.original_share) * weights / weights.sum()
        probabilities += self.original_share * original / original.sum()
        return probabilities / probabilities.sum()

    def sample(
        self, rng: np.random.Generator, size: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``size`` pairs of condition index and trial index."""
        indices = rng.choice(len(self.conditions), size=size, p=self.probabilities())
        num_trials = np.array([c.num_trials for c in self.conditions])
        return indices, rng.integers(0, num_trials[indices])
