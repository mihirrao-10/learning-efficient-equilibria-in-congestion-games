"""Common interfaces and trajectory accounting for learning dynamics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from math import isfinite, sqrt
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from efficient_equilibria.game import NetworkCongestionGame, Profile
from efficient_equilibria.tolls import MarginalExternalityToll

Schedule = Literal["round_robin", "random", "seeded_random"]
TieBreaking = Literal["first", "random", "deterministic", "seeded"]
RateSchedule = Literal["constant", "inverse_sqrt", "harmonic", "decaying"]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class AlgorithmConfig:
    """Validated controls shared by the four learning algorithms.

    Parameters that do not apply to a selected algorithm are harmless.  All
    randomness is derived from ``seed`` through one local
    :class:`numpy.random.Generator`.
    """

    horizon: int = 1_000
    seed: int = 0
    schedule: Schedule = "round_robin"
    tie_breaking: TieBreaking = "first"
    tolerance: float = 1e-9
    strict_improvement: bool = True
    learning_rate: float = 0.2
    learning_rate_schedule: RateSchedule = "constant"
    exploration_rate: float = 0.2
    exploration: float | None = None
    exploration_schedule: RateSchedule = "inverse_sqrt"
    min_exploration: float = 0.01
    q_initial: float = 0.0
    initial_profile: Profile | None = None

    def __post_init__(self) -> None:
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self.schedule not in {"round_robin", "random", "seeded_random"}:
            raise ValueError("unknown update schedule")
        if self.tie_breaking not in {"first", "random", "deterministic", "seeded"}:
            raise ValueError("unknown tie-breaking rule")
        if self.tolerance < 0 or not isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and nonnegative")
        if self.learning_rate <= 0 or not isfinite(self.learning_rate):
            raise ValueError("learning_rate must be finite and positive")
        if self.learning_rate_schedule not in {
            "constant",
            "inverse_sqrt",
            "harmonic",
            "decaying",
        }:
            raise ValueError("unknown learning_rate_schedule")
        if self.exploration is not None:
            if not 0 <= self.exploration <= 1 or not isfinite(self.exploration):
                raise ValueError("exploration must be finite and in [0, 1]")
            object.__setattr__(self, "exploration_rate", self.exploration)
        if not 0 <= self.exploration_rate <= 1 or not isfinite(self.exploration_rate):
            raise ValueError("exploration_rate must be finite and in [0, 1]")
        if self.exploration_schedule not in {"constant", "inverse_sqrt", "harmonic", "decaying"}:
            raise ValueError("unknown exploration_schedule")
        if not 0 <= self.min_exploration <= self.exploration_rate:
            raise ValueError("min_exploration must be in [0, exploration_rate]")
        if not isfinite(self.q_initial):
            raise ValueError("q_initial must be finite")
        if self.initial_profile is not None:
            object.__setattr__(self, "initial_profile", tuple(int(value) for value in self.initial_profile))


@dataclass(frozen=True, slots=True)
class TrajectoryPoint:
    """One observed joint action and its exact evaluation metrics."""

    step: int
    evaluation_rounds: int
    profile: Profile
    edge_loads: tuple[int, ...]
    true_costs: tuple[float, ...]
    toll_payments: tuple[float, ...]
    generalized_costs: tuple[float, ...]
    social_latency: float
    total_generalized_cost: float
    toll_revenue: float
    potential: float
    exploitability: float
    external_regret: tuple[float, ...]
    average_external_regret: tuple[float, ...]
    max_external_regret: float
    mean_external_regret: float
    max_average_external_regret: float
    mean_average_external_regret: float
    empirical_cce_gap: float
    action_probabilities: tuple[tuple[float, ...], ...] | None = None
    updated_agent: int | None = None
    action_changed: bool | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""

        return cast(dict[str, object], _jsonify(asdict(self)))


@dataclass(frozen=True, slots=True)
class RunResult:
    """Complete deterministic output of one learning-dynamics run."""

    algorithm: str
    config: AlgorithmConfig
    seed: int
    initial_profile: Profile
    trajectory: tuple[TrajectoryPoint, ...]
    rounds_completed: int
    termination_reason: str
    reached_pure_nash: bool
    information_assumption: str
    algorithm_state: dict[str, object] = field(default_factory=dict)

    @property
    def records(self) -> tuple[TrajectoryPoint, ...]:
        """Alias for ``trajectory`` used by experiment serializers."""

        return self.trajectory

    @property
    def final_profile(self) -> Profile:
        """Last observed pure action profile."""

        if not self.trajectory:
            return self.initial_profile
        return self.trajectory[-1].profile

    @property
    def profiles(self) -> tuple[Profile, ...]:
        """Observed action-profile series."""

        return tuple(point.profile for point in self.trajectory)

    @property
    def social_latency_series(self) -> tuple[float, ...]:
        """Instantaneous true social latency."""

        return tuple(point.social_latency for point in self.trajectory)

    @property
    def running_average_social_latency(self) -> tuple[float, ...]:
        """Play-round prefix average, with the initialization shown at step zero."""

        total = 0.0
        values: list[float] = []
        counted = 0
        for point in self.trajectory:
            if point.evaluation_rounds > counted:
                total += point.social_latency
                counted += 1
                values.append(total / counted)
            else:
                values.append(point.social_latency if counted == 0 else total / counted)
        return tuple(values)

    @property
    def exploitability_series(self) -> tuple[float, ...]:
        """Current-profile generalized-cost exploitability."""

        return tuple(point.exploitability for point in self.trajectory)

    @property
    def empirical_cce_gap_series(self) -> tuple[float, ...]:
        """Empirical CCE deviation-gap series."""

        return tuple(point.empirical_cce_gap for point in self.trajectory)

    @property
    def max_average_external_regret_series(self) -> tuple[float, ...]:
        """Maximum per-agent average external regret at each observation."""

        return tuple(point.max_average_external_regret for point in self.trajectory)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable run payload."""

        return {
            "algorithm": self.algorithm,
            "config": _jsonify(asdict(self.config)),
            "seed": self.seed,
            "initial_profile": list(self.initial_profile),
            "trajectory": [point.to_dict() for point in self.trajectory],
            "rounds_completed": self.rounds_completed,
            "termination_reason": self.termination_reason,
            "reached_pure_nash": self.reached_pure_nash,
            "information_assumption": self.information_assumption,
            "algorithm_state": _jsonify(self.algorithm_state),
        }


class LearningAlgorithm(ABC):
    """Common interface implemented by every learning rule."""

    name: str
    information_assumption: str

    @abstractmethod
    def run(
        self,
        game: NetworkCongestionGame,
        config: AlgorithmConfig | None = None,
        *,
        initial_profile: Sequence[int] | None = None,
    ) -> RunResult:
        """Run the algorithm on ``game`` with no global random state."""


class TrajectoryRecorder:
    """Compute exact online diagnostics without exposing them to learners."""

    def __init__(self, game: NetworkCongestionGame) -> None:
        self.game = game
        self.points: list[TrajectoryPoint] = []
        self.observations = 0
        self._realized = np.zeros(game.population, dtype=np.float64)
        self._fixed_action_costs = [
            np.zeros(action_count, dtype=np.float64) for action_count in game.action_counts
        ]

    def record(
        self,
        profile: Sequence[int],
        *,
        step: int,
        action_probabilities: Sequence[ArrayLike] | None = None,
        updated_agent: int | None = None,
        action_changed: bool | None = None,
        count_for_repeated_metrics: bool = True,
    ) -> TrajectoryPoint:
        """Evaluate and append one profile, including offline repeated-play metrics.

        An algorithm may expose an exogenous initialization at step zero while
        excluding it from the repeated-play distribution by passing
        ``count_for_repeated_metrics=False``.
        """

        canonical = self.game.validate_profile(profile)
        probabilities = None
        if action_probabilities is not None:
            if len(action_probabilities) != self.game.population:
                raise ValueError("one action-probability vector is required per agent")
            rows: list[tuple[float, ...]] = []
            for agent_index, row in enumerate(action_probabilities):
                array = np.asarray(row, dtype=np.float64)
                if array.shape != (self.game.action_counts[agent_index],):
                    raise ValueError("action-probability vector has the wrong shape")
                if np.any(array < 0) or not np.all(np.isfinite(array)):
                    raise ValueError("action probabilities must be finite and nonnegative")
                if not np.isclose(float(np.sum(array)), 1.0, atol=1e-9):
                    raise ValueError("action probabilities must sum to one")
                rows.append(tuple(float(value) for value in array.tolist()))
            probabilities = tuple(rows)

        true, toll, generalized = self.game.profile_costs(canonical)
        if count_for_repeated_metrics:
            self._realized += generalized
            for agent_index in range(self.game.population):
                self._fixed_action_costs[agent_index] += self.game.counterfactual_costs(
                    agent_index, canonical
                )
            self.observations += 1
        if self.observations:
            regrets = np.asarray(
                [
                    self._realized[agent_index]
                    - float(np.min(self._fixed_action_costs[agent_index]))
                    for agent_index in range(self.game.population)
                ],
                dtype=np.float64,
            )
            average_regrets = regrets / self.observations
        else:
            regrets = np.zeros(self.game.population, dtype=np.float64)
            average_regrets = regrets.copy()
        maximum_average_regret = float(np.max(average_regrets))

        point = TrajectoryPoint(
            step=step,
            evaluation_rounds=self.observations,
            profile=canonical,
            edge_loads=tuple(int(load) for load in self.game.edge_loads(canonical)),
            true_costs=tuple(float(value) for value in true),
            toll_payments=tuple(float(value) for value in toll),
            generalized_costs=tuple(float(value) for value in generalized),
            social_latency=self.game.social_latency(canonical),
            total_generalized_cost=float(np.sum(generalized)),
            toll_revenue=self.game.total_toll_revenue(canonical),
            potential=potential_value(self.game, canonical),
            exploitability=self.game.exploitability(canonical),
            external_regret=tuple(float(value) for value in regrets),
            average_external_regret=tuple(float(value) for value in average_regrets),
            max_external_regret=float(np.max(regrets)),
            mean_external_regret=float(np.mean(regrets)),
            max_average_external_regret=maximum_average_regret,
            mean_average_external_regret=float(np.mean(average_regrets)),
            empirical_cce_gap=maximum_average_regret,
            action_probabilities=probabilities,
            updated_agent=updated_agent,
            action_changed=action_changed,
        )
        self.points.append(point)
        return point


def potential_value(game: NetworkCongestionGame, profile: Sequence[int]) -> float:
    """Return the exact potential appropriate to the active edge-cost policy."""

    if isinstance(game.toll_policy, MarginalExternalityToll):
        return game.social_latency(profile)
    return game.perceived_potential(profile)


def resolve_initial_profile(
    game: NetworkCongestionGame,
    config: AlgorithmConfig,
    rng: np.random.Generator,
    override: Sequence[int] | None,
) -> Profile:
    """Resolve an explicit profile or sample one reproducibly."""

    candidate = override if override is not None else config.initial_profile
    if candidate is not None:
        return game.validate_profile(candidate)
    return tuple(int(rng.integers(action_count)) for action_count in game.action_counts)


def choose_minimizer(
    values: ArrayLike,
    rng: np.random.Generator,
    tie_breaking: TieBreaking,
    tolerance: float,
) -> int:
    """Choose an argmin with deterministic or seeded tie-breaking."""

    array = np.asarray(values, dtype=np.float64)
    minimum = float(np.min(array))
    tied = np.flatnonzero(array <= minimum + tolerance)
    if tie_breaking in {"first", "deterministic"}:
        return int(tied[0])
    return int(rng.choice(tied))


def choose_maximizer(
    values: ArrayLike,
    rng: np.random.Generator,
    tie_breaking: TieBreaking,
    tolerance: float,
) -> int:
    """Choose an argmax with deterministic or seeded tie-breaking."""

    array = np.asarray(values, dtype=np.float64)
    maximum = float(np.max(array))
    tied = np.flatnonzero(array >= maximum - tolerance)
    if tie_breaking in {"first", "deterministic"}:
        return int(tied[0])
    return int(rng.choice(tied))


def scheduled_rate(base: float, schedule: RateSchedule, step: int) -> float:
    """Evaluate a positive constant or decaying rate at one-indexed ``step``."""

    if step <= 0:
        raise ValueError("step must be positive")
    if schedule == "constant":
        return base
    if schedule in {"inverse_sqrt", "decaying"}:
        return base / sqrt(step)
    return base / step


def stable_softmax(log_weights: FloatArray) -> FloatArray:
    """Normalize log weights after subtracting their maximum."""

    shifted = log_weights - float(np.max(log_weights))
    weights = np.exp(shifted)
    return weights / float(np.sum(weights))


def one_hot_probabilities(game: NetworkCongestionGame, profile: Sequence[int]) -> tuple[tuple[float, ...], ...]:
    """Represent a pure profile as per-agent categorical distributions."""

    canonical = game.validate_profile(profile)
    rows: list[tuple[float, ...]] = []
    for agent_index, selected in enumerate(canonical):
        rows.append(
            tuple(
                1.0 if action_index == selected else 0.0
                for action_index in range(game.action_counts[agent_index])
            )
        )
    return tuple(rows)


def _jsonify(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_jsonify(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonify(item) for item in value]
    return value
