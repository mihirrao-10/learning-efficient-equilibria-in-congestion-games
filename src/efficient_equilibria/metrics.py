"""Trajectory metrics for repeated play in finite congestion games.

Regret and coarse-correlated-equilibrium (CCE) quantities always use agents'
generalized private costs.  Social-latency helpers continue to exclude tolls.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from efficient_equilibria.game import NetworkCongestionGame, Profile

FloatArray = NDArray[np.float64]


def running_average(values: ArrayLike) -> FloatArray:
    """Return prefix averages of a one-dimensional numeric sequence."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("running_average expects a one-dimensional sequence")
    if array.size == 0:
        return array.copy()
    denominators = np.arange(1, array.size + 1, dtype=np.float64)
    return np.cumsum(array, dtype=np.float64) / denominators


def social_latency_trajectory(
    game: NetworkCongestionGame, trajectory: Sequence[Sequence[int]]
) -> FloatArray:
    """Return true social latency at every observed profile."""

    profiles = _validate_trajectory(game, trajectory)
    return np.asarray([game.social_latency(profile) for profile in profiles], dtype=np.float64)


def running_average_social_latency(
    game: NetworkCongestionGame, trajectory: Sequence[Sequence[int]]
) -> FloatArray:
    """Return the prefix average of true social latency."""

    return running_average(social_latency_trajectory(game, trajectory))


def exploitability_trajectory(
    game: NetworkCongestionGame,
    trajectory: Sequence[Sequence[int]],
    *,
    tolerance: float = 1e-12,
) -> FloatArray:
    """Return perceived-game pure-strategy exploitability at every profile."""

    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")
    profiles = _validate_trajectory(game, trajectory)
    return np.asarray(
        [game.exploitability(profile, tolerance=tolerance) for profile in profiles],
        dtype=np.float64,
    )


def external_regret_trajectory(
    game: NetworkCongestionGame, trajectory: Sequence[Sequence[int]]
) -> FloatArray:
    """Return cumulative external regret for every prefix and every agent.

    Entry ``[t, i]`` is player ``i``'s cumulative realized generalized cost
    through round ``t`` minus the cumulative cost of its best fixed path over
    the same observed opponent profiles.  The learner need not have had access
    to these counterfactual costs; this function is an offline evaluator.
    """

    profiles = _validate_trajectory(game, trajectory)
    horizon = len(profiles)
    regrets = np.zeros((horizon, game.population), dtype=np.float64)
    if horizon == 0:
        return regrets

    realized_cumulative = np.zeros(game.population, dtype=np.float64)
    fixed_cumulative = [
        np.zeros(action_count, dtype=np.float64) for action_count in game.action_counts
    ]
    for round_index, profile in enumerate(profiles):
        generalized = game.profile_costs(profile)[2]
        realized_cumulative += generalized
        for agent_index in range(game.population):
            fixed_cumulative[agent_index] += game.counterfactual_costs(agent_index, profile)
            regrets[round_index, agent_index] = (
                realized_cumulative[agent_index]
                - float(np.min(fixed_cumulative[agent_index]))
            )
    return regrets


def external_regret(
    game: NetworkCongestionGame, trajectory: Sequence[Sequence[int]]
) -> FloatArray:
    """Return each agent's cumulative external regret over a nonempty trajectory."""

    regrets = external_regret_trajectory(game, trajectory)
    if regrets.shape[0] == 0:
        raise ValueError("external regret is undefined for an empty trajectory")
    return np.asarray(regrets[-1], dtype=np.float64).copy()


def average_external_regret_trajectory(
    game: NetworkCongestionGame, trajectory: Sequence[Sequence[int]]
) -> FloatArray:
    """Return per-round external regret for every prefix and agent."""

    regrets = external_regret_trajectory(game, trajectory)
    if regrets.shape[0] == 0:
        return regrets
    rounds = np.arange(1, regrets.shape[0] + 1, dtype=np.float64)[:, np.newaxis]
    return regrets / rounds


def empirical_cce_deviation_gaps(
    game: NetworkCongestionGame, trajectory: Sequence[Sequence[int]]
) -> FloatArray:
    """Return each player's cost-based deviation gap under the empirical law.

    The vector is exactly cumulative external regret divided by the horizon.
    Values are left unclipped so the identity remains visible; a negative value
    means every fixed deviation was more expensive than realized play.
    """

    profiles = _require_nonempty_trajectory(game, trajectory, metric="empirical CCE gap")
    return external_regret(game, profiles) / len(profiles)


def empirical_cce_gap(
    game: NetworkCongestionGame, trajectory: Sequence[Sequence[int]]
) -> float:
    """Return the maximum empirical cost-based CCE deviation gap."""

    return float(np.max(empirical_cce_deviation_gaps(game, trajectory)))


def empirical_cce_gap_trajectory(
    game: NetworkCongestionGame, trajectory: Sequence[Sequence[int]]
) -> FloatArray:
    """Return the empirical CCE gap of every nonempty trajectory prefix."""

    average_regrets = average_external_regret_trajectory(game, trajectory)
    if average_regrets.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    return np.asarray(np.max(average_regrets, axis=1), dtype=np.float64)


def maximum_external_regret_trajectory(
    game: NetworkCongestionGame, trajectory: Sequence[Sequence[int]]
) -> FloatArray:
    """Return the maximum cumulative external regret across agents by prefix."""

    regrets = external_regret_trajectory(game, trajectory)
    if regrets.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    return np.asarray(np.max(regrets, axis=1), dtype=np.float64)


def mean_external_regret_trajectory(
    game: NetworkCongestionGame, trajectory: Sequence[Sequence[int]]
) -> FloatArray:
    """Return mean cumulative external regret across agents by prefix."""

    regrets = external_regret_trajectory(game, trajectory)
    if regrets.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    return np.asarray(np.mean(regrets, axis=1), dtype=np.float64)


def _validate_trajectory(
    game: NetworkCongestionGame, trajectory: Sequence[Sequence[int]]
) -> tuple[Profile, ...]:
    return tuple(game.validate_profile(profile) for profile in trajectory)


def _require_nonempty_trajectory(
    game: NetworkCongestionGame,
    trajectory: Sequence[Sequence[int]],
    *,
    metric: str,
) -> tuple[Profile, ...]:
    profiles = _validate_trajectory(game, trajectory)
    if not profiles:
        raise ValueError(f"{metric} is undefined for an empty trajectory")
    return profiles
