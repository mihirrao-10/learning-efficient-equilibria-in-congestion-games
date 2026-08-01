"""Tests for regret, empirical CCE, and trajectory summaries."""

from __future__ import annotations

import numpy as np
import pytest

from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame, PathAction
from efficient_equilibria.latency import AffineLatency, ConstantLatency
from efficient_equilibria.metrics import (
    average_external_regret_trajectory,
    empirical_cce_deviation_gaps,
    empirical_cce_gap,
    empirical_cce_gap_trajectory,
    exploitability_trajectory,
    external_regret,
    external_regret_trajectory,
    maximum_external_regret_trajectory,
    mean_external_regret_trajectory,
    running_average,
    running_average_social_latency,
    social_latency_trajectory,
)
from efficient_equilibria.tolls import MarginalExternalityToll


def two_link_game(*, tolled: bool = False) -> NetworkCongestionGame:
    edges = (
        EdgeSpec("load", "s", "t", AffineLatency(0.0, 1.0)),
        EdgeSpec("fixed", "s", "t", ConstantLatency(2.0)),
    )
    actions = (PathAction("load", ("load",)), PathAction("fixed", ("fixed",)))
    agents = tuple(AgentSpec(f"p{i}", "s", "t", actions) for i in range(2))
    policy = MarginalExternalityToll() if tolled else None
    return NetworkCongestionGame(edges, agents, policy)


def brute_force_regret(
    game: NetworkCongestionGame, trajectory: tuple[tuple[int, ...], ...]
) -> np.ndarray:
    result = np.zeros(game.population)
    for agent_index in range(game.population):
        realized = sum(
            game.profile_costs(profile)[2][agent_index] for profile in trajectory
        )
        fixed_costs = [
            sum(
                game.counterfactual_cost(agent_index, action, profile)[2]
                for profile in trajectory
            )
            for action in range(game.action_counts[agent_index])
        ]
        result[agent_index] = realized - min(fixed_costs)
    return result


def test_external_regret_matches_direct_fixed_action_calculation() -> None:
    game = two_link_game()
    trajectory = ((0, 0), (0, 1), (1, 0), (1, 1))

    regrets = external_regret_trajectory(game, trajectory)
    assert regrets.shape == (4, 2)
    assert regrets == pytest.approx(
        np.asarray([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    )
    assert external_regret(game, trajectory) == pytest.approx(brute_force_regret(game, trajectory))
    assert maximum_external_regret_trajectory(game, trajectory) == pytest.approx(
        [0.0, 0.0, 0.0, 1.0]
    )
    assert mean_external_regret_trajectory(game, trajectory) == pytest.approx(
        [0.0, 0.0, 0.0, 1.0]
    )


def test_empirical_cce_gap_is_maximum_average_external_regret() -> None:
    game = two_link_game()
    trajectory = ((0, 0), (0, 1), (1, 0), (1, 1))

    average_regrets = average_external_regret_trajectory(game, trajectory)
    gaps = empirical_cce_gap_trajectory(game, trajectory)
    assert gaps == pytest.approx(np.max(average_regrets, axis=1))
    assert empirical_cce_deviation_gaps(game, trajectory) == pytest.approx([0.25, 0.25])
    assert empirical_cce_gap(game, trajectory) == pytest.approx(0.25)
    assert gaps[-1] == pytest.approx(np.max(external_regret(game, trajectory)) / 4)


def test_regret_evaluator_uses_generalized_cost_when_tolled() -> None:
    game = two_link_game(tolled=True)
    trajectory = ((0, 0), (0, 0), (1, 0))

    # At load two the true cost is 2 but each load-edge user also pays a toll 1.
    assert game.profile_costs(trajectory[0])[0] == pytest.approx([2.0, 2.0])
    assert game.profile_costs(trajectory[0])[2] == pytest.approx([3.0, 3.0])
    assert external_regret(game, trajectory) == pytest.approx(
        brute_force_regret(game, trajectory)
    )


def test_social_latency_and_exploitability_trajectories_remain_distinct() -> None:
    game = two_link_game(tolled=True)
    trajectory = ((0, 0), (0, 1), (1, 1))

    social = social_latency_trajectory(game, trajectory)
    assert social == pytest.approx([4.0, 3.0, 4.0])
    assert running_average_social_latency(game, trajectory) == pytest.approx(
        [4.0, 3.5, 11.0 / 3.0]
    )
    assert exploitability_trajectory(game, trajectory) == pytest.approx(
        [1.0, 0.0, 1.0]
    )


def test_running_average_and_empty_trajectory_behavior() -> None:
    assert running_average([2.0, 4.0, 9.0]) == pytest.approx([2.0, 3.0, 5.0])
    assert running_average([]).shape == (0,)
    with pytest.raises(ValueError, match="one-dimensional"):
        running_average([[1.0], [2.0]])

    game = two_link_game()
    assert external_regret_trajectory(game, ()).shape == (0, 2)
    assert average_external_regret_trajectory(game, ()).shape == (0, 2)
    assert empirical_cce_gap_trajectory(game, ()).shape == (0,)
    with pytest.raises(ValueError, match="empty trajectory"):
        external_regret(game, ())
    with pytest.raises(ValueError, match="empty trajectory"):
        empirical_cce_gap(game, ())


def test_invalid_profiles_and_tolerances_are_rejected() -> None:
    game = two_link_game()
    with pytest.raises(ValueError, match="expected 2"):
        external_regret_trajectory(game, ((0,),))
    with pytest.raises(ValueError, match="nonnegative"):
        exploitability_trajectory(game, ((0, 0),), tolerance=-1.0)
