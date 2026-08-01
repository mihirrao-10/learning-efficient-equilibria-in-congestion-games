"""Tests for exact finite-action fictitious play."""

from __future__ import annotations

import numpy as np
import pytest

from efficient_equilibria.algorithms import (
    AlgorithmConfig,
    expected_action_costs,
    poisson_binomial_distribution,
    run_fictitious_play,
)
from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame, PathAction
from efficient_equilibria.latency import AffineLatency, ConstantLatency


def three_player_game() -> NetworkCongestionGame:
    edges = (
        EdgeSpec("congestible", "s", "t", AffineLatency(intercept=0.0, slope=1.0)),
        EdgeSpec("constant", "s", "t", ConstantLatency(2.5)),
    )
    actions = (
        PathAction("congestible", ("congestible",)),
        PathAction("constant", ("constant",)),
    )
    agents = tuple(AgentSpec(f"a{index}", "s", "t", actions) for index in range(3))
    return NetworkCongestionGame(edges, agents, name="three-player-parallel")


def test_poisson_binomial_dynamic_program() -> None:
    distribution = poisson_binomial_distribution((0.5, 0.5))

    assert distribution == pytest.approx(np.asarray([0.25, 0.5, 0.25]))
    assert float(np.sum(distribution)) == pytest.approx(1.0)


def test_expected_cost_integrates_exact_opponent_edge_load() -> None:
    game = three_player_game()
    frequencies = (
        (1.0, 0.0),
        (1.0, 1.0),
        (1.0, 1.0),
    )

    costs = expected_action_costs(game, 0, frequencies)

    # On the congestible edge, E[1 + K] = 2 for K ~ Binomial(2, 1/2).
    assert costs == pytest.approx(np.asarray([2.0, 2.5]))


def test_fictitious_play_tracks_exact_beliefs_and_is_seeded() -> None:
    game = three_player_game()
    config = AlgorithmConfig(horizon=8, seed=23, tie_breaking="random")

    first = run_fictitious_play(game, config, initial_profile=(0, 0, 0))
    second = run_fictitious_play(game, config, initial_profile=(0, 0, 0))

    assert first.to_dict() == second.to_dict()
    assert len(first.trajectory) == config.horizon + 1
    assert first.rounds_completed == config.horizon
    assert first.algorithm_state["belief_model"] == "independent_empirical_opponent_marginals_exact"
    counts = first.algorithm_state["belief_counts"]
    assert isinstance(counts, list)
    assert all(sum(row) == config.horizon + 1 for row in counts)
    assert all(point.action_probabilities is not None for point in first.trajectory)
    final_costs = [
        expected_action_costs(game, agent_index, counts).tolist()
        for agent_index in range(game.population)
    ]
    np.testing.assert_allclose(
        first.algorithm_state["final_belief_expected_action_costs"],
        final_costs,
    )
    assert first.trajectory[0].evaluation_rounds == 0
    assert first.trajectory[-1].evaluation_rounds == config.horizon
