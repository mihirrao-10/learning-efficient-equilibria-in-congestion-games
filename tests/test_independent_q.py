"""Tests for stateless independent Q-learning."""

from __future__ import annotations

import pytest

from efficient_equilibria.algorithms import AlgorithmConfig, run_independent_q
from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame, PathAction
from efficient_equilibria.latency import ConstantLatency


def one_player_game() -> NetworkCongestionGame:
    edges = (
        EdgeSpec("low", "s", "t", ConstantLatency(1.0)),
        EdgeSpec("high", "s", "t", ConstantLatency(3.0)),
    )
    actions = (PathAction("low", ("low",)), PathAction("high", ("high",)))
    return NetworkCongestionGame(
        edges,
        (AgentSpec("learner", "s", "t", actions),),
        name="one-player-q",
    )


def test_q_learning_updates_only_experienced_action() -> None:
    game = one_player_game()
    config = AlgorithmConfig(
        horizon=1,
        seed=3,
        learning_rate=0.5,
        learning_rate_schedule="constant",
        exploration_rate=0.0,
        exploration_schedule="constant",
        min_exploration=0.0,
        initial_profile=(0,),
    )
    result = run_independent_q(game, config)

    q_values = result.algorithm_state["final_q_values"]
    visits = result.algorithm_state["visit_counts"]
    assert q_values == [[-0.5, 0.0]]
    assert visits == [[1, 0]]
    assert result.algorithm_state["feedback"] == "experienced_only"
    assert result.trajectory[0].generalized_costs == (1.0,)


def test_q_learning_is_seeded_and_records_offline_diagnostics() -> None:
    game = one_player_game()
    config = AlgorithmConfig(
        horizon=60,
        seed=29,
        learning_rate=0.15,
        learning_rate_schedule="inverse_sqrt",
        exploration_rate=0.4,
        exploration_schedule="inverse_sqrt",
        min_exploration=0.05,
        tie_breaking="random",
    )

    first = run_independent_q(game, config)
    second = run_independent_q(game, config)

    assert first.to_dict() == second.to_dict()
    assert first.algorithm_state["regret_evaluation"] == (
        "offline_exact_counterfactuals_not_used_by_learner"
    )
    assert len(first.trajectory) == config.horizon + 1
    assert first.trajectory[-1].empirical_cce_gap == pytest.approx(
        max(0.0, max(first.trajectory[-1].average_external_regret))
    )
    probabilities = first.algorithm_state["next_action_probabilities"]
    assert isinstance(probabilities, list)
    assert sum(probabilities[0]) == pytest.approx(1.0)
    assert first.trajectory[0].evaluation_rounds == 0
    assert first.trajectory[0].empirical_cce_gap == 0.0
    assert first.trajectory[-1].evaluation_rounds == config.horizon
