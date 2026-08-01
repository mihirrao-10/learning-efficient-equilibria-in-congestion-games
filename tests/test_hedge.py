"""Tests for full-information Hedge."""

from __future__ import annotations

import math

import pytest

from efficient_equilibria.algorithms import AlgorithmConfig, run_hedge
from efficient_equilibria.algorithms.base import TrajectoryRecorder
from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame, PathAction
from efficient_equilibria.latency import AffineLatency, ConstantLatency
from efficient_equilibria.metrics import external_regret


def one_player_game() -> NetworkCongestionGame:
    edges = (
        EdgeSpec("low", "s", "t", ConstantLatency(1.0)),
        EdgeSpec("high", "s", "t", ConstantLatency(2.5)),
    )
    actions = (PathAction("low", ("low",)), PathAction("high", ("high",)))
    return NetworkCongestionGame(
        edges,
        (AgentSpec("learner", "s", "t", actions),),
        name="one-player-learning",
    )


def test_hedge_moves_probability_to_lower_cost_action() -> None:
    game = one_player_game()
    config = AlgorithmConfig(
        horizon=80,
        seed=7,
        learning_rate=0.2,
        learning_rate_schedule="constant",
        initial_profile=(1,),
    )
    result = run_hedge(game, config)

    final_probabilities = result.algorithm_state["final_action_probabilities"]
    assert isinstance(final_probabilities, list)
    assert final_probabilities[0][0] > 0.99
    assert sum(final_probabilities[0]) == pytest.approx(1.0)
    assert result.algorithm_state["generalized_cost_bounds"] == [2.5]
    assert result.algorithm_state["loss_normalization_scales"] == [2.5]
    assert result.algorithm_state["hedge_update_units"] == (
        "generalized_cost_divided_by_population_load_path_bound"
    )
    assert len(result.trajectory) == config.horizon + 1
    assert result.trajectory[-1].empirical_cce_gap == pytest.approx(
        result.trajectory[-1].max_average_external_regret
    )
    assert result.trajectory[-1].external_regret == pytest.approx(
        external_regret(game, result.profiles[1:])
    )
    assert result.trajectory[0].evaluation_rounds == 0
    assert result.trajectory[0].empirical_cce_gap == 0.0
    assert result.trajectory[-1].evaluation_rounds == config.horizon


def test_hedge_log_weights_are_finite_and_probabilities_are_normalized() -> None:
    game = one_player_game()
    config = AlgorithmConfig(
        horizon=25,
        seed=2,
        learning_rate=1.0,
        learning_rate_schedule="inverse_sqrt",
    )
    result = run_hedge(game, config)

    log_weights = result.algorithm_state["final_log_weights"]
    probabilities = result.algorithm_state["final_action_probabilities"]
    assert isinstance(log_weights, list)
    assert isinstance(probabilities, list)
    assert all(math.isfinite(value) for value in log_weights[0])
    assert sum(probabilities[0]) == pytest.approx(1.0)
    assert all(
        sum(point.action_probabilities[0]) == pytest.approx(1.0)
        for point in result.trajectory
        if point.action_probabilities is not None
    )


def test_hedge_seed_reproduces_profiles_and_metrics() -> None:
    game = one_player_game()
    config = AlgorithmConfig(horizon=30, seed=101, learning_rate=0.05)

    assert run_hedge(game, config).to_dict() == run_hedge(game, config).to_dict()


def test_exogenous_initial_profile_is_excluded_from_regret_and_cce() -> None:
    result = run_hedge(
        one_player_game(),
        AlgorithmConfig(horizon=1, seed=2, initial_profile=(1,)),
    )

    assert result.profiles == ((1,), (0,))
    assert result.trajectory[0].evaluation_rounds == 0
    assert result.trajectory[-1].evaluation_rounds == 1
    assert result.trajectory[-1].external_regret == (0.0,)
    assert result.trajectory[-1].empirical_cce_gap == 0.0


def test_reported_cce_gap_preserves_the_defined_signed_deviation_gap() -> None:
    edges = (
        EdgeSpec("left", "s", "t", AffineLatency(0.0, 1.0)),
        EdgeSpec("right", "s", "t", AffineLatency(0.0, 1.0)),
    )
    actions = (PathAction("left", ("left",)), PathAction("right", ("right",)))
    game = NetworkCongestionGame(
        edges,
        tuple(AgentSpec(f"a{index}", "s", "t", actions) for index in range(2)),
    )
    recorder = TrajectoryRecorder(game)
    recorder.record((0, 1), step=1)
    point = recorder.record((1, 0), step=2)

    assert point.external_regret == pytest.approx((-1.0, -1.0))
    assert point.average_external_regret == pytest.approx((-0.5, -0.5))
    # The public metric follows the requested formula exactly. A negative maximum
    # means every fixed-action deviation was more expensive than realized play.
    assert point.max_average_external_regret == pytest.approx(-0.5)
    assert point.empirical_cce_gap == pytest.approx(-0.5)
