"""Branch-focused tests for shared algorithm and game helpers."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from efficient_equilibria.algorithms.base import (
    AlgorithmConfig,
    RunResult,
    TrajectoryRecorder,
    choose_maximizer,
    choose_minimizer,
    one_hot_probabilities,
    potential_value,
    resolve_initial_profile,
    scheduled_rate,
    stable_softmax,
)
from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame, PathAction
from efficient_equilibria.latency import AffineLatency, ConstantLatency
from efficient_equilibria.tolls import MarginalExternalityToll


def small_game(*, tolled: bool = False) -> NetworkCongestionGame:
    edges = (
        EdgeSpec("load", "s", "t", AffineLatency(0.0, 1.0)),
        EdgeSpec("fixed", "s", "t", ConstantLatency(1.5)),
    )
    actions = (PathAction("load", ("load",)), PathAction("fixed", ("fixed",)))
    agents = tuple(AgentSpec(f"a{index}", "s", "t", actions) for index in range(2))
    policy = MarginalExternalityToll() if tolled else None
    return NetworkCongestionGame(edges, agents, policy, name="helpers")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"horizon": 0}, "horizon"),
        ({"schedule": "simultaneous"}, "schedule"),
        ({"tie_breaking": "last"}, "tie-breaking"),
        ({"tolerance": -1.0}, "tolerance"),
        ({"tolerance": float("inf")}, "tolerance"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"learning_rate": float("nan")}, "learning_rate"),
        ({"learning_rate_schedule": "exponential"}, "learning_rate_schedule"),
        ({"exploration": -0.1}, "exploration"),
        ({"exploration": float("nan")}, "exploration"),
        ({"exploration_rate": 1.1}, "exploration_rate"),
        ({"exploration_rate": float("nan")}, "exploration_rate"),
        ({"exploration_schedule": "linear"}, "exploration_schedule"),
        ({"min_exploration": -0.1}, "min_exploration"),
        ({"exploration_rate": 0.1, "min_exploration": 0.2}, "min_exploration"),
        ({"q_initial": float("inf")}, "q_initial"),
    ],
)
def test_algorithm_config_rejects_invalid_controls(
    kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        AlgorithmConfig(**kwargs)


def test_algorithm_config_alias_and_initial_profile_canonicalization() -> None:
    config = AlgorithmConfig(exploration=0.35, initial_profile=[1, 0])  # type: ignore[arg-type]

    assert config.exploration_rate == 0.35
    assert config.initial_profile == (1, 0)


def test_run_result_properties_and_json_conversion() -> None:
    config = AlgorithmConfig(horizon=2, initial_profile=(0, 1))
    empty = RunResult(
        algorithm="test",
        config=config,
        seed=5,
        initial_profile=(0, 1),
        trajectory=(),
        rounds_completed=0,
        termination_reason="empty",
        reached_pure_nash=False,
        information_assumption="test only",
        algorithm_state={"array": np.asarray([1, 2]), "scalar": np.int64(3), "pair": (4, 5)},
    )

    assert empty.final_profile == (0, 1)
    assert empty.records == ()
    assert empty.profiles == ()
    assert empty.social_latency_series == ()
    assert empty.running_average_social_latency == ()
    assert empty.exploitability_series == ()
    assert empty.empirical_cce_gap_series == ()
    assert empty.max_average_external_regret_series == ()
    payload = empty.to_dict()
    assert payload["algorithm_state"] == {"array": [1, 2], "scalar": 3, "pair": [4, 5]}
    json.dumps(payload, allow_nan=False)

    game = small_game()
    recorder = TrajectoryRecorder(game)
    first = recorder.record((0, 0), step=0)
    second = recorder.record((1, 0), step=1, updated_agent=0, action_changed=True)
    result = RunResult(
        algorithm="test",
        config=config,
        seed=5,
        initial_profile=(0, 0),
        trajectory=(first, second),
        rounds_completed=1,
        termination_reason="done",
        reached_pure_nash=True,
        information_assumption="test only",
    )
    assert result.final_profile == (1, 0)
    assert result.profiles == ((0, 0), (1, 0))
    assert result.social_latency_series == (4.0, 2.5)
    assert result.running_average_social_latency == pytest.approx((4.0, 3.25))
    assert result.exploitability_series == (0.5, 0.0)
    assert result.empirical_cce_gap_series == tuple(
        point.empirical_cce_gap for point in result.trajectory
    )
    assert result.max_average_external_regret_series == tuple(
        point.max_average_external_regret for point in result.trajectory
    )
    assert second.to_dict()["updated_agent"] == 0


@pytest.mark.parametrize(
    ("probabilities", "message"),
    [
        ([(0.5, 0.5)], "one action-probability"),
        ([(1.0,), (0.5, 0.5)], "wrong shape"),
        ([(1.1, -0.1), (0.5, 0.5)], "finite and nonnegative"),
        ([(float("nan"), 0.0), (0.5, 0.5)], "finite and nonnegative"),
        ([(0.2, 0.2), (0.5, 0.5)], "sum to one"),
    ],
)
def test_trajectory_recorder_rejects_invalid_action_probabilities(
    probabilities: list[tuple[float, ...]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        TrajectoryRecorder(small_game()).record(
            (0, 1),
            step=0,
            action_probabilities=probabilities,
        )


def test_trajectory_recorder_validation_failure_is_atomic() -> None:
    recorder = TrajectoryRecorder(small_game())

    with pytest.raises(ValueError, match="sum to one"):
        recorder.record(
            (0, 1),
            step=0,
            action_probabilities=((0.2, 0.2), (0.5, 0.5)),
        )

    assert recorder.observations == 0
    assert recorder.points == []
    point = recorder.record(
        (0, 1),
        step=0,
        action_probabilities=((0.5, 0.5), (0.5, 0.5)),
    )
    assert recorder.observations == 1
    assert point.external_regret == (0.0, 0.0)


def test_recorder_accepts_valid_probabilities_and_uses_relevant_potential() -> None:
    probabilities = ((0.75, 0.25), np.asarray([0.4, 0.6]))
    untolled = small_game()
    point = TrajectoryRecorder(untolled).record(
        (0, 1),
        step=4,
        action_probabilities=probabilities,
        updated_agent=1,
        action_changed=False,
    )
    assert point.action_probabilities == ((0.75, 0.25), (0.4, 0.6))
    assert point.updated_agent == 1
    assert point.action_changed is False
    assert point.potential == untolled.rosenthal_potential((0, 1))

    tolled = small_game(tolled=True)
    assert potential_value(tolled, (0, 1)) == tolled.social_latency((0, 1))


def test_initial_profile_ties_rates_softmax_and_one_hot_helpers() -> None:
    game = small_game()
    rng = np.random.default_rng(91)
    config = AlgorithmConfig(horizon=2, initial_profile=(1, 0))
    assert resolve_initial_profile(game, config, rng, None) == (1, 0)
    assert resolve_initial_profile(game, config, rng, (0, 1)) == (0, 1)
    sampled = resolve_initial_profile(game, AlgorithmConfig(horizon=2), rng, None)
    assert all(0 <= action < 2 for action in sampled)

    assert choose_minimizer([2.0, 1.0, 1.0], rng, "first", 1e-12) == 1
    assert choose_minimizer([2.0, 1.0, 1.0], rng, "deterministic", 1e-12) == 1
    seeded_min = choose_minimizer([2.0, 1.0, 1.0], np.random.default_rng(3), "seeded", 1e-12)
    assert seeded_min in {1, 2}
    assert choose_maximizer([2.0, 2.0, 1.0], rng, "first", 1e-12) == 0
    assert choose_maximizer([2.0, 2.0, 1.0], rng, "deterministic", 1e-12) == 0
    seeded_max = choose_maximizer([2.0, 2.0, 1.0], np.random.default_rng(3), "random", 1e-12)
    assert seeded_max in {0, 1}

    assert scheduled_rate(0.8, "constant", 4) == pytest.approx(0.8)
    assert scheduled_rate(0.8, "inverse_sqrt", 4) == pytest.approx(0.4)
    assert scheduled_rate(0.8, "decaying", 4) == pytest.approx(0.4)
    assert scheduled_rate(0.8, "harmonic", 4) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="step must be positive"):
        scheduled_rate(0.8, "constant", 0)

    probabilities = stable_softmax(np.asarray([1_000.0, 999.0]))
    shifted = stable_softmax(np.asarray([20.0, 19.0]))
    assert probabilities == pytest.approx(shifted)
    assert float(np.sum(probabilities)) == pytest.approx(1.0)
    assert one_hot_probabilities(game, (1, 0)) == ((0.0, 1.0), (1.0, 0.0))


@pytest.mark.parametrize(
    "factory",
    [
        lambda: EdgeSpec("", "s", "t", ConstantLatency(1.0)),
        lambda: EdgeSpec("edge", "", "t", ConstantLatency(1.0)),
        lambda: EdgeSpec("edge", "s", "s", ConstantLatency(1.0)),
        lambda: PathAction("", ("edge",)),
        lambda: PathAction("empty", ()),
        lambda: PathAction("repeat", ("edge", "edge")),
        lambda: AgentSpec("", "s", "t", (PathAction("p", ("edge",)),)),
        lambda: AgentSpec("a", "s", "s", (PathAction("p", ("edge",)),)),
        lambda: AgentSpec("a", "s", "t", ()),
        lambda: AgentSpec(
            "a",
            "s",
            "t",
            (PathAction("p", ("edge",)), PathAction("p", ("edge",))),
        ),
    ],
)
def test_public_specifications_reject_invalid_values(factory: Any) -> None:
    with pytest.raises(ValueError):
        factory()


def test_game_constructor_and_helper_error_branches() -> None:
    edge = EdgeSpec("edge", "s", "t", ConstantLatency(1.0))
    action = PathAction("path", ("edge",))
    agent = AgentSpec("agent", "s", "t", (action,))

    with pytest.raises(ValueError, match="at least one edge"):
        NetworkCongestionGame((), (agent,))
    with pytest.raises(ValueError, match="at least one agent"):
        NetworkCongestionGame((edge,), ())
    with pytest.raises(ValueError, match="edge identifiers"):
        NetworkCongestionGame((edge, edge), (agent,))
    with pytest.raises(ValueError, match="agent identifiers"):
        NetworkCongestionGame((edge,), (agent, agent))

    game = small_game()
    with pytest.raises(IndexError, match="agent index"):
        game.counterfactual_cost(-1, 0, (0, 0))
    with pytest.raises(ValueError, match="invalid action"):
        game.counterfactual_cost(0, 3, (0, 0))
    with pytest.raises(ValueError, match="one action name"):
        game.profile_from_names(("load",))
    with pytest.raises(ValueError, match="unknown action name"):
        game.profile_from_names(("missing", "load"))

    assert list(game.all_action_edges()) == [
        (0, 0, (0,)),
        (0, 1, (1,)),
        (1, 0, (0,)),
        (1, 1, (1,)),
    ]
    tolled = game.with_toll_policy(MarginalExternalityToll())
    assert tolled.is_tolled
    assert tolled.name == game.name
    assert tolled.rosental_potential((0, 1)) == tolled.rosenthal_potential((0, 1))
