"""Tests for asynchronous best-response dynamics."""

from __future__ import annotations

from efficient_equilibria.algorithms import AlgorithmConfig, run_best_response
from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame, PathAction
from efficient_equilibria.latency import AffineLatency, ConstantLatency, LatencyFunction


class ZeroEdgeSurcharge:
    """Custom policy used to verify generic perceived-potential accounting."""

    name = "zero-edge-surcharge"

    def toll(self, latency: LatencyFunction, load: int, population: int) -> float:
        return 10.0 if latency.value(load, population) == 0 else 0.0


def parallel_game() -> NetworkCongestionGame:
    edges = (
        EdgeSpec("congestible", "s", "t", AffineLatency(intercept=0.0, slope=1.0)),
        EdgeSpec("constant", "s", "t", ConstantLatency(1.5)),
    )
    actions = (
        PathAction("congestible", ("congestible",)),
        PathAction("constant", ("constant",)),
    )
    agents = tuple(AgentSpec(f"a{index}", "s", "t", actions) for index in range(2))
    return NetworkCongestionGame(edges, agents, name="two-player-parallel")


def test_round_robin_strict_best_response_reaches_pure_nash() -> None:
    game = parallel_game()
    result = run_best_response(
        game,
        AlgorithmConfig(horizon=10, seed=4, schedule="round_robin"),
        initial_profile=(0, 0),
    )

    assert result.reached_pure_nash
    assert result.termination_reason == "pure_nash"
    assert result.final_profile == (1, 0)
    assert result.rounds_completed == 1
    assert result.trajectory[1].updated_agent == 0
    assert result.trajectory[1].action_changed is True
    assert result.trajectory[1].exploitability == 0.0
    assert result.trajectory[1].potential < result.trajectory[0].potential
    assert result.algorithm_state["potential_verified"] is True


def test_initial_equilibrium_stops_without_an_update() -> None:
    game = parallel_game()
    result = run_best_response(
        game,
        AlgorithmConfig(horizon=10),
        initial_profile=(0, 1),
    )

    assert result.termination_reason == "pure_nash_initial"
    assert result.rounds_completed == 0
    assert len(result.trajectory) == 1


def test_seeded_random_schedule_is_deterministic() -> None:
    game = parallel_game()
    config = AlgorithmConfig(horizon=20, seed=19, schedule="random", tie_breaking="random")

    first = run_best_response(game, config, initial_profile=(0, 0))
    second = run_best_response(game, config, initial_profile=(0, 0))

    assert first.to_dict() == second.to_dict()
    assert first.records == first.trajectory
    assert first.profiles[-1] == first.final_profile


def test_custom_toll_policy_uses_its_generalized_cost_potential() -> None:
    edges = (
        EdgeSpec("zero", "s", "t", ConstantLatency(0.0)),
        EdgeSpec("one", "s", "t", ConstantLatency(1.0)),
    )
    actions = (PathAction("zero", ("zero",)), PathAction("one", ("one",)))
    game = NetworkCongestionGame(
        edges,
        (AgentSpec("agent", "s", "t", actions),),
        ZeroEdgeSurcharge(),
    )

    result = run_best_response(game, AlgorithmConfig(horizon=2), initial_profile=(0,))

    assert result.final_profile == (1,)
    assert result.trajectory[1].potential < result.trajectory[0].potential
    assert result.trajectory[1].social_latency > result.trajectory[0].social_latency
