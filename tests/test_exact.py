"""Tests for exhaustive and symmetry-reduced exact analysis."""

from __future__ import annotations

import math

import pytest

from efficient_equilibria.exact import (
    ProfileSpaceTooLargeError,
    analyze_exact,
    analyze_symmetric_loads,
    enumerate_profiles,
    is_pure_nash,
)
from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame, PathAction
from efficient_equilibria.latency import AffineLatency, ConstantLatency
from efficient_equilibria.tolls import MarginalExternalityToll


def pigou_game(population: int, *, tolled: bool = False) -> NetworkCongestionGame:
    edges = (
        EdgeSpec("congestion", "s", "t", AffineLatency(0.0, 1.0, normalized=True)),
        EdgeSpec("constant", "s", "t", ConstantLatency(1.0)),
    )
    actions = (
        PathAction("congestion", ("congestion",)),
        PathAction("constant", ("constant",)),
    )
    agents = tuple(AgentSpec(f"p{i}", "s", "t", actions) for i in range(population))
    policy = MarginalExternalityToll() if tolled else None
    return NetworkCongestionGame(edges, agents, policy, name=f"pigou-{population}")


def test_exact_pigou_equilibria_optimum_poa_and_pos() -> None:
    analysis = analyze_exact(pigou_game(4))

    assert analysis.profile_count == 16
    assert analysis.enumerated_state_count == 16
    assert analysis.enumeration_mode == "profiles"
    assert len(analysis.equilibria) == 5
    assert {summary.edge_loads for summary in analysis.equilibria} == {
        (("congestion", 3), ("constant", 1)),
        (("congestion", 4), ("constant", 0)),
    }
    assert len(analysis.social_optima) == math.comb(4, 2)
    assert analysis.optimal_social_latency == pytest.approx(3.0)
    assert analysis.best_equilibrium_social_latency == pytest.approx(3.25)
    assert analysis.worst_equilibrium_social_latency == pytest.approx(4.0)
    assert analysis.price_of_anarchy == pytest.approx(4.0 / 3.0)
    assert analysis.price_of_stability == pytest.approx(13.0 / 12.0)
    assert all(summary.exploitability == pytest.approx(0.0) for summary in analysis.equilibria)
    assert analysis.to_dict()["equilibrium_count"] == 5


def test_exact_tolled_pigou_aligns_equilibrium_and_optimum() -> None:
    analysis = analyze_exact(pigou_game(4, tolled=True))

    assert len(analysis.equilibria) == math.comb(4, 2)
    assert {summary.edge_loads for summary in analysis.equilibria} == {
        (("congestion", 2), ("constant", 2))
    }
    assert analysis.optimal_social_latency == pytest.approx(3.0)
    assert analysis.price_of_anarchy == pytest.approx(1.0)
    assert analysis.price_of_stability == pytest.approx(1.0)
    summary = analysis.equilibria[0]
    assert summary.total_toll_revenue == pytest.approx(0.5)
    assert summary.total_generalized_cost == pytest.approx(3.5)


def test_profile_enumerator_refuses_before_large_enumeration() -> None:
    game = pigou_game(30)

    with pytest.raises(ProfileSpaceTooLargeError, match=r"1,073,741,824 profiles") as caught:
        list(enumerate_profiles(game, max_profiles=1_000))
    assert caught.value.state_count == 2**30
    assert caught.value.threshold == 1_000
    with pytest.raises(ProfileSpaceTooLargeError):
        analyze_exact(game, max_profiles=1_000)


def test_symmetric_load_analyzer_handles_two_hundred_agent_pigou_exactly() -> None:
    untolled = analyze_symmetric_loads(pigou_game(200))
    tolled = analyze_symmetric_loads(pigou_game(200, tolled=True))

    assert untolled.profile_count == 2**200
    assert untolled.enumerated_state_count == 201
    assert len(untolled.equilibria) == 2
    assert {dict(summary.action_loads)["congestion"] for summary in untolled.equilibria} == {
        199,
        200,
    }
    assert untolled.optimal_social_latency == pytest.approx(150.0)
    assert untolled.price_of_anarchy == pytest.approx(4.0 / 3.0)

    assert tolled.enumerated_state_count == 201
    assert len(tolled.equilibria) == 1
    assert dict(tolled.equilibria[0].action_loads) == {"congestion": 100, "constant": 100}
    assert tolled.price_of_anarchy == pytest.approx(1.0)
    assert tolled.price_of_stability == pytest.approx(1.0)


def test_symmetric_analysis_validates_structure_and_load_state_threshold() -> None:
    game = pigou_game(3)
    incompatible = AgentSpec(
        "different",
        "s",
        "t",
        (PathAction("only-constant", ("constant",)),),
    )
    heterogeneous = NetworkCongestionGame(game.edges, (*game.agents[:-1], incompatible))

    with pytest.raises(ValueError, match="identical origins"):
        analyze_symmetric_loads(heterogeneous)
    with pytest.raises(ProfileSpaceTooLargeError, match="load states"):
        analyze_symmetric_loads(pigou_game(200), max_load_states=200)


def test_pure_nash_uses_generalized_cost_in_tolled_game() -> None:
    untolled = pigou_game(4)
    tolled = pigou_game(4, tolled=True)
    socially_optimal_profile = (0, 0, 1, 1)

    assert not is_pure_nash(untolled, socially_optimal_profile)
    assert is_pure_nash(tolled, socially_optimal_profile)


@pytest.mark.parametrize("bad_threshold", [0, -1])
def test_profile_threshold_must_be_positive(bad_threshold: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        list(enumerate_profiles(pigou_game(2), max_profiles=bad_threshold))
