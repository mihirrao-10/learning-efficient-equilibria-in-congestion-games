"""Tests for discrete marginal-externality tolls and accounting separation."""

from __future__ import annotations

from itertools import product

import pytest

from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame, PathAction
from efficient_equilibria.latency import AffineLatency, ConstantLatency, PolynomialLatency
from efficient_equilibria.tolls import MarginalExternalityToll, NoToll


@pytest.mark.parametrize("load", range(0, 7))
def test_raw_affine_marginal_externality_formula(load: int) -> None:
    latency = AffineLatency(intercept=0.5, slope=2.0)
    policy = MarginalExternalityToll()

    expected = 0.0 if load == 0 else (load - 1) * 2.0
    assert policy.toll(latency, load, population=7) == pytest.approx(expected)
    if load > 0:
        perceived = latency.value(load, 7) + policy.toll(latency, load, 7)
        discrete_marginal_social_cost = (
            load * latency.value(load, 7)
            - (load - 1) * latency.value(load - 1, 7)
        )
        assert perceived == pytest.approx(discrete_marginal_social_cost)


@pytest.mark.parametrize("load", range(1, 11))
def test_normalized_load_toll_uses_game_population(load: int) -> None:
    latency = AffineLatency(intercept=0.0, slope=1.0, normalized=True)
    policy = MarginalExternalityToll()

    assert policy.toll(latency, load, population=10) == pytest.approx((load - 1) / 10)
    assert latency.value(load, 10) + policy.toll(latency, load, 10) == pytest.approx(
        (2 * load - 1) / 10
    )


def test_constant_latency_has_zero_marginal_externality_toll() -> None:
    latency = ConstantLatency(3.5)
    policy = MarginalExternalityToll()

    assert [policy.toll(latency, load, 10) for load in range(11)] == pytest.approx(
        [0.0] * 11
    )
    assert NoToll().toll(latency, load=5, population=10) == 0.0


def pigou_game() -> NetworkCongestionGame:
    edges = (
        EdgeSpec("congestion", "s", "t", AffineLatency(0.0, 1.0, normalized=True)),
        EdgeSpec("constant", "s", "t", ConstantLatency(1.0)),
    )
    actions = (
        PathAction("congestion", ("congestion",)),
        PathAction("constant", ("constant",)),
    )
    agents = tuple(AgentSpec(f"p{i}", "s", "t", actions) for i in range(4))
    return NetworkCongestionGame(edges, agents, MarginalExternalityToll())


def test_latency_tolls_generalized_cost_and_revenue_are_separate() -> None:
    game = pigou_game()
    profile = (0, 0, 0, 1)
    true, tolls, generalized = game.profile_costs(profile)

    assert true == pytest.approx([0.75, 0.75, 0.75, 1.0])
    assert tolls == pytest.approx([0.5, 0.5, 0.5, 0.0])
    assert generalized == pytest.approx([1.25, 1.25, 1.25, 1.0])
    assert game.social_latency(profile) == pytest.approx(3.25)
    assert game.total_toll_revenue(profile) == pytest.approx(1.5)
    assert float(generalized.sum()) == pytest.approx(4.75)
    assert game.social_latency(profile) + game.total_toll_revenue(profile) == pytest.approx(
        float(generalized.sum())
    )


def polynomial_parallel_game() -> NetworkCongestionGame:
    edges = (
        EdgeSpec("poly", "s", "t", PolynomialLatency((0.1, 0.3, 0.6), normalized=True)),
        EdgeSpec("affine", "s", "t", AffineLatency(0.35, 0.4, normalized=True)),
        EdgeSpec("fixed", "s", "t", ConstantLatency(0.9)),
    )
    actions = tuple(PathAction(edge.edge_id, (edge.edge_id,)) for edge in edges)
    agents = tuple(AgentSpec(f"p{i}", "s", "t", actions) for i in range(4))
    return NetworkCongestionGame(edges, agents, MarginalExternalityToll())


def test_social_cost_identity_for_all_profiles_and_deviations_with_polynomials() -> None:
    game = polynomial_parallel_game()
    profiles = product(*(range(count) for count in game.action_counts))
    checks = 0

    for profile in profiles:
        old_generalized = game.profile_costs(profile)[2]
        old_social = game.social_latency(profile)
        for agent_index, old_action in enumerate(profile):
            for action in range(game.action_counts[agent_index]):
                if action == old_action:
                    continue
                deviated = (*profile[:agent_index], action, *profile[agent_index + 1 :])
                new_generalized = game.profile_costs(deviated)[2][agent_index]
                assert new_generalized - old_generalized[agent_index] == pytest.approx(
                    game.social_latency(deviated) - old_social,
                    abs=1e-12,
                )
                checks += 1

    assert checks == 3**4 * 4 * 2
