"""Focused tests for finite network-congestion-game evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame, PathAction
from efficient_equilibria.latency import AffineLatency, ConstantLatency


def _small_game() -> NetworkCongestionGame:
    edges = (
        EdgeSpec("direct", "s", "t", AffineLatency(0.0, 1.0)),
        EdgeSpec("s-u", "s", "u", ConstantLatency(0.4)),
        EdgeSpec("u-t", "u", "t", ConstantLatency(0.6)),
    )
    actions = (
        PathAction("direct", ("direct",)),
        PathAction("detour", ("s-u", "u-t")),
    )
    agents = tuple(AgentSpec(f"a{index}", "s", "t", actions) for index in range(2))
    return NetworkCongestionGame(edges, agents, name="small")


def test_loads_profile_costs_and_social_latency() -> None:
    game = _small_game()

    np.testing.assert_array_equal(game.edge_loads((0, 1)), np.asarray([1, 1, 1]))
    true, toll, generalized = game.profile_costs((0, 1))
    np.testing.assert_allclose(true, np.asarray([1.0, 1.0]))
    np.testing.assert_allclose(toll, np.zeros(2))
    np.testing.assert_allclose(generalized, true)
    assert game.social_latency((0, 1)) == pytest.approx(2.0)
    assert game.total_toll_revenue((0, 1)) == 0.0

    np.testing.assert_array_equal(game.edge_loads((0, 0)), np.asarray([2, 0, 0]))
    assert game.social_latency((0, 0)) == pytest.approx(4.0)


def test_counterfactual_cost_removes_the_players_old_action() -> None:
    game = _small_game()

    assert game.counterfactual_cost(0, 1, (0, 0)) == pytest.approx((1.0, 0.0, 1.0))
    np.testing.assert_allclose(game.counterfactual_costs(0, (0, 0)), np.asarray([2.0, 1.0]))
    assert game.exploitability((0, 0)) == pytest.approx(1.0)
    assert not game.is_pure_nash((0, 0))
    assert game.is_pure_nash((0, 1))


def test_profile_helpers_and_serialization() -> None:
    game = _small_game()

    assert game.population == 2
    assert game.action_counts == (2, 2)
    assert game.profile_count == 4
    assert game.profile_from_names(("detour", "direct")) == (1, 0)
    assert game.profile_action_names((1, 0)) == ("detour", "direct")
    assert game.load_dict((1, 0)) == {"direct": 1, "s-u": 1, "u-t": 1}
    description = game.to_dict()
    assert description["name"] == "small"
    assert description["population"] == 2


@pytest.mark.parametrize(
    "profile", [(), (0,), (0, 0, 0), (-1, 0), (2, 0), (0.5, 0), (False, 0)]
)
def test_invalid_profiles_are_rejected(profile: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        _small_game().validate_profile(profile)


def test_game_rejects_discontinuous_or_wrong_endpoint_paths() -> None:
    edges = (
        EdgeSpec("s-a", "s", "a", ConstantLatency(1.0)),
        EdgeSpec("b-t", "b", "t", ConstantLatency(1.0)),
    )
    agent = AgentSpec("agent", "s", "t", (PathAction("broken", ("s-a", "b-t")),))
    with pytest.raises(ValueError, match="continuous"):
        NetworkCongestionGame(edges, (agent,))

    wrong_origin = AgentSpec("agent", "x", "t", (PathAction("wrong", ("s-a", "b-t")),))
    with pytest.raises(ValueError, match="does not connect"):
        NetworkCongestionGame(edges, (wrong_origin,))

    missing_edge = AgentSpec("agent", "s", "t", (PathAction("missing", ("s-t",)),))
    with pytest.raises(ValueError, match="unknown edge id"):
        NetworkCongestionGame(edges, (missing_edge,))
