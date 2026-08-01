"""Mathematical invariant tests for exact congestion-game potentials."""

from __future__ import annotations

from itertools import product

import pytest

from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame, PathAction
from efficient_equilibria.latency import AffineLatency, ConstantLatency, PolynomialLatency
from efficient_equilibria.tolls import MarginalExternalityToll


def routing_game(*, tolled: bool = False) -> NetworkCongestionGame:
    edges = (
        EdgeSpec("sa", "s", "a", AffineLatency(0.2, 0.8, normalized=True)),
        EdgeSpec("at", "a", "t", PolynomialLatency((0.1, 0.2, 0.7), normalized=True)),
        EdgeSpec("sb", "s", "b", ConstantLatency(0.6)),
        EdgeSpec("bt", "b", "t", AffineLatency(0.15, 0.55, normalized=True)),
        EdgeSpec("ab", "a", "b", ConstantLatency(0.05)),
    )
    actions = (
        PathAction("upper", ("sa", "at")),
        PathAction("lower", ("sb", "bt")),
        PathAction("zigzag", ("sa", "ab", "bt")),
    )
    agents = tuple(AgentSpec(f"p{i}", "s", "t", actions) for i in range(3))
    policy = MarginalExternalityToll() if tolled else None
    return NetworkCongestionGame(edges, agents, policy, name="invariant-routing")


def all_profiles(game: NetworkCongestionGame) -> tuple[tuple[int, ...], ...]:
    return tuple(product(*(range(count) for count in game.action_counts)))


def test_rosenthal_potential_exactly_tracks_every_unilateral_cost_change() -> None:
    game = routing_game()
    checked = 0

    for profile in all_profiles(game):
        current_costs = game.profile_costs(profile)[0]
        for agent_index, old_action in enumerate(profile):
            for new_action in range(game.action_counts[agent_index]):
                if new_action == old_action:
                    continue
                deviated = (*profile[:agent_index], new_action, *profile[agent_index + 1 :])
                player_delta = (
                    game.profile_costs(deviated)[0][agent_index] - current_costs[agent_index]
                )
                potential_delta = (
                    game.rosenthal_potential(deviated) - game.rosenthal_potential(profile)
                )
                assert player_delta == pytest.approx(potential_delta, abs=1e-12)
                checked += 1

    assert checked == 3**3 * 3 * 2


def test_untolled_perceived_potential_is_rosenthal_potential() -> None:
    game = routing_game()
    for profile in all_profiles(game):
        assert game.perceived_potential(profile) == pytest.approx(
            game.rosenthal_potential(profile), abs=1e-12
        )
        # Retain and verify the historical misspelling as an intentional API alias.
        assert game.rosental_potential(profile) == pytest.approx(
            game.rosenthal_potential(profile), abs=1e-12
        )


def test_every_strict_better_response_strictly_descends_rosenthal_potential() -> None:
    game = routing_game()
    improving_moves = 0

    for profile in all_profiles(game):
        current_costs = game.profile_costs(profile)[2]
        for agent_index, old_action in enumerate(profile):
            for new_action in range(game.action_counts[agent_index]):
                if new_action == old_action:
                    continue
                new_cost = game.counterfactual_cost(agent_index, new_action, profile)[2]
                if new_cost < current_costs[agent_index] - 1e-12:
                    deviated = (*profile[:agent_index], new_action, *profile[agent_index + 1 :])
                    assert game.rosenthal_potential(deviated) < (
                        game.rosenthal_potential(profile) - 1e-12
                    )
                    improving_moves += 1

    assert improving_moves > 0


def test_marginal_toll_perceived_potential_equals_social_latency() -> None:
    game = routing_game(tolled=True)
    for profile in all_profiles(game):
        assert game.perceived_potential(profile) == pytest.approx(
            game.social_latency(profile), abs=1e-12
        )


def test_marginal_tolls_track_social_cost_for_every_unilateral_deviation() -> None:
    game = routing_game(tolled=True)
    checked = 0

    for profile in all_profiles(game):
        current_generalized = game.profile_costs(profile)[2]
        for agent_index, old_action in enumerate(profile):
            for new_action in range(game.action_counts[agent_index]):
                if new_action == old_action:
                    continue
                deviated = (*profile[:agent_index], new_action, *profile[agent_index + 1 :])
                player_delta = (
                    game.profile_costs(deviated)[2][agent_index]
                    - current_generalized[agent_index]
                )
                social_delta = game.social_latency(deviated) - game.social_latency(profile)
                assert player_delta == pytest.approx(social_delta, abs=1e-12)
                checked += 1

    assert checked == 3**3 * 3 * 2
