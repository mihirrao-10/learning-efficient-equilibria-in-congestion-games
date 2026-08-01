"""Structural and numerical validation of the public benchmark games."""

from __future__ import annotations

import networkx as nx
import pytest

from efficient_equilibria.benchmarks import (
    make_braess_game,
    make_grid_game,
    make_parallel_links_game,
    make_pigou_game,
    make_random_affine_game,
)
from efficient_equilibria.exact import analyze_symmetric_loads
from efficient_equilibria.latency import AffineLatency


def test_pigou_normalized_costs_and_finite_atomic_welfare() -> None:
    game = make_pigou_game(4)
    assert game.action_counts == (2, 2, 2, 2)
    assert game.profile_action_names((0, 1, 1, 1)) == (
        "constant",
        "congestion",
        "congestion",
        "congestion",
    )
    assert game.edge_latency(0, 4) == pytest.approx(1.0)
    assert game.edge_latency(1, 3) == pytest.approx(0.75)

    analysis = analyze_symmetric_loads(game)
    assert analysis.optimal_social_latency == pytest.approx(3.0)
    assert analysis.best_equilibrium_social_latency == pytest.approx(3.25)
    assert analysis.worst_equilibrium_social_latency == pytest.approx(4.0)
    assert analysis.price_of_anarchy == pytest.approx(4.0 / 3.0)
    assert analysis.price_of_stability == pytest.approx(13.0 / 12.0)


def test_pigou_tolls_change_private_cost_not_social_latency() -> None:
    untolled = make_pigou_game(4)
    tolled = make_pigou_game(4, tolled=True)
    all_congestible = (1, 1, 1, 1)

    assert untolled.social_latency(all_congestible) == pytest.approx(4.0)
    assert tolled.social_latency(all_congestible) == pytest.approx(4.0)
    assert tolled.edge_toll(1, 4) == pytest.approx(0.75)
    assert tolled.total_toll_revenue(all_congestible) == pytest.approx(3.0)
    assert tolled.profile_costs(all_congestible)[2][0] == pytest.approx(1.75)


def test_braess_paradox_values_with_and_without_central_edge() -> None:
    central = make_braess_game(4, central_edge=True)
    removed = make_braess_game(4, central_edge=False)

    all_zigzag = (2, 2, 2, 2)
    balanced_outer = (0, 0, 1, 1)
    assert central.profile_action_names(all_zigzag) == ("zigzag",) * 4
    assert central.is_pure_nash(all_zigzag)
    assert central.social_latency(all_zigzag) == pytest.approx(8.0)
    assert "v-w" in central.load_dict(all_zigzag)

    assert removed.action_counts == (2, 2, 2, 2)
    assert removed.is_pure_nash(balanced_outer)
    assert removed.social_latency(balanced_outer) == pytest.approx(6.0)
    assert "v-w" not in removed.load_dict(balanced_outer)

    central_analysis = analyze_symmetric_loads(central)
    removed_analysis = analyze_symmetric_loads(removed)
    assert central_analysis.optimal_social_latency == pytest.approx(6.0)
    assert central_analysis.worst_equilibrium_social_latency == pytest.approx(8.0)
    assert removed_analysis.optimal_social_latency == pytest.approx(6.0)
    assert removed_analysis.price_of_anarchy == pytest.approx(1.0)


def test_parallel_links_have_equilibria_with_distinct_welfare() -> None:
    game = make_parallel_links_game()
    analysis = analyze_symmetric_loads(game)
    equilibrium_loads = {tuple(summary.action_loads) for summary in analysis.equilibria}

    assert equilibrium_loads == {
        (("link-a", 2), ("link-b", 2), ("link-c", 2)),
        (("link-a", 2), ("link-b", 3), ("link-c", 1)),
    }
    assert {summary.social_latency for summary in analysis.equilibria} == {7.5, 7.75}
    assert analysis.optimal_social_latency == pytest.approx(7.5)
    assert analysis.price_of_anarchy == pytest.approx(31.0 / 30.0)
    assert analysis.price_of_stability == pytest.approx(1.0)


def test_grid_has_two_od_classes_and_bounded_valid_paths() -> None:
    game = make_grid_game(population=6, paths_per_agent=4)

    assert game.population == 6
    assert len(game.edges) == 34
    assert {(agent.origin, agent.destination) for agent in game.agents} == {
        ("r0c0", "r2c3"),
        ("r2c0", "r0c3"),
    }
    assert all(1 <= count <= 4 for count in game.action_counts)
    assert all(
        len(action.edges) == len(set(action.edges))
        for agent in game.agents
        for action in agent.actions
    )
    game.edge_loads(tuple(0 for _ in game.agents))

    explicit = make_grid_game(agents_by_class=(2, 3), paths_per_agent=2, tolled=True)
    assert explicit.population == 5
    assert explicit.action_counts == (2, 2, 2, 2, 2)
    assert explicit.is_tolled

    with pytest.raises(ValueError, match="sum"):
        make_grid_game(population=6, agents_by_class=(2, 3))


def test_random_affine_network_is_seeded_connected_and_feasible() -> None:
    first = make_random_affine_game(19, nodes=7, n_agents=6, od_classes=2, paths_per_agent=3)
    repeated = make_random_affine_game(19, nodes=7, n_agents=6, od_classes=2, paths_per_agent=3)
    different = make_random_affine_game(20, nodes=7, n_agents=6, od_classes=2, paths_per_agent=3)

    assert first.to_dict() == repeated.to_dict()
    assert first.to_dict() != different.to_dict()
    graph = nx.DiGraph((edge.source, edge.target) for edge in first.edges)
    assert nx.is_strongly_connected(graph)
    assert len({(agent.origin, agent.destination) for agent in first.agents}) == 2
    assert all(1 <= count <= 3 for count in first.action_counts)
    assert all(
        isinstance(edge.latency, AffineLatency)
        and edge.latency.normalized
        and edge.latency.slope > 0
        and edge.latency.value(2, first.population) >= edge.latency.value(1, first.population)
        for edge in first.edges
    )
    first.edge_loads(tuple(0 for _ in first.agents))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"nodes": 3}, "nodes"),
        ({"n_agents": 0}, "n_agents"),
        ({"n_agents": 2, "od_classes": 3}, "od_classes"),
        ({"paths_per_agent": 0}, "paths_per_agent"),
        ({"edge_probability": 1.1}, "edge_probability"),
    ],
)
def test_random_affine_network_validates_configuration(
    kwargs: dict[str, int | float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        make_random_affine_game(1, **kwargs)  # type: ignore[arg-type]
