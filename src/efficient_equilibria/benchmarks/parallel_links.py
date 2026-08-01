"""Parallel-link equilibrium-selection benchmark."""

from __future__ import annotations

from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame, PathAction
from efficient_equilibria.latency import AffineLatency
from efficient_equilibria.tolls import MarginalExternalityToll, NoToll


def make_parallel_links_game(population: int = 6, *, tolled: bool = False) -> NetworkCongestionGame:
    """Build a three-link atomic load-balancing game.

    At the default population of six, the untolled game has exactly two Nash
    load vectors: ``(2, 2, 2)`` with social latency 7.5 and ``(2, 3, 1)`` with
    social latency 7.75.  Ties at the unilateral-deviation boundary create
    equilibrium-selection sensitivity without making any two links identical.
    """

    if population <= 0:
        raise ValueError("population must be positive")

    edges = (
        EdgeSpec("link-a", "s", "t", AffineLatency(0.0, 0.5)),
        EdgeSpec("link-b", "s", "t", AffineLatency(1.0, 0.15)),
        EdgeSpec("link-c", "s", "t", AffineLatency(1.35, 0.05)),
    )
    actions = tuple(PathAction(edge.edge_id, (edge.edge_id,)) for edge in edges)
    agents = tuple(AgentSpec(f"agent-{index}", "s", "t", actions) for index in range(population))
    policy = MarginalExternalityToll() if tolled else NoToll()
    return NetworkCongestionGame(edges, agents, policy, name="parallel-links")
