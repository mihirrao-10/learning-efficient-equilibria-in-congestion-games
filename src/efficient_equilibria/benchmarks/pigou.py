"""Finite-population Pigou routing benchmark."""

from __future__ import annotations

from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame, PathAction
from efficient_equilibria.latency import AffineLatency, ConstantLatency
from efficient_equilibria.tolls import MarginalExternalityToll, NoToll


def make_pigou_game(population: int = 20, *, tolled: bool = False) -> NetworkCongestionGame:
    """Build the two-route Pigou game with costs ``1`` and ``x = k/N``.

    Action zero is the constant route and action one is the normalized-load
    route.  Keeping that order stable makes load-scaling experiments and public
    result files straightforward to interpret.
    """

    if population <= 0:
        raise ValueError("population must be positive")

    edges = (
        EdgeSpec("constant", "s", "t", ConstantLatency(1.0)),
        EdgeSpec("congestion", "s", "t", AffineLatency(0.0, 1.0, normalized=True)),
    )
    actions = (
        PathAction("constant", ("constant",)),
        PathAction("congestion", ("congestion",)),
    )
    agents = tuple(AgentSpec(f"agent-{index}", "s", "t", actions) for index in range(population))
    policy = MarginalExternalityToll() if tolled else NoToll()
    return NetworkCongestionGame(edges, agents, policy, name="pigou")
