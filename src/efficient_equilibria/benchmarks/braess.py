"""Normalized atomic version of the classic Braess network."""

from __future__ import annotations

from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame, PathAction
from efficient_equilibria.latency import AffineLatency, ConstantLatency
from efficient_equilibria.tolls import MarginalExternalityToll, NoToll


def make_braess_game(
    population: int = 20,
    *,
    central_edge: bool = True,
    tolled: bool = False,
) -> NetworkCongestionGame:
    """Build the normalized Braess network, optionally removing ``v -> w``.

    The outer routes have costs ``x + 1``.  When present, the zero-latency
    central edge enables the zig-zag route with cost ``x_sv + x_wt``.
    """

    if population <= 0:
        raise ValueError("population must be positive")

    edges: tuple[EdgeSpec, ...] = (
        EdgeSpec("s-v", "s", "v", AffineLatency(0.0, 1.0, normalized=True)),
        EdgeSpec("v-t", "v", "t", ConstantLatency(1.0)),
        EdgeSpec("s-w", "s", "w", ConstantLatency(1.0)),
        EdgeSpec("w-t", "w", "t", AffineLatency(0.0, 1.0, normalized=True)),
    )
    actions: tuple[PathAction, ...] = (
        PathAction("upper", ("s-v", "v-t")),
        PathAction("lower", ("s-w", "w-t")),
    )
    if central_edge:
        edges += (EdgeSpec("v-w", "v", "w", ConstantLatency(0.0)),)
        actions += (PathAction("zigzag", ("s-v", "v-w", "w-t")),)

    agents = tuple(AgentSpec(f"agent-{index}", "s", "t", actions) for index in range(population))
    policy = MarginalExternalityToll() if tolled else NoToll()
    variant = "central" if central_edge else "removed"
    return NetworkCongestionGame(edges, agents, policy, name=f"braess-{variant}")
