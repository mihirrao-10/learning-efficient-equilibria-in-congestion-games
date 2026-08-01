"""Reproducible connected random affine-network benchmarks."""

from __future__ import annotations

import numpy as np

from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame
from efficient_equilibria.latency import AffineLatency
from efficient_equilibria.paths import bounded_k_shortest_simple_paths
from efficient_equilibria.tolls import MarginalExternalityToll, NoToll


def make_random_affine_game(
    seed: int,
    *,
    nodes: int = 7,
    n_agents: int = 6,
    od_classes: int = 2,
    paths_per_agent: int = 4,
    edge_probability: float = 0.28,
    tolled: bool = False,
) -> NetworkCongestionGame:
    """Build a seeded strongly connected directed affine-latency game.

    A bidirected ring guarantees connectivity; independently sampled extra arcs
    add route diversity.  All coefficients are nonnegative, slopes are strictly
    positive, and path sets are explicitly capped by ``paths_per_agent``.
    """

    if nodes < 4:
        raise ValueError("nodes must be at least four")
    if n_agents <= 0:
        raise ValueError("n_agents must be positive")
    if od_classes <= 0 or od_classes > n_agents:
        raise ValueError("od_classes must be between one and n_agents")
    if od_classes > nodes * (nodes - 1):
        raise ValueError("too many distinct OD classes for the node count")
    if paths_per_agent <= 0:
        raise ValueError("paths_per_agent must be positive")
    if not 0.0 <= edge_probability <= 1.0:
        raise ValueError("edge_probability must lie in [0, 1]")

    rng = np.random.default_rng(seed)
    node_names = tuple(f"n{index}" for index in range(nodes))
    arc_pairs: set[tuple[int, int]] = set()
    for index in range(nodes):
        neighbor = (index + 1) % nodes
        arc_pairs.add((index, neighbor))
        arc_pairs.add((neighbor, index))
    for source in range(nodes):
        for target in range(nodes):
            if source == target or (source, target) in arc_pairs:
                continue
            if rng.random() < edge_probability:
                arc_pairs.add((source, target))

    edges: list[EdgeSpec] = []
    for source, target in sorted(arc_pairs):
        intercept = round(float(rng.uniform(0.12, 0.85)), 4)
        slope = round(float(rng.uniform(0.18, 1.10)), 4)
        source_name = node_names[source]
        target_name = node_names[target]
        edges.append(
            EdgeSpec(
                f"{source_name}-{target_name}",
                source_name,
                target_name,
                AffineLatency(intercept, slope, normalized=True),
            )
        )

    possible_od_pairs = tuple(
        (source, target) for source in node_names for target in node_names if source != target
    )
    selected_indices = rng.choice(len(possible_od_pairs), size=od_classes, replace=False)
    selected_od_pairs = tuple(possible_od_pairs[int(index)] for index in selected_indices)
    class_paths = tuple(
        bounded_k_shortest_simple_paths(edges, origin, destination, paths_per_agent)
        for origin, destination in selected_od_pairs
    )

    agents = tuple(
        AgentSpec(
            f"class-{class_index + 1}-agent-{agent_index}",
            selected_od_pairs[class_index][0],
            selected_od_pairs[class_index][1],
            class_paths[class_index],
        )
        for agent_index in range(n_agents)
        for class_index in (agent_index % od_classes,)
    )
    policy = MarginalExternalityToll() if tolled else NoToll()
    return NetworkCongestionGame(edges, agents, policy, name=f"random-affine-seed-{seed}")
