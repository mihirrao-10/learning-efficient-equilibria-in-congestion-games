"""Bounded shortest-simple-path construction for benchmark action sets."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import islice, pairwise

import networkx as nx

from efficient_equilibria.game import EdgeSpec, PathAction


def bounded_k_shortest_simple_paths(
    edges: Sequence[EdgeSpec], origin: str, destination: str, k: int
) -> tuple[PathAction, ...]:
    """Return up to ``k`` free-flow-shortest directed simple paths.

    The generator is intended for ordinary directed graphs. Parallel edges should
    be supplied as explicit benchmark actions because NetworkX's simple-path
    generator does not distinguish parallel resources.
    """

    if k <= 0:
        raise ValueError("k must be positive")
    graph: nx.DiGraph[str] = nx.DiGraph()
    edge_by_pair: dict[tuple[str, str], EdgeSpec] = {}
    for edge in edges:
        pair = (edge.source, edge.target)
        if pair in edge_by_pair:
            raise ValueError("parallel edges require explicit path actions")
        edge_by_pair[pair] = edge
        graph.add_edge(
            edge.source,
            edge.target,
            weight=edge.latency.value(0, 1),
        )
    if origin not in graph or destination not in graph:
        raise ValueError("origin and destination must appear in the graph")
    try:
        node_paths = list(
            islice(nx.shortest_simple_paths(graph, origin, destination, weight="weight"), k)
        )
    except nx.NetworkXNoPath as error:
        raise ValueError(f"no directed path from {origin!r} to {destination!r}") from error
    actions: list[PathAction] = []
    for index, nodes in enumerate(node_paths):
        path_edges = tuple(
            edge_by_pair[(left, right)].edge_id
            for left, right in pairwise(nodes)
        )
        actions.append(PathAction(name=f"path-{index + 1}", edges=path_edges))
    if not actions:
        raise ValueError(f"no directed path from {origin!r} to {destination!r}")
    return tuple(actions)
