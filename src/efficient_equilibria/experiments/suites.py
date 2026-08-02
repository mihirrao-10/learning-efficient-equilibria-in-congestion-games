"""Benchmark registries and paired deterministic seed construction."""

from __future__ import annotations

import hashlib

import numpy as np

from efficient_equilibria.benchmarks import (
    make_braess_game,
    make_grid_game,
    make_parallel_links_game,
    make_pigou_game,
)
from efficient_equilibria.game import NetworkCongestionGame, Profile

REPLAY_BENCHMARKS = ("braess", "pigou", "parallel_links", "grid")
REPLAY_DEFAULT_POPULATIONS = {
    "pigou": 10,
    "braess": 8,
    "parallel_links": 6,
    "grid": 6,
}


def stable_child_seed(*parts: object) -> int:
    """Derive a process-independent NumPy seed from semantic labels."""

    digest = hashlib.blake2b(
        "|".join(str(part) for part in parts).encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big") % (2**32 - 1)


def make_learning_game(benchmark: str, population: int, *, tolled: bool) -> NetworkCongestionGame:
    """Construct one principal learning benchmark."""

    if benchmark == "pigou":
        return make_pigou_game(population=population, tolled=tolled)
    if benchmark == "parallel_links":
        return make_parallel_links_game(population=population, tolled=tolled)
    if benchmark == "grid":
        return make_grid_game(population=population, tolled=tolled, paths_per_agent=4)
    raise ValueError(f"unknown learning benchmark: {benchmark}")


def make_replay_game(benchmark: str, population: int, *, tolled: bool) -> NetworkCongestionGame:
    """Construct one network used by the public representative replays."""

    if benchmark == "braess":
        return make_braess_game(population=population, central_edge=True, tolled=tolled)
    return make_learning_game(benchmark, population, tolled=tolled)


def paired_initial_profile(game: NetworkCongestionGame, benchmark: str, seed: int) -> Profile:
    """Sample the common starting profile for every algorithm/toll pair."""

    rng = np.random.default_rng(stable_child_seed("initial", benchmark, seed))
    return tuple(int(rng.integers(action_count)) for action_count in game.action_counts)


def network_payload(game: NetworkCongestionGame, benchmark: str) -> dict[str, object]:
    """Return deterministic browser coordinates and edge annotations."""

    node_ids = sorted({edge.source for edge in game.edges} | {edge.target for edge in game.edges})
    if benchmark in {"pigou", "parallel_links"}:
        coordinates = {"s": (70, 180), "t": (550, 180)}
    elif benchmark == "braess":
        coordinates = {
            "s": (70, 180),
            "v": (290, 70),
            "w": (290, 290),
            "t": (550, 180),
        }
    elif benchmark == "grid":
        coordinates = {
            node: (80 + int(node[3]) * 150, 70 + int(node[1]) * 110)
            for node in node_ids
            if node.startswith("r") and "c" in node
        }
    else:
        coordinates = {node: (80 + index * 90, 180) for index, node in enumerate(node_ids)}
    sources = {agent.origin for agent in game.agents}
    targets = {agent.destination for agent in game.agents}
    nodes = []
    for node in node_ids:
        x, y = coordinates.get(node, (310, 180))
        kind = "source" if node in sources else "terminal" if node in targets else "internal"
        nodes.append({"id": node, "label": node, "x": x, "y": y, "kind": kind})
    edge_offsets: dict[str, int] = {}
    if benchmark in {"pigou", "parallel_links"}:
        ordered = [edge.edge_id for edge in game.edges]
        center = (len(ordered) - 1) / 2
        edge_offsets = {
            edge_id: int((index - center) * 80) for index, edge_id in enumerate(ordered)
        }
    else:
        directed_pairs = {(edge.source, edge.target) for edge in game.edges}
        edge_offsets = {
            edge.edge_id: 18
            if (edge.target, edge.source) in directed_pairs
            else 0
            for edge in game.edges
        }
    return {
        "population": game.population,
        "nodes": nodes,
        "edges": [
            {
                "id": edge.edge_id,
                "source": edge.source,
                "target": edge.target,
                "latency_label": edge.latency.label(),
                "toll_label": (
                    "marginal"
                    if game.is_tolled
                    and edge.latency.value(game.population, game.population)
                    > edge.latency.value(game.population - 1, game.population)
                    else ""
                ),
                "offset": edge_offsets.get(edge.edge_id, 0),
            }
            for edge in game.edges
        ],
        "agents": [
            {
                "id": agent.agent_id,
                "origin": agent.origin,
                "destination": agent.destination,
                "actions": [
                    {"name": action.name, "edges": list(action.edges)}
                    for action in agent.actions
                ],
            }
            for agent in game.agents
        ],
    }
