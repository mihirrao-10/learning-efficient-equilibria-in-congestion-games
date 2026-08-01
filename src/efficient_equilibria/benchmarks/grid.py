"""Directed-grid benchmark with two origin-destination classes."""

from __future__ import annotations

from efficient_equilibria.game import AgentSpec, EdgeSpec, NetworkCongestionGame
from efficient_equilibria.latency import AffineLatency
from efficient_equilibria.paths import bounded_k_shortest_simple_paths
from efficient_equilibria.tolls import MarginalExternalityToll, NoToll


def _node(row: int, column: int) -> str:
    return f"r{row}c{column}"


def _grid_edges(rows: int = 3, columns: int = 4) -> tuple[EdgeSpec, ...]:
    edges: list[EdgeSpec] = []
    for row in range(rows):
        for column in range(columns - 1):
            left = _node(row, column)
            right = _node(row, column + 1)
            east_intercept = 0.16 + 0.03 * row
            east_slope = 0.48 + 0.12 * ((row + column) % 2)
            west_intercept = 0.30 + 0.02 * row
            west_slope = 0.36 + 0.08 * ((row + column) % 2)
            edges.append(
                EdgeSpec(
                    f"{left}-{right}",
                    left,
                    right,
                    AffineLatency(east_intercept, east_slope, normalized=True),
                )
            )
            edges.append(
                EdgeSpec(
                    f"{right}-{left}",
                    right,
                    left,
                    AffineLatency(west_intercept, west_slope, normalized=True),
                )
            )

    for row in range(rows - 1):
        for column in range(columns):
            top = _node(row, column)
            bottom = _node(row + 1, column)
            vertical_slope = 0.42 + 0.14 * (column % 2)
            edges.append(
                EdgeSpec(
                    f"{top}-{bottom}",
                    top,
                    bottom,
                    AffineLatency(0.20 + 0.02 * column, vertical_slope, normalized=True),
                )
            )
            edges.append(
                EdgeSpec(
                    f"{bottom}-{top}",
                    bottom,
                    top,
                    AffineLatency(0.22 + 0.02 * column, vertical_slope + 0.06, normalized=True),
                )
            )
    return tuple(edges)


def make_grid_game(
    population: int | None = None,
    *,
    agents_by_class: tuple[int, int] | None = None,
    paths_per_agent: int = 4,
    tolled: bool = False,
) -> NetworkCongestionGame:
    """Build a 3-by-4 bidirected grid with two crossing OD classes.

    ``agents_by_class`` can specify the two class sizes explicitly.  Otherwise
    ``population`` (six by default) is split as evenly as possible.  Every
    player in a class receives the same bounded set of free-flow-shortest simple
    paths.
    """

    if paths_per_agent <= 0:
        raise ValueError("paths_per_agent must be positive")
    if agents_by_class is not None:
        if len(agents_by_class) != 2 or any(count <= 0 for count in agents_by_class):
            raise ValueError("agents_by_class must contain two positive counts")
        class_counts = agents_by_class
        total = sum(class_counts)
        if population is not None and population != total:
            raise ValueError("population must equal the sum of agents_by_class")
    else:
        total = 6 if population is None else population
        if total < 2:
            raise ValueError("grid population must be at least two")
        class_counts = ((total + 1) // 2, total // 2)

    edges = _grid_edges()
    od_pairs = ((_node(0, 0), _node(2, 3)), (_node(2, 0), _node(0, 3)))
    paths = tuple(
        bounded_k_shortest_simple_paths(edges, origin, destination, paths_per_agent)
        for origin, destination in od_pairs
    )
    agents: list[AgentSpec] = []
    for class_index, ((origin, destination), count) in enumerate(
        zip(od_pairs, class_counts, strict=True)
    ):
        agents.extend(
            AgentSpec(
                f"class-{class_index + 1}-agent-{agent_index}",
                origin,
                destination,
                paths[class_index],
            )
            for agent_index in range(count)
        )

    policy = MarginalExternalityToll() if tolled else NoToll()
    return NetworkCongestionGame(edges, agents, policy, name="directed-grid")
