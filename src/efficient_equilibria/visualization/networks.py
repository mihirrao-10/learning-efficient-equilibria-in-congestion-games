"""Reusable, load-aware network drawing for publication figures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

# Okabe-Ito-derived colors: categories also differ by shape, line style, or labels.
INK = "#18212b"
MUTED = "#5f6b76"
GRID = "#d9e0e7"
BLUE = "#0072b2"
SKY = "#56b4e9"
GREEN = "#009e73"
ORANGE = "#e69f00"
VERMILION = "#d55e00"
PURPLE = "#cc79a7"


def draw_network(
    ax: Axes,
    nodes: Sequence[Mapping[str, Any]],
    edges: Sequence[Mapping[str, Any]],
    loads: Mapping[str, float],
    *,
    title: str,
    tolls: Mapping[str, str] | None = None,
    show_edge_labels: bool = True,
) -> None:
    """Draw a directed network with edge width proportional to observed load.

    Node dictionaries require ``id``, ``x``, and ``y``.  Edge dictionaries
    require ``id``, ``source``, and ``target`` and may include
    ``latency_label`` and ``label_offset``.  Toll annotations are rendered on a
    separate line and with a distinct symbol, never folded into latency.
    """

    if not nodes or not edges:
        raise ValueError("network figures require nonempty nodes and edges")
    positions = _normalized_positions(nodes)
    maximum_load = max((float(loads.get(str(edge["id"]), 0.0)) for edge in edges), default=0.0)
    maximum_load = max(maximum_load, 1.0)
    edge_pairs = {(str(edge["source"]), str(edge["target"])) for edge in edges}

    for edge in edges:
        edge_id = str(edge["id"])
        source = str(edge["source"])
        target = str(edge["target"])
        start = positions[source]
        end = positions[target]
        load = float(loads.get(edge_id, 0.0))
        reciprocal = (target, source) in edge_pairs
        curvature = 0.10 * (1 if source < target else -1) if reciprocal else 0.0
        width = 0.9 + 4.6 * load / maximum_load
        color = BLUE if load > 1e-12 else "#aeb8c2"
        alpha = 0.94 if load > 1e-12 else 0.42
        arrow = FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=11,
            connectionstyle=f"arc3,rad={curvature}",
            linewidth=width,
            color=color,
            alpha=alpha,
            shrinkA=14,
            shrinkB=14,
            capstyle="round",
            joinstyle="round",
            zorder=1,
        )
        ax.add_patch(arrow)
        if show_edge_labels:
            _draw_edge_label(
                ax,
                edge,
                start,
                end,
                load,
                tolls.get(edge_id, "") if tolls else "",
                curvature,
            )

    for node in nodes:
        node_id = str(node["id"])
        x, y = positions[node_id]
        kind = str(node.get("kind", "internal"))
        marker, face, size = _node_style(kind)
        ax.scatter(
            [x],
            [y],
            s=size,
            marker=marker,
            facecolor=face,
            edgecolor=INK,
            linewidth=1.4,
            zorder=4,
        )
        ax.text(
            x,
            y,
            str(node.get("label", node_id)),
            ha="center",
            va="center",
            color=INK,
            fontsize=9,
            fontweight="bold",
            zorder=5,
        )

    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=10)
    ax.set_xlim(-0.09, 1.09)
    ax.set_ylim(-0.10, 1.10)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="s",
                color="none",
                markerfacecolor=SKY,
                markeredgecolor=INK,
                markersize=9,
                label="origin",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                markerfacecolor=ORANGE,
                markeredgecolor=INK,
                markersize=8,
                label="destination",
            ),
            Line2D([0], [0], color=BLUE, linewidth=4, label="width = observed load"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.07),
        ncol=3,
        frameon=False,
        fontsize=8,
    )


def braess_network_spec(
    analysis: Mapping[str, Any],
    *,
    include_central: bool,
    tolled: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float], dict[str, str]]:
    """Build a Braess diagram specification from an exact-analysis result row."""

    profile = representative_equilibrium(analysis)
    raw_loads = _mapping(profile, "edge_loads")
    loads = {str(key): float(value) for key, value in raw_loads.items()}
    population = len(_sequence(profile, "profile"))
    if population <= 0:
        raise ValueError("Braess analysis profile must contain at least one agent")

    nodes: list[dict[str, Any]] = [
        {"id": "s", "label": "s", "kind": "source", "x": 0.0, "y": 0.5},
        {"id": "v", "label": "v", "kind": "internal", "x": 0.38, "y": 0.88},
        {"id": "w", "label": "w", "kind": "internal", "x": 0.38, "y": 0.12},
        {"id": "t", "label": "t", "kind": "terminal", "x": 0.92, "y": 0.5},
    ]
    edges: list[dict[str, Any]] = [
        {
            "id": "s-v",
            "source": "s",
            "target": "v",
            "latency_label": "c(x)=x",
            "label_offset": (0.00, 0.08),
        },
        {
            "id": "v-t",
            "source": "v",
            "target": "t",
            "latency_label": "c=1",
            "label_offset": (0.02, 0.08),
        },
        {
            "id": "s-w",
            "source": "s",
            "target": "w",
            "latency_label": "c=1",
            "label_offset": (0.00, -0.10),
        },
        {
            "id": "w-t",
            "source": "w",
            "target": "t",
            "latency_label": "c(x)=x",
            "label_offset": (0.02, -0.10),
        },
    ]
    if include_central:
        edges.append(
            {
                "id": "v-w",
                "source": "v",
                "target": "w",
                "latency_label": "c=0",
                "label_offset": (0.10, 0.0),
            }
        )

    tolls: dict[str, str] = {}
    if tolled:
        for edge in edges:
            edge_id = str(edge["id"])
            load = loads.get(edge_id, 0.0)
            toll = (
                max(0.0, load - 1.0) / population
                if edge_id in {"s-v", "w-t"}
                else 0.0
            )
            tolls[edge_id] = f"τ={toll:.3g}"
    return nodes, edges, loads, tolls


def representative_equilibrium(analysis: Mapping[str, Any]) -> Mapping[str, Any]:
    """Select the reported worst equilibrium, with a schema-compatible fallback."""

    representative = analysis.get("representative_worst_equilibrium")
    if isinstance(representative, Mapping):
        return representative
    equilibria = analysis.get("equilibria")
    if not isinstance(equilibria, Sequence) or isinstance(equilibria, (str, bytes)) or not equilibria:
        raise ValueError("Braess analysis is missing equilibrium profiles")
    candidates = [item for item in equilibria if isinstance(item, Mapping)]
    if not candidates:
        raise ValueError("Braess equilibrium profiles have an invalid schema")
    return max(candidates, key=lambda item: float(item.get("social_latency", float("-inf"))))


def _normalized_positions(nodes: Sequence[Mapping[str, Any]]) -> dict[str, tuple[float, float]]:
    raw = {
        str(node["id"]): (float(node["x"]), float(node["y"]))
        for node in nodes
    }
    xs = np.asarray([point[0] for point in raw.values()], dtype=np.float64)
    ys = np.asarray([point[1] for point in raw.values()], dtype=np.float64)
    x_span = max(float(np.ptp(xs)), 1.0)
    y_span = max(float(np.ptp(ys)), 1.0)
    return {
        node_id: ((x - float(np.min(xs))) / x_span, (y - float(np.min(ys))) / y_span)
        for node_id, (x, y) in raw.items()
    }


def _draw_edge_label(
    ax: Axes,
    edge: Mapping[str, Any],
    start: tuple[float, float],
    end: tuple[float, float],
    load: float,
    toll: str,
    curvature: float,
) -> None:
    x = (start[0] + end[0]) / 2
    y = (start[1] + end[1]) / 2
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    norm = max(float(np.hypot(dx, dy)), 1e-9)
    offset = edge.get("label_offset", (0.0, 0.0))
    if not isinstance(offset, Sequence) or len(offset) != 2:
        offset = (0.0, 0.0)
    x += float(offset[0]) - curvature * dy / norm * 0.18
    y += float(offset[1]) + curvature * dx / norm * 0.18
    latency_label = str(edge.get("latency_label", "latency reported in data"))
    label = f"{latency_label}  ·  load {load:g}"
    if toll:
        label += f"\n{toll} (transfer)"
    ax.text(
        x,
        y,
        label,
        ha="center",
        va="center",
        fontsize=7.5,
        color=INK,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": GRID, "alpha": 0.94},
        zorder=6,
    )


def _node_style(kind: str) -> tuple[str, str, float]:
    if kind == "source":
        return "s", SKY, 610.0
    if kind in {"terminal", "target", "destination"}:
        return "D", ORANGE, 570.0
    return "o", "white", 500.0


def _mapping(container: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = container.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"expected object field {key!r}")
    return value


def _sequence(container: Mapping[str, Any], key: str) -> Sequence[Any]:
    value = container.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"expected array field {key!r}")
    return value
