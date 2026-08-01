"""Tests for bounded directed path-action generation."""

from __future__ import annotations

import pytest

from efficient_equilibria.game import EdgeSpec
from efficient_equilibria.latency import ConstantLatency
from efficient_equilibria.paths import bounded_k_shortest_simple_paths


def _path_edges() -> tuple[EdgeSpec, ...]:
    return (
        EdgeSpec("s-a", "s", "a", ConstantLatency(1.0)),
        EdgeSpec("a-t", "a", "t", ConstantLatency(1.0)),
        EdgeSpec("s-b", "s", "b", ConstantLatency(1.0)),
        EdgeSpec("b-t", "b", "t", ConstantLatency(1.5)),
        EdgeSpec("s-t", "s", "t", ConstantLatency(3.0)),
    )


def test_bounded_shortest_paths_are_ordered_and_capped() -> None:
    paths = bounded_k_shortest_simple_paths(_path_edges(), "s", "t", 2)

    assert len(paths) == 2
    assert paths[0].name == "path-1"
    assert paths[0].edges == ("s-a", "a-t")
    assert paths[1].edges == ("s-b", "b-t")
    assert len(bounded_k_shortest_simple_paths(_path_edges(), "s", "t", 20)) == 3


def test_path_generation_rejects_invalid_requests() -> None:
    with pytest.raises(ValueError, match="positive"):
        bounded_k_shortest_simple_paths(_path_edges(), "s", "t", 0)
    with pytest.raises(ValueError, match="appear"):
        bounded_k_shortest_simple_paths(_path_edges(), "missing", "t", 2)

    disconnected = (
        EdgeSpec("s-a", "s", "a", ConstantLatency(1.0)),
        EdgeSpec("t-u", "t", "u", ConstantLatency(1.0)),
    )
    with pytest.raises(ValueError, match="no directed path"):
        bounded_k_shortest_simple_paths(disconnected, "s", "t", 2)


def test_parallel_edges_require_explicit_actions() -> None:
    parallel = (
        EdgeSpec("route-a", "s", "t", ConstantLatency(1.0)),
        EdgeSpec("route-b", "s", "t", ConstantLatency(2.0)),
    )
    with pytest.raises(ValueError, match="parallel edges"):
        bounded_k_shortest_simple_paths(parallel, "s", "t", 2)
