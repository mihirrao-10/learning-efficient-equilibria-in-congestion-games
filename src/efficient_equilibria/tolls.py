"""Load-dependent toll policies for atomic congestion games."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from efficient_equilibria.latency import LatencyFunction


@runtime_checkable
class TollPolicy(Protocol):
    """Protocol for an edge toll evaluated at the load including the user."""

    @property
    def name(self) -> str:
        """Short public policy label."""

    def toll(self, latency: LatencyFunction, load: int, population: int) -> float:
        """Return the payment made by each user at this load."""


@dataclass(frozen=True, slots=True)
class NoToll:
    """Zero-toll baseline."""

    name: str = "untolled"

    def toll(self, latency: LatencyFunction, load: int, population: int) -> float:
        del latency, load, population
        return 0.0


@dataclass(frozen=True, slots=True)
class MarginalExternalityToll:
    """Discrete Pigouvian toll ``(k-1)(c(k)-c(k-1))``."""

    name: str = "tolled"

    def toll(self, latency: LatencyFunction, load: int, population: int) -> float:
        if load <= 0:
            return 0.0
        return float((load - 1) * (latency.value(load, population) - latency.value(load - 1, population)))
