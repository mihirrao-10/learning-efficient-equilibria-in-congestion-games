"""Monotone edge-latency functions with raw or population-normalized load."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Protocol, runtime_checkable


@runtime_checkable
class LatencyFunction(Protocol):
    """Protocol implemented by edge latency functions."""

    @property
    def normalized(self) -> bool:
        """Whether integer load is divided by the game population."""

    def value(self, load: int, population: int) -> float:
        """Return latency at an integer edge load."""

    def label(self) -> str:
        """Return a compact mathematical label."""

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable description."""


def _argument(load: int, population: int, normalized: bool) -> float:
    if load < 0:
        raise ValueError("load must be nonnegative")
    if population <= 0:
        raise ValueError("population must be positive")
    return load / population if normalized else float(load)


@dataclass(frozen=True, slots=True)
class ConstantLatency:
    """Constant nonnegative latency."""

    constant: float
    normalized: bool = False

    def __post_init__(self) -> None:
        if not isfinite(self.constant) or self.constant < 0:
            raise ValueError("constant latency must be finite and nonnegative")

    def value(self, load: int, population: int) -> float:
        _argument(load, population, self.normalized)
        return float(self.constant)

    def label(self) -> str:
        return f"{self.constant:g}"

    def to_dict(self) -> dict[str, object]:
        return {"kind": "constant", "constant": self.constant, "normalized": self.normalized}


@dataclass(frozen=True, slots=True)
class AffineLatency:
    """Latency ``intercept + slope * load``."""

    intercept: float
    slope: float
    normalized: bool = False

    def __post_init__(self) -> None:
        if (
            not isfinite(self.intercept)
            or not isfinite(self.slope)
            or self.intercept < 0
            or self.slope < 0
        ):
            raise ValueError("affine latency coefficients must be finite and nonnegative")

    def value(self, load: int, population: int) -> float:
        x = _argument(load, population, self.normalized)
        return float(self.intercept + self.slope * x)

    def label(self) -> str:
        variable = "x" if self.normalized else "k"
        if self.slope == 0:
            return f"{self.intercept:g}"
        if self.intercept == 0:
            return variable if self.slope == 1 else f"{self.slope:g}{variable}"
        return f"{self.intercept:g} + {self.slope:g}{variable}"

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "affine",
            "intercept": self.intercept,
            "slope": self.slope,
            "normalized": self.normalized,
        }


@dataclass(frozen=True, slots=True)
class PolynomialLatency:
    """Polynomial latency with coefficients in ascending degree order."""

    coefficients: tuple[float, ...]
    normalized: bool = False

    def __post_init__(self) -> None:
        if not self.coefficients:
            raise ValueError("a polynomial needs at least one coefficient")
        if any(
            not isfinite(coefficient) or coefficient < 0
            for coefficient in self.coefficients
        ):
            raise ValueError("polynomial coefficients must be finite and nonnegative")

    def value(self, load: int, population: int) -> float:
        x = _argument(load, population, self.normalized)
        return float(sum(coefficient * x**degree for degree, coefficient in enumerate(self.coefficients)))

    def label(self) -> str:
        variable = "x" if self.normalized else "k"
        terms: list[str] = []
        for degree, coefficient in enumerate(self.coefficients):
            if coefficient == 0:
                continue
            if degree == 0:
                terms.append(f"{coefficient:g}")
            elif degree == 1:
                terms.append(variable if coefficient == 1 else f"{coefficient:g}{variable}")
            else:
                prefix = "" if coefficient == 1 else f"{coefficient:g}"
                terms.append(f"{prefix}{variable}^{degree}")
        return " + ".join(terms) if terms else "0"

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": "polynomial",
            "coefficients": list(self.coefficients),
            "normalized": self.normalized,
        }
