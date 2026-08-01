"""Unit tests for latency functions and normalized-load semantics."""

from __future__ import annotations

import pytest

from efficient_equilibria.latency import AffineLatency, ConstantLatency, PolynomialLatency


def test_constant_latency_is_load_independent_but_validates_inputs() -> None:
    latency = ConstantLatency(2.5)
    assert latency.value(0, 7) == 2.5
    assert latency.value(6, 7) == 2.5
    assert latency.label() == "2.5"
    assert latency.to_dict()["kind"] == "constant"

    with pytest.raises(ValueError, match="nonnegative"):
        ConstantLatency(-0.1)
    with pytest.raises(ValueError, match="finite"):
        ConstantLatency(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        ConstantLatency(float("inf"))
    with pytest.raises(ValueError, match="load"):
        latency.value(-1, 7)
    with pytest.raises(ValueError, match="population"):
        latency.value(0, 0)


def test_affine_latency_supports_raw_and_normalized_loads() -> None:
    raw = AffineLatency(intercept=0.5, slope=1.25)
    normalized = AffineLatency(intercept=0.5, slope=1.25, normalized=True)

    assert raw.value(4, 8) == pytest.approx(5.5)
    assert normalized.value(4, 8) == pytest.approx(1.125)
    assert raw.label() == "0.5 + 1.25k"
    assert normalized.label() == "0.5 + 1.25x"
    assert normalized.to_dict() == {
        "kind": "affine",
        "intercept": 0.5,
        "slope": 1.25,
        "normalized": True,
    }

    with pytest.raises(ValueError, match="nonnegative"):
        AffineLatency(-1.0, 1.0)
    with pytest.raises(ValueError, match="nonnegative"):
        AffineLatency(1.0, -1.0)
    with pytest.raises(ValueError, match="finite"):
        AffineLatency(float("nan"), 1.0)
    with pytest.raises(ValueError, match="finite"):
        AffineLatency(1.0, float("inf"))


def test_polynomial_latency_uses_ascending_coefficients() -> None:
    raw = PolynomialLatency((1.0, 2.0, 3.0))
    normalized = PolynomialLatency((1.0, 2.0, 3.0), normalized=True)

    assert raw.value(2, 4) == pytest.approx(17.0)
    assert normalized.value(2, 4) == pytest.approx(2.75)
    assert raw.label() == "1 + 2k + 3k^2"
    assert PolynomialLatency((0.0, 1.0, 1.0), normalized=True).label() == "x + x^2"

    with pytest.raises(ValueError, match="at least one"):
        PolynomialLatency(())
    with pytest.raises(ValueError, match="nonnegative"):
        PolynomialLatency((1.0, -0.5))
    with pytest.raises(ValueError, match="finite"):
        PolynomialLatency((1.0, float("nan")))
