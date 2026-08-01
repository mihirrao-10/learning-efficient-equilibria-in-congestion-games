"""Tests for validated experiment-suite configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from efficient_equilibria.config import load_suite_config


def valid_config() -> dict[str, Any]:
    return {
        "name": "quick",
        "seeds": [7],
        "horizon": 3,
        "algorithms": ["best_response", "hedge"],
        "benchmarks": ["pigou"],
        "toll_conditions": [False, True],
        "benchmark_population": {"pigou": 3},
        "algorithm_parameters": {"hedge": {"learning_rate": 0.25}},
        "exact_profile_threshold": 1_000,
        "trajectory_points": 4,
        "invariant_samples": 2,
        "output": "results/aggregate/test.json",
    }


def write_config(path: Path, payload: object) -> Path:
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_load_suite_config_canonicalizes_valid_yaml(tmp_path: Path) -> None:
    config = load_suite_config(write_config(tmp_path / "suite.yaml", valid_config()))

    assert config.name == "quick"
    assert config.seeds == (7,)
    assert config.algorithms == ("best_response", "hedge")
    assert config.benchmarks == ("pigou",)
    assert config.toll_conditions == (False, True)
    assert config.output == Path("results/aggregate/test.json")
    assert config.algorithm_parameters["hedge"]["learning_rate"] == 0.25


def test_load_suite_config_reports_missing_and_malformed_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        load_suite_config(tmp_path / "missing.yaml")

    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("benchmarks: [pigou", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid YAML"):
        load_suite_config(malformed)

    with pytest.raises(ValueError, match="must be a mapping"):
        load_suite_config(write_config(tmp_path / "list.yaml", ["quick"]))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("name", "smoke", "suite name"),
        ("seeds", [], "seeds"),
        ("seeds", [4, 4], "unique"),
        ("seeds", [-1], "nonnegative"),
        ("horizon", 0, "horizon"),
        ("algorithms", [], "nonempty"),
        ("algorithms", ["hedge", "hedge"], "unique"),
        ("algorithms", ["oracle"], "unknown algorithms"),
        ("benchmarks", [], "nonempty"),
        ("benchmarks", ["pigou", "pigou"], "unique"),
        ("benchmarks", ["unknown"], "unknown learning benchmarks"),
        ("toll_conditions", [], "toll condition"),
        ("toll_conditions", [False, False], "unique"),
        ("exact_profile_threshold", 0, "threshold"),
        ("trajectory_points", 1, "trajectory_points"),
        ("invariant_samples", 0, "invariant_samples"),
    ],
)
def test_invalid_scalar_and_sequence_fields_are_rejected(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    payload = valid_config()
    payload[field] = value

    with pytest.raises(ValueError, match=message):
        load_suite_config(write_config(tmp_path / f"{field}.yaml", payload))


def test_benchmark_population_is_complete_and_positive(tmp_path: Path) -> None:
    missing = valid_config()
    missing["benchmark_population"] = {}
    with pytest.raises(ValueError, match="missing benchmark populations"):
        load_suite_config(write_config(tmp_path / "missing-population.yaml", missing))

    nonpositive = valid_config()
    nonpositive["benchmark_population"] = {"pigou": 0}
    with pytest.raises(ValueError, match="must be positive"):
        load_suite_config(write_config(tmp_path / "zero-population.yaml", nonpositive))


@pytest.mark.parametrize("field", ["benchmark_population", "algorithm_parameters"])
def test_mapping_fields_reject_non_mappings(tmp_path: Path, field: str) -> None:
    payload = valid_config()
    payload[field] = []

    with pytest.raises(ValueError, match="must be a mapping"):
        load_suite_config(write_config(tmp_path / f"{field}.yaml", payload))


@pytest.mark.parametrize("value", [["false"], [0, 1], True])
def test_toll_conditions_require_yaml_booleans(tmp_path: Path, value: object) -> None:
    payload = valid_config()
    payload["toll_conditions"] = value

    with pytest.raises(ValueError, match="sequence of booleans"):
        load_suite_config(write_config(tmp_path / "tolls.yaml", payload))
