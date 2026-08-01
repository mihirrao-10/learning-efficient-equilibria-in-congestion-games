"""Validated YAML configuration for deterministic experiment suites."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ALGORITHMS = ("best_response", "fictitious_play", "hedge", "independent_q")
BENCHMARKS = ("pigou", "parallel_links", "grid")


@dataclass(frozen=True, slots=True)
class SuiteConfig:
    """Configuration shared by quick and full experiment suites."""

    name: str
    seeds: tuple[int, ...]
    horizon: int
    algorithms: tuple[str, ...]
    benchmarks: tuple[str, ...]
    toll_conditions: tuple[bool, ...]
    exact_profile_threshold: int
    trajectory_points: int
    output: Path
    benchmark_population: dict[str, int]
    algorithm_parameters: dict[str, dict[str, Any]]
    invariant_samples: int

    def __post_init__(self) -> None:
        if self.name not in {"quick", "full"}:
            raise ValueError("suite name must be 'quick' or 'full'")
        if not self.seeds or any(seed < 0 for seed in self.seeds):
            raise ValueError("seeds must be a nonempty sequence of nonnegative integers")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("suite seeds must be unique")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        unknown_algorithms = set(self.algorithms) - set(ALGORITHMS)
        if not self.algorithms:
            raise ValueError("algorithms must be nonempty")
        if unknown_algorithms:
            raise ValueError(f"unknown algorithms: {sorted(unknown_algorithms)}")
        if len(set(self.algorithms)) != len(self.algorithms):
            raise ValueError("suite algorithms must be unique")
        unknown_benchmarks = set(self.benchmarks) - set(BENCHMARKS)
        if not self.benchmarks:
            raise ValueError("benchmarks must be nonempty")
        if unknown_benchmarks:
            raise ValueError(f"unknown learning benchmarks: {sorted(unknown_benchmarks)}")
        if len(set(self.benchmarks)) != len(self.benchmarks):
            raise ValueError("suite benchmarks must be unique")
        if not self.toll_conditions:
            raise ValueError("at least one toll condition is required")
        if len(set(self.toll_conditions)) != len(self.toll_conditions):
            raise ValueError("toll conditions must be unique")
        if self.exact_profile_threshold <= 0:
            raise ValueError("exact profile threshold must be positive")
        if self.trajectory_points < 2:
            raise ValueError("trajectory_points must be at least two")
        if self.invariant_samples <= 0:
            raise ValueError("invariant_samples must be positive")
        missing = set(self.benchmarks) - set(self.benchmark_population)
        if missing:
            raise ValueError(f"missing benchmark populations: {sorted(missing)}")
        if any(population <= 0 for population in self.benchmark_population.values()):
            raise ValueError("benchmark populations must be positive")


def _mapping(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a mapping")
    return {str(key): item for key, item in value.items()}


def load_suite_config(path: str | Path) -> SuiteConfig:
    """Read and validate a suite YAML file."""

    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"configuration file does not exist: {config_path}") from error
    except yaml.YAMLError as error:
        raise ValueError(f"invalid YAML in {config_path}: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError("suite configuration must be a mapping")
    populations = _mapping(raw.get("benchmark_population", {}), "benchmark_population")
    parameters = _mapping(raw.get("algorithm_parameters", {}), "algorithm_parameters")
    toll_conditions = raw.get("toll_conditions", [False, True])
    if not isinstance(toll_conditions, list) or any(
        not isinstance(item, bool) for item in toll_conditions
    ):
        raise ValueError("toll_conditions must be a sequence of booleans")
    return SuiteConfig(
        name=str(raw.get("name", "")),
        seeds=tuple(int(seed) for seed in raw.get("seeds", [])),
        horizon=int(raw.get("horizon", 0)),
        algorithms=tuple(str(item) for item in raw.get("algorithms", ALGORITHMS)),
        benchmarks=tuple(str(item) for item in raw.get("benchmarks", BENCHMARKS)),
        toll_conditions=tuple(toll_conditions),
        exact_profile_threshold=int(raw.get("exact_profile_threshold", 100_000)),
        trajectory_points=int(raw.get("trajectory_points", 81)),
        output=Path(str(raw.get("output", f"results/aggregate/{raw.get('name', 'suite')}.json"))),
        benchmark_population={key: int(value) for key, value in populations.items()},
        algorithm_parameters={
            key: _mapping(value, f"algorithm_parameters.{key}") for key, value in parameters.items()
        },
        invariant_samples=int(raw.get("invariant_samples", 100)),
    )
