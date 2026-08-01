"""Uncertainty-aware aggregation for variable-length learning trajectories."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def downsample_indices(length: int, maximum_points: int) -> list[int]:
    """Return deterministic, endpoint-preserving sample indices."""

    if length <= 0:
        return []
    if maximum_points < 2:
        raise ValueError("maximum_points must be at least two")
    if length <= maximum_points:
        return list(range(length))
    return sorted(set(np.linspace(0, length - 1, maximum_points, dtype=np.int64).tolist()))


def carry_forward(values: Sequence[float], length: int) -> FloatArray:
    """Pad a stopped process with its last observed value."""

    if not values:
        raise ValueError("cannot aggregate an empty trajectory")
    if length < len(values):
        raise ValueError("target length is shorter than the trajectory")
    array = np.empty(length, dtype=np.float64)
    array[: len(values)] = np.asarray(values, dtype=np.float64)
    array[len(values) :] = float(values[-1])
    return array


def mean_confidence_interval(samples: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return mean and normal-approximation 95% confidence limits across rows."""

    if samples.ndim != 2 or samples.shape[0] == 0:
        raise ValueError("samples must be a nonempty two-dimensional array")
    mean = np.mean(samples, axis=0)
    if samples.shape[0] == 1:
        return mean, mean.copy(), mean.copy()
    standard_error = np.std(samples, axis=0, ddof=1) / np.sqrt(samples.shape[0])
    margin = 1.96 * standard_error
    return mean, mean - margin, mean + margin


def aggregate_condition(
    runs: Sequence[dict[str, Any]], horizon: int, maximum_points: int
) -> dict[str, Any]:
    """Aggregate one benchmark/algorithm/toll cell with paired-seed uncertainty."""

    if not runs:
        raise ValueError("at least one run is required")
    conditions = {
        (str(run["benchmark"]), str(run["algorithm"]), bool(run["tolled"])) for run in runs
    }
    if len(conditions) != 1:
        raise ValueError("all runs must belong to the same experimental condition")
    seeds = [int(run["seed"]) for run in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError("condition run seeds must be unique")
    indices = downsample_indices(horizon + 1, maximum_points)
    metric_names = (
        "social_latency",
        "running_average_social_latency",
        "exploitability",
        "potential",
        "average_external_regret",
        "cce_gap",
        "toll_revenue",
        "generalized_cost",
    )
    trajectories: dict[str, Any] = {}
    individual: dict[str, dict[str, list[float]]] = {}
    for run in runs:
        seed_key = str(run["seed"])
        individual[seed_key] = {}
        for metric in metric_names:
            values = [float(value) for value in run["trajectory"][metric]]
            padded = carry_forward(values, horizon + 1)
            individual[seed_key][metric] = [float(padded[index]) for index in indices]
    for metric in metric_names:
        matrix = np.vstack(
            [carry_forward(run["trajectory"][metric], horizon + 1) for run in runs]
        )
        mean, lower, upper = mean_confidence_interval(matrix)
        trajectories[metric] = {
            "mean": [float(mean[index]) for index in indices],
            "lower_95_ci": [float(lower[index]) for index in indices],
            "upper_95_ci": [float(upper[index]) for index in indices],
        }
    terminal_latency = np.asarray([run["final"]["social_latency"] for run in runs], dtype=float)
    terminal_exploitability = np.asarray(
        [run["final"]["exploitability"] for run in runs], dtype=float
    )
    pure_nash_endpoints = np.asarray(
        [bool(run["final_profile_is_pure_nash"]) for run in runs], dtype=float
    )
    edge_ids = list(runs[0]["final"]["edge_loads"])
    mean_edge_loads = {
        edge_id: float(
            np.mean([float(run["final"]["edge_loads"][edge_id]) for run in runs])
        )
        for edge_id in edge_ids
    }
    action_names = sorted(
        {
            action
            for run in runs
            for action in run["final"]["action_frequencies"]
        }
    )
    mean_action_frequencies = {
        action: float(
            np.mean(
                [float(run["final"]["action_frequencies"].get(action, 0.0)) for run in runs]
            )
        )
        for action in action_names
    }
    return {
        "benchmark": runs[0]["benchmark"],
        "algorithm": runs[0]["algorithm"],
        "tolled": runs[0]["tolled"],
        "seeds": [int(run["seed"]) for run in runs],
        "steps": indices,
        "uncertainty": "pointwise normal-approximation 95% confidence interval across paired seeds",
        "trajectory": trajectories,
        "individual": individual,
        "terminal": {
            "social_latency_mean": float(np.mean(terminal_latency)),
            "social_latency_sd": float(np.std(terminal_latency, ddof=1))
            if len(terminal_latency) > 1
            else 0.0,
            "exploitability_mean": float(np.mean(terminal_exploitability)),
            "pure_nash_endpoint_rate": float(np.mean(pure_nash_endpoints)),
            "edge_loads_mean": mean_edge_loads,
            "action_frequencies_mean": mean_action_frequencies,
        },
    }


def group_and_aggregate(
    runs: Sequence[dict[str, Any]], horizon: int, maximum_points: int
) -> list[dict[str, Any]]:
    """Group runs by experimental condition and aggregate each group."""

    groups: dict[tuple[str, str, bool], list[dict[str, Any]]] = {}
    for run in runs:
        key = (str(run["benchmark"]), str(run["algorithm"]), bool(run["tolled"]))
        groups.setdefault(key, []).append(run)
    return [
        aggregate_condition(sorted(group, key=lambda item: int(item["seed"])), horizon, maximum_points)
        for _, group in sorted(groups.items())
    ]
