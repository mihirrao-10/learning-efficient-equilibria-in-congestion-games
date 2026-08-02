"""Focused integration tests for experiment orchestration and aggregation."""

from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from efficient_equilibria.config import load_suite_config
from efficient_equilibria.exact import ProfileSpaceTooLargeError
from efficient_equilibria.experiments.aggregate import (
    aggregate_condition,
    carry_forward,
    downsample_indices,
    group_and_aggregate,
    mean_confidence_interval,
)
from efficient_equilibria.experiments.runner import (
    RUNNERS,
    _algorithm_config,
    _exact_analyses,
    _serialize_run,
    run_suite,
)
from efficient_equilibria.experiments.suites import (
    REPLAY_BENCHMARKS,
    make_learning_game,
    paired_initial_profile,
)
from efficient_equilibria.results import read_json, stable_hash, to_jsonable


def tiny_suite_payload() -> dict[str, Any]:
    return {
        "name": "quick",
        "seeds": [7],
        "horizon": 3,
        "algorithms": ["best_response", "fictitious_play", "hedge", "independent_q"],
        "benchmarks": ["pigou"],
        "toll_conditions": [False],
        "benchmark_population": {"pigou": 3},
        "algorithm_parameters": {
            "best_response": {"schedule": "seeded_random", "tie_breaking": "seeded"},
            "fictitious_play": {"tie_breaking": "seeded"},
            "hedge": {"learning_rate": 0.2, "learning_rate_schedule": "decaying"},
            "independent_q": {
                "learning_rate": 0.2,
                "learning_rate_schedule": "decaying",
                "exploration": 0.2,
                "exploration_schedule": "decaying",
            },
        },
        "exact_profile_threshold": 10_000,
        "trajectory_points": 4,
        "invariant_samples": 1,
        "output": "results/aggregate/tiny.json",
    }


def write_tiny_suite(root: Path) -> Path:
    path = root / "tiny.yaml"
    path.write_text(yaml.safe_dump(tiny_suite_payload()), encoding="utf-8")
    return path


def fake_run(seed: int, offset: float, *, algorithm: str = "hedge") -> dict[str, Any]:
    metrics = {
        "social_latency": [offset + 1.0, offset + 2.0],
        "running_average_social_latency": [offset + 1.0, offset + 1.5],
        "exploitability": [1.0, 0.0],
        "potential": [offset + 2.0, offset + 1.0],
        "average_external_regret": [0.5, 0.25],
        "cce_gap": [0.5, 0.25],
        "toll_revenue": [0.0, 0.0],
        "generalized_cost": [offset + 1.0, offset + 2.0],
    }
    return {
        "benchmark": "pigou",
        "algorithm": algorithm,
        "tolled": False,
        "seed": seed,
        "trajectory": metrics,
        "final_profile_is_pure_nash": True,
        "final": {
            "social_latency": offset + 2.0,
            "exploitability": 0.0,
            "edge_loads": {"constant": 1, "congestion": 2},
            "action_frequencies": {"constant": 1 / 3, "congestion": 2 / 3},
        },
    }


def test_aggregation_carries_stopped_runs_and_computes_confidence_intervals() -> None:
    assert downsample_indices(10, 4)[0] == 0
    assert downsample_indices(10, 4)[-1] == 9
    assert carry_forward([1.0, 2.0], 4) == pytest.approx([1.0, 2.0, 2.0, 2.0])

    samples = np.asarray([[1.0, 3.0], [3.0, 5.0]])
    mean, lower, upper = mean_confidence_interval(samples)
    assert mean == pytest.approx([2.0, 4.0])
    assert lower == pytest.approx([0.04, 2.04])
    assert upper == pytest.approx([3.96, 5.96])

    condition = aggregate_condition([fake_run(2, 2.0), fake_run(1, 0.0)], 2, 3)
    assert condition["steps"] == [0, 1, 2]
    assert condition["trajectory"]["social_latency"]["mean"] == pytest.approx(
        [2.0, 3.0, 3.0]
    )
    assert condition["terminal"]["social_latency_mean"] == pytest.approx(3.0)
    assert condition["terminal"]["social_latency_sd"] == pytest.approx(2**0.5)
    assert condition["terminal"]["pure_nash_endpoint_rate"] == 1.0

    grouped = group_and_aggregate([fake_run(2, 2.0), fake_run(1, 0.0)], 2, 3)
    assert grouped[0]["seeds"] == [1, 2]
    assert grouped[0]["individual"].keys() == {"1", "2"}

    with pytest.raises(ValueError, match="same experimental condition"):
        aggregate_condition(
            [fake_run(1, 0.0), fake_run(2, 2.0, algorithm="best_response")],
            2,
            3,
        )
    with pytest.raises(ValueError, match="seeds must be unique"):
        aggregate_condition([fake_run(1, 0.0), fake_run(1, 2.0)], 2, 3)


def test_exact_suite_threshold_applies_to_symmetric_load_enumeration(tmp_path: Path) -> None:
    payload = tiny_suite_payload()
    payload["exact_profile_threshold"] = 1
    path = tmp_path / "threshold.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ProfileSpaceTooLargeError) as error:
        _exact_analyses(load_suite_config(path))

    assert error.value.kind == "load states"
    assert error.value.threshold == 1


def test_seeded_runner_configuration_ignores_numpy_global_state(tmp_path: Path) -> None:
    path = write_tiny_suite(tmp_path)
    suite = load_suite_config(path)
    game = make_learning_game("pigou", 3, tolled=False)
    initial = paired_initial_profile(game, "pigou", 7)

    for algorithm in suite.algorithms:
        controls = _algorithm_config(suite, "pigou", algorithm, False, 7, initial)
        tolled_controls = _algorithm_config(suite, "pigou", algorithm, True, 7, initial)
        assert controls.seed == tolled_controls.seed
        np.random.seed(1)
        first = RUNNERS[algorithm](game, controls, initial_profile=initial)
        np.random.seed(4_294_967_000)
        second = RUNNERS[algorithm](game, controls, initial_profile=initial)
        assert _serialize_run(game, "pigou", False, 7, first) == _serialize_run(
            game, "pigou", False, 7, second
        )


def test_tiny_suite_writes_public_and_selected_run_schemas(tmp_path: Path) -> None:
    config_path = write_tiny_suite(tmp_path)
    selected_directory = tmp_path / "results" / "selected-runs"
    selected_directory.mkdir(parents=True)
    stale_same_suite = selected_directory / "quick-obsolete-condition-99.json"
    stale_same_suite.write_text("{}\n", encoding="utf-8")
    other_suite = selected_directory / "full-preserve-me.json"
    other_suite.write_text("{}\n", encoding="utf-8")
    unrelated = selected_directory / "README.txt"
    unrelated.write_text("preserve\n", encoding="utf-8")

    payload = run_suite(config_path, project_root=tmp_path)

    assert payload["schema_version"] == 1
    assert payload["suite"] == "quick"
    assert payload["invariants"]["passed"] is True
    assert payload["metadata"]["seed_count"] == 1
    assert payload["metadata"]["run_count"] == 4
    assert len(payload["metadata"]["config_hash"]) == 16
    assert len(payload["runs"]) == 4
    assert {condition["algorithm"] for condition in payload["conditions"]} == set(
        tiny_suite_payload()["algorithms"]
    )
    assert all(condition["steps"] == [0, 1, 2, 3] for condition in payload["conditions"])
    assert payload["exact"]["rows"]
    assert payload["pigou_scaling"]
    assert set(payload["braess"]) == {
        "braess-central",
        "braess-removed",
        "braess-central-tolled",
    }
    assert payload["runtime_scaling"]
    expected_replay_count = (
        len(REPLAY_BENCHMARKS)
        * len(tiny_suite_payload()["algorithms"])
        * len(tiny_suite_payload()["toll_conditions"])
    )
    assert payload["metadata"]["representative_replay_count"] == expected_replay_count
    assert len(payload["replays"]) == expected_replay_count
    assert set(payload["replay_networks"]) == {
        f"{benchmark}:false" for benchmark in REPLAY_BENCHMARKS
    }
    assert {replay["benchmark"] for replay in payload["replays"]} == set(REPLAY_BENCHMARKS)
    for replay in payload["replays"]:
        trajectory = replay["trajectory"]
        assert replay["seed"] == 7
        assert trajectory["steps"] == [0, 1, 2, 3]
        assert set(trajectory) == {
            "steps",
            "profiles",
            "edge_loads",
            "social_latency",
            "exploitability",
            "average_external_regret",
            "updated_agents",
            "action_changed",
        }
        assert all(len(values) == 4 for values in trajectory.values())
        network = payload["replay_networks"][
            f"{replay['benchmark']}:{str(replay['tolled']).lower()}"
        ]
        assert replay["edge_order"] == [edge["id"] for edge in network["edges"]]
        assert all(len(profile) == network["population"] for profile in trajectory["profiles"])
        assert all(len(loads) == len(network["edges"]) for loads in trajectory["edge_loads"])
        assert len(network["agents"]) == network["population"]
        assert all(agent["actions"] for agent in network["agents"])
        carried = [
            index
            for index, step in enumerate(trajectory["steps"])
            if step > replay["rounds_completed"]
        ]
        if carried:
            first = carried[0]
            assert all(
                trajectory["profiles"][index] == trajectory["profiles"][first]
                for index in carried
            )
            assert all(trajectory["updated_agents"][index] is None for index in carried)
            assert all(trajectory["action_changed"][index] is False for index in carried)

    primary_replays = {
        replay["algorithm"]: replay
        for replay in payload["replays"]
        if replay["benchmark"] == "pigou" and replay["tolled"] is False
    }
    primary_conditions = {
        condition["algorithm"]: condition
        for condition in payload["conditions"]
        if condition["benchmark"] == "pigou" and condition["tolled"] is False
    }
    for algorithm, replay in primary_replays.items():
        assert replay["trajectory"]["social_latency"] == pytest.approx(
            primary_conditions[algorithm]["individual"]["7"]["social_latency"]
        )

    public_output = tmp_path / "results" / "aggregate" / "tiny.json"
    metadata_output = tmp_path / "results" / "metadata" / "quick.json"
    assert read_json(public_output)["schema_version"] == 1
    metadata_payload = read_json(metadata_output)
    assert metadata_payload["config_hash"] == stable_hash(asdict(load_suite_config(config_path)))

    assert not stale_same_suite.exists()
    assert other_suite.exists()
    assert unrelated.exists()
    selected = sorted(selected_directory.glob("quick-*.json"))
    assert len(selected) == 4
    for path in selected:
        run = read_json(path)
        assert set(run) >= {
            "benchmark",
            "algorithm",
            "tolled",
            "seed",
            "algorithm_seed",
            "initial_profile",
            "trajectory",
            "final",
            "algorithm_state",
        }
        assert len(run["trajectory"]["steps"]) <= 4
        assert run["trajectory"]["steps"][0] == 0

    # The in-memory payload may contain Path values, but its serialized form must be pure JSON.
    assert copy.deepcopy(to_jsonable(payload)) == read_json(public_output)
