"""Tests for deterministic result serialization and metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from efficient_equilibria.results import (
    environment_metadata,
    read_json,
    stable_hash,
    to_jsonable,
    write_json,
)


@dataclass(frozen=True)
class ExamplePayload:
    name: str
    values: tuple[int, ...]
    output: Path


def test_to_jsonable_handles_project_result_types() -> None:
    payload = ExamplePayload("example", (1, 2), Path("results/example.json"))

    assert to_jsonable(payload) == {
        "name": "example",
        "values": [1, 2],
        "output": "results/example.json",
    }
    assert to_jsonable(np.asarray([1.5, 2.5])) == [1.5, 2.5]
    assert to_jsonable(np.int64(7)) == 7
    with pytest.raises(TypeError, match="cannot serialize"):
        to_jsonable({1, 2})


def test_stable_hash_is_order_independent_and_content_sensitive() -> None:
    left = {"b": [2, 3], "a": {"value": 1}}
    reordered = {"a": {"value": 1}, "b": (2, 3)}

    assert stable_hash(left) == stable_hash(reordered)
    assert len(stable_hash(left)) == 16
    assert stable_hash(left) != stable_hash({"b": [2, 4], "a": {"value": 1}})


def test_write_and_read_json_are_stable_and_atomic(tmp_path: Path) -> None:
    output = tmp_path / "nested" / "result.json"
    payload = {"z": np.asarray([2, 1]), "a": Path("artifact.svg")}

    write_json(output, payload)

    assert output.read_text(encoding="utf-8").endswith("\n")
    assert output.read_text(encoding="utf-8").index('"a"') < output.read_text(
        encoding="utf-8"
    ).index('"z"')
    assert read_json(output) == {"a": "artifact.svg", "z": [2, 1]}
    assert not output.with_suffix(".json.tmp").exists()

    list_payload = tmp_path / "list.json"
    list_payload.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected a JSON object"):
        read_json(list_payload)


def test_write_json_rejects_nonfinite_values(tmp_path: Path) -> None:
    output = tmp_path / "invalid.json"

    with pytest.raises(ValueError, match="Out of range float values"):
        write_json(output, {"value": float("nan")})
    assert not output.exists()


def test_environment_metadata_has_reproducibility_schema(tmp_path: Path) -> None:
    config = {"name": "quick", "seeds": [7]}
    metadata = environment_metadata(config, tmp_path)

    assert metadata["config_hash"] == stable_hash(config)
    assert metadata["python"]
    assert metadata["platform"]
    assert metadata["git_commit"] is None
    generated = datetime.fromisoformat(metadata["generated_at_utc"])
    assert generated.tzinfo is not None
    assert set(metadata["dependencies"]) == {"numpy", "networkx", "matplotlib", "pyyaml"}
    json.dumps(to_jsonable(metadata), allow_nan=False)
