"""Reproducible result serialization and metadata."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import networkx
import numpy
import yaml


def to_jsonable(value: Any) -> Any:
    """Recursively convert dataclasses, arrays, paths, and tuples to JSON values."""

    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return to_jsonable(value.tolist())
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"cannot serialize value of type {type(value).__name__}")


def stable_hash(value: Any) -> str:
    """Return a short SHA-256 hash of canonical JSON content."""

    payload = json.dumps(to_jsonable(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def write_json(path: str | Path, value: Any, *, indent: int | None = 2) -> None:
    """Write JSON atomically with stable key ordering."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    if indent is None:
        serialized = json.dumps(
            to_jsonable(value),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    else:
        serialized = json.dumps(
            to_jsonable(value),
            indent=indent,
            sort_keys=True,
            allow_nan=False,
        )
    temporary.write_text(
        serialized + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)


def read_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON object from disk."""

    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _git_commit(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def environment_metadata(config: Any, project_root: str | Path) -> dict[str, Any]:
    """Capture the reproducibility envelope for a suite run."""

    root = Path(project_root).resolve()
    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(root),
        "config_hash": stable_hash(config),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "dependencies": {
            "numpy": numpy.__version__,
            "networkx": networkx.__version__,
            "matplotlib": matplotlib.__version__,
            "pyyaml": yaml.__version__,
        },
    }
