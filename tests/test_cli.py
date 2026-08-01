"""Tests for command-line parsing, dispatch, and module entry points."""

from __future__ import annotations

import argparse
import json
import logging
import runpy
from pathlib import Path
from typing import Any

import pytest

from efficient_equilibria import cli


class FakeAnalysis:
    def __init__(self, kind: str, game: object, limit: int | None = None) -> None:
        self.kind = kind
        self.game = game
        self.limit = limit

    def to_dict(self) -> dict[str, object]:
        return {"kind": self.kind, "game": self.game, "limit": self.limit}


def arguments(benchmark: str, **overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "benchmark": benchmark,
        "population": 5,
        "tolled": True,
        "central_edge": False,
        "seed": 41,
        "max_profiles": 123,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_analyze_dispatches_each_benchmark_to_the_right_exact_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory_calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    def factory(name: str) -> Any:
        def build(*args: object, **kwargs: object) -> str:
            factory_calls.append((name, args, kwargs))
            return name

        return build

    monkeypatch.setattr(cli, "make_pigou_game", factory("pigou"))
    monkeypatch.setattr(cli, "make_braess_game", factory("braess"))
    monkeypatch.setattr(cli, "make_parallel_links_game", factory("parallel_links"))
    monkeypatch.setattr(cli, "make_grid_game", factory("grid"))
    monkeypatch.setattr(cli, "make_random_affine_game", factory("random"))
    monkeypatch.setattr(
        cli,
        "analyze_symmetric_loads",
        lambda game: FakeAnalysis("symmetric", game),
    )
    monkeypatch.setattr(
        cli,
        "analyze_exact",
        lambda game, *, max_profiles: FakeAnalysis("profiles", game, max_profiles),
    )

    assert cli._analyze(arguments("pigou")) == {
        "kind": "symmetric",
        "game": "pigou",
        "limit": None,
    }
    assert cli._analyze(arguments("braess"))["game"] == "braess"
    assert cli._analyze(arguments("parallel_links"))["game"] == "parallel_links"
    assert cli._analyze(arguments("grid")) == {
        "kind": "profiles",
        "game": "grid",
        "limit": 123,
    }
    assert cli._analyze(arguments("random"))["game"] == "random"

    assert factory_calls == [
        ("pigou", (), {"population": 5, "tolled": True}),
        (
            "braess",
            (),
            {"population": 5, "central_edge": False, "tolled": True},
        ),
        ("parallel_links", (), {"population": 5, "tolled": True}),
        ("grid", (), {"population": 5, "tolled": True}),
        ("random", (41,), {"n_agents": 5, "tolled": True}),
    ]


def test_main_dispatches_run_figures_site_and_analyze(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    logging_calls: list[bool] = []
    monkeypatch.setattr(cli, "_configure_logging", logging_calls.append)
    monkeypatch.setattr(
        cli,
        "run_suite",
        lambda path: {
            "suite": "quick",
            "metadata": {"run_count": 8, "suite_runtime_seconds": 1.25},
            "path": str(path),
        },
    )
    cli.main(["--verbose", "run", "--config", str(tmp_path / "quick.yaml")])
    assert json.loads(capsys.readouterr().out) == {"runs": 8, "seconds": 1.25, "suite": "quick"}
    assert logging_calls == [True]

    figure_calls: list[tuple[Path, Path]] = []

    def build_figures(results: Path, output: Path) -> tuple[Path, ...]:
        figure_calls.append((results, output))
        return (output / "one.svg", output / "one.png")

    monkeypatch.setattr(cli, "build_all_figures", build_figures)
    cli.main(["figures", "--results", "results/quick.json"])
    assert json.loads(capsys.readouterr().out) == {
        "figures": ["results/figures/one.svg", "results/figures/one.png"]
    }
    assert figure_calls == [(Path("results/quick.json"), Path("results/figures"))]

    site_calls: list[tuple[Path, Path]] = []

    def build_site(results: Path, site: Path) -> tuple[Path, ...]:
        site_calls.append((results, site))
        return (site / "data" / "explorer.json",)

    monkeypatch.setattr(cli, "build_site_data", build_site)
    cli.main(["site", "--results", "results/full.json", "--site", "public"])
    assert json.loads(capsys.readouterr().out) == {
        "generated": ["public/data/explorer.json"]
    }
    assert site_calls == [(Path("results/full.json"), Path("public"))]

    captured_args: list[argparse.Namespace] = []

    def analyze(args: argparse.Namespace) -> dict[str, object]:
        captured_args.append(args)
        return {"benchmark": args.benchmark, "exact": True}

    monkeypatch.setattr(cli, "_analyze", analyze)
    cli.main(
        [
            "analyze",
            "braess",
            "--population",
            "4",
            "--tolled",
            "--no-central-edge",
            "--seed",
            "9",
            "--max-profiles",
            "321",
        ]
    )
    assert json.loads(capsys.readouterr().out) == {"benchmark": "braess", "exact": True}
    assert captured_args[0].population == 4
    assert captured_args[0].tolled is True
    assert captured_args[0].central_edge is False
    assert captured_args[0].seed == 9
    assert captured_args[0].max_profiles == 321
    assert logging_calls == [True, False, False, False]


def test_logging_levels_and_parser_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: calls.append(kwargs))

    cli._configure_logging(False)
    cli._configure_logging(True)

    assert calls[0]["level"] == logging.WARNING
    assert calls[1]["level"] == logging.INFO
    assert "%(levelname)s" in str(calls[0]["format"])

    with pytest.raises(SystemExit) as missing:
        cli.main([])
    assert missing.value.code == 2
    assert "required" in capsys.readouterr().err

    with pytest.raises(SystemExit) as invalid:
        cli.main(["analyze", "not-a-benchmark"])
    assert invalid.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_python_module_entrypoint_invokes_cli_main(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(cli, "main", lambda: calls.append("called"))

    runpy.run_module("efficient_equilibria.__main__", run_name="__main__")

    assert calls == ["called"]
