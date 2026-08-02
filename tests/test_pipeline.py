"""End-to-end validation for generated site data and measured documentation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from efficient_equilibria.config import load_suite_config
from efficient_equilibria.experiments.runner import _representative_replays
from efficient_equilibria.experiments.suites import REPLAY_BENCHMARKS
from efficient_equilibria.visualization import site_data
from efficient_equilibria.visualization.site_data import build_site_data

ROOT = Path(__file__).resolve().parents[1]
QUICK_RESULTS = ROOT / "results" / "aggregate" / "quick.json"


@pytest.fixture(scope="module")
def replay_ready_quick_results(tmp_path_factory: pytest.TempPathFactory) -> Path:
    source = _read_json(QUICK_RESULTS)
    config = load_suite_config(ROOT / "configs" / "quick.yaml")
    replays, networks = _representative_replays(config)
    source["replays"] = replays
    source["replay_networks"] = networks
    source["metadata"]["representative_replay_count"] = len(replays)
    root = tmp_path_factory.mktemp("replay-ready-results")
    output = root / "results" / "aggregate" / "quick.json"
    output.parent.mkdir(parents=True)
    output.write_text(json.dumps(source), encoding="utf-8")
    return output


@pytest.fixture(scope="module")
def generated_site_data(
    tmp_path_factory: pytest.TempPathFactory,
    replay_ready_quick_results: Path,
) -> tuple[Path, tuple[Path, Path, Path, Path, Path]]:
    build_root = tmp_path_factory.mktemp("site-data-build")
    outputs = build_site_data(replay_ready_quick_results, build_root / "site")
    return build_root, outputs


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def test_project_root_falls_back_to_repository_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A normally installed wheel can still build data while invoked in the repository."""

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(site_data, "__file__", str(tmp_path / "installed" / "site_data.py"))
    assert site_data._module_root() == ROOT


def test_static_site_has_required_backend_free_sources() -> None:
    required = (
        ROOT / "site" / "index.html",
        ROOT / "site" / "base.css",
        ROOT / "site" / "styles.css",
        ROOT / "site" / "app.js",
        ROOT / "site" / ".nojekyll",
    )
    assert all(path.is_file() for path in required)
    app = (ROOT / "site" / "app.js").read_text(encoding="utf-8")
    for generated_name in ("explorer.json", "findings.json"):
        assert f"data/{generated_name}" in app


def test_static_site_uses_shared_story_structure_and_checked_replay_contract() -> None:
    html = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    app = (ROOT / "site" / "app.js").read_text(encoding="utf-8")

    assert html.index('href="base.css"') < html.index('href="styles.css"')
    sections = (
        '<nav class="project-nav"',
        '<section class="intro reading-column"',
        '<section class="story reading-column"',
        '<section class="interactive-section"',
        '<section class="results reading-column"',
        '<section class="implementation reading-column"',
        '<section class="technical-details reading-column"',
        '<footer class="project-footer"',
    )
    positions = [html.index(section) for section in sections]
    assert positions == sorted(positions)
    for label in ("The idea", "Interactive experiment", "Results", "How it works"):
        assert f'<p class="section-heading">{label}</p>' in html
    assert 'data-network-preset="braess"' in html
    assert "Scalable Vector Graphics (SVG)" in html
    assert "JavaScript Object Notation (JSON)" in html
    for replay_field in (
        "profiles",
        "edge_loads",
        "social_latency",
        "exploitability",
        "average_external_regret",
        "updated_agents",
        "action_changed",
    ):
        assert replay_field in app
    assert "EXPECTED_SCHEMA_VERSION = 2" in app
    assert "Math.random" not in app


def test_visible_site_sources_do_not_contain_forbidden_unicode_dashes() -> None:
    visible_sources = [
        ROOT / "site" / "index.html",
        ROOT / "site" / "app.js",
        *sorted((ROOT / "site" / "data").glob("*.json")),
        ROOT / "src" / "efficient_equilibria" / "visualization" / "site_data.py",
        ROOT / "src" / "efficient_equilibria" / "visualization" / "static.py",
        ROOT / "docs" / "RESULTS.md",
        ROOT / "docs" / "RESUME.md",
    ]
    for source in visible_sources:
        text = source.read_text(encoding="utf-8")
        assert "\N{EN DASH}" not in text, source
        assert "\N{EM DASH}" not in text, source


def test_build_writes_complete_browser_schemas_and_docs(
    generated_site_data: tuple[Path, tuple[Path, Path, Path, Path, Path]],
) -> None:
    build_root, outputs = generated_site_data
    explorer_path, exact_path, findings_path, results_doc, resume_doc = outputs
    assert outputs == (
        build_root / "site" / "data" / "explorer.json",
        build_root / "site" / "data" / "exact.json",
        build_root / "site" / "data" / "findings.json",
        build_root / "docs" / "RESULTS.md",
        build_root / "docs" / "RESUME.md",
    )
    assert all(path.is_file() and path.stat().st_size > 0 for path in outputs)

    source = _read_json(QUICK_RESULTS)
    explorer = _read_json(explorer_path)
    exact = _read_json(exact_path)
    findings = _read_json(findings_path)
    config = source["config"]

    assert explorer["schema_version"] == 2
    assert explorer["source_suite"] == source["suite"]
    assert explorer["seed_count"] == len(config["seeds"])
    assert explorer["representative_seed"] == config["seeds"][0]
    assert explorer["horizon"] == config["horizon"]
    assert explorer["benchmarks"] == list(REPLAY_BENCHMARKS)
    assert explorer["algorithms"] == config["algorithms"]
    assert explorer["toll_conditions"] == config["toll_conditions"]
    assert "conditions" not in explorer
    assert "metrics" not in explorer
    expected_replay_keys = {
        (benchmark, algorithm, tolled)
        for benchmark in REPLAY_BENCHMARKS
        for algorithm in config["algorithms"]
        for tolled in config["toll_conditions"]
    }
    assert {
        (replay["benchmark"], replay["algorithm"], replay["tolled"])
        for replay in explorer["replays"]
    } == expected_replay_keys
    assert set(explorer["replay_networks"]) == {
        f"{benchmark}:{str(tolled).lower()}"
        for benchmark in REPLAY_BENCHMARKS
        for tolled in config["toll_conditions"]
    }
    assert explorer["checkpoints"][0] == 0
    assert explorer["checkpoints"][-1] == config["horizon"]
    for replay in explorer["replays"]:
        trajectory = replay["trajectory"]
        assert trajectory["steps"] == explorer["checkpoints"]
        assert replay["seed"] == config["seeds"][0]
        assert all(
            len(trajectory[name]) == len(explorer["checkpoints"])
            for name in (
                "profiles",
                "edge_loads",
                "social_latency",
                "exploitability",
                "average_external_regret",
                "updated_agents",
                "action_changed",
            )
        )
        network = explorer["replay_networks"][
            f"{replay['benchmark']}:{str(replay['tolled']).lower()}"
        ]
        assert replay["edge_order"] == [edge["id"] for edge in network["edges"]]
        assert len(network["agents"]) == network["population"]
        assert all(action["edges"] for agent in network["agents"] for action in agent["actions"])
    assert set(explorer["references"]) == set(REPLAY_BENCHMARKS)
    for benchmark in REPLAY_BENCHMARKS:
        for tolled in config["toll_conditions"]:
            reference = explorer["references"][benchmark][str(tolled).lower()]
            assert reference["optimal_social_latency"] >= 0
            assert reference["worst_equilibrium_social_latency"] >= reference[
                "optimal_social_latency"
            ]
    braess_best_response = next(
        replay
        for replay in explorer["replays"]
        if replay["benchmark"] == "braess"
        and replay["algorithm"] == "best_response"
        and replay["tolled"] is False
    )
    assert braess_best_response["trajectory"]["social_latency"][0] == pytest.approx(12.25)
    assert braess_best_response["trajectory"]["social_latency"][-1] == pytest.approx(14.25)
    assert braess_best_response["trajectory"]["exploitability"][-1] == pytest.approx(0.0)

    assert exact["schema_version"] == 1
    assert exact["rows"] == source["exact"]["rows"]
    assert exact["references"] == source["exact"]["references"]
    assert exact["pigou_scaling"] == source["pigou_scaling"]
    assert exact["braess"] == source["braess"]
    assert findings["cards"]
    assert findings["case_studies"]["pigou"]
    assert findings["case_studies"]["braess"]

    results_text = results_doc.read_text(encoding="utf-8")
    resume_text = resume_doc.read_text(encoding="utf-8")
    for heading in (
        "Mathematical invariant validation",
        "Exact finite-game references",
        "Hypotheses and observed outcomes",
        "Tolling ablation",
        "Information and feedback comparison",
        "Runtime scaling",
        "Interpretation limits",
    ):
        assert heading in results_text
    for heading in (
        "One-line description",
        "Resume bullets",
        "Technology",
        "Homepage-card description",
        "Likely technical interview questions",
    ):
        assert heading in resume_text
    for text in (results_text, resume_text):
        assert "TODO" not in text
        assert "TBD" not in text
        assert "X%" not in text
    assert "custom SVG" in resume_text
    assert "Plotly" not in resume_text


def test_findings_values_are_recomputed_from_source_results(
    generated_site_data: tuple[Path, tuple[Path, Path, Path, Path, Path]],
) -> None:
    _, outputs = generated_site_data
    source = _read_json(QUICK_RESULTS)
    findings = _read_json(outputs[2])
    cards = {card["id"]: card for card in findings["cards"]}

    condition_map = {
        (condition["benchmark"], condition["algorithm"], condition["tolled"]): condition
        for condition in source["conditions"]
    }
    pairs: list[float] = []
    for benchmark in source["config"]["benchmarks"]:
        for algorithm in source["config"]["algorithms"]:
            untolled = condition_map[(benchmark, algorithm, False)]["terminal"][
                "social_latency_mean"
            ]
            tolled = condition_map[(benchmark, algorithm, True)]["terminal"]["social_latency_mean"]
            pairs.append(100.0 * (tolled - untolled) / untolled)
    improved = sum(change < -1e-9 for change in pairs)
    unchanged = sum(abs(change) <= 1e-9 for change in pairs)
    worsened = sum(change > 1e-9 for change in pairs)
    toll_evidence = cards["toll-ablation"]["evidence"]
    assert toll_evidence["cell_count"] == len(pairs)
    assert toll_evidence["improved_cells"] == improved
    assert toll_evidence["unchanged_cells"] == unchanged
    assert toll_evidence["worsened_cells"] == worsened
    assert cards["toll-ablation"]["value"] == f"{improved} / {len(pairs)} improved"

    invariant_errors = [
        source["invariants"]["max_rosenthal_identity_error"],
        source["invariants"]["max_tolled_social_potential_identity_error"],
        source["invariants"]["max_optimized_reference_error"],
    ]
    assert cards["invariants"]["evidence"]["max_error"] == max(invariant_errors)
    assert cards["invariants"]["evidence"]["samples"] == source["invariants"]["samples"]

    pigou_evidence = findings["case_study_evidence"]["pigou"]["values"]
    largest_population = max(row["population"] for row in source["pigou_scaling"])
    untolled = next(
        row
        for row in source["pigou_scaling"]
        if row["population"] == largest_population and not row["tolled"]
    )
    assert pigou_evidence["population"] == largest_population
    assert (
        pigou_evidence["untolled_worst_equilibrium"] == untolled["worst_equilibrium_social_latency"]
    )
    assert pigou_evidence["untolled_price_of_anarchy"] == untolled["price_of_anarchy"]

    braess_evidence = findings["case_study_evidence"]["braess"]["values"]
    assert (
        braess_evidence["central_worst_equilibrium"]
        == source["braess"]["braess-central"]["worst_equilibrium_social_latency"]
    )
    assert (
        braess_evidence["tolled_worst_equilibrium"]
        == source["braess"]["braess-central-tolled"]["worst_equilibrium_social_latency"]
    )
    assert cards["exact-interventions"]["value"] == "4/3 → 1"


def test_schema_validation_rejects_missing_individual_seed(
    tmp_path: Path, replay_ready_quick_results: Path
) -> None:
    corrupted = _read_json(replay_ready_quick_results)
    seed = str(corrupted["config"]["seeds"][0])
    del corrupted["conditions"][0]["individual"][seed]
    bad_results = tmp_path / "results" / "aggregate" / "bad.json"
    bad_results.parent.mkdir(parents=True)
    bad_results.write_text(json.dumps(corrupted), encoding="utf-8")

    with pytest.raises(ValueError, match="every and only paired seed"):
        build_site_data(bad_results, tmp_path / "site")


def test_schema_validation_rejects_unknown_version(
    tmp_path: Path, replay_ready_quick_results: Path
) -> None:
    corrupted = _read_json(replay_ready_quick_results)
    corrupted["schema_version"] = 99
    bad_results = tmp_path / "bad-version.json"
    bad_results.write_text(json.dumps(corrupted), encoding="utf-8")

    with pytest.raises(ValueError, match="schema_version must equal 1"):
        build_site_data(bad_results, tmp_path / "site")


def test_schema_validation_rejects_replay_load_inconsistent_with_profile(
    tmp_path: Path, replay_ready_quick_results: Path
) -> None:
    corrupted = _read_json(replay_ready_quick_results)
    corrupted["replays"][0]["trajectory"]["edge_loads"][0][0] += 1
    bad_results = tmp_path / "bad-replay-load.json"
    bad_results.write_text(json.dumps(corrupted), encoding="utf-8")

    with pytest.raises(ValueError, match="edge_loads does not match its action profile"):
        build_site_data(bad_results, tmp_path / "site")


def test_schema_validation_rejects_missing_public_replay(
    tmp_path: Path, replay_ready_quick_results: Path
) -> None:
    corrupted = _read_json(replay_ready_quick_results)
    corrupted["replays"].pop()
    corrupted["metadata"]["representative_replay_count"] -= 1
    bad_results = tmp_path / "missing-replay.json"
    bad_results.write_text(json.dumps(corrupted), encoding="utf-8")

    with pytest.raises(ValueError, match="missing public control cells"):
        build_site_data(bad_results, tmp_path / "site")
