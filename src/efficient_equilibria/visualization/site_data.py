"""Validate experiment results and generate browser data and measured prose."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

from efficient_equilibria.experiments.aggregate import downsample_indices
from efficient_equilibria.experiments.suites import REPLAY_BENCHMARKS
from efficient_equilibria.results import read_json, write_json

METRICS = (
    "social_latency",
    "running_average_social_latency",
    "exploitability",
    "potential",
    "average_external_regret",
    "cce_gap",
    "toll_revenue",
    "generalized_cost",
)

ALGORITHM_LABELS = {
    "best_response": "Asynchronous best response",
    "fictitious_play": "Fictitious play",
    "hedge": "Hedge / multiplicative weights",
    "independent_q": "Independent Q-learning",
}

BENCHMARK_LABELS = {
    "pigou": "Pigou",
    "parallel_links": "Parallel links",
    "grid": "Directed grid",
    "braess-central": "Braess · central edge",
    "braess-removed": "Braess · edge removed",
    "braess-central-tolled": "Braess · central edge with tolls",
}


def build_site_data(
    results_path: str | Path, site_dir: str | Path
) -> tuple[Path, Path, Path, Path, Path]:
    """Generate browser JSON plus result and resume documentation.

    Relative paths are resolved from the installed source tree's project root,
    so the command works from another current directory.  An absolute
    ``site_dir`` is treated as a standalone build root, which also makes local
    validation and tests non-destructive.
    """

    root, source, destination = _resolve_paths(results_path, site_dir)
    try:
        results = read_json(source)
    except FileNotFoundError as error:
        raise ValueError(f"results file does not exist: {source}") from error
    except ValueError as error:
        raise ValueError(f"invalid results JSON in {source}: {error}") from error
    _validate_results(results)

    source_label = _relative_label(source, root)
    evidence = _derive_evidence(results)
    explorer = _explorer_payload(results, source_label)
    exact = _exact_payload(results, source_label)
    findings = _findings_payload(results, evidence, source_label)

    data_dir = destination / "data"
    explorer_path = data_dir / "explorer.json"
    exact_path = data_dir / "exact.json"
    findings_path = data_dir / "findings.json"
    results_doc = root / "docs" / "RESULTS.md"
    resume_doc = root / "docs" / "RESUME.md"

    write_json(explorer_path, explorer, indent=None)
    write_json(exact_path, exact, indent=None)
    write_json(findings_path, findings, indent=None)
    _write_text(results_doc, _render_results(results, evidence, source_label))
    _write_text(resume_doc, _render_resume(results, evidence, source_label))
    return explorer_path, exact_path, findings_path, results_doc, resume_doc


def _module_root() -> Path:
    search_roots = (Path.cwd().resolve(), Path(__file__).resolve())
    for search_root in search_roots:
        candidates = (search_root, *search_root.parents)
        for candidate in candidates:
            if (candidate / "pyproject.toml").is_file() and (
                candidate / "src" / "efficient_equilibria"
            ).is_dir():
                return candidate
    raise RuntimeError("could not locate the efficient-equilibria project root")


def _marked_ancestor(path: Path) -> Path | None:
    start = path if path.is_dir() else path.parent
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file() and (
            candidate / "src" / "efficient_equilibria"
        ).is_dir():
            return candidate
    return None


def _results_ancestor(path: Path) -> Path | None:
    for candidate in path.parents:
        if candidate.name == "results":
            return candidate.parent
    return None


def _resolve_paths(results_path: str | Path, site_dir: str | Path) -> tuple[Path, Path, Path]:
    raw_results = Path(results_path).expanduser()
    raw_site = Path(site_dir).expanduser()
    module_root = _module_root()
    if raw_site.is_absolute():
        resolved_site = raw_site.resolve()
        root = _marked_ancestor(resolved_site) or resolved_site.parent
    elif raw_results.is_absolute():
        resolved_results = raw_results.resolve()
        root = (
            _marked_ancestor(resolved_results) or _results_ancestor(resolved_results) or module_root
        )
        resolved_site = (root / raw_site).resolve()
    else:
        root = module_root
        resolved_site = (root / raw_site).resolve()
    resolved_results = (
        raw_results.resolve() if raw_results.is_absolute() else (root / raw_results).resolve()
    )
    return root, resolved_results, resolved_site


def _relative_label(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text.rstrip() + "\n", encoding="utf-8")
    temporary.replace(path)


def _object(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{location} must be a JSON object with string keys")
    return cast(dict[str, Any], value)


def _array(value: Any, location: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{location} must be a JSON array")
    return value


def _required(mapping: Mapping[str, Any], names: Sequence[str], location: str) -> None:
    missing = [name for name in names if name not in mapping]
    if missing:
        raise ValueError(f"{location} is missing required field(s): {', '.join(missing)}")


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{location} must be a nonempty string")
    return value


def _integer(value: Any, location: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{location} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{location} must be at least {minimum}")
    return int(value)


def _number(value: Any, location: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{location} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{location} must be finite")
    if minimum is not None and number < minimum:
        raise ValueError(f"{location} must be at least {minimum}")
    return number


def _boolean(value: Any, location: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{location} must be boolean")
    return value


def _string_list(value: Any, location: str) -> list[str]:
    items = _array(value, location)
    strings = [_string(item, f"{location}[{index}]") for index, item in enumerate(items)]
    if not strings or len(strings) != len(set(strings)):
        raise ValueError(f"{location} must contain unique nonempty strings")
    return strings


def _numeric_series(value: Any, location: str, length: int) -> list[float]:
    items = _array(value, location)
    if len(items) != length:
        raise ValueError(f"{location} has length {len(items)}; expected {length}")
    return [_number(item, f"{location}[{index}]") for index, item in enumerate(items)]


def _validate_results(results: dict[str, Any]) -> None:
    _required(
        results,
        (
            "schema_version",
            "suite",
            "config",
            "metadata",
            "hypotheses",
            "invariants",
            "exact",
            "pigou_scaling",
            "braess",
            "conditions",
            "runs",
            "best_response_selection",
            "replays",
            "replay_networks",
            "runtime_scaling",
        ),
        "results",
    )
    if _integer(results["schema_version"], "results.schema_version") != 1:
        raise ValueError("results.schema_version must equal 1")
    _string(results["suite"], "results.suite")

    config = _object(results["config"], "results.config")
    _required(
        config,
        ("algorithms", "benchmarks", "seeds", "toll_conditions", "horizon", "trajectory_points"),
        "results.config",
    )
    algorithms = _string_list(config["algorithms"], "results.config.algorithms")
    benchmarks = _string_list(config["benchmarks"], "results.config.benchmarks")
    if set(algorithms) != set(ALGORITHM_LABELS):
        raise ValueError("results.config.algorithms must contain the four public learning rules")
    if set(benchmarks) != {"pigou", "parallel_links", "grid"}:
        raise ValueError("results.config.benchmarks must contain Pigou, parallel links, and grid")
    seed_values = _array(config["seeds"], "results.config.seeds")
    seeds = [
        _integer(value, f"results.config.seeds[{index}]", minimum=0)
        for index, value in enumerate(seed_values)
    ]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("results.config.seeds must contain unique seeds")
    toll_values = _array(config["toll_conditions"], "results.config.toll_conditions")
    tolls = [
        _boolean(value, f"results.config.toll_conditions[{index}]")
        for index, value in enumerate(toll_values)
    ]
    if not tolls or len(tolls) != len(set(tolls)):
        raise ValueError("results.config.toll_conditions must contain unique booleans")
    if set(tolls) != {False, True}:
        raise ValueError("results.config.toll_conditions must include untolled and tolled cells")
    horizon = _integer(config["horizon"], "results.config.horizon", minimum=1)
    trajectory_points = _integer(
        config["trajectory_points"], "results.config.trajectory_points", minimum=2
    )

    metadata = _object(results["metadata"], "results.metadata")
    _required(
        metadata,
        (
            "config_hash",
            "generated_at_utc",
            "python",
            "run_count",
            "seed_count",
            "suite_runtime_seconds",
        ),
        "results.metadata",
    )
    _string(metadata["config_hash"], "results.metadata.config_hash")
    _string(metadata["generated_at_utc"], "results.metadata.generated_at_utc")
    _string(metadata["python"], "results.metadata.python")
    if _integer(metadata["seed_count"], "results.metadata.seed_count") != len(seeds):
        raise ValueError("results.metadata.seed_count does not match configured seeds")
    _number(metadata["suite_runtime_seconds"], "results.metadata.suite_runtime_seconds", minimum=0)

    hypotheses = _array(results["hypotheses"], "results.hypotheses")
    if not hypotheses:
        raise ValueError("results.hypotheses cannot be empty")
    for index, hypothesis in enumerate(hypotheses):
        _string(hypothesis, f"results.hypotheses[{index}]")

    _validate_invariants(_object(results["invariants"], "results.invariants"))
    _validate_exact(results, benchmarks, tolls)
    _validate_conditions(results, benchmarks, algorithms, seeds, tolls, horizon, trajectory_points)
    _validate_runs(results, benchmarks, algorithms, seeds, tolls)
    _validate_best_response_selection(results, benchmarks, seeds, tolls)
    _validate_replays(results, algorithms, seeds[0], tolls, horizon, trajectory_points)
    _validate_scaling(results)


def _validate_invariants(invariants: dict[str, Any]) -> None:
    names = (
        "samples",
        "tolerance",
        "passed",
        "strict_descent_checks",
        "max_rosenthal_identity_error",
        "max_tolled_social_potential_identity_error",
        "max_optimized_reference_error",
    )
    _required(invariants, names, "results.invariants")
    _integer(invariants["samples"], "results.invariants.samples", minimum=1)
    tolerance = _number(invariants["tolerance"], "results.invariants.tolerance", minimum=0)
    _integer(
        invariants["strict_descent_checks"],
        "results.invariants.strict_descent_checks",
        minimum=0,
    )
    if not _boolean(invariants["passed"], "results.invariants.passed"):
        raise ValueError("results.invariants reports a failed mathematical validation")
    for name in names[-3:]:
        error = _number(invariants[name], f"results.invariants.{name}", minimum=0)
        if error > tolerance:
            raise ValueError(f"results.invariants.{name} exceeds the declared tolerance")


def _validate_exact_summary(value: Any, location: str) -> dict[str, Any]:
    summary = _object(value, location)
    _required(
        summary,
        (
            "game_name",
            "enumeration_mode",
            "enumerated_state_count",
            "equilibrium_count",
            "optimal_social_latency",
            "best_equilibrium_social_latency",
            "worst_equilibrium_social_latency",
            "price_of_anarchy",
            "price_of_stability",
        ),
        location,
    )
    _string(summary["game_name"], f"{location}.game_name")
    mode = _string(summary["enumeration_mode"], f"{location}.enumeration_mode")
    if mode not in {"profiles", "symmetric_loads"}:
        raise ValueError(f"{location}.enumeration_mode is not exact")
    _integer(summary["enumerated_state_count"], f"{location}.enumerated_state_count", minimum=1)
    _integer(summary["equilibrium_count"], f"{location}.equilibrium_count", minimum=1)
    optimum = _number(
        summary["optimal_social_latency"], f"{location}.optimal_social_latency", minimum=0
    )
    best = _number(
        summary["best_equilibrium_social_latency"],
        f"{location}.best_equilibrium_social_latency",
        minimum=0,
    )
    worst = _number(
        summary["worst_equilibrium_social_latency"],
        f"{location}.worst_equilibrium_social_latency",
        minimum=0,
    )
    if best + 1e-9 < optimum or worst + 1e-9 < best:
        raise ValueError(f"{location} has inconsistent optimum/equilibrium latencies")
    _number(summary["price_of_anarchy"], f"{location}.price_of_anarchy", minimum=1)
    _number(summary["price_of_stability"], f"{location}.price_of_stability", minimum=1)
    return summary


def _validate_exact(results: dict[str, Any], benchmarks: list[str], tolls: list[bool]) -> None:
    exact = _object(results["exact"], "results.exact")
    _required(exact, ("rows", "references"), "results.exact")
    rows = _array(exact["rows"], "results.exact.rows")
    if not rows:
        raise ValueError("results.exact.rows cannot be empty")
    for index, value in enumerate(rows):
        row = _validate_exact_summary(value, f"results.exact.rows[{index}]")
        _string(row.get("instance"), f"results.exact.rows[{index}].instance")
        _boolean(row.get("tolled"), f"results.exact.rows[{index}].tolled")

    references = _object(exact["references"], "results.exact.references")
    for benchmark in benchmarks:
        by_toll = _object(references.get(benchmark), f"results.exact.references.{benchmark}")
        for tolled in tolls:
            key = str(tolled).lower()
            _validate_exact_summary(by_toll.get(key), f"results.exact.references.{benchmark}.{key}")

    braess = _object(results["braess"], "results.braess")
    for case in ("braess-central", "braess-removed", "braess-central-tolled"):
        summary = _validate_exact_summary(braess.get(case), f"results.braess.{case}")
        _required(
            summary,
            ("representative_worst_equilibrium", "representative_optimum"),
            f"results.braess.{case}",
        )
        representative = _object(
            summary["representative_worst_equilibrium"],
            f"results.braess.{case}.representative_worst_equilibrium",
        )
        profile = _array(
            representative.get("profile"),
            f"results.braess.{case}.representative_worst_equilibrium.profile",
        )
        if not profile:
            raise ValueError(f"results.braess.{case} has an empty representative profile")


def _validate_conditions(
    results: dict[str, Any],
    benchmarks: list[str],
    algorithms: list[str],
    seeds: list[int],
    tolls: list[bool],
    horizon: int,
    trajectory_points: int,
) -> None:
    values = _array(results["conditions"], "results.conditions")
    expected = {
        (benchmark, algorithm, tolled)
        for benchmark in benchmarks
        for algorithm in algorithms
        for tolled in tolls
    }
    observed: set[tuple[str, str, bool]] = set()
    for index, value in enumerate(values):
        location = f"results.conditions[{index}]"
        condition = _object(value, location)
        _required(
            condition,
            (
                "benchmark",
                "algorithm",
                "tolled",
                "seeds",
                "steps",
                "uncertainty",
                "trajectory",
                "individual",
                "terminal",
                "network",
            ),
            location,
        )
        benchmark = _string(condition["benchmark"], f"{location}.benchmark")
        algorithm = _string(condition["algorithm"], f"{location}.algorithm")
        tolled = _boolean(condition["tolled"], f"{location}.tolled")
        key = (benchmark, algorithm, tolled)
        if key not in expected or key in observed:
            raise ValueError(f"{location} is an unexpected or duplicate condition: {key}")
        observed.add(key)
        condition_seeds = [
            _integer(item, f"{location}.seeds[{position}]", minimum=0)
            for position, item in enumerate(_array(condition["seeds"], f"{location}.seeds"))
        ]
        if condition_seeds != seeds:
            raise ValueError(f"{location}.seeds does not match the paired suite seeds")
        steps = [
            _integer(item, f"{location}.steps[{position}]", minimum=0)
            for position, item in enumerate(_array(condition["steps"], f"{location}.steps"))
        ]
        if (
            len(steps) < 2
            or len(steps) > trajectory_points
            or steps[0] != 0
            or steps[-1] != horizon
            or any(right <= left for left, right in pairwise(steps))
        ):
            raise ValueError(f"{location}.steps is not a valid endpoint-preserving downsample")
        _string(condition["uncertainty"], f"{location}.uncertainty")
        trajectory = _object(condition["trajectory"], f"{location}.trajectory")
        individual = _object(condition["individual"], f"{location}.individual")
        for metric in METRICS:
            aggregate = _object(trajectory.get(metric), f"{location}.trajectory.{metric}")
            _required(
                aggregate,
                ("mean", "lower_95_ci", "upper_95_ci"),
                f"{location}.trajectory.{metric}",
            )
            mean = _numeric_series(
                aggregate["mean"], f"{location}.trajectory.{metric}.mean", len(steps)
            )
            lower = _numeric_series(
                aggregate["lower_95_ci"],
                f"{location}.trajectory.{metric}.lower_95_ci",
                len(steps),
            )
            upper = _numeric_series(
                aggregate["upper_95_ci"],
                f"{location}.trajectory.{metric}.upper_95_ci",
                len(steps),
            )
            if any(
                lo > avg + 1e-9 or avg > hi + 1e-9
                for lo, avg, hi in zip(lower, mean, upper, strict=True)
            ):
                raise ValueError(
                    f"{location}.trajectory.{metric} has inconsistent confidence bounds"
                )
        if set(individual) != {str(seed) for seed in seeds}:
            raise ValueError(f"{location}.individual must contain every and only paired seed")
        for seed in seeds:
            seed_metrics = _object(individual[str(seed)], f"{location}.individual.{seed}")
            for metric in METRICS:
                _numeric_series(
                    seed_metrics.get(metric),
                    f"{location}.individual.{seed}.{metric}",
                    len(steps),
                )
        _validate_terminal(condition["terminal"], f"{location}.terminal")
        _validate_network(condition["network"], f"{location}.network", condition["terminal"])
    if observed != expected:
        missing = sorted(expected - observed)
        raise ValueError(f"results.conditions is missing experimental cells: {missing}")


def _validate_terminal(value: Any, location: str) -> None:
    terminal = _object(value, location)
    _required(
        terminal,
        (
            "social_latency_mean",
            "social_latency_sd",
            "exploitability_mean",
            "pure_nash_endpoint_rate",
            "edge_loads_mean",
            "action_frequencies_mean",
        ),
        location,
    )
    _number(terminal["social_latency_mean"], f"{location}.social_latency_mean", minimum=0)
    _number(terminal["social_latency_sd"], f"{location}.social_latency_sd", minimum=0)
    _number(terminal["exploitability_mean"], f"{location}.exploitability_mean", minimum=0)
    endpoint_rate = _number(
        terminal["pure_nash_endpoint_rate"],
        f"{location}.pure_nash_endpoint_rate",
    )
    if not 0 <= endpoint_rate <= 1:
        raise ValueError(f"{location}.pure_nash_endpoint_rate must lie in [0, 1]")
    loads = _object(terminal["edge_loads_mean"], f"{location}.edge_loads_mean")
    if not loads:
        raise ValueError(f"{location}.edge_loads_mean cannot be empty")
    for edge, load in loads.items():
        _number(load, f"{location}.edge_loads_mean.{edge}", minimum=0)
    frequencies = _object(
        terminal["action_frequencies_mean"], f"{location}.action_frequencies_mean"
    )
    total = sum(
        _number(value, f"{location}.action_frequencies_mean.{name}", minimum=0)
        for name, value in frequencies.items()
    )
    if not frequencies or not math.isclose(total, 1.0, abs_tol=1e-8):
        raise ValueError(f"{location}.action_frequencies_mean must sum to one")


def _validate_network(value: Any, location: str, terminal_value: Any | None = None) -> None:
    network = _object(value, location)
    _required(network, ("nodes", "edges"), location)
    nodes = _array(network["nodes"], f"{location}.nodes")
    edges = _array(network["edges"], f"{location}.edges")
    node_ids: set[str] = set()
    for index, item in enumerate(nodes):
        node = _object(item, f"{location}.nodes[{index}]")
        _required(node, ("id", "label", "x", "y", "kind"), f"{location}.nodes[{index}]")
        identifier = _string(node["id"], f"{location}.nodes[{index}].id")
        if identifier in node_ids:
            raise ValueError(f"{location}.nodes contains duplicate id {identifier}")
        node_ids.add(identifier)
        _string(node["label"], f"{location}.nodes[{index}].label")
        _number(node["x"], f"{location}.nodes[{index}].x")
        _number(node["y"], f"{location}.nodes[{index}].y")
        if _string(node["kind"], f"{location}.nodes[{index}].kind") not in {
            "source",
            "terminal",
            "internal",
        }:
            raise ValueError(f"{location}.nodes[{index}].kind is invalid")
    edge_ids: set[str] = set()
    for index, item in enumerate(edges):
        edge = _object(item, f"{location}.edges[{index}]")
        _required(
            edge,
            ("id", "source", "target", "latency_label", "toll_label", "offset"),
            f"{location}.edges[{index}]",
        )
        identifier = _string(edge["id"], f"{location}.edges[{index}].id")
        if identifier in edge_ids:
            raise ValueError(f"{location}.edges contains duplicate id {identifier}")
        edge_ids.add(identifier)
        source = _string(edge["source"], f"{location}.edges[{index}].source")
        target = _string(edge["target"], f"{location}.edges[{index}].target")
        if source not in node_ids or target not in node_ids:
            raise ValueError(f"{location}.edges[{index}] references an unknown node")
        _string(edge["latency_label"], f"{location}.edges[{index}].latency_label")
        if not isinstance(edge["toll_label"], str):
            raise ValueError(f"{location}.edges[{index}].toll_label must be a string")
        _number(edge["offset"], f"{location}.edges[{index}].offset")
    if terminal_value is not None:
        terminal = _object(terminal_value, f"{location}.terminal_reference")
        loads = _object(
            terminal["edge_loads_mean"], f"{location}.terminal_reference.edge_loads_mean"
        )
        if set(loads) != edge_ids:
            raise ValueError(f"{location} edges do not match terminal edge-load keys")


def _validate_replay_network(
    value: Any, location: str
) -> tuple[int, list[str], list[list[list[str]]]]:
    network = _object(value, location)
    _validate_network(network, location)
    _required(network, ("population", "agents"), location)
    population = _integer(network["population"], f"{location}.population", minimum=1)
    nodes = _array(network["nodes"], f"{location}.nodes")
    node_ids = {
        _string(_object(node, f"{location}.nodes[]")["id"], f"{location}.nodes[].id")
        for node in nodes
    }
    edges = _array(network["edges"], f"{location}.edges")
    edge_order = [
        _string(_object(edge, f"{location}.edges[]")["id"], f"{location}.edges[].id")
        for edge in edges
    ]
    edge_ids = set(edge_order)
    agents = _array(network["agents"], f"{location}.agents")
    if len(agents) != population:
        raise ValueError(f"{location}.agents must contain exactly population entries")
    agent_ids: set[str] = set()
    action_edges: list[list[list[str]]] = []
    for agent_index, item in enumerate(agents):
        agent_location = f"{location}.agents[{agent_index}]"
        agent = _object(item, agent_location)
        _required(agent, ("id", "origin", "destination", "actions"), agent_location)
        identifier = _string(agent["id"], f"{agent_location}.id")
        if identifier in agent_ids:
            raise ValueError(f"{location}.agents contains duplicate id {identifier}")
        agent_ids.add(identifier)
        origin = _string(agent["origin"], f"{agent_location}.origin")
        destination = _string(agent["destination"], f"{agent_location}.destination")
        if origin not in node_ids or destination not in node_ids:
            raise ValueError(f"{agent_location} references an unknown endpoint")
        actions = _array(agent["actions"], f"{agent_location}.actions")
        if not actions:
            raise ValueError(f"{agent_location}.actions cannot be empty")
        action_names: set[str] = set()
        agent_action_edges: list[list[str]] = []
        for action_index, action_value in enumerate(actions):
            action_location = f"{agent_location}.actions[{action_index}]"
            action = _object(action_value, action_location)
            _required(action, ("name", "edges"), action_location)
            name = _string(action["name"], f"{action_location}.name")
            if name in action_names:
                raise ValueError(f"{agent_location}.actions contains duplicate name {name}")
            action_names.add(name)
            route = [
                _string(edge, f"{action_location}.edges[{index}]")
                for index, edge in enumerate(_array(action["edges"], f"{action_location}.edges"))
            ]
            if not route or any(edge not in edge_ids for edge in route):
                raise ValueError(f"{action_location}.edges must reference known network edges")
            agent_action_edges.append(route)
        action_edges.append(agent_action_edges)
    return population, edge_order, action_edges


def _validate_replays(
    results: dict[str, Any],
    algorithms: list[str],
    representative_seed: int,
    tolls: list[bool],
    horizon: int,
    trajectory_points: int,
) -> None:
    networks = _object(results["replay_networks"], "results.replay_networks")
    expected_networks = {
        f"{benchmark}:{str(tolled).lower()}"
        for benchmark in REPLAY_BENCHMARKS
        for tolled in tolls
    }
    if set(networks) != expected_networks:
        raise ValueError("results.replay_networks must cover every public benchmark/toll pair")
    validated_networks = {
        key: _validate_replay_network(network, f"results.replay_networks.{key}")
        for key, network in networks.items()
    }

    values = _array(results["replays"], "results.replays")
    expected = {
        (benchmark, algorithm, tolled)
        for benchmark in REPLAY_BENCHMARKS
        for algorithm in algorithms
        for tolled in tolls
    }
    observed: set[tuple[str, str, bool]] = set()
    expected_steps = downsample_indices(horizon + 1, trajectory_points)
    for replay_index, value in enumerate(values):
        location = f"results.replays[{replay_index}]"
        replay = _object(value, location)
        _required(
            replay,
            (
                "benchmark",
                "algorithm",
                "tolled",
                "seed",
                "algorithm_seed",
                "rounds_completed",
                "termination_reason",
                "final_profile_is_pure_nash",
                "information_assumption",
                "trajectory",
                "edge_order",
            ),
            location,
        )
        benchmark = _string(replay["benchmark"], f"{location}.benchmark")
        algorithm = _string(replay["algorithm"], f"{location}.algorithm")
        tolled = _boolean(replay["tolled"], f"{location}.tolled")
        key = (benchmark, algorithm, tolled)
        if key not in expected or key in observed:
            raise ValueError(f"{location} is an unexpected or duplicate replay: {key}")
        observed.add(key)
        if _integer(replay["seed"], f"{location}.seed", minimum=0) != representative_seed:
            raise ValueError(f"{location}.seed must be the suite's first configured seed")
        _integer(replay["algorithm_seed"], f"{location}.algorithm_seed", minimum=0)
        rounds_completed = _integer(
            replay["rounds_completed"], f"{location}.rounds_completed", minimum=0
        )
        if rounds_completed > horizon:
            raise ValueError(f"{location}.rounds_completed exceeds the configured horizon")
        _string(replay["termination_reason"], f"{location}.termination_reason")
        _boolean(
            replay["final_profile_is_pure_nash"],
            f"{location}.final_profile_is_pure_nash",
        )
        _string(replay["information_assumption"], f"{location}.information_assumption")

        network_key = f"{benchmark}:{str(tolled).lower()}"
        population, edge_order, action_edges = validated_networks[network_key]
        replay_edge_order = _string_list(replay["edge_order"], f"{location}.edge_order")
        if replay_edge_order != edge_order:
            raise ValueError(f"{location}.edge_order does not match its replay network")

        trajectory = _object(replay["trajectory"], f"{location}.trajectory")
        _required(
            trajectory,
            (
                "steps",
                "profiles",
                "edge_loads",
                "social_latency",
                "exploitability",
                "average_external_regret",
                "updated_agents",
                "action_changed",
            ),
            f"{location}.trajectory",
        )
        steps = [
            _integer(step, f"{location}.trajectory.steps[{index}]", minimum=0)
            for index, step in enumerate(
                _array(trajectory["steps"], f"{location}.trajectory.steps")
            )
        ]
        if steps != expected_steps:
            raise ValueError(f"{location}.trajectory.steps is not the fixed suite checkpoint grid")
        length = len(steps)
        profiles = _array(trajectory["profiles"], f"{location}.trajectory.profiles")
        loads = _array(trajectory["edge_loads"], f"{location}.trajectory.edge_loads")
        if len(profiles) != length or len(loads) != length:
            raise ValueError(f"{location}.trajectory profile/load lengths must match steps")
        edge_index = {edge: index for index, edge in enumerate(edge_order)}
        canonical_profiles: list[list[int]] = []
        canonical_loads: list[list[int]] = []
        for point_index, (profile_value, load_value) in enumerate(
            zip(profiles, loads, strict=True)
        ):
            point_location = f"{location}.trajectory[{point_index}]"
            profile_items = _array(profile_value, f"{point_location}.profile")
            if len(profile_items) != population:
                raise ValueError(f"{point_location}.profile has the wrong population")
            profile: list[int] = []
            derived_loads = [0] * len(edge_order)
            for agent_index, action_value in enumerate(profile_items):
                action = _integer(
                    action_value, f"{point_location}.profile[{agent_index}]", minimum=0
                )
                if action >= len(action_edges[agent_index]):
                    raise ValueError(f"{point_location}.profile contains an unknown action")
                profile.append(action)
                for edge in action_edges[agent_index][action]:
                    derived_loads[edge_index[edge]] += 1
            load_items = _array(load_value, f"{point_location}.edge_loads")
            if len(load_items) != len(edge_order):
                raise ValueError(f"{point_location}.edge_loads has the wrong edge count")
            point_loads = [
                _integer(load, f"{point_location}.edge_loads[{index}]", minimum=0)
                for index, load in enumerate(load_items)
            ]
            if point_loads != derived_loads:
                raise ValueError(f"{point_location}.edge_loads does not match its action profile")
            canonical_profiles.append(profile)
            canonical_loads.append(point_loads)

        metric_series = {
            name: _numeric_series(trajectory[name], f"{location}.trajectory.{name}", length)
            for name in ("social_latency", "exploitability", "average_external_regret")
        }
        updated_agents = _array(
            trajectory["updated_agents"], f"{location}.trajectory.updated_agents"
        )
        action_changed = _array(
            trajectory["action_changed"], f"{location}.trajectory.action_changed"
        )
        if len(updated_agents) != length or len(action_changed) != length:
            raise ValueError(f"{location}.trajectory update arrays must match steps")
        for point_index, (agent, changed) in enumerate(
            zip(updated_agents, action_changed, strict=True)
        ):
            if agent is not None:
                agent_index = _integer(
                    agent,
                    f"{location}.trajectory.updated_agents[{point_index}]",
                    minimum=0,
                )
                if agent_index >= population:
                    raise ValueError(f"{location}.trajectory has an unknown updated agent")
            if changed is not None:
                _boolean(changed, f"{location}.trajectory.action_changed[{point_index}]")
            if steps[point_index] > rounds_completed and (agent is not None or changed is not False):
                raise ValueError(f"{location}.trajectory must mark carried-forward states as idle")
        if updated_agents[0] is not None or action_changed[0] is not None:
            raise ValueError(f"{location}.trajectory step zero cannot report an update")

        carried_indices = [index for index, step in enumerate(steps) if step > rounds_completed]
        if carried_indices:
            first = carried_indices[0]
            for index in carried_indices[1:]:
                if canonical_profiles[index] != canonical_profiles[first]:
                    raise ValueError(f"{location}.trajectory does not carry its terminal profile")
                if canonical_loads[index] != canonical_loads[first]:
                    raise ValueError(f"{location}.trajectory does not carry its terminal loads")
                if any(
                    not math.isclose(series[index], series[first], abs_tol=1e-12)
                    for series in metric_series.values()
                ):
                    raise ValueError(f"{location}.trajectory does not carry terminal metrics")
    if observed != expected:
        raise ValueError(f"results.replays is missing public control cells: {sorted(expected - observed)}")

    metadata = _object(results["metadata"], "results.metadata")
    if _integer(
        metadata.get("representative_replay_count"),
        "results.metadata.representative_replay_count",
        minimum=1,
    ) != len(values):
        raise ValueError("results.metadata.representative_replay_count does not match replays")


def _validate_runs(
    results: dict[str, Any],
    benchmarks: list[str],
    algorithms: list[str],
    seeds: list[int],
    tolls: list[bool],
) -> None:
    values = _array(results["runs"], "results.runs")
    metadata = _object(results["metadata"], "results.metadata")
    if _integer(metadata["run_count"], "results.metadata.run_count") != len(values):
        raise ValueError("results.metadata.run_count does not match results.runs")
    expected = {
        (benchmark, algorithm, tolled, seed)
        for benchmark in benchmarks
        for algorithm in algorithms
        for tolled in tolls
        for seed in seeds
    }
    observed: set[tuple[str, str, bool, int]] = set()
    for index, item in enumerate(values):
        location = f"results.runs[{index}]"
        run = _object(item, location)
        _required(
            run,
            (
                "benchmark",
                "algorithm",
                "tolled",
                "seed",
                "rounds_completed",
                "final_profile_is_pure_nash",
                "information_assumption",
                "runtime_seconds",
                "final",
            ),
            location,
        )
        key = (
            _string(run["benchmark"], f"{location}.benchmark"),
            _string(run["algorithm"], f"{location}.algorithm"),
            _boolean(run["tolled"], f"{location}.tolled"),
            _integer(run["seed"], f"{location}.seed", minimum=0),
        )
        if key not in expected or key in observed:
            raise ValueError(f"{location} is an unexpected or duplicate run: {key}")
        observed.add(key)
        _integer(run["rounds_completed"], f"{location}.rounds_completed", minimum=0)
        _boolean(
            run["final_profile_is_pure_nash"],
            f"{location}.final_profile_is_pure_nash",
        )
        _string(run["information_assumption"], f"{location}.information_assumption")
        _number(run["runtime_seconds"], f"{location}.runtime_seconds", minimum=0)
        final = _object(run["final"], f"{location}.final")
        _required(
            final,
            (
                "social_latency",
                "generalized_cost",
                "toll_revenue",
                "exploitability",
                "average_external_regret",
                "cce_gap",
                "edge_loads",
                "action_frequencies",
            ),
            f"{location}.final",
        )
        for field in (
            "social_latency",
            "generalized_cost",
            "toll_revenue",
            "exploitability",
            "average_external_regret",
            "cce_gap",
        ):
            _number(final[field], f"{location}.final.{field}")
        _object(final["edge_loads"], f"{location}.final.edge_loads")
        _object(final["action_frequencies"], f"{location}.final.action_frequencies")
    if observed != expected:
        raise ValueError(f"results.runs is missing run cells: {sorted(expected - observed)}")


def _validate_best_response_selection(
    results: dict[str, Any],
    benchmarks: list[str],
    seeds: list[int],
    tolls: list[bool],
) -> None:
    values = _array(results["best_response_selection"], "results.best_response_selection")
    metadata = _object(results["metadata"], "results.metadata")
    if _integer(
        metadata.get("best_response_selection_run_count"),
        "results.metadata.best_response_selection_run_count",
        minimum=1,
    ) != len(values):
        raise ValueError(
            "results.metadata.best_response_selection_run_count does not match selection runs"
        )
    cells = {(benchmark, tolled) for benchmark in benchmarks for tolled in tolls}
    cells.update(
        {
            ("braess-central", False),
            ("braess-central", True),
            ("braess-removed", False),
        }
    )
    expected = {
        (benchmark, tolled, seed)
        for benchmark, tolled in cells
        for seed in seeds
    }
    observed: set[tuple[str, bool, int]] = set()
    for index, item in enumerate(values):
        location = f"results.best_response_selection[{index}]"
        run = _object(item, location)
        _required(
            run,
            (
                "benchmark",
                "algorithm",
                "tolled",
                "seed",
                "rounds_completed",
                "final_profile_is_pure_nash",
                "final",
            ),
            location,
        )
        if run["algorithm"] != "best_response":
            raise ValueError(f"{location}.algorithm must be best_response")
        key = (
            _string(run["benchmark"], f"{location}.benchmark"),
            _boolean(run["tolled"], f"{location}.tolled"),
            _integer(run["seed"], f"{location}.seed", minimum=0),
        )
        if key not in expected or key in observed:
            raise ValueError(f"{location} is an unexpected or duplicate selection run: {key}")
        observed.add(key)
        _integer(run["rounds_completed"], f"{location}.rounds_completed", minimum=0)
        _boolean(
            run["final_profile_is_pure_nash"],
            f"{location}.final_profile_is_pure_nash",
        )
        final = _object(run["final"], f"{location}.final")
        _number(final.get("social_latency"), f"{location}.final.social_latency", minimum=0)
        _number(final.get("exploitability"), f"{location}.final.exploitability", minimum=0)
    if observed != expected:
        raise ValueError(
            "results.best_response_selection is missing run cells: "
            f"{sorted(expected - observed)}"
        )


def _validate_scaling(results: dict[str, Any]) -> None:
    pigou = _array(results["pigou_scaling"], "results.pigou_scaling")
    if not pigou:
        raise ValueError("results.pigou_scaling cannot be empty")
    seen: set[tuple[int, bool]] = set()
    for index, item in enumerate(pigou):
        location = f"results.pigou_scaling[{index}]"
        row = _object(item, location)
        _required(
            row,
            (
                "population",
                "tolled",
                "optimal_social_latency",
                "worst_equilibrium_social_latency",
                "price_of_anarchy",
                "price_of_stability",
                "nonatomic_reference",
            ),
            location,
        )
        key = (
            _integer(row["population"], f"{location}.population", minimum=1),
            _boolean(row["tolled"], f"{location}.tolled"),
        )
        if key in seen:
            raise ValueError(f"{location} duplicates Pigou scaling cell {key}")
        seen.add(key)
        for field in (
            "optimal_social_latency",
            "worst_equilibrium_social_latency",
            "price_of_anarchy",
            "price_of_stability",
            "nonatomic_reference",
        ):
            _number(row[field], f"{location}.{field}", minimum=0)
    populations = {population for population, _ in seen}
    if any(
        (population, False) not in seen or (population, True) not in seen
        for population in populations
    ):
        raise ValueError("results.pigou_scaling must pair tolled and untolled rows")

    runtime = _array(results["runtime_scaling"], "results.runtime_scaling")
    if not runtime:
        raise ValueError("results.runtime_scaling cannot be empty")
    for index, item in enumerate(runtime):
        location = f"results.runtime_scaling[{index}]"
        row = _object(item, location)
        _required(row, ("axis", "value", "horizon", "seconds"), location)
        _string(row["axis"], f"{location}.axis")
        _integer(row["value"], f"{location}.value", minimum=1)
        _integer(row["horizon"], f"{location}.horizon", minimum=1)
        _number(row["seconds"], f"{location}.seconds", minimum=0)


def _explorer_payload(results: dict[str, Any], source_label: str) -> dict[str, Any]:
    config = _object(results["config"], "results.config")
    metadata = _object(results["metadata"], "results.metadata")
    return {
        "schema_version": 2,
        "source": source_label,
        "source_suite": results["suite"],
        "config_hash": metadata["config_hash"],
        "generated_at_utc": metadata["generated_at_utc"],
        "benchmarks": list(REPLAY_BENCHMARKS),
        "algorithms": config["algorithms"],
        "toll_conditions": config["toll_conditions"],
        "representative_seed": _array(config["seeds"], "results.config.seeds")[0],
        "seed_count": metadata["seed_count"],
        "horizon": config["horizon"],
        "checkpoints": _object(
            _array(results["replays"], "results.replays")[0], "results.replays[0]"
        )["trajectory"]["steps"],
        "replays": results["replays"],
        "replay_networks": results["replay_networks"],
        "references": _compact_exact_references(results),
    }


def _compact_exact_summary(value: Any, location: str) -> dict[str, Any]:
    summary = _object(value, location)
    return {
        name: summary[name]
        for name in (
            "enumeration_mode",
            "optimal_social_latency",
            "best_equilibrium_social_latency",
            "worst_equilibrium_social_latency",
            "price_of_anarchy",
            "price_of_stability",
        )
    }


def _compact_exact_references(results: dict[str, Any]) -> dict[str, dict[str, Any]]:
    references = _object(_object(results["exact"], "results.exact")["references"], "references")
    compact = {
        benchmark: {
            tolled: _compact_exact_summary(
                summary, f"results.exact.references.{benchmark}.{tolled}"
            )
            for tolled, summary in _object(
                references[benchmark], f"results.exact.references.{benchmark}"
            ).items()
        }
        for benchmark in ("pigou", "parallel_links", "grid")
    }
    braess = _object(results["braess"], "results.braess")
    compact["braess"] = {
        "false": _compact_exact_summary(
            braess["braess-central"], "results.braess.braess-central"
        ),
        "true": _compact_exact_summary(
            braess["braess-central-tolled"], "results.braess.braess-central-tolled"
        ),
    }
    return compact


def _exact_payload(results: dict[str, Any], source_label: str) -> dict[str, Any]:
    exact = _object(results["exact"], "results.exact")
    metadata = _object(results["metadata"], "results.metadata")
    return {
        "schema_version": 1,
        "source": source_label,
        "source_suite": results["suite"],
        "config_hash": metadata["config_hash"],
        "rows": exact["rows"],
        "references": exact["references"],
        "pigou_scaling": results["pigou_scaling"],
        "braess": results["braess"],
    }


def _conditions(results: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        _object(value, "results.conditions[]")
        for value in _array(results["conditions"], "results.conditions")
    ]


def _runs(results: dict[str, Any]) -> list[dict[str, Any]]:
    return [_object(value, "results.runs[]") for value in _array(results["runs"], "results.runs")]


def _condition_map(results: dict[str, Any]) -> dict[tuple[str, str, bool], dict[str, Any]]:
    return {
        (str(item["benchmark"]), str(item["algorithm"]), bool(item["tolled"])): item
        for item in _conditions(results)
    }


def _distinct(values: Sequence[float], tolerance: float = 1e-9) -> list[float]:
    distinct: list[float] = []
    for value in sorted(values):
        if not distinct or not math.isclose(value, distinct[-1], abs_tol=tolerance):
            distinct.append(value)
    return distinct


def _derive_evidence(results: dict[str, Any]) -> dict[str, Any]:
    config = _object(results["config"], "results.config")
    metadata = _object(results["metadata"], "results.metadata")
    invariants = _object(results["invariants"], "results.invariants")
    conditions = _condition_map(results)
    runs = _runs(results)
    benchmarks = cast(list[str], config["benchmarks"])
    algorithms = cast(list[str], config["algorithms"])

    identity_errors = {
        name: float(invariants[name])
        for name in (
            "max_rosenthal_identity_error",
            "max_tolled_social_potential_identity_error",
            "max_optimized_reference_error",
        )
    }
    toll_pairs: list[dict[str, Any]] = []
    for benchmark in benchmarks:
        for algorithm in algorithms:
            untolled = conditions[(benchmark, algorithm, False)]
            tolled_condition = conditions[(benchmark, algorithm, True)]
            untolled_terminal = _object(untolled["terminal"], "condition.terminal")
            tolled_terminal = _object(tolled_condition["terminal"], "condition.terminal")
            untolled_sc = float(untolled_terminal["social_latency_mean"])
            tolled_sc = float(tolled_terminal["social_latency_mean"])
            relative = 100.0 * (tolled_sc - untolled_sc) / untolled_sc
            toll_pairs.append(
                {
                    "benchmark": benchmark,
                    "algorithm": algorithm,
                    "untolled_social_latency": untolled_sc,
                    "tolled_social_latency": tolled_sc,
                    "relative_change_percent": relative,
                    "untolled_exploitability": float(untolled_terminal["exploitability_mean"]),
                    "tolled_exploitability": float(tolled_terminal["exploitability_mean"]),
                    "untolled_cce_gap": float(untolled["trajectory"]["cce_gap"]["mean"][-1]),
                    "tolled_cce_gap": float(tolled_condition["trajectory"]["cce_gap"]["mean"][-1]),
                    "tolled_generalized_cost": float(
                        tolled_condition["trajectory"]["generalized_cost"]["mean"][-1]
                    ),
                    "tolled_toll_revenue": float(
                        tolled_condition["trajectory"]["toll_revenue"]["mean"][-1]
                    ),
                }
            )
    improved = sum(pair["relative_change_percent"] < -1e-9 for pair in toll_pairs)
    worsened = sum(pair["relative_change_percent"] > 1e-9 for pair in toll_pairs)
    unchanged = len(toll_pairs) - improved - worsened

    best_response_runs = [
        _object(value, "results.best_response_selection[]")
        for value in _array(
            results["best_response_selection"], "results.best_response_selection"
        )
    ]
    selection_cells: list[dict[str, Any]] = []
    for benchmark in benchmarks:
        for tolled_flag in (False, True):
            cell_runs = [
                run
                for run in best_response_runs
                if run["benchmark"] == benchmark and bool(run["tolled"]) is tolled_flag
            ]
            outcomes = _distinct(
                [float(_object(run["final"], "run.final")["social_latency"]) for run in cell_runs]
            )
            if len(outcomes) > 1:
                selection_cells.append(
                    {
                        "benchmark": benchmark,
                        "tolled": tolled_flag,
                        "terminal_latencies": outcomes,
                    }
                )

    hedge_cells = [
        condition for condition in conditions.values() if condition["algorithm"] == "hedge"
    ]
    hedge_reductions: list[float] = []
    hedge_baseline_steps: list[int] = []
    for condition in hedge_cells:
        series = cast(list[float], condition["trajectory"]["average_external_regret"]["mean"])
        steps = cast(list[int], condition["steps"])
        baseline_index = next(index for index, step in enumerate(steps) if step > 0)
        baseline = float(series[baseline_index])
        reduction = (
            0.0
            if abs(baseline) <= 1e-15
            else 100.0 * (baseline - float(series[-1])) / baseline
        )
        hedge_reductions.append(reduction)
        hedge_baseline_steps.append(int(steps[baseline_index]))

    algorithm_summary: list[dict[str, Any]] = []
    for algorithm in algorithms:
        algorithm_conditions = [
            condition for condition in conditions.values() if condition["algorithm"] == algorithm
        ]
        algorithm_runs = [run for run in runs if run["algorithm"] == algorithm]
        algorithm_summary.append(
            {
                "algorithm": algorithm,
                "information_assumption": algorithm_runs[0]["information_assumption"],
                "run_count": len(algorithm_runs),
                "pure_nash_endpoints": sum(
                    bool(run["final_profile_is_pure_nash"])
                    for run in algorithm_runs
                ),
                "mean_terminal_exploitability": statistics.mean(
                    float(condition["terminal"]["exploitability_mean"])
                    for condition in algorithm_conditions
                ),
                "mean_final_average_external_regret": statistics.mean(
                    float(condition["trajectory"]["average_external_regret"]["mean"][-1])
                    for condition in algorithm_conditions
                ),
                "mean_final_cce_gap": statistics.mean(
                    float(condition["trajectory"]["cce_gap"]["mean"][-1])
                    for condition in algorithm_conditions
                ),
                "mean_terminal_social_latency_sd": statistics.mean(
                    float(condition["terminal"]["social_latency_sd"])
                    for condition in algorithm_conditions
                ),
            }
        )

    seed_sensitive_groups = 0
    for benchmark in benchmarks:
        for algorithm in algorithms:
            for tolled_flag in (False, True):
                values = [
                    float(_object(run["final"], "run.final")["social_latency"])
                    for run in runs
                    if run["benchmark"] == benchmark
                    and run["algorithm"] == algorithm
                    and bool(run["tolled"]) is tolled_flag
                ]
                seed_sensitive_groups += len(_distinct(values)) > 1

    pigou_rows = [
        _object(value, "results.pigou_scaling[]")
        for value in _array(results["pigou_scaling"], "results.pigou_scaling")
    ]
    largest_population = max(int(row["population"]) for row in pigou_rows)
    pigou_untolled = next(
        row
        for row in pigou_rows
        if int(row["population"]) == largest_population and not bool(row["tolled"])
    )
    pigou_tolled = next(
        row
        for row in pigou_rows
        if int(row["population"]) == largest_population and bool(row["tolled"])
    )

    braess = _object(results["braess"], "results.braess")
    braess_central = _object(braess["braess-central"], "results.braess.braess-central")
    braess_removed = _object(braess["braess-removed"], "results.braess.braess-removed")
    braess_tolled = _object(braess["braess-central-tolled"], "results.braess.braess-central-tolled")
    representative = _object(
        braess_central["representative_worst_equilibrium"],
        "results.braess.braess-central.representative_worst_equilibrium",
    )
    population = len(_array(representative["profile"], "representative profile"))

    return {
        "source_suite": results["suite"],
        "seed_count": int(metadata["seed_count"]),
        "horizon": int(config["horizon"]),
        "run_count": int(metadata["run_count"]),
        "suite_runtime_seconds": float(metadata["suite_runtime_seconds"]),
        "invariants": {
            "samples": int(invariants["samples"]),
            "strict_descent_checks": int(invariants["strict_descent_checks"]),
            "tolerance": float(invariants["tolerance"]),
            "errors": identity_errors,
            "max_error": max(identity_errors.values()),
        },
        "best_response": {
            "run_count": len(best_response_runs),
            "pure_nash_endpoints": sum(
                bool(run["final_profile_is_pure_nash"])
                for run in best_response_runs
            ),
            "max_terminal_exploitability": max(
                float(_object(run["final"], "run.final")["exploitability"])
                for run in best_response_runs
            ),
            "selection_cells": selection_cells,
        },
        "hedge": {
            "cell_count": len(hedge_cells),
            "cells_with_lower_final_regret": sum(reduction > 0 for reduction in hedge_reductions),
            "median_regret_reduction_percent": statistics.median(hedge_reductions),
            "minimum_regret_reduction_percent": min(hedge_reductions),
            "baseline_round": min(hedge_baseline_steps),
            "baseline_round_is_common": len(set(hedge_baseline_steps)) == 1,
            "mean_final_average_external_regret": statistics.mean(
                float(condition["trajectory"]["average_external_regret"]["mean"][-1])
                for condition in hedge_cells
            ),
            "mean_final_cce_gap": statistics.mean(
                float(condition["trajectory"]["cce_gap"]["mean"][-1]) for condition in hedge_cells
            ),
        },
        "toll_ablation": {
            "cell_count": len(toll_pairs),
            "improved_cells": improved,
            "unchanged_cells": unchanged,
            "worsened_cells": worsened,
            "mean_relative_change_percent": statistics.mean(
                float(pair["relative_change_percent"]) for pair in toll_pairs
            ),
            "median_relative_change_percent": statistics.median(
                float(pair["relative_change_percent"]) for pair in toll_pairs
            ),
            "pairs": toll_pairs,
        },
        "algorithm_summary": algorithm_summary,
        "seed_sensitive_condition_count": seed_sensitive_groups,
        "pigou": {
            "population": largest_population,
            "untolled_optimum": float(pigou_untolled["optimal_social_latency"]),
            "untolled_worst_equilibrium": float(pigou_untolled["worst_equilibrium_social_latency"]),
            "untolled_price_of_anarchy": float(pigou_untolled["price_of_anarchy"]),
            "tolled_optimum": float(pigou_tolled["optimal_social_latency"]),
            "tolled_worst_equilibrium": float(pigou_tolled["worst_equilibrium_social_latency"]),
            "tolled_price_of_anarchy": float(pigou_tolled["price_of_anarchy"]),
            "nonatomic_reference": float(pigou_untolled["nonatomic_reference"]),
        },
        "braess": {
            "population": population,
            "central_optimum": float(braess_central["optimal_social_latency"]),
            "central_worst_equilibrium": float(braess_central["worst_equilibrium_social_latency"]),
            "central_price_of_anarchy": float(braess_central["price_of_anarchy"]),
            "removed_worst_equilibrium": float(braess_removed["worst_equilibrium_social_latency"]),
            "removed_price_of_anarchy": float(braess_removed["price_of_anarchy"]),
            "tolled_worst_equilibrium": float(braess_tolled["worst_equilibrium_social_latency"]),
            "tolled_price_of_anarchy": float(braess_tolled["price_of_anarchy"]),
        },
        "max_exact_enumerated_states": max(
            int(_object(row, "results.exact.rows[]")["enumerated_state_count"])
            for row in _array(
                _object(results["exact"], "results.exact")["rows"], "results.exact.rows"
            )
        ),
    }


def _findings_payload(
    results: dict[str, Any], evidence: dict[str, Any], source_label: str
) -> dict[str, Any]:
    invariant = _object(evidence["invariants"], "evidence.invariants")
    best_response = _object(evidence["best_response"], "evidence.best_response")
    hedge = _object(evidence["hedge"], "evidence.hedge")
    toll = _object(evidence["toll_ablation"], "evidence.toll_ablation")
    pigou = _object(evidence["pigou"], "evidence.pigou")
    braess = _object(evidence["braess"], "evidence.braess")
    seed_count = int(evidence["seed_count"])
    suite = str(evidence["source_suite"])
    unchanged_verb = "was" if int(toll["unchanged_cells"]) == 1 else "were"

    pigou_text = (
        f"At N={pigou['population']}, exact symmetry-reduced analysis gives an untolled "
        f"worst-equilibrium latency of {_fmt(pigou['untolled_worst_equilibrium'])} versus "
        f"the optimum {_fmt(pigou['untolled_optimum'])} (PoA "
        f"{_fmt(pigou['untolled_price_of_anarchy'])}). With marginal-externality tolls, "
        f"the worst equilibrium is {_fmt(pigou['tolled_worst_equilibrium'])} and PoA is "
        f"{_fmt(pigou['tolled_price_of_anarchy'])}. The {_fmt(pigou['nonatomic_reference'])} "
        "line is a nonatomic reference; the plotted points are exact finite-population results."
    )
    braess_text = (
        f"With {braess['population']} atomic agents, the central-edge network has a worst pure "
        f"equilibrium latency of {_fmt(braess['central_worst_equilibrium'])} against an exact "
        f"optimum of {_fmt(braess['central_optimum'])} (PoA "
        f"{_fmt(braess['central_price_of_anarchy'])}). Removing the edge or retaining it with "
        f"marginal tolls yields worst-equilibrium latency "
        f"{_fmt(braess['removed_worst_equilibrium'])} and "
        f"{_fmt(braess['tolled_worst_equilibrium'])}, respectively. These are exact finite-game "
        "comparisons, not learned estimates."
    )
    return {
        "schema_version": 1,
        "source": source_label,
        "source_suite": suite,
        "config_hash": _object(results["metadata"], "results.metadata")["config_hash"],
        "scope_note": (
            f"Generated from the {suite} suite with {seed_count} paired seeds. "
            "Empirical statements are descriptive for these configured runs; exact statements "
            "are identified separately."
        ),
        "cards": [
            {
                "id": "invariants",
                "value": f"≤ {_fmt_scientific(invariant['max_error'])}",
                "title": "Potential identities matched numerically",
                "text": (
                    f"Across {invariant['samples']} sampled deviations, the largest Rosenthal, "
                    "tolled-social-potential, or optimized/reference discrepancy stayed below "
                    f"the declared {_fmt_scientific(invariant['tolerance'])} tolerance."
                ),
                "evidence": invariant,
                "source_paths": ["invariants"],
            },
            {
                "id": "best-response",
                "value": (
                    f"{best_response['pure_nash_endpoints']} / {best_response['run_count']} PNE"
                ),
                "title": "Best-response runs reached a pure equilibrium",
                "text": (
                    "Every tested best-response run ended at zero measured exploitability. "
                    f"Across-seed welfare selection differed in "
                    f"{len(cast(list[Any], best_response['selection_cells']))} benchmark/toll cells, "
                    "so reaching a pure equilibrium did not identify a unique welfare outcome."
                ),
                "evidence": best_response,
                "source_paths": [
                    "best_response_selection[*].final_profile_is_pure_nash",
                    "best_response_selection[*].final.exploitability",
                ],
            },
            {
                "id": "hedge-regret",
                "value": f"{_fmt(hedge['median_regret_reduction_percent'], 1)}% median drop",
                "title": "Hedge's average deviation metric declined",
                "text": (
                    "From the first positive-round plotted checkpoint "
                    f"(round {hedge['baseline_round']}) to round {evidence['horizon']}, mean "
                    "maximum average external regret fell in "
                    f"{hedge['cells_with_lower_final_regret']} of {hedge['cell_count']} Hedge cells. "
                    "This supports a time-average regret statement, not final-profile Nash "
                    "convergence."
                ),
                "evidence": hedge,
                "source_paths": ["conditions[*].trajectory.average_external_regret"],
            },
            {
                "id": "toll-ablation",
                "value": f"{toll['improved_cells']} / {toll['cell_count']} improved",
                "title": "Tolls usually lowered terminal true latency in this suite",
                "text": (
                    f"Across matched benchmark/algorithm cells, {toll['unchanged_cells']} "
                    f"{unchanged_verb} unchanged and {toll['worsened_cells']} "
                    "worsened. The unweighted mean relative "
                    f"change was {_fmt(toll['mean_relative_change_percent'], 2)}%; toll revenue "
                    "remains separate from social latency."
                ),
                "evidence": toll,
                "source_paths": ["conditions[*].terminal", "conditions[*].trajectory.toll_revenue"],
            },
            {
                "id": "exact-interventions",
                "value": (
                    f"{_ratio_label(pigou['untolled_price_of_anarchy'])} → "
                    f"{_ratio_label(pigou['tolled_price_of_anarchy'])}"
                ),
                "title": "Exact intervention examples close the inefficiency gap",
                "text": (
                    "The principal finite Pigou example changes from a worst-equilibrium ratio "
                    f"of {_ratio_label(pigou['untolled_price_of_anarchy'])} to "
                    f"{_ratio_label(pigou['tolled_price_of_anarchy'])}; Braess changes from "
                    f"{_ratio_label(braess['central_price_of_anarchy'])} to "
                    f"{_ratio_label(braess['tolled_price_of_anarchy'])}. These are exact "
                    "calculations, not learned estimates."
                ),
                "evidence": {"pigou": pigou, "braess": braess},
                "source_paths": ["pigou_scaling", "braess"],
            },
        ],
        "case_studies": {"pigou": pigou_text, "braess": braess_text},
        "case_study_evidence": {
            "pigou": {"values": pigou, "source_paths": ["pigou_scaling"]},
            "braess": {"values": braess, "source_paths": ["braess"]},
        },
        "evidence": evidence,
    }


def _fmt(value: Any, digits: int = 4) -> str:
    number = float(value)
    if number != 0 and abs(number) < 10 ** (-(digits - 1)):
        return f"{number:.3e}"
    return f"{number:.{digits}f}".rstrip("0").rstrip(".")


def _ratio_label(value: Any) -> str:
    number = float(value)
    if math.isclose(number, 4.0 / 3.0, rel_tol=0.0, abs_tol=1e-9):
        return "4/3"
    return _fmt(number, 2)


def _fmt_scientific(value: Any) -> str:
    return f"{float(value):.2e}"


def _markdown(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _render_results(results: dict[str, Any], evidence: dict[str, Any], source_label: str) -> str:
    metadata = _object(results["metadata"], "results.metadata")
    config = _object(results["config"], "results.config")
    invariants = _object(evidence["invariants"], "evidence.invariants")
    best_response = _object(evidence["best_response"], "evidence.best_response")
    hedge = _object(evidence["hedge"], "evidence.hedge")
    toll = _object(evidence["toll_ablation"], "evidence.toll_ablation")
    algorithm_summary = cast(list[dict[str, Any]], evidence["algorithm_summary"])
    exact_rows = cast(list[dict[str, Any]], _object(results["exact"], "results.exact")["rows"])
    runtime_rows = cast(list[dict[str, Any]], results["runtime_scaling"])
    seed_count = int(evidence["seed_count"])
    suite = str(evidence["source_suite"])

    lines = [
        "# Generated Results",
        "",
        f"> Generated from `{source_label}` (configuration hash `{metadata['config_hash']}`).",
        "> Numeric claims in this file are regenerated by `build_site_data`; do not edit them manually.",
        "",
        "## Reproducibility envelope",
        "",
        "| Field | Recorded value |",
        "|---|---:|",
        f"| Suite | `{suite}` |",
        f"| Generated at | `{metadata['generated_at_utc']}` |",
        f"| Paired seeds | {seed_count} |",
        f"| Learning horizon | {evidence['horizon']} rounds |",
        f"| Run-level summaries | {evidence['run_count']} |",
        f"| Suite runtime | {_fmt(evidence['suite_runtime_seconds'], 3)} s |",
        f"| Python | `{metadata['python']}` |",
        f"| Git commit recorded at run time | `{metadata.get('git_commit') or 'not available'}` |",
        "",
        (
            f"Aggregate trajectories use the configured {seed_count} paired seeds and "
            "pointwise normal-approximation 95% confidence intervals (mean ± 1.96 standard "
            "errors). Terminal `social_latency_sd` is a sample standard deviation, not a "
            "confidence interval. The generated explorer separately retains a compact, "
            "fixed-checkpoint replay of the first configured seed for each public control cell."
        ),
        (
            "The paired exogenous initialization is displayed at step zero but excluded from "
            "the configured learner rounds, regret, empirical CCE, and post-initialization "
            "running averages."
        ),
        "",
        "## Mathematical invariant validation",
        "",
        "| Check | Maximum absolute error |",
        "|---|---:|",
        (
            "| Untolled private-cost / Rosenthal-potential identity | "
            f"{_fmt_scientific(invariants['errors']['max_rosenthal_identity_error'])} |"
        ),
        (
            "| Tolled generalized-cost / social-latency identity | "
            f"{_fmt_scientific(invariants['errors']['max_tolled_social_potential_identity_error'])} |"
        ),
        (
            "| Optimized / direct reference calculations | "
            f"{_fmt_scientific(invariants['errors']['max_optimized_reference_error'])} |"
        ),
        "",
        (
            f"All {invariants['samples']} sampled checks passed tolerance "
            f"{_fmt_scientific(invariants['tolerance'])}; "
            f"{invariants['strict_descent_checks']} sampled strict improvements also passed the "
            "potential-descent check."
        ),
        "",
        "## Exact finite-game references",
        "",
        "| Instance | Tolls | Mode | States | PNE | Optimum | Best PNE | Worst PNE | PoA | PoS |",
        "|---|:---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in exact_rows:
        lines.append(
            "| "
            + " | ".join(
                (
                    BENCHMARK_LABELS.get(str(row["instance"]), str(row["instance"])),
                    "yes" if row["tolled"] else "no",
                    str(row["enumeration_mode"]),
                    str(row["enumerated_state_count"]),
                    str(row["equilibrium_count"]),
                    _fmt(row["optimal_social_latency"]),
                    _fmt(row["best_equilibrium_social_latency"]),
                    _fmt(row["worst_equilibrium_social_latency"]),
                    _fmt(row["price_of_anarchy"]),
                    _fmt(row["price_of_stability"]),
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            (
                "These are complete finite-profile or symmetry-reduced load-state enumerations. "
                "The largest public exact analysis enumerated "
                f"{evidence['max_exact_enumerated_states']} states."
            ),
            "",
            "## Hypotheses and observed outcomes",
            "",
            "1. **Asynchronous better response reaches pure Nash, but need not select one welfare outcome.** "
            f"Observed: {best_response['pure_nash_endpoints']} of {best_response['run_count']} runs "
            f"ended at pure Nash, with maximum terminal exploitability "
            f"{_fmt(best_response['max_terminal_exploitability'])}. "
            f"Across-seed terminal welfare differed in "
            f"{len(cast(list[Any], best_response['selection_cells']))} best-response condition cells.",
            "2. **Hedge reduces external regret and empirical CCE gap.** "
            "Observed: final average regret was below the first positive-round plotted "
            f"checkpoint (round {hedge['baseline_round']}) in "
            f"{hedge['cells_with_lower_final_regret']} of {hedge['cell_count']} Hedge cells; the "
            f"median reduction was {_fmt(hedge['median_regret_reduction_percent'], 2)}%. This is "
            "evidence about time averages, not last-iterate Nash convergence.",
            "3. **Experienced-feedback Q-learning is less stable.** Observed evidence is mixed. "
            + _q_comparison_sentence(algorithm_summary)
            + " No general convergence claim is made.",
            "4. **Marginal-externality tolls improve welfare.** "
            f"Observed: terminal mean true latency improved in {toll['improved_cells']} of "
            f"{toll['cell_count']} matched cells, was unchanged in {toll['unchanged_cells']}, and "
            f"worsened in {toll['worsened_cells']}. The unweighted cell-mean relative change was "
            f"{_fmt(toll['mean_relative_change_percent'], 2)}%.",
            "5. **Initialization and dynamics affect selection.** "
            f"Across all algorithm/benchmark/toll groups, {evidence['seed_sensitive_condition_count']} "
            "groups produced more than one terminal social-latency value across paired seeds. "
            "This is descriptive sensitivity, not a causal decomposition.",
            "",
            "## Tolling ablation",
            "",
            "True social latency excludes toll transfers. Generalized cost includes them.",
            "",
            "| Benchmark | Algorithm | SC untolled | SC tolled | Δ SC | Exploitability U/T | CCE gap U/T | Tolled generalized cost | Toll revenue |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pair in cast(list[dict[str, Any]], toll["pairs"]):
        lines.append(
            "| "
            + " | ".join(
                (
                    BENCHMARK_LABELS.get(str(pair["benchmark"]), str(pair["benchmark"])),
                    ALGORITHM_LABELS.get(str(pair["algorithm"]), str(pair["algorithm"])),
                    _fmt(pair["untolled_social_latency"]),
                    _fmt(pair["tolled_social_latency"]),
                    f"{_fmt(pair['relative_change_percent'], 2)}%",
                    f"{_fmt(pair['untolled_exploitability'])} / {_fmt(pair['tolled_exploitability'])}",
                    f"{_fmt(pair['untolled_cce_gap'])} / {_fmt(pair['tolled_cce_gap'])}",
                    _fmt(pair["tolled_generalized_cost"]),
                    _fmt(pair["tolled_toll_revenue"]),
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Information and feedback comparison",
            "",
            "The statistics below are unweighted means across configured benchmark/toll cells. "
            "They compare feedback regimes descriptively; social-cost scales differ by benchmark.",
            "",
            "| Algorithm | Learner information | Runs ending at PNE | Mean terminal exploitability | Mean final avg. regret | Mean final CCE gap | Mean terminal SC SD |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in algorithm_summary:
        lines.append(
            "| "
            + " | ".join(
                (
                    ALGORITHM_LABELS.get(str(row["algorithm"]), str(row["algorithm"])),
                    _markdown(row["information_assumption"]),
                    f"{row['pure_nash_endpoints']} / {row['run_count']}",
                    _fmt(row["mean_terminal_exploitability"]),
                    _fmt(row["mean_final_average_external_regret"]),
                    _fmt(row["mean_final_cce_gap"]),
                    _fmt(row["mean_terminal_social_latency_sd"]),
                )
            )
            + " |"
        )

    findings = _findings_payload(results, evidence, source_label)
    lines.extend(
        [
            "",
            "## Pigou and Braess case studies",
            "",
            str(findings["case_studies"]["pigou"]),
            "",
            str(findings["case_studies"]["braess"]),
            "",
            "## Runtime scaling",
            "",
            f"The complete `{suite}` suite took {_fmt(evidence['suite_runtime_seconds'], 3)} seconds. "
            "The microprofiles below are secondary measurements and should not be extrapolated "
            "as complexity fits.",
            "",
            "| Axis | Value | Agents | Actions/agent | Edges | Horizon | Seconds |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in runtime_rows:
        lines.append(
            "| "
            + " | ".join(
                (
                    str(row["axis"]),
                    str(row["value"]),
                    str(
                        row.get(
                            "agents",
                            row.get("value") if row["axis"] == "agents" else "Not available",
                        )
                    ),
                    str(
                        row.get(
                            "actions_per_agent",
                            row.get("value") if row["axis"] == "paths" else "Not available",
                        )
                    ),
                    str(row.get("edges", "Not available")),
                    str(row["horizon"]),
                    _fmt(row["seconds"], 5),
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            f"This file reports the configured `{suite}` suite: {seed_count} paired seeds and "
            f"a {config['horizon']}-round horizon. Confidence bands are pointwise normal "
            "approximations; with few seeds they are especially uncertain. Low regret and a low "
            "empirical CCE gap concern the empirical time distribution, not convergence of the "
            "last pure profile. A zero current-profile exploitability identifies pure Nash under "
            "the relevant perceived costs; it does not by itself identify a social optimum.",
        ]
    )
    return "\n".join(lines)


def _q_comparison_sentence(rows: list[dict[str, Any]]) -> str:
    by_algorithm = {str(row["algorithm"]): row for row in rows}
    hedge = by_algorithm["hedge"]
    q_learning = by_algorithm["independent_q"]
    return (
        f"Q-learning's unweighted mean final CCE gap was {_fmt(q_learning['mean_final_cce_gap'])} "
        f"versus Hedge's {_fmt(hedge['mean_final_cce_gap'])}, while mean terminal exploitability "
        f"was {_fmt(q_learning['mean_terminal_exploitability'])} versus "
        f"{_fmt(hedge['mean_terminal_exploitability'])}."
    )


def _render_resume(results: dict[str, Any], evidence: dict[str, Any], source_label: str) -> str:
    metadata = _object(results["metadata"], "results.metadata")
    invariants = _object(evidence["invariants"], "evidence.invariants")
    toll = _object(evidence["toll_ablation"], "evidence.toll_ablation")
    best_response = _object(evidence["best_response"], "evidence.best_response")
    pigou = _object(evidence["pigou"], "evidence.pigou")
    suite = str(evidence["source_suite"])
    return "\n".join(
        [
            "# Learning Efficient Equilibria in Congestion Games",
            "",
            f"> Generated from `{source_label}` (configuration hash `{metadata['config_hash']}`).",
            "",
            "## One-line description",
            "",
            "A reproducible algorithmic-game-theory study of equilibrium selection, no-regret learning, independent reinforcement learning, exact welfare, and mechanism-designed tolls in atomic congestion networks.",
            "",
            "## Resume bullets",
            "",
            "- Built a typed Python package implementing asynchronous best response, exact-belief fictitious play, log-space Hedge, and stateless independent Q-learning, plus exact pure-Nash, social-optimum, price-of-anarchy, and price-of-stability analysis; validated "
            f"{invariants['samples']} sampled potential/cost identities with maximum numerical error "
            f"{_fmt_scientific(invariants['max_error'])}.",
            "- Designed and ran "
            f"{evidence['run_count']} reproducible algorithm/benchmark/toll trials using "
            f"{evidence['seed_count']} paired seeds and a {evidence['horizon']}-round horizon; marginal-externality tolls lowered terminal mean true latency in "
            f"{toll['improved_cells']} of {toll['cell_count']} matched cells and left "
            f"{toll['unchanged_cells']} unchanged, with backend-free interactive visualizations and generated 95% confidence bands.",
            "",
            "## Technology",
            "",
            "Python 3.11+ · NumPy · NetworkX · Matplotlib · PyYAML · pytest · Ruff · mypy · vanilla JavaScript · custom SVG · GitHub Actions · GitHub Pages",
            "",
            "## Homepage-card description",
            "",
            "A computational study of how best response, fictitious play, no-regret learning, and independent Q-learning select equilibria in congestion games, with exact welfare analysis and marginal-externality tolls.",
            "",
            "## Numeric evidence snapshot",
            "",
            f"- Best response ended at pure Nash in {best_response['pure_nash_endpoints']} of {best_response['run_count']} configured selection runs (`best_response_selection[*].final_profile_is_pure_nash`).",
            f"- The exact N={pigou['population']} Pigou worst-equilibrium ratio was {_fmt(pigou['untolled_price_of_anarchy'])} untolled and {_fmt(pigou['tolled_price_of_anarchy'])} tolled (`pigou_scaling`).",
            f"- The `{suite}` experiment suite runtime was {_fmt(evidence['suite_runtime_seconds'], 3)} seconds (`metadata.suite_runtime_seconds`).",
            "",
            "## Likely technical interview questions",
            "",
            "### Why is asynchronous best response guaranteed to terminate here?",
            "",
            "In a finite untolled congestion game, every unilateral private-cost change equals the corresponding Rosenthal-potential change. A strict improvement therefore strictly decreases a potential over a finite profile space. With marginal-externality tolls, true social latency plays the analogous potential role.",
            "",
            "### Why do toll payments not appear in social latency?",
            "",
            "They are transfers between agents and the mechanism, not time or resource loss. The implementation reports true latency, toll revenue, and generalized private cost separately.",
            "",
            "### What does Hedge converge to?",
            "",
            "The defensible object is low external regret and therefore a small empirical coarse-correlated-equilibrium deviation gap for the time-averaged joint distribution. The last sampled pure profile need not be Nash.",
            "",
            "### How is fictitious play exact rather than heuristic?",
            "",
            "Each player tracks every opponent's empirical action frequencies. Edge-use probabilities induce a Poisson-binomial distribution for the other-user count; expected route cost is then the sum of exact expected edge costs.",
            "",
            "### What information differs across the four learners?",
            "",
            "Best response uses exact unilateral counterfactuals, fictitious play uses empirical opponent beliefs plus the model, Hedge observes every action's counterfactual cost, and Q-learning updates only the chosen action from experienced reward.",
            "",
            "### Do marginal-externality tolls guarantee the global optimum?",
            "",
            "No. They make unilateral generalized-cost changes match social-latency changes, so social latency is a potential. A pure equilibrium is therefore a unilateral local minimum, which need not be the global minimum in every finite instance.",
            "",
            "### How are the public numbers kept consistent?",
            "",
            "The experiment runner serializes seeds, configuration hash, environment, exact references, run summaries, and downsampled trajectories. One validated generator builds the website JSON, this resume material, and the results report from that same source file.",
        ]
    )
