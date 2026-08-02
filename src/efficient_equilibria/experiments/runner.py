"""End-to-end quick and full experiment orchestration."""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from efficient_equilibria.algorithms import (
    AlgorithmConfig,
    RunResult,
    run_best_response,
    run_fictitious_play,
    run_hedge,
    run_independent_q,
)
from efficient_equilibria.benchmarks import (
    make_braess_game,
    make_grid_game,
    make_parallel_links_game,
    make_pigou_game,
    make_random_affine_game,
)
from efficient_equilibria.config import SuiteConfig, load_suite_config
from efficient_equilibria.exact import analyze_exact, analyze_symmetric_loads
from efficient_equilibria.experiments.aggregate import downsample_indices, group_and_aggregate
from efficient_equilibria.experiments.suites import (
    REPLAY_BENCHMARKS,
    REPLAY_DEFAULT_POPULATIONS,
    make_learning_game,
    make_replay_game,
    network_payload,
    paired_initial_profile,
    stable_child_seed,
)
from efficient_equilibria.game import NetworkCongestionGame, Profile
from efficient_equilibria.results import environment_metadata, stable_hash, write_json

LOGGER = logging.getLogger(__name__)
AlgorithmRunner = Callable[..., RunResult]
RUNNERS: dict[str, AlgorithmRunner] = {
    "best_response": run_best_response,
    "fictitious_play": run_fictitious_play,
    "hedge": run_hedge,
    "independent_q": run_independent_q,
}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _direct_agent_cost(
    game: NetworkCongestionGame, agent_index: int, profile: Profile
) -> tuple[float, float, float]:
    loads = game.edge_loads(profile)
    true = 0.0
    toll = 0.0
    for edge_index in game.action_edge_indices(agent_index, profile[agent_index]):
        load = int(loads[edge_index])
        true += game.edge_latency(edge_index, load)
        toll += game.edge_toll(edge_index, load)
    return true, toll, true + toll


def validate_mathematical_invariants(samples: int, seed: int = 20260801) -> dict[str, Any]:
    """Randomly verify identities and optimized/reference agreement."""

    rng = np.random.default_rng(seed)
    max_rosenthal_error = 0.0
    max_toll_error = 0.0
    max_reference_error = 0.0
    untolled_descent_checks = 0
    tolled_descent_checks = 0
    for sample in range(samples):
        structure_seed = stable_child_seed("invariant", sample // 12)
        untolled = make_random_affine_game(
            structure_seed,
            nodes=6 + sample % 3,
            n_agents=4 + sample % 3,
            od_classes=2,
            paths_per_agent=3,
            tolled=False,
        )
        tolled = make_random_affine_game(
            structure_seed,
            nodes=6 + sample % 3,
            n_agents=4 + sample % 3,
            od_classes=2,
            paths_per_agent=3,
            tolled=True,
        )
        profile = tuple(int(rng.integers(count)) for count in untolled.action_counts)
        agent = int(rng.integers(untolled.population))
        action = int(rng.integers(untolled.action_counts[agent]))
        deviated = list(profile)
        deviated[agent] = action
        deviation = tuple(deviated)

        old_private = untolled.profile_costs(profile)[2][agent]
        new_private = untolled.profile_costs(deviation)[2][agent]
        private_delta = float(new_private - old_private)
        potential_delta = untolled.rosenthal_potential(deviation) - untolled.rosenthal_potential(
            profile
        )
        max_rosenthal_error = max(max_rosenthal_error, abs(private_delta - potential_delta))

        old_generalized = tolled.profile_costs(profile)[2][agent]
        new_generalized = tolled.profile_costs(deviation)[2][agent]
        generalized_delta = float(new_generalized - old_generalized)
        social_delta = tolled.social_latency(deviation) - tolled.social_latency(profile)
        max_toll_error = max(max_toll_error, abs(generalized_delta - social_delta))

        optimized = untolled.profile_costs(profile)
        direct = _direct_agent_cost(untolled, agent, profile)
        counterfactual = untolled.counterfactual_cost(agent, action, profile)
        direct_counterfactual = _direct_agent_cost(untolled, agent, deviation)
        max_reference_error = max(
            max_reference_error,
            abs(float(optimized[0][agent]) - direct[0]),
            abs(float(optimized[1][agent]) - direct[1]),
            abs(float(optimized[2][agent]) - direct[2]),
            abs(counterfactual[0] - direct_counterfactual[0]),
            abs(counterfactual[1] - direct_counterfactual[1]),
            abs(counterfactual[2] - direct_counterfactual[2]),
            abs(untolled.social_latency(profile) - float(np.sum(optimized[0]))),
        )
        costs = untolled.counterfactual_costs(agent, profile)
        best = int(np.argmin(costs))
        if float(costs[best]) < float(costs[profile[agent]]) - 1e-12:
            improved = list(profile)
            improved[agent] = best
            if untolled.rosenthal_potential(improved) > untolled.rosenthal_potential(profile) + 1e-10:
                raise AssertionError("strict better response increased Rosenthal potential")
            untolled_descent_checks += 1

        tolled_costs = tolled.counterfactual_costs(agent, profile)
        tolled_best = int(np.argmin(tolled_costs))
        if float(tolled_costs[tolled_best]) < float(tolled_costs[profile[agent]]) - 1e-12:
            improved = list(profile)
            improved[agent] = tolled_best
            if tolled.social_latency(improved) > tolled.social_latency(profile) + 1e-10:
                raise AssertionError(
                    "strict better response increased tolled social-cost potential"
                )
            tolled_descent_checks += 1

    tolerance = 1e-10
    passed = max(max_rosenthal_error, max_toll_error, max_reference_error) <= tolerance
    if not passed:
        raise AssertionError("a mathematical invariant exceeded the numerical tolerance")
    return {
        "samples": samples,
        "seed": seed,
        "tolerance": tolerance,
        "passed": passed,
        "strict_descent_checks": untolled_descent_checks + tolled_descent_checks,
        "untolled_strict_descent_checks": untolled_descent_checks,
        "tolled_strict_descent_checks": tolled_descent_checks,
        "max_rosenthal_identity_error": max_rosenthal_error,
        "max_tolled_social_potential_identity_error": max_toll_error,
        "max_optimized_reference_error": max_reference_error,
    }


def _exact_analyses(config: SuiteConfig) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    references: dict[str, Any] = {"pigou": {}, "parallel_links": {}, "grid": {}}

    for benchmark in ("pigou", "parallel_links", "grid"):
        population = config.benchmark_population.get(benchmark, 6)
        for tolled in (False, True):
            game = make_learning_game(benchmark, population, tolled=tolled)
            if benchmark in {"pigou", "parallel_links"}:
                analysis = analyze_symmetric_loads(
                    game, max_load_states=config.exact_profile_threshold
                )
            else:
                analysis = analyze_exact(game, max_profiles=config.exact_profile_threshold)
            row = {"instance": benchmark, "tolled": tolled, **analysis.to_dict()}
            rows.append(row)
            references[benchmark][str(tolled).lower()] = analysis.to_dict()

    braess_cases = (
        ("braess-central", True, False),
        ("braess-removed", False, False),
        ("braess-central-tolled", True, True),
    )
    braess: dict[str, Any] = {}
    for label, central_edge, tolled in braess_cases:
        game = make_braess_game(population=8, central_edge=central_edge, tolled=tolled)
        analysis = analyze_symmetric_loads(
            game, max_load_states=config.exact_profile_threshold
        )
        payload = analysis.to_dict()
        worst = max(analysis.equilibria, key=lambda item: item.social_latency)
        payload["representative_worst_equilibrium"] = worst.to_dict()
        payload["representative_optimum"] = analysis.social_optima[0].to_dict()
        braess[label] = payload
        rows.append({"instance": label, "tolled": tolled, **analysis.to_dict()})
    return rows, references, braess


def _pigou_scaling() -> list[dict[str, Any]]:
    scaling: list[dict[str, Any]] = []
    for population in (5, 10, 20, 50, 100, 200):
        for tolled in (False, True):
            analysis = analyze_symmetric_loads(
                make_pigou_game(population=population, tolled=tolled)
            )
            scaling.append(
                {
                    "population": population,
                    "tolled": tolled,
                    "equilibrium_count_load_states": len(analysis.equilibria),
                    "optimal_social_latency": analysis.optimal_social_latency,
                    "best_equilibrium_social_latency": analysis.best_equilibrium_social_latency,
                    "worst_equilibrium_social_latency": analysis.worst_equilibrium_social_latency,
                    "price_of_anarchy": analysis.price_of_anarchy,
                    "price_of_stability": analysis.price_of_stability,
                    "nonatomic_reference": 4.0 / 3.0,
                }
            )
    return scaling


def _algorithm_config(
    suite: SuiteConfig,
    benchmark: str,
    algorithm: str,
    tolled: bool,
    seed: int,
    initial_profile: Profile,
) -> AlgorithmConfig:
    parameters = dict(suite.algorithm_parameters.get(algorithm, {}))
    parameters.update(
        {
            "horizon": suite.horizon,
            # Toll ablations share the same random stream as well as the same
            # initial profile, making seed-wise differences genuinely paired.
            "seed": stable_child_seed("algorithm", benchmark, algorithm, seed),
            "initial_profile": initial_profile,
        }
    )
    return AlgorithmConfig(**parameters)


def _serialize_run(
    game: NetworkCongestionGame,
    benchmark: str,
    tolled: bool,
    user_seed: int,
    result: RunResult,
) -> dict[str, Any]:
    running_average = list(result.running_average_social_latency)
    final = result.trajectory[-1]
    action_counts = Counter(game.profile_action_names(final.profile))
    return {
        "benchmark": benchmark,
        "algorithm": result.algorithm,
        "tolled": tolled,
        "seed": user_seed,
        "algorithm_seed": result.seed,
        "initial_profile": list(result.initial_profile),
        "rounds_completed": result.rounds_completed,
        "termination_reason": result.termination_reason,
        "final_profile_is_pure_nash": result.reached_pure_nash,
        "information_assumption": result.information_assumption,
        "trajectory": {
            "steps": [point.step for point in result.trajectory],
            "evaluation_rounds": [point.evaluation_rounds for point in result.trajectory],
            "social_latency": [point.social_latency for point in result.trajectory],
            "running_average_social_latency": running_average,
            "exploitability": [point.exploitability for point in result.trajectory],
            "potential": [point.potential for point in result.trajectory],
            "average_external_regret": [
                point.max_average_external_regret for point in result.trajectory
            ],
            "cce_gap": [point.empirical_cce_gap for point in result.trajectory],
            "toll_revenue": [point.toll_revenue for point in result.trajectory],
            "generalized_cost": [point.total_generalized_cost for point in result.trajectory],
        },
        "final": {
            "profile": list(final.profile),
            "action_names": list(game.profile_action_names(final.profile)),
            "action_frequencies": {
                name: count / game.population for name, count in sorted(action_counts.items())
            },
            "edge_loads": game.load_dict(final.profile),
            "social_latency": final.social_latency,
            "generalized_cost": final.total_generalized_cost,
            "toll_revenue": final.toll_revenue,
            "exploitability": final.exploitability,
            "average_external_regret": final.max_average_external_regret,
            "cce_gap": final.empirical_cce_gap,
        },
        "algorithm_state": result.algorithm_state,
    }


def _compact_run(run: dict[str, Any], maximum_points: int) -> dict[str, Any]:
    length = len(run["trajectory"]["steps"])
    indices = downsample_indices(length, maximum_points)
    compact = {key: value for key, value in run.items() if key != "trajectory"}
    compact["trajectory"] = {
        key: [values[index] for index in indices] for key, values in run["trajectory"].items()
    }
    return compact


def _compact_replay(
    game: NetworkCongestionGame,
    benchmark: str,
    tolled: bool,
    user_seed: int,
    result: RunResult,
    horizon: int,
    maximum_points: int,
) -> dict[str, Any]:
    """Serialize one fixed-checkpoint replay from actual recorded trajectory states."""

    steps = downsample_indices(horizon + 1, maximum_points)
    if not result.trajectory or result.trajectory[0].step != 0:
        raise ValueError("a representative replay requires a step-zero trajectory point")
    observed = iter(result.trajectory)
    current = next(observed)
    upcoming = next(observed, None)
    points = []
    observed_at_checkpoint: list[bool] = []
    for step in steps:
        while upcoming is not None and upcoming.step <= step:
            current = upcoming
            upcoming = next(observed, None)
        points.append(current)
        observed_at_checkpoint.append(current.step == step)

    return {
        "benchmark": benchmark,
        "algorithm": result.algorithm,
        "tolled": tolled,
        "seed": user_seed,
        "algorithm_seed": result.seed,
        "rounds_completed": result.rounds_completed,
        "termination_reason": result.termination_reason,
        "final_profile_is_pure_nash": result.reached_pure_nash,
        "information_assumption": result.information_assumption,
        "trajectory": {
            "steps": steps,
            "profiles": [list(point.profile) for point in points],
            "edge_loads": [list(point.edge_loads) for point in points],
            "social_latency": [point.social_latency for point in points],
            "exploitability": [point.exploitability for point in points],
            "average_external_regret": [
                point.max_average_external_regret for point in points
            ],
            "updated_agents": [
                point.updated_agent if observed_here else None
                for point, observed_here in zip(points, observed_at_checkpoint, strict=True)
            ],
            "action_changed": [
                point.action_changed if observed_here else False
                for point, observed_here in zip(points, observed_at_checkpoint, strict=True)
            ],
        },
        "edge_order": [edge.edge_id for edge in game.edges],
    }


def _representative_replays(
    config: SuiteConfig,
    cached: dict[
        tuple[str, str, bool], tuple[NetworkCongestionGame, RunResult]
    ] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, object]]]:
    """Build one actual, paired-seed replay for every public control combination."""

    representative_seed = config.seeds[0]
    cached_results = cached or {}
    replays: list[dict[str, Any]] = []
    networks: dict[str, dict[str, object]] = {}
    for benchmark in REPLAY_BENCHMARKS:
        population = config.benchmark_population.get(
            benchmark, REPLAY_DEFAULT_POPULATIONS[benchmark]
        )
        experiment_benchmark = "braess-central" if benchmark == "braess" else benchmark
        base_game = make_replay_game(benchmark, population, tolled=False)
        initial = paired_initial_profile(base_game, experiment_benchmark, representative_seed)
        for tolled in config.toll_conditions:
            game = make_replay_game(benchmark, population, tolled=tolled)
            network_key = f"{benchmark}:{str(tolled).lower()}"
            networks[network_key] = network_payload(game, benchmark)
            for algorithm in config.algorithms:
                key = (benchmark, algorithm, tolled)
                cached_item = cached_results.get(key)
                if cached_item is None:
                    controls = _algorithm_config(
                        config,
                        experiment_benchmark,
                        algorithm,
                        tolled,
                        representative_seed,
                        initial,
                    )
                    result = RUNNERS[algorithm](game, controls, initial_profile=initial)
                else:
                    game, result = cached_item
                replays.append(
                    _compact_replay(
                        game,
                        benchmark,
                        tolled,
                        representative_seed,
                        result,
                        config.horizon,
                        config.trajectory_points,
                    )
                )
    return replays, networks


def _run_level_summary(run: dict[str, Any]) -> dict[str, Any]:
    """Keep per-run outcomes without duplicating public trajectory arrays."""

    return {
        key: value
        for key, value in run.items()
        if key not in {"trajectory", "algorithm_state"}
    }


def _runtime_scaling(config: SuiteConfig) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    horizon = 36 if config.name == "quick" else 60
    agent_counts = (5, 10, 20) if config.name == "quick" else (5, 10, 20, 40)
    for population in agent_counts:
        game = make_pigou_game(population=population)
        controls = AlgorithmConfig(horizon=horizon, seed=stable_child_seed("scale", population))
        start = time.perf_counter()
        run_hedge(game, controls)
        records.append(
            {
                "axis": "agents",
                "value": population,
                "actions_per_agent": 2,
                "edges": len(game.edges),
                "horizon": horizon,
                "seconds": time.perf_counter() - start,
            }
        )
    action_games = (
        ("pigou", make_pigou_game(population=6)),
        ("parallel", make_parallel_links_game(population=6)),
        ("grid", make_grid_game(population=6, paths_per_agent=4)),
    )
    for label, game in action_games:
        controls = AlgorithmConfig(horizon=horizon, seed=stable_child_seed("paths", label))
        start = time.perf_counter()
        run_hedge(game, controls)
        records.append(
            {
                "axis": "paths",
                "label": label,
                "value": max(game.action_counts),
                "agents": game.population,
                "edges": len(game.edges),
                "horizon": horizon,
                "seconds": time.perf_counter() - start,
            }
        )
    network_sizes = (6, 9) if config.name == "quick" else (6, 9, 12, 15)
    for nodes in network_sizes:
        game = make_random_affine_game(
            stable_child_seed("network", nodes),
            nodes=nodes,
            n_agents=6,
            paths_per_agent=3,
        )
        controls = AlgorithmConfig(horizon=horizon, seed=stable_child_seed("network-run", nodes))
        start = time.perf_counter()
        run_hedge(game, controls)
        records.append(
            {
                "axis": "network_edges",
                "value": len(game.edges),
                "nodes": nodes,
                "agents": game.population,
                "actions_per_agent": max(game.action_counts),
                "horizon": horizon,
                "seconds": time.perf_counter() - start,
            }
        )
    return records


def _braess_best_response_selection(config: SuiteConfig) -> list[dict[str, Any]]:
    """Run the missing structural Braess cases from multiple initial profiles."""

    selections: list[dict[str, Any]] = []
    cases = (
        ("braess-central", True, False),
        ("braess-central", True, True),
        ("braess-removed", False, False),
    )
    for label, central_edge, tolled in cases:
        game = make_braess_game(population=8, central_edge=central_edge, tolled=tolled)
        for user_seed in config.seeds:
            initial = paired_initial_profile(game, label, user_seed)
            controls = _algorithm_config(
                config,
                label,
                "best_response",
                tolled,
                user_seed,
                initial,
            )
            result = run_best_response(game, controls, initial_profile=initial)
            selections.append(
                _run_level_summary(_serialize_run(game, label, tolled, user_seed, result))
            )
    return selections


def run_suite(config_path: str | Path, *, project_root: str | Path | None = None) -> dict[str, Any]:
    """Run a validated suite, serialize compact results, and return its payload."""

    root = Path(project_root).resolve() if project_root is not None else _project_root()
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root / config_file
    config = load_suite_config(config_file)
    suite_start = time.perf_counter()
    LOGGER.info("suite_start name=%s seeds=%d horizon=%d", config.name, len(config.seeds), config.horizon)

    invariants = validate_mathematical_invariants(config.invariant_samples)
    exact_rows, exact_references, braess = _exact_analyses(config)
    pigou_scaling = _pigou_scaling()

    full_runs: list[dict[str, Any]] = []
    representative_results: dict[
        tuple[str, str, bool], tuple[NetworkCongestionGame, RunResult]
    ] = {}
    selected_written: set[tuple[str, str, bool]] = set()
    selected_names: set[str] = set()
    for benchmark in config.benchmarks:
        population = config.benchmark_population[benchmark]
        for user_seed in config.seeds:
            base_game = make_learning_game(benchmark, population, tolled=False)
            initial = paired_initial_profile(base_game, benchmark, user_seed)
            for tolled in config.toll_conditions:
                game = make_learning_game(benchmark, population, tolled=tolled)
                for algorithm in config.algorithms:
                    controls = _algorithm_config(
                        config, benchmark, algorithm, tolled, user_seed, initial
                    )
                    start = time.perf_counter()
                    result = RUNNERS[algorithm](game, controls, initial_profile=initial)
                    if user_seed == config.seeds[0]:
                        representative_results[(benchmark, algorithm, tolled)] = (game, result)
                    elapsed = time.perf_counter() - start
                    serialized = _serialize_run(game, benchmark, tolled, user_seed, result)
                    serialized["runtime_seconds"] = elapsed
                    full_runs.append(serialized)
                    condition_key = (benchmark, algorithm, tolled)
                    if condition_key not in selected_written:
                        selected_written.add(condition_key)
                        name = f"{config.name}-{benchmark}-{algorithm}-{'tolled' if tolled else 'untolled'}-{user_seed}.json"
                        selected_names.add(name)
                        write_json(
                            root / "results" / "selected-runs" / name,
                            _compact_run(serialized, config.trajectory_points),
                        )
                    LOGGER.info(
                        "run_complete benchmark=%s algorithm=%s tolled=%s seed=%d seconds=%.4f",
                        benchmark,
                        algorithm,
                        tolled,
                        user_seed,
                        elapsed,
                    )

    selected_directory = root / "results" / "selected-runs"
    for stale in selected_directory.glob(f"{config.name}-*.json"):
        if stale.name not in selected_names:
            stale.unlink()

    aggregates = group_and_aggregate(full_runs, config.horizon, config.trajectory_points)
    game_networks = {
        f"{benchmark}:{str(tolled).lower()}": network_payload(
            make_learning_game(
                benchmark,
                config.benchmark_population[benchmark],
                tolled=tolled,
            ),
            benchmark,
        )
        for benchmark in config.benchmarks
        for tolled in config.toll_conditions
    }
    for condition in aggregates:
        condition["network"] = game_networks[
            f"{condition['benchmark']}:{str(condition['tolled']).lower()}"
        ]

    best_response_selection = [
        _run_level_summary(run) for run in full_runs if run["algorithm"] == "best_response"
    ]
    best_response_selection.extend(_braess_best_response_selection(config))
    replays, replay_networks = _representative_replays(config, representative_results)
    runtime_scaling = _runtime_scaling(config)
    metadata = environment_metadata(asdict(config), root)
    metadata.update(
        {
            "suite_runtime_seconds": time.perf_counter() - suite_start,
            "seed_count": len(config.seeds),
            "run_count": len(full_runs),
            "primary_learning_run_count": len(full_runs),
            "best_response_selection_run_count": len(best_response_selection),
            "representative_replay_count": len(replays),
            "runtime_profile_count": len(runtime_scaling),
        }
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "suite": config.name,
        "config": asdict(config),
        "metadata": metadata,
        "hypotheses": [
            "Asynchronous strict better response reaches a pure equilibrium but need not select the socially best one.",
            "Hedge reduces average external regret and empirical CCE gap even without last-profile stabilization.",
            "Experienced-feedback independent Q-learning is less stable in the nonstationary multi-agent environment.",
            "Marginal-externality tolls generally reduce true social latency by aligning unilateral incentives.",
            "Initialization and information feedback affect equilibrium selection.",
        ],
        "invariants": invariants,
        "exact": {"rows": exact_rows, "references": exact_references},
        "pigou_scaling": pigou_scaling,
        "braess": braess,
        "best_response_selection": best_response_selection,
        "replays": replays,
        "replay_networks": replay_networks,
        "conditions": aggregates,
        "runs": [_run_level_summary(run) for run in full_runs],
        "runtime_scaling": runtime_scaling,
    }
    output = config.output if config.output.is_absolute() else root / config.output
    write_json(output, payload)
    write_json(
        root / "results" / "metadata" / f"{config.name}.json",
        {"metadata": metadata, "config": asdict(config), "config_hash": stable_hash(asdict(config))},
    )
    LOGGER.info(
        "suite_complete name=%s runs=%d seconds=%.3f output=%s",
        config.name,
        len(full_runs),
        metadata["suite_runtime_seconds"],
        output,
    )
    return payload
