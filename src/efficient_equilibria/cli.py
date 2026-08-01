"""Command-line interface for analysis, experiments, figures, and site data."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from efficient_equilibria.benchmarks import (
    make_braess_game,
    make_grid_game,
    make_parallel_links_game,
    make_pigou_game,
    make_random_affine_game,
)
from efficient_equilibria.exact import analyze_exact, analyze_symmetric_loads
from efficient_equilibria.experiments.runner import run_suite
from efficient_equilibria.visualization.site_data import build_site_data
from efficient_equilibria.visualization.static import build_all_figures


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="efficient-equilibria",
        description="Learning and exact welfare analysis in atomic congestion games.",
    )
    parser.add_argument("--verbose", action="store_true", help="show per-run progress")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="run a validated experiment suite")
    run.add_argument("--config", required=True, type=Path)

    figures = subparsers.add_parser("figures", help="generate static SVG and PNG figures")
    figures.add_argument("--results", required=True, type=Path)
    figures.add_argument("--output", type=Path, default=Path("results/figures"))

    site = subparsers.add_parser("site", help="generate static-site data and documentation")
    site.add_argument("--results", required=True, type=Path)
    site.add_argument("--site", type=Path, default=Path("site"))

    analyze = subparsers.add_parser("analyze", help="print an exact benchmark analysis")
    analyze.add_argument(
        "benchmark", choices=("pigou", "braess", "parallel_links", "grid", "random")
    )
    analyze.add_argument("--population", type=int, default=6)
    analyze.add_argument("--tolled", action="store_true")
    analyze.add_argument("--central-edge", action=argparse.BooleanOptionalAction, default=True)
    analyze.add_argument("--seed", type=int, default=1701)
    analyze.add_argument("--max-profiles", type=int, default=200_000)
    return parser


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def _analyze(args: argparse.Namespace) -> dict[str, object]:
    if args.benchmark == "pigou":
        game = make_pigou_game(population=args.population, tolled=args.tolled)
        return analyze_symmetric_loads(game).to_dict()
    if args.benchmark == "braess":
        game = make_braess_game(
            population=args.population,
            central_edge=args.central_edge,
            tolled=args.tolled,
        )
        return analyze_symmetric_loads(game).to_dict()
    if args.benchmark == "parallel_links":
        game = make_parallel_links_game(population=args.population, tolled=args.tolled)
        return analyze_symmetric_loads(game).to_dict()
    if args.benchmark == "grid":
        game = make_grid_game(population=args.population, tolled=args.tolled)
    else:
        game = make_random_affine_game(
            args.seed,
            n_agents=args.population,
            tolled=args.tolled,
        )
    return analyze_exact(game, max_profiles=args.max_profiles).to_dict()


def main(argv: Sequence[str] | None = None) -> None:
    """Parse arguments and execute one project command."""

    parser = _parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    if args.command == "run":
        payload = run_suite(args.config)
        print(
            json.dumps(
                {
                    "suite": payload["suite"],
                    "runs": payload["metadata"]["run_count"],
                    "seconds": payload["metadata"]["suite_runtime_seconds"],
                },
                sort_keys=True,
            )
        )
    elif args.command == "figures":
        paths = build_all_figures(args.results, args.output)
        print(json.dumps({"figures": [str(path) for path in paths]}, sort_keys=True))
    elif args.command == "site":
        outputs = build_site_data(args.results, args.site)
        print(json.dumps({"generated": [str(path) for path in outputs]}, sort_keys=True))
    elif args.command == "analyze":
        print(json.dumps(_analyze(args), indent=2, sort_keys=True))
    else:  # pragma: no cover - argparse enforces a command
        parser.error("unknown command")
