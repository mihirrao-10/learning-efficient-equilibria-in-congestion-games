"""Publication-quality static figures generated solely from experiment JSON."""

from __future__ import annotations

import json
import shutil
import textwrap
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import MaxNLocator, PercentFormatter

from efficient_equilibria.visualization.networks import (
    BLUE,
    GREEN,
    GRID,
    INK,
    MUTED,
    ORANGE,
    PURPLE,
    VERMILION,
    braess_network_spec,
    draw_network,
    representative_equilibrium,
)

JsonObject = dict[str, Any]
FigureFactory = Callable[[Mapping[str, Any]], tuple[Figure, str, str]]

FIGURE_NAMES = (
    "pigou-poa",
    "potential-descent",
    "social-latency-trajectories",
    "running-average-latency",
    "exploitability",
    "external-regret",
    "empirical-cce-gap",
    "braess-with-edge",
    "braess-without-edge",
    "untolled-vs-tolled-loads",
    "tolling-efficiency",
    "equilibrium-table",
    "runtime-scaling",
    "learning-comparison",
    "hero-network",
    "og",
)

ALGORITHM_ORDER = ("best_response", "fictitious_play", "hedge", "independent_q")
ALGORITHM_LABELS = {
    "best_response": "Asynchronous best response",
    "fictitious_play": "Fictitious play",
    "hedge": "Hedge",
    "independent_q": "Independent Q-learning",
}
ALGORITHM_COLORS = {
    "best_response": BLUE,
    "fictitious_play": ORANGE,
    "hedge": GREEN,
    "independent_q": PURPLE,
}
ALGORITHM_STYLES = {
    "best_response": "-",
    "fictitious_play": "--",
    "hedge": "-.",
    "independent_q": ":",
}

PUBLICATION_STYLE: dict[str, object] = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "grid.alpha": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "svg.hashsalt": "efficient-equilibria-v1",
}


class FigureDataError(ValueError):
    """Raised when a required public-result field is absent or malformed."""


def build_all_figures(
    results_path: str | Path,
    output_dir: str | Path,
) -> list[Path]:
    """Generate every required figure as SVG and PNG and publish the social preview.

    The function never runs a simulation or fills missing observations.  Every
    quantitative mark is read from ``results_path`` or derived transparently
    from values in that payload.
    """

    source = Path(results_path)
    destination = Path(output_dir)
    payload = _load_payload(source)
    destination.mkdir(parents=True, exist_ok=True)

    factories: dict[str, FigureFactory] = {
        "pigou-poa": _pigou_poa,
        "potential-descent": _potential_descent,
        "social-latency-trajectories": lambda data: _trajectory_figure(
            data,
            benchmark="grid",
            tolled=False,
            metric="social_latency",
            title="Instantaneous social latency by learning rule",
            ylabel="True social latency",
            caption=(
                "Grid benchmark, untolled. Lines are seed means; shaded regions are the "
                "reported 95% confidence intervals. Tolls are never counted as latency."
            ),
        ),
        "running-average-latency": lambda data: _trajectory_figure(
            data,
            benchmark="grid",
            tolled=True,
            metric="running_average_social_latency",
            title="Time-averaged social latency under marginal tolls",
            ylabel="Running-average true latency",
            caption=(
                "Grid benchmark with marginal-externality tolls. Curves average true social "
                "latency over observed play, excluding toll transfers."
            ),
        ),
        "exploitability": lambda data: _trajectory_figure(
            data,
            benchmark="parallel_links",
            tolled=False,
            metric="exploitability",
            title="Current-profile pure-strategy exploitability",
            ylabel="Maximum unilateral cost improvement",
            caption=(
                "Parallel-link benchmark, untolled. Zero marks a pure Nash profile; low "
                "time-averaged regret does not imply that the last profile has zero exploitability."
            ),
        ),
        "external-regret": lambda data: _trajectory_figure(
            data,
            benchmark="pigou",
            tolled=False,
            metric="average_external_regret",
            title="Average external regret by learning rule",
            ylabel="External regret per round",
            caption=(
                "Pigou benchmark, untolled. Counterfactual fixed-action costs are used for "
                "evaluation; only Hedge uses them as learner feedback."
            ),
        ),
        "empirical-cce-gap": lambda data: _trajectory_figure(
            data,
            benchmark="pigou",
            tolled=False,
            metric="cce_gap",
            title="Empirical coarse-correlated-equilibrium gap",
            ylabel="Cost-based empirical CCE gap",
            caption=(
                "Pigou benchmark, untolled. The gap equals maximum average external regret "
                "for the empirical distribution; it is not a claim of Nash convergence."
            ),
        ),
        "braess-with-edge": lambda data: _braess_figure(
            data, key="braess-central", include_central=True, tolled=False
        ),
        "braess-without-edge": lambda data: _braess_figure(
            data, key="braess-removed", include_central=False, tolled=False
        ),
        "untolled-vs-tolled-loads": _braess_toll_ablation,
        "tolling-efficiency": _tolling_efficiency,
        "equilibrium-table": _equilibrium_table,
        "runtime-scaling": _runtime_scaling,
        "learning-comparison": _learning_comparison,
        "hero-network": lambda data: _hero(data, og=False),
        "og": _og_preview,
    }

    generated: list[Path] = []
    with plt.rc_context(PUBLICATION_STYLE):  # type: ignore[arg-type]
        for name in FIGURE_NAMES:
            figure, title, caption = factories[name](payload)
            try:
                generated.extend(_save_pair(figure, destination, name, title, caption))
            finally:
                plt.close(figure)

    site_assets = _site_assets_for(source)
    site_assets.mkdir(parents=True, exist_ok=True)
    # The public page draws its visualizations from generated JSON.  Keep the
    # social-preview image in the deployable site, while leaving the complete
    # publication figure set under results/figures.
    png_source = destination / "og.png"
    png_target = site_assets / png_source.name
    _publish_copy(png_source, png_target, generated)
    return list(dict.fromkeys(generated))


def _load_payload(path: Path) -> JsonObject:
    if not path.is_file():
        raise FileNotFoundError(f"result payload does not exist: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise FigureDataError(f"invalid result JSON: {error}") from error
    if not isinstance(value, dict):
        raise FigureDataError("result payload must be a JSON object")
    required = {"braess", "conditions", "exact", "pigou_scaling", "runs", "runtime_scaling"}
    missing = sorted(required.difference(value))
    if missing:
        raise FigureDataError(f"result payload is missing required fields: {', '.join(missing)}")
    return value


def _save_pair(
    figure: Figure,
    output_dir: Path,
    name: str,
    title: str,
    caption: str,
) -> list[Path]:
    _finish_figure(figure, title, caption)
    svg = output_dir / f"{name}.svg"
    png = output_dir / f"{name}.png"
    bounding_box = figure.bbox_inches if name == "og" else "tight"
    figure.savefig(
        svg,
        format="svg",
        bbox_inches=bounding_box,
        metadata={
            "Title": title,
            "Description": caption,
            "Creator": "efficient-equilibria",
            "Date": None,
        },
    )
    if name == "og":
        svg_text = svg.read_text(encoding="utf-8")
        svg.write_text(
            "\n".join(line.rstrip() for line in svg_text.splitlines()) + "\n",
            encoding="utf-8",
        )
    figure.savefig(
        png,
        format="png",
        dpi=190,
        bbox_inches=bounding_box,
        metadata={"Title": title, "Description": caption, "Software": "efficient-equilibria"},
    )
    return [svg, png]


def _finish_figure(figure: Figure, title: str, caption: str) -> None:
    if figure.get_label() == "og":
        figure.suptitle(
            title,
            x=0.06,
            y=0.935,
            ha="left",
            fontsize=27,
            fontweight="bold",
            color="#000000",
        )
        figure.text(
            0.06,
            0.045,
            textwrap.fill(caption, width=105),
            ha="left",
            va="bottom",
            fontsize=10,
            color="#666666",
        )
        figure.subplots_adjust(left=0.055, right=0.965, bottom=0.13, top=0.82)
        return
    figure.suptitle(title, x=0.055, y=0.985, ha="left", fontsize=17, fontweight="bold", color=INK)
    figure.text(
        0.055,
        0.018,
        textwrap.fill(caption, width=130),
        ha="left",
        va="bottom",
        fontsize=8.5,
        color=MUTED,
    )
    if any(len(ax.tables) > 0 for ax in figure.axes) or figure.get_label() in {"hero", "og"}:
        figure.subplots_adjust(left=0.055, right=0.985, bottom=0.10, top=0.90)
    else:
        figure.tight_layout(rect=(0.035, 0.075, 0.985, 0.925))


def _pigou_poa(payload: Mapping[str, Any]) -> tuple[Figure, str, str]:
    rows = _object_sequence(payload, "pigou_scaling")
    figure, ax = plt.subplots(figsize=(9.6, 5.5))
    for tolled, color, marker, label in (
        (False, BLUE, "o", "Untolled atomic PoA"),
        (True, ORANGE, "s", "Marginal-toll PoA"),
    ):
        selected = sorted(
            (row for row in rows if bool(row.get("tolled")) is tolled),
            key=lambda row: int(row["population"]),
        )
        populations = [int(row["population"]) for row in selected]
        poa = [float(row["price_of_anarchy"]) for row in selected]
        ax.plot(populations, poa, color=color, marker=marker, linewidth=2.3, markersize=6, label=label)
    reference = float(rows[0]["nonatomic_reference"])
    ax.axhline(reference, color=VERMILION, linewidth=1.6, linestyle="--", label="Nonatomic reference 4/3")
    ax.set_xscale("log")
    ax.set_xticks(sorted({int(row["population"]) for row in rows}))
    ax.set_xticklabels([str(value) for value in sorted({int(row["population"]) for row in rows})])
    ax.set_xlabel("Atomic population N (log scale)")
    ax.set_ylabel("Worst-equilibrium latency / optimum latency")
    ax.set_ylim(bottom=min(0.98, min(float(row["price_of_anarchy"]) for row in rows) - 0.02))
    ax.legend(loc="best")
    ax.annotate(
        "finite-N untolled ratio",
        xy=(int(rows[-2]["population"]), float(rows[-2]["price_of_anarchy"])),
        xytext=(-125, -35),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": MUTED},
        color=MUTED,
    )
    return (
        figure,
        "Pigou inefficiency approaches the 4/3 continuum reference",
        "Exact symmetry-reduced finite atomic analysis. The dashed line is the classic nonatomic reference, not an additional simulated observation.",
    )


def _potential_descent(payload: Mapping[str, Any]) -> tuple[Figure, str, str]:
    conditions = [
        condition
        for condition in _object_sequence(payload, "conditions")
        if condition.get("algorithm") == "best_response" and not bool(condition.get("tolled"))
    ]
    if not conditions:
        raise FigureDataError("no untolled best-response aggregate condition is available")

    def descent(condition: Mapping[str, Any]) -> float:
        potential = _numeric_sequence(
            _object(_object(condition, "trajectory"), "potential"), "mean"
        )
        return potential[0] - potential[-1]

    condition = max(conditions, key=descent)
    steps = _numeric_sequence(condition, "steps")
    summary = _object(_object(condition, "trajectory"), "potential")
    potential = _numeric_sequence(summary, "mean")
    lower = _numeric_sequence(summary, "lower_95_ci")
    upper = _numeric_sequence(summary, "upper_95_ci")
    if not (len(steps) == len(potential) == len(lower) == len(upper)):
        raise FigureDataError("best-response aggregate potential arrays differ in length")
    differences = np.diff(potential)
    if np.any(differences > 1e-9):
        raise FigureDataError("reported mean strict best-response potential increases")
    moves = np.flatnonzero(differences < -1e-10) + 1
    figure, ax = plt.subplots(figsize=(9.6, 5.5))
    ax.step(
        steps,
        potential,
        where="post",
        color=BLUE,
        linewidth=2.4,
        label="Mean Rosenthal potential Φ",
    )
    ax.fill_between(steps, lower, upper, step="post", color=BLUE, alpha=0.14, linewidth=0)
    ax.scatter(
        np.asarray(steps)[moves],
        np.asarray(potential)[moves],
        marker="v",
        color=VERMILION,
        s=54,
        label="observed mean decrease",
        zorder=3,
    )
    ax.set_xlabel("Recorded unilateral update")
    ax.set_ylabel("Rosenthal potential Φ(a)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="best")
    ax.text(
        0.99,
        0.03,
        f"{condition['benchmark']} · {len(_sequence(condition, 'seeds'))} paired seeds\n"
        f"Φ: {potential[0]:.3g} → {potential[-1]:.3g}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color=MUTED,
        fontsize=9,
    )
    return (
        figure,
        "Strict asynchronous better responses descend the exact potential",
        "Untolled best-response condition with the largest mean drop. The line is the seed mean and the band is the reported 95% confidence interval; flat segments are non-moving updates.",
    )


def _trajectory_figure(
    payload: Mapping[str, Any],
    *,
    benchmark: str,
    tolled: bool,
    metric: str,
    title: str,
    ylabel: str,
    caption: str,
) -> tuple[Figure, str, str]:
    figure, ax = plt.subplots(figsize=(9.8, 5.7))
    conditions = [
        _condition(payload, benchmark, algorithm, tolled) for algorithm in ALGORITHM_ORDER
    ]
    for condition in conditions:
        algorithm = str(condition["algorithm"])
        steps = _numeric_sequence(condition, "steps")
        summary = _object(_object(condition, "trajectory"), metric)
        mean = _numeric_sequence(summary, "mean")
        lower = _numeric_sequence(summary, "lower_95_ci")
        upper = _numeric_sequence(summary, "upper_95_ci")
        if not (len(steps) == len(mean) == len(lower) == len(upper)):
            raise FigureDataError(f"aggregate arrays differ in length for {benchmark}/{algorithm}/{metric}")
        color = ALGORITHM_COLORS[algorithm]
        ax.plot(
            steps,
            mean,
            color=color,
            linestyle=ALGORITHM_STYLES[algorithm],
            linewidth=2.1,
            label=ALGORITHM_LABELS[algorithm],
        )
        ax.fill_between(steps, lower, upper, color=color, alpha=0.13, linewidth=0)
    optimum = _exact_optimum(payload, benchmark, tolled)
    if metric in {"social_latency", "running_average_social_latency"}:
        ax.axhline(optimum, color=VERMILION, linestyle=(0, (3, 3)), linewidth=1.4, label="Exact social optimum")
    elif metric in {"exploitability", "average_external_regret", "cce_gap"}:
        ax.axhline(0.0, color=MUTED, linewidth=1.0, linestyle=(0, (3, 3)))
    ax.set_xlabel("Round / recorded update")
    ax.set_ylabel(ylabel)
    ax.legend(loc="best", ncol=2, fontsize=8.5)
    return figure, title, caption


def _braess_figure(
    payload: Mapping[str, Any],
    *,
    key: str,
    include_central: bool,
    tolled: bool,
) -> tuple[Figure, str, str]:
    analysis = _object(_object(payload, "braess"), key)
    profile = representative_equilibrium(analysis)
    nodes, edges, loads, tolls = braess_network_spec(
        analysis, include_central=include_central, tolled=tolled
    )
    figure, ax = plt.subplots(figsize=(9.8, 6.1))
    state = "central edge present" if include_central else "central edge removed"
    draw_network(
        ax,
        nodes,
        edges,
        loads,
        tolls=tolls,
        title=(
            f"Representative worst pure equilibrium · SC={float(profile['social_latency']):.3g} · "
            f"optimum={float(analysis['optimal_social_latency']):.3g}"
        ),
    )
    return (
        figure,
        f"Braess network — {state}",
        "Edge width is the exact equilibrium load. Labels separate latency functions from loads; source and destination also differ by shape.",
    )


def _braess_toll_ablation(payload: Mapping[str, Any]) -> tuple[Figure, str, str]:
    braess = _object(payload, "braess")
    cases = (
        ("braess-central", False, "Untolled worst equilibrium"),
        ("braess-central-tolled", True, "Marginal-toll equilibrium"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 5.8))
    for ax, (key, tolled, label) in zip(axes, cases, strict=True):
        analysis = _object(braess, key)
        profile = representative_equilibrium(analysis)
        nodes, edges, loads, tolls = braess_network_spec(
            analysis, include_central=True, tolled=tolled
        )
        draw_network(
            ax,
            nodes,
            edges,
            loads,
            tolls=tolls,
            title=(
                f"{label}\nSC={float(profile['social_latency']):.3g} · "
                f"toll revenue={float(profile['total_toll_revenue']):.3g}"
            ),
        )
    return (
        figure,
        "Marginal-externality tolls rebalance Braess equilibrium loads",
        "Both panels report true social latency. The separate τ annotations are transfers, not latency; edge width is equilibrium load.",
    )


def _tolling_efficiency(payload: Mapping[str, Any]) -> tuple[Figure, str, str]:
    benchmarks = ("pigou", "parallel_links", "grid")
    values: dict[str, list[float]] = {algorithm: [] for algorithm in ALGORITHM_ORDER}
    margins: dict[str, list[float]] = {algorithm: [] for algorithm in ALGORITHM_ORDER}
    for algorithm in ALGORITHM_ORDER:
        for benchmark in benchmarks:
            untolled = _condition(payload, benchmark, algorithm, False)
            tolled = _condition(payload, benchmark, algorithm, True)
            reductions = _paired_terminal_reductions(untolled, tolled)
            values[algorithm].append(float(np.mean(reductions)))
            margins[algorithm].append(
                0.0
                if len(reductions) == 1
                else float(1.96 * np.std(reductions, ddof=1) / np.sqrt(len(reductions)))
            )
    figure, ax = plt.subplots(figsize=(10.4, 6.1))
    x = np.arange(len(benchmarks), dtype=np.float64)
    width = 0.18
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(ALGORITHM_ORDER))
    hatches = ("", "//", "xx", "..")
    for offset, algorithm, hatch in zip(offsets, ALGORITHM_ORDER, hatches, strict=True):
        bars = ax.bar(
            x + offset,
            values[algorithm],
            width,
            color=ALGORITHM_COLORS[algorithm],
            yerr=margins[algorithm],
            capsize=3,
            error_kw={"elinewidth": 1.0, "ecolor": INK},
            alpha=0.82,
            edgecolor=INK,
            linewidth=0.45,
            hatch=hatch,
            label=ALGORITHM_LABELS[algorithm],
        )
        ax.bar_label(bars, fmt="%.1f%%", fontsize=7, padding=2)
    ax.axhline(0.0, color=INK, linewidth=1.0)
    ax.set_xticks(x, ["Pigou", "Parallel links", "Grid"])
    ax.set_ylabel("Reduction in terminal mean true latency")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.legend(loc="best", ncol=2, fontsize=8.5)
    return (
        figure,
        "Tolling ablation across algorithms and benchmarks",
        "Positive bars mean lower terminal true social latency with marginal-externality tolls. Bars are paired-seed mean reductions; whiskers are normal-approximation 95% confidence intervals.",
    )


def _equilibrium_table(payload: Mapping[str, Any]) -> tuple[Figure, str, str]:
    rows = _object_sequence(_object(payload, "exact"), "rows")
    figure, ax = plt.subplots(figsize=(13.3, 6.0))
    ax.axis("off")
    columns = ("Instance", "Tolls", "Optimum", "Best PNE", "Worst PNE", "PoS", "PoA", "# PNE")
    table_rows: list[list[str]] = []
    for row in rows:
        table_rows.append(
            [
                str(row["instance"]).replace("_", " "),
                "yes" if bool(row["tolled"]) else "no",
                _format_number(row["optimal_social_latency"]),
                _format_number(row["best_equilibrium_social_latency"]),
                _format_number(row["worst_equilibrium_social_latency"]),
                _format_number(row["price_of_stability"]),
                _format_number(row["price_of_anarchy"]),
                str(int(row["equilibrium_count"])),
            ]
        )
    if any(len(row) != len(columns) for row in table_rows):
        raise FigureDataError("equilibrium table rows and columns differ in length")
    table = ax.table(
        cellText=table_rows,
        colLabels=columns,
        cellLoc="right",
        colLoc="right",
        loc="center",
        colWidths=[0.22, 0.08, 0.11, 0.11, 0.11, 0.09, 0.09, 0.09],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.6)
    table.scale(1.0, 1.55)
    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.7)
        if row_index == 0:
            cell.set_facecolor(INK)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        elif table_rows[row_index - 1][1] == "yes":
            cell.set_facecolor("#e8f5f0")
        else:
            cell.set_facecolor("#f7f9fb" if row_index % 2 else "white")
        if column_index == 0:
            cell.get_text().set_horizontalalignment("left")
    return (
        figure,
        "Exact finite-game welfare reference",
        "PNE means pure Nash equilibrium in perceived private cost. Optimum and all welfare ratios use true social latency; toll transfers are excluded.",
    )


def _runtime_scaling(payload: Mapping[str, Any]) -> tuple[Figure, str, str]:
    rows = _object_sequence(payload, "runtime_scaling")
    axes_order = ("agents", "paths", "network_edges")
    labels = {
        "agents": "Agents",
        "paths": "Paths per agent",
        "network_edges": "Directed network edges",
    }
    figure, axes = plt.subplots(1, 3, figsize=(13.0, 4.7))
    for ax, axis_name in zip(axes, axes_order, strict=True):
        selected = sorted(
            (row for row in rows if row.get("axis") == axis_name),
            key=lambda row: float(row["value"]),
        )
        if not selected:
            raise FigureDataError(f"runtime scaling is missing axis {axis_name!r}")
        x = [float(row["value"]) for row in selected]
        y = [float(row["seconds"]) for row in selected]
        ax.plot(x, y, marker="o", color=BLUE, linewidth=2.0)
        for row, x_value, y_value in zip(selected, x, y, strict=True):
            label = str(row.get("label", ""))
            if label:
                ax.annotate(label, (x_value, y_value), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5, color=MUTED)
        ax.set_xlabel(labels[axis_name])
        ax.set_ylabel("Wall time (seconds)" if axis_name == axes_order[0] else "")
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return (
        figure,
        "Modest runtime scaling profile",
        "Measured wall-clock times from the generated suite. Panels vary one coarse workload dimension and are diagnostic rather than asymptotic complexity claims.",
    )


def _learning_comparison(payload: Mapping[str, Any]) -> tuple[Figure, str, str]:
    benchmarks = ("pigou", "parallel_links", "grid")
    figure, axes = plt.subplots(1, 3, figsize=(13.3, 5.0), sharey=True)
    x = np.arange(len(ALGORITHM_ORDER), dtype=np.float64)
    for ax, benchmark in zip(axes, benchmarks, strict=True):
        for tolled, color, marker, label in (
            (False, BLUE, "o", "Untolled"),
            (True, ORANGE, "s", "Marginal tolls"),
        ):
            optimum = _exact_optimum(payload, benchmark, tolled)
            ratios = [
                float(_object(_condition(payload, benchmark, algorithm, tolled), "terminal")["social_latency_mean"])
                / optimum
                for algorithm in ALGORITHM_ORDER
            ]
            ax.plot(x, ratios, color=color, marker=marker, linewidth=1.8, label=label)
        ax.axhline(1.0, color=MUTED, linestyle=(0, (3, 3)), linewidth=1.0)
        ax.set_title(benchmark.replace("_", " ").title())
        ax.set_xticks(x, ["BR", "FP", "Hedge", "IQL"], rotation=25, ha="right")
        ax.set_xlabel("Learning rule")
    axes[0].set_ylabel("Terminal mean latency / exact optimum")
    axes[-1].legend(loc="best", fontsize=8.5)
    return (
        figure,
        "Learning rules select different welfare outcomes",
        "Terminal seed means are normalized by each condition's exact social optimum. BR = asynchronous best response; FP = fictitious play; IQL = stateless independent Q-learning.",
    )


def _hero(payload: Mapping[str, Any], *, og: bool) -> tuple[Figure, str, str]:
    analysis = _object(_object(payload, "braess"), "braess-central")
    nodes, edges, loads, tolls = braess_network_spec(analysis, include_central=True, tolled=False)
    # The OG canvas uses the platform-standard 1.91:1 social-preview ratio.
    figure = plt.figure(figsize=(12.0, 6.28 if og else 6.7))
    figure.set_label("og" if og else "hero")
    grid = figure.add_gridspec(1, 2, width_ratios=(1.05, 0.95), wspace=0.17)
    network_ax = figure.add_subplot(grid[0, 0])
    curve_ax = figure.add_subplot(grid[0, 1])
    profile = representative_equilibrium(analysis)
    draw_network(
        network_ax,
        nodes,
        edges,
        loads,
        tolls=tolls,
        title=f"Braess equilibrium · SC={float(profile['social_latency']):.3g}",
    )

    rows = _object_sequence(payload, "pigou_scaling")
    for tolled, color, marker, label in (
        (False, BLUE, "o", "Untolled"),
        (True, ORANGE, "s", "Marginal tolls"),
    ):
        selected = sorted(
            (row for row in rows if bool(row["tolled"]) is tolled),
            key=lambda row: int(row["population"]),
        )
        curve_ax.plot(
            [int(row["population"]) for row in selected],
            [float(row["price_of_anarchy"]) for row in selected],
            color=color,
            marker=marker,
            linewidth=2.2,
            label=label,
        )
    curve_ax.axhline(4 / 3, color=VERMILION, linestyle="--", linewidth=1.3, label="4/3 reference")
    curve_ax.set_xscale("log")
    curve_ax.set_xlabel("Pigou population N")
    curve_ax.set_ylabel("Exact price of anarchy")
    curve_ax.set_title("Finite populations and designed incentives", loc="left")
    curve_ax.legend(loc="best", fontsize=8.5)
    return (
        figure,
        "Learning Efficient Equilibria in Congestion Games",
        "Exact network loads and finite-population welfare results generated by the project—no stock or synthetic imagery.",
    )


def _og_preview(payload: Mapping[str, Any]) -> tuple[Figure, str, str]:
    """Draw the restrained black, white, and red social preview used by the site."""

    braess = _object(payload, "braess")
    central = _object(braess, "braess-central")
    tolled = _object(braess, "braess-central-tolled")
    nodes, edges, loads, _ = braess_network_spec(central, include_central=True, tolled=False)
    profile = representative_equilibrium(central)
    population = max(1, len(_sequence(profile, "profile")))
    before = _ratio_text(central["price_of_anarchy"])
    after = _ratio_text(tolled["price_of_anarchy"])

    figure, ax = plt.subplots(figsize=(12.0, 6.28))
    figure.set_label("og")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.025,
        0.73,
        "How decentralized route choices\nsettle—and what tolls change.",
        ha="left",
        va="top",
        color="#000000",
        fontsize=20,
        fontweight="normal",
        linespacing=1.35,
    )
    ax.plot([0.025, 0.12], [0.49, 0.49], color="#c40000", linewidth=3.2, solid_capstyle="butt")
    ax.text(
        0.025,
        0.42,
        f"Exact Braess example: {before} → {after} with intervention",
        ha="left",
        va="top",
        color="#000000",
        fontsize=13,
        fontweight="bold",
    )
    ax.text(
        0.025,
        0.29,
        "Python · algorithmic game theory\nMulti-agent learning · exact welfare analysis",
        ha="left",
        va="top",
        color="#666666",
        fontsize=11,
        linespacing=1.55,
    )

    positions = {
        str(node["id"]): (0.59 + 0.36 * float(node["x"]), 0.18 + 0.68 * float(node["y"]))
        for node in nodes
    }
    for edge in edges:
        edge_id = str(edge["id"])
        start = positions[str(edge["source"])]
        end = positions[str(edge["target"])]
        arrow = FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.3,
            color="#555555",
            shrinkA=13,
            shrinkB=13,
            zorder=1,
        )
        ax.add_patch(arrow)
        load = float(loads.get(edge_id, 0.0))
        if load > 0:
            start_array = np.asarray(start)
            end_array = np.asarray(end)
            inset_start = start_array + 0.055 * (end_array - start_array)
            inset_end = end_array - 0.055 * (end_array - start_array)
            ax.plot(
                [inset_start[0], inset_end[0]],
                [inset_start[1], inset_end[1]],
                color="#c40000",
                linewidth=1.5 + 6.0 * load / population,
                alpha=0.32 + 0.58 * load / population,
                solid_capstyle="round",
                zorder=2,
            )
            midpoint = (start_array + end_array) / 2
            ax.text(
                float(midpoint[0]) + 0.012,
                float(midpoint[1]) + 0.018,
                f"load {load:g}",
                color="#000000",
                fontsize=8.5,
                ha="left",
                va="center",
                zorder=3,
            )
    for node in nodes:
        x, y = positions[str(node["id"])]
        ax.scatter(
            [x],
            [y],
            s=640,
            marker="o",
            facecolor="#ffffff",
            edgecolor="#000000",
            linewidth=1.8,
            zorder=4,
        )
        ax.text(
            x,
            y,
            str(node.get("label", node["id"])).upper(),
            ha="center",
            va="center",
            color="#000000",
            fontsize=10,
            fontweight="bold",
            zorder=5,
        )
    ax.text(
        0.59,
        0.08,
        "Red width encodes checked equilibrium load",
        ha="left",
        va="center",
        color="#666666",
        fontsize=9.5,
    )
    return (
        figure,
        "Learning Efficient Equilibria in Congestion Games",
        "Precomputed route-learning experiments and exact finite-game references, presented with a generated Braess equilibrium load profile.",
    )


def _ratio_text(value: Any) -> str:
    number = float(value)
    if np.isclose(number, 4.0 / 3.0, rtol=0.0, atol=1e-9):
        return "4/3"
    return f"{number:.2f}".rstrip("0").rstrip(".")


def _condition(
    payload: Mapping[str, Any], benchmark: str, algorithm: str, tolled: bool
) -> Mapping[str, Any]:
    for condition in _object_sequence(payload, "conditions"):
        if (
            condition.get("benchmark") == benchmark
            and condition.get("algorithm") == algorithm
            and bool(condition.get("tolled")) is tolled
        ):
            return condition
    raise FigureDataError(
        f"missing aggregate condition benchmark={benchmark}, algorithm={algorithm}, tolled={tolled}"
    )


def _exact_optimum(payload: Mapping[str, Any], benchmark: str, tolled: bool) -> float:
    rows = _object_sequence(_object(payload, "exact"), "rows")
    for row in rows:
        if row.get("instance") == benchmark and bool(row.get("tolled")) is tolled:
            return float(row["optimal_social_latency"])
    raise FigureDataError(f"missing exact optimum for {benchmark}, tolled={tolled}")


def _site_assets_for(results_path: Path) -> Path:
    resolved = results_path.resolve()
    if resolved.parent.name == "aggregate" and resolved.parent.parent.name == "results":
        return resolved.parent.parent.parent / "site" / "assets"
    return resolved.parent / "site" / "assets"


def _publish_copy(source: Path, target: Path, generated: list[Path]) -> None:
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)
    if target not in generated:
        generated.append(target)


def _paired_terminal_reductions(
    untolled: Mapping[str, Any], tolled: Mapping[str, Any]
) -> np.ndarray:
    untolled_individual = _object(untolled, "individual")
    tolled_individual = _object(tolled, "individual")
    seeds = sorted(set(untolled_individual).intersection(tolled_individual), key=int)
    if not seeds:
        raise FigureDataError("tolling ablation has no paired individual seeds")
    reductions: list[float] = []
    for seed in seeds:
        untolled_seed = untolled_individual[seed]
        tolled_seed = tolled_individual[seed]
        if not isinstance(untolled_seed, Mapping) or not isinstance(tolled_seed, Mapping):
            raise FigureDataError("individual trajectory payload must be an object")
        baseline = _numeric_sequence(untolled_seed, "social_latency")[-1]
        treated = _numeric_sequence(tolled_seed, "social_latency")[-1]
        if baseline <= 0:
            raise FigureDataError("paired terminal baseline latency must be positive")
        reductions.append(100.0 * (baseline - treated) / baseline)
    return np.asarray(reductions, dtype=np.float64)


def _object(container: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = container.get(key)
    if not isinstance(value, Mapping):
        raise FigureDataError(f"expected result object field {key!r}")
    return value


def _sequence(container: Mapping[str, Any], key: str) -> Sequence[Any]:
    value = container.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise FigureDataError(f"expected result array field {key!r}")
    return value


def _object_sequence(container: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    value = container.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise FigureDataError(f"expected result array field {key!r}")
    result = [item for item in value if isinstance(item, Mapping)]
    if len(result) != len(value):
        raise FigureDataError(f"result array {key!r} contains a non-object item")
    if not result:
        raise FigureDataError(f"result array {key!r} is empty")
    return result


def _numeric_sequence(container: Mapping[str, Any], key: str) -> list[float]:
    value = container.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise FigureDataError(f"expected numeric array field {key!r}")
    try:
        result = [float(item) for item in value]
    except (TypeError, ValueError) as error:
        raise FigureDataError(f"result array {key!r} contains a nonnumeric item") from error
    if not result:
        raise FigureDataError(f"result array {key!r} is empty")
    if not np.all(np.isfinite(result)):
        raise FigureDataError(f"result array {key!r} contains nonfinite values")
    return result


def _format_number(value: object) -> str:
    if not isinstance(value, (int, float, str)):
        raise FigureDataError("expected a numeric equilibrium-table value")
    return f"{float(value):.3f}".rstrip("0").rstrip(".")
