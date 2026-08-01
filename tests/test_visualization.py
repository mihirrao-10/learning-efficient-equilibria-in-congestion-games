"""End-to-end tests for data-derived static publication figures."""

from __future__ import annotations

import json
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from matplotlib import pyplot as plt

from efficient_equilibria.visualization.networks import braess_network_spec
from efficient_equilibria.visualization.static import (
    FIGURE_NAMES,
    FigureDataError,
    _equilibrium_table,
    _paired_terminal_reductions,
    _potential_descent,
    build_all_figures,
)


@pytest.fixture(scope="module")
def generated_figures(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[Path]]:
    root = tmp_path_factory.mktemp("publication-figures")
    aggregate = root / "results" / "aggregate"
    aggregate.mkdir(parents=True)
    fixture = Path("results/aggregate/quick.json")
    if not fixture.is_file():
        pytest.skip("quick aggregate fixture has not been generated")
    copied_fixture = aggregate / "quick.json"
    shutil.copy2(fixture, copied_fixture)
    outputs = build_all_figures(copied_fixture, root / "results" / "figures")
    return root, outputs


def test_build_generates_every_svg_and_png_and_site_copy(
    generated_figures: tuple[Path, list[Path]],
) -> None:
    root, outputs = generated_figures
    output_dir = root / "results" / "figures"
    site_assets = root / "site" / "assets"

    assert len(outputs) == 2 * len(FIGURE_NAMES) + len(FIGURE_NAMES) + 2
    assert len(outputs) == len(set(outputs))
    assert {path.suffix for path in output_dir.iterdir()} == {".svg", ".png"}
    for name in FIGURE_NAMES:
        svg = output_dir / f"{name}.svg"
        png = output_dir / f"{name}.png"
        assert svg.stat().st_size > 5_000
        assert png.stat().st_size > 10_000
        assert (site_assets / svg.name).read_bytes() == svg.read_bytes()
    assert (site_assets / "hero-network.png").read_bytes() == (
        output_dir / "hero-network.png"
    ).read_bytes()
    assert (site_assets / "og.png").read_bytes() == (output_dir / "og.png").read_bytes()
    assert not (site_assets / "pigou-poa.png").exists()


def test_svg_metadata_and_visible_semantics_are_embedded(
    generated_figures: tuple[Path, list[Path]],
) -> None:
    root, _ = generated_figures
    figures = root / "results" / "figures"
    braess = (figures / "braess-with-edge.svg").read_text(encoding="utf-8")
    tolls = (figures / "untolled-vs-tolled-loads.svg").read_text(encoding="utf-8")
    trajectories = (figures / "social-latency-trajectories.svg").read_text(encoding="utf-8")

    assert "<title>Braess network" in braess
    assert "c(x)=x" in braess
    assert "load 8" in braess
    assert "τ=0.375 (transfer)" in tolls
    assert "true social latency" in tolls
    assert "95% confidence intervals" in trajectories
    assert "stock" not in braess.lower()
    assert "TODO" not in "".join(path.read_text(encoding="utf-8") for path in figures.glob("*.svg"))
    ET.parse(figures / "hero-network.svg")


def test_pngs_have_publication_resolution_and_og_aspect_ratio(
    generated_figures: tuple[Path, list[Path]],
) -> None:
    root, _ = generated_figures
    figures = root / "results" / "figures"
    for name in FIGURE_NAMES:
        width, height = _png_dimensions(figures / f"{name}.png")
        assert width >= 1_600
        assert height >= 850
    og_width, og_height = _png_dimensions(figures / "og.png")
    assert og_width / og_height == pytest.approx(1.91, abs=0.03)


def test_braess_tolls_are_computed_from_reported_load_and_population() -> None:
    payload = json.loads(Path("results/aggregate/quick.json").read_text(encoding="utf-8"))
    analysis = payload["braess"]["braess-central-tolled"]
    _, _, loads, tolls = braess_network_spec(analysis, include_central=True, tolled=True)

    assert loads == {"s-v": 4.0, "s-w": 4.0, "v-t": 4.0, "v-w": 0.0, "w-t": 4.0}
    assert tolls["s-v"] == "τ=0.375"
    assert tolls["w-t"] == "τ=0.375"
    assert tolls["s-w"] == "τ=0"
    assert tolls["v-w"] == "τ=0"


def test_potential_descent_uses_aggregate_condition_not_run_trajectories() -> None:
    payload = json.loads(Path("results/aggregate/quick.json").read_text(encoding="utf-8"))
    payload["runs"] = [
        {key: value for key, value in run.items() if key != "trajectory"}
        for run in payload["runs"]
    ]

    figure, title, caption = _potential_descent(payload)
    try:
        assert "potential" in title.lower()
        assert "seed mean" in caption
        assert len(figure.axes[0].lines) >= 1
    finally:
        plt.close(figure)


def test_equilibrium_table_has_exactly_one_cell_per_column() -> None:
    payload = json.loads(Path("results/aggregate/quick.json").read_text(encoding="utf-8"))
    figure, _, _ = _equilibrium_table(payload)
    try:
        cells = figure.axes[0].tables[0].get_celld()
        columns = sorted(column for row, column in cells if row == 1)
        assert columns == list(range(8))
        assert cells[(1, 0)].get_text().get_text() == "pigou"
        assert cells[(1, 1)].get_text().get_text() == "no"
    finally:
        plt.close(figure)


def test_tolling_reductions_pair_the_same_seed_before_aggregation() -> None:
    payload = json.loads(Path("results/aggregate/quick.json").read_text(encoding="utf-8"))
    untolled = next(
        condition
        for condition in payload["conditions"]
        if condition["benchmark"] == "pigou"
        and condition["algorithm"] == "hedge"
        and not condition["tolled"]
    )
    tolled = next(
        condition
        for condition in payload["conditions"]
        if condition["benchmark"] == "pigou"
        and condition["algorithm"] == "hedge"
        and condition["tolled"]
    )
    reductions = _paired_terminal_reductions(untolled, tolled)
    seeds = sorted(set(untolled["individual"]).intersection(tolled["individual"]), key=int)
    expected = [
        100
        * (
            untolled["individual"][seed]["social_latency"][-1]
            - tolled["individual"][seed]["social_latency"][-1]
        )
        / untolled["individual"][seed]["social_latency"][-1]
        for seed in seeds
    ]
    assert reductions == pytest.approx(expected)
    assert len(reductions) == len(seeds)


def test_missing_or_invalid_result_data_fails_loudly(tmp_path: Path) -> None:
    malformed = tmp_path / "malformed.json"
    malformed.write_text("[]", encoding="utf-8")
    with pytest.raises(FigureDataError, match="JSON object"):
        build_all_figures(malformed, tmp_path / "figures")

    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text('{"conditions": []}', encoding="utf-8")
    with pytest.raises(FigureDataError, match="missing required fields"):
        build_all_figures(incomplete, tmp_path / "figures")


def _png_dimensions(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", header[16:24])
