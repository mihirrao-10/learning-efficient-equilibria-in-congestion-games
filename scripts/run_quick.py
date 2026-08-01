"""Run the reduced end-to-end experiment suite."""

from efficient_equilibria.experiments.runner import run_suite
from efficient_equilibria.visualization.site_data import build_site_data
from efficient_equilibria.visualization.static import build_all_figures

if __name__ == "__main__":
    run_suite("configs/quick.yaml")
    build_all_figures("results/aggregate/quick.json", "results/figures")
    build_site_data("results/aggregate/quick.json", "site")
