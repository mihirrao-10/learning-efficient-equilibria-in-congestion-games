"""Generate all publication figures from the full result payload."""

from efficient_equilibria.visualization.static import build_all_figures

if __name__ == "__main__":
    build_all_figures("results/aggregate/full.json", "results/figures")
