"""Generate browser JSON, findings, and result documentation."""

from efficient_equilibria.visualization.site_data import build_site_data

if __name__ == "__main__":
    build_site_data("results/aggregate/full.json", "site")
