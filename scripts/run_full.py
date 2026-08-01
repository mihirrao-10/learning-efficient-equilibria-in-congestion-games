"""Run the checked-in full experiment suite."""

from efficient_equilibria.experiments.runner import run_suite

if __name__ == "__main__":
    run_suite("configs/full.yaml")
