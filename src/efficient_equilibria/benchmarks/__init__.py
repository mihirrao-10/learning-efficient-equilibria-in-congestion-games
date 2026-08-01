"""Validated benchmark constructors used by experiments and examples."""

from efficient_equilibria.benchmarks.braess import make_braess_game
from efficient_equilibria.benchmarks.grid import make_grid_game
from efficient_equilibria.benchmarks.parallel_links import make_parallel_links_game
from efficient_equilibria.benchmarks.pigou import make_pigou_game
from efficient_equilibria.benchmarks.random_network import make_random_affine_game

__all__ = [
    "make_braess_game",
    "make_grid_game",
    "make_parallel_links_game",
    "make_pigou_game",
    "make_random_affine_game",
]
