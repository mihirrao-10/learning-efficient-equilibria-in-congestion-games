"""Exact finite-action fictitious play for network congestion games."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from efficient_equilibria.algorithms.base import (
    AlgorithmConfig,
    LearningAlgorithm,
    RunResult,
    TrajectoryRecorder,
    choose_minimizer,
    one_hot_probabilities,
    resolve_initial_profile,
)
from efficient_equilibria.game import NetworkCongestionGame

FloatArray = NDArray[np.float64]


def poisson_binomial_distribution(probabilities: Sequence[float]) -> FloatArray:
    """Return the exact distribution of a sum of independent Bernoulli variables."""

    distribution = np.asarray([1.0], dtype=np.float64)
    for probability in probabilities:
        value = float(probability)
        if not 0.0 <= value <= 1.0:
            raise ValueError("Bernoulli probabilities must lie in [0, 1]")
        updated = np.zeros(len(distribution) + 1, dtype=np.float64)
        updated[:-1] += distribution * (1.0 - value)
        updated[1:] += distribution * value
        distribution = updated
    return distribution


def expected_action_costs(
    game: NetworkCongestionGame,
    agent_index: int,
    action_frequencies: Sequence[ArrayLike],
) -> FloatArray:
    """Compute exact route costs against independent empirical opponent beliefs.

    Each opponent's edge-use probability is derived from that opponent's
    empirical action frequencies.  A Poisson-binomial dynamic program then
    integrates the generalized edge cost over the number of other users.
    Correlations between different edges are irrelevant because route cost is
    a sum and expectation is linear.
    """

    if agent_index < 0 or agent_index >= game.population:
        raise IndexError("agent index out of range")
    if len(action_frequencies) != game.population:
        raise ValueError("one action-frequency vector is required per agent")

    normalized: list[FloatArray] = []
    for opponent, (frequencies, action_count) in enumerate(
        zip(action_frequencies, game.action_counts, strict=True)
    ):
        row = np.asarray(frequencies, dtype=np.float64)
        if row.shape != (action_count,):
            raise ValueError(f"agent {opponent} has an invalid action-frequency vector")
        if np.any(row < 0) or not np.all(np.isfinite(row)) or float(np.sum(row)) <= 0:
            raise ValueError("action frequencies must be finite, nonnegative, and have positive mass")
        normalized.append(row / float(np.sum(row)))

    expected_edge_cost: dict[int, float] = {}
    candidate_edges = {
        edge_index
        for action in range(game.action_counts[agent_index])
        for edge_index in game.action_edge_indices(agent_index, action)
    }
    for edge_index in candidate_edges:
        use_probabilities: list[float] = []
        for opponent in range(game.population):
            if opponent == agent_index:
                continue
            probability = sum(
                float(normalized[opponent][action])
                for action in range(game.action_counts[opponent])
                if edge_index in game.action_edge_indices(opponent, action)
            )
            use_probabilities.append(probability)
        load_distribution = poisson_binomial_distribution(use_probabilities)
        expected_edge_cost[edge_index] = float(
            sum(
                probability * game.edge_generalized_cost(edge_index, other_users + 1)
                for other_users, probability in enumerate(load_distribution)
            )
        )

    return np.asarray(
        [
            sum(
                expected_edge_cost[edge_index]
                for edge_index in game.action_edge_indices(agent_index, action)
            )
            for action in range(game.action_counts[agent_index])
        ],
        dtype=np.float64,
    )


class FictitiousPlay(LearningAlgorithm):
    """Simultaneous fictitious play with exact product-of-marginals beliefs."""

    name = "fictitious_play"
    information_assumption = (
        "Empirical frequencies of every opponent's actions plus the full game model; "
        "expected route costs are integrated exactly by Poisson-binomial dynamic programming."
    )

    def run(
        self,
        game: NetworkCongestionGame,
        config: AlgorithmConfig | None = None,
        *,
        initial_profile: Sequence[int] | None = None,
    ) -> RunResult:
        """Run exact finite-action fictitious play for the configured horizon."""

        controls = config or AlgorithmConfig()
        rng = np.random.default_rng(controls.seed)
        current = resolve_initial_profile(game, controls, rng, initial_profile)
        starting_profile = current
        counts = [np.zeros(action_count, dtype=np.float64) for action_count in game.action_counts]
        for agent_index, action in enumerate(current):
            counts[agent_index][action] += 1.0

        recorder = TrajectoryRecorder(game)
        recorder.record(
            current,
            step=0,
            action_probabilities=one_hot_probabilities(game, current),
            count_for_repeated_metrics=False,
        )
        last_expected_costs = [
            expected_action_costs(game, agent_index, counts)
            for agent_index in range(game.population)
        ]

        for round_index in range(1, controls.horizon + 1):
            last_expected_costs = [
                expected_action_costs(game, agent_index, counts)
                for agent_index in range(game.population)
            ]
            current = tuple(
                choose_minimizer(
                    last_expected_costs[agent_index],
                    rng,
                    controls.tie_breaking,
                    controls.tolerance,
                )
                for agent_index in range(game.population)
            )
            for agent_index, action in enumerate(current):
                counts[agent_index][action] += 1.0
            recorder.record(
                current,
                step=round_index,
                action_probabilities=one_hot_probabilities(game, current),
            )

        empirical_frequencies = [row / float(np.sum(row)) for row in counts]
        final_expected_costs = [
            expected_action_costs(game, agent_index, counts)
            for agent_index in range(game.population)
        ]
        return RunResult(
            algorithm=self.name,
            config=controls,
            seed=controls.seed,
            initial_profile=starting_profile,
            trajectory=tuple(recorder.points),
            rounds_completed=controls.horizon,
            termination_reason="horizon",
            reached_pure_nash=game.is_pure_nash(current, tolerance=controls.tolerance),
            information_assumption=self.information_assumption,
            algorithm_state={
                "belief_counts": [row.tolist() for row in counts],
                "empirical_action_frequencies": [row.tolist() for row in empirical_frequencies],
                "last_decision_expected_action_costs": [
                    row.tolist() for row in last_expected_costs
                ],
                "final_belief_expected_action_costs": [
                    row.tolist() for row in final_expected_costs
                ],
                "belief_model": "independent_empirical_opponent_marginals_exact",
                "update_mode": "simultaneous",
            },
        )


def run_fictitious_play(
    game: NetworkCongestionGame,
    config: AlgorithmConfig | None = None,
    *,
    initial_profile: Sequence[int] | None = None,
) -> RunResult:
    """Convenience wrapper for :class:`FictitiousPlay`."""

    return FictitiousPlay().run(game, config, initial_profile=initial_profile)
