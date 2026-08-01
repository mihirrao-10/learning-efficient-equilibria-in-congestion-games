"""Stateless independent Q-learning with experienced feedback only."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from efficient_equilibria.algorithms.base import (
    AlgorithmConfig,
    LearningAlgorithm,
    RunResult,
    TrajectoryRecorder,
    one_hot_probabilities,
    resolve_initial_profile,
    scheduled_rate,
)
from efficient_equilibria.game import NetworkCongestionGame

FloatArray = NDArray[np.float64]


def epsilon_greedy_probabilities(
    q_values: ArrayLike,
    epsilon: float,
    *,
    random_ties: bool,
    tolerance: float,
) -> FloatArray:
    """Return an epsilon-greedy distribution for reward-maximizing action values."""

    values = np.asarray(q_values, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("q_values must be a nonempty vector")
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must lie in [0, 1]")
    probabilities = np.full(len(values), epsilon / len(values), dtype=np.float64)
    maximum = float(np.max(values))
    tied = np.flatnonzero(values >= maximum - tolerance)
    if not random_ties:
        tied = tied[:1]
    probabilities[tied] += (1.0 - epsilon) / len(tied)
    return probabilities


class IndependentQLearning(LearningAlgorithm):
    """Independent bandit-feedback Q-learning in a singleton-state game."""

    name = "independent_q"
    information_assumption = (
        "Experienced feedback only for learning: each stateless learner updates only the "
        "chosen action from reward equal to negative experienced generalized cost. "
        "Counterfactual regret and CCE diagnostics are computed offline and never affect Q updates."
    )

    def run(
        self,
        game: NetworkCongestionGame,
        config: AlgorithmConfig | None = None,
        *,
        initial_profile: Sequence[int] | None = None,
    ) -> RunResult:
        """Run epsilon-greedy independent Q-learning for the configured horizon."""

        controls = config or AlgorithmConfig()
        rng = np.random.default_rng(controls.seed)
        starting_profile = resolve_initial_profile(game, controls, rng, initial_profile)
        q_values = [
            np.full(action_count, controls.q_initial, dtype=np.float64)
            for action_count in game.action_counts
        ]
        visit_counts = [np.zeros(action_count, dtype=np.int64) for action_count in game.action_counts]
        recorder = TrajectoryRecorder(game)
        current = starting_profile
        recorder.record(
            current,
            step=0,
            action_probabilities=one_hot_probabilities(game, current),
            count_for_repeated_metrics=False,
        )

        for round_index in range(1, controls.horizon + 1):
            epsilon = max(
                controls.min_exploration,
                scheduled_rate(
                    controls.exploration_rate,
                    controls.exploration_schedule,
                    round_index,
                ),
            )
            policies = [
                epsilon_greedy_probabilities(
                    row,
                    epsilon,
                    random_ties=controls.tie_breaking in {"random", "seeded"},
                    tolerance=controls.tolerance,
                )
                for row in q_values
            ]
            current = tuple(
                int(rng.choice(game.action_counts[agent_index], p=policies[agent_index]))
                for agent_index in range(game.population)
            )

            # This is the complete learner feedback path: no counterfactual cost enters it.
            experienced_generalized_cost = game.profile_costs(current)[2]
            learning_rate = scheduled_rate(
                controls.learning_rate,
                controls.learning_rate_schedule,
                round_index,
            )
            for agent_index, action in enumerate(current):
                reward = -float(experienced_generalized_cost[agent_index])
                q_values[agent_index][action] += learning_rate * (
                    reward - q_values[agent_index][action]
                )
                visit_counts[agent_index][action] += 1

            # Exact counterfactual metrics below are evaluation only.
            recorder.record(current, step=round_index, action_probabilities=policies)

        next_epsilon = max(
            controls.min_exploration,
            scheduled_rate(
                controls.exploration_rate,
                controls.exploration_schedule,
                controls.horizon + 1,
            ),
        )
        next_probabilities = [
            epsilon_greedy_probabilities(
                row,
                next_epsilon,
                random_ties=controls.tie_breaking in {"random", "seeded"},
                tolerance=controls.tolerance,
            )
            for row in q_values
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
                "final_q_values": [row.tolist() for row in q_values],
                "visit_counts": [row.tolist() for row in visit_counts],
                "next_action_probabilities": [row.tolist() for row in next_probabilities],
                "next_exploration_rate": next_epsilon,
                "learning_rate_schedule": controls.learning_rate_schedule,
                "exploration_schedule": controls.exploration_schedule,
                "feedback": "experienced_only",
                "regret_evaluation": "offline_exact_counterfactuals_not_used_by_learner",
                "state_space": "singleton",
            },
        )


def run_independent_q(
    game: NetworkCongestionGame,
    config: AlgorithmConfig | None = None,
    *,
    initial_profile: Sequence[int] | None = None,
) -> RunResult:
    """Convenience wrapper for :class:`IndependentQLearning`."""

    return IndependentQLearning().run(game, config, initial_profile=initial_profile)
