"""Full-information Hedge for repeated congestion games."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from efficient_equilibria.algorithms.base import (
    AlgorithmConfig,
    LearningAlgorithm,
    RunResult,
    TrajectoryRecorder,
    one_hot_probabilities,
    resolve_initial_profile,
    scheduled_rate,
    stable_softmax,
)
from efficient_equilibria.game import NetworkCongestionGame


class Hedge(LearningAlgorithm):
    """Independent log-space multiplicative weights with full-information costs."""

    name = "hedge"
    information_assumption = (
        "Full-information feedback: after each joint action, every agent evaluates the "
        "generalized cost of all of its actions against the realized opponents' actions."
    )

    def run(
        self,
        game: NetworkCongestionGame,
        config: AlgorithmConfig | None = None,
        *,
        initial_profile: Sequence[int] | None = None,
    ) -> RunResult:
        """Sample from and update stable log weights for the configured horizon."""

        controls = config or AlgorithmConfig()
        rng = np.random.default_rng(controls.seed)
        starting_profile = resolve_initial_profile(game, controls, rng, initial_profile)
        log_weights = [np.zeros(action_count, dtype=np.float64) for action_count in game.action_counts]
        cost_bounds = [
            max(
                sum(
                    game.edge_generalized_cost(edge_index, game.population)
                    for edge_index in game.action_edge_indices(agent_index, action)
                )
                for action in range(game.action_counts[agent_index])
            )
            for agent_index in range(game.population)
        ]
        if any(not np.isfinite(bound) or bound < 0 for bound in cost_bounds):
            raise ValueError("Hedge requires finite nonnegative generalized-cost bounds")
        loss_scales = [bound if bound > 0 else 1.0 for bound in cost_bounds]
        recorder = TrajectoryRecorder(game)
        current = starting_profile
        recorder.record(
            current,
            step=0,
            action_probabilities=one_hot_probabilities(game, current),
            count_for_repeated_metrics=False,
        )

        for round_index in range(1, controls.horizon + 1):
            policies = [stable_softmax(row) for row in log_weights]
            current = tuple(
                int(rng.choice(game.action_counts[agent_index], p=policies[agent_index]))
                for agent_index in range(game.population)
            )

            counterfactual_costs = [
                game.counterfactual_costs(agent_index, current)
                for agent_index in range(game.population)
            ]
            recorder.record(current, step=round_index, action_probabilities=policies)

            learning_rate = scheduled_rate(
                controls.learning_rate,
                controls.learning_rate_schedule,
                round_index,
            )
            for agent_index, costs in enumerate(counterfactual_costs):
                if np.any(costs < -controls.tolerance) or np.any(
                    costs > cost_bounds[agent_index] + controls.tolerance
                ):
                    raise ValueError(
                        "observed generalized costs violate the population-load path bound"
                    )
                normalized_costs = costs / loss_scales[agent_index]
                log_weights[agent_index] -= learning_rate * normalized_costs
                # Translation leaves softmax unchanged and prevents overflow/underflow drift.
                log_weights[agent_index] -= float(np.max(log_weights[agent_index]))

        final_probabilities = [stable_softmax(row) for row in log_weights]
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
                "final_log_weights": [row.tolist() for row in log_weights],
                "final_action_probabilities": [row.tolist() for row in final_probabilities],
                "generalized_cost_bounds": cost_bounds,
                "loss_normalization_scales": loss_scales,
                "learning_rate_schedule": controls.learning_rate_schedule,
                "hedge_update_units": "generalized_cost_divided_by_population_load_path_bound",
                "regret_evaluation": "offline_exact_counterfactuals_also_used_by_learner",
            },
        )


def run_hedge(
    game: NetworkCongestionGame,
    config: AlgorithmConfig | None = None,
    *,
    initial_profile: Sequence[int] | None = None,
) -> RunResult:
    """Convenience wrapper for :class:`Hedge`."""

    return Hedge().run(game, config, initial_profile=initial_profile)
