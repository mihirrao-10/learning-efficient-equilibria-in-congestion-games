"""Asynchronous strict best-response dynamics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from efficient_equilibria.algorithms.base import (
    AlgorithmConfig,
    LearningAlgorithm,
    RunResult,
    TrajectoryRecorder,
    choose_minimizer,
    one_hot_probabilities,
    potential_value,
    resolve_initial_profile,
)
from efficient_equilibria.game import NetworkCongestionGame


class BestResponseDynamics(LearningAlgorithm):
    """Update one scheduled player at a time using full model knowledge."""

    name = "best_response"
    information_assumption = (
        "Full game model and exact unilateral counterfactual generalized costs; "
        "one agent updates at a time."
    )

    def run(
        self,
        game: NetworkCongestionGame,
        config: AlgorithmConfig | None = None,
        *,
        initial_profile: Sequence[int] | None = None,
    ) -> RunResult:
        """Run until a perceived-cost pure Nash equilibrium or the iteration limit."""

        controls = config or AlgorithmConfig()
        rng = np.random.default_rng(controls.seed)
        current = resolve_initial_profile(game, controls, rng, initial_profile)
        starting_profile = current
        recorder = TrajectoryRecorder(game)
        recorder.record(
            current,
            step=0,
            action_probabilities=one_hot_probabilities(game, current),
            updated_agent=None,
            action_changed=None,
            count_for_repeated_metrics=False,
        )

        if game.is_pure_nash(current, tolerance=controls.tolerance):
            return RunResult(
                algorithm=self.name,
                config=controls,
                seed=controls.seed,
                initial_profile=starting_profile,
                trajectory=tuple(recorder.points),
                rounds_completed=0,
                termination_reason="pure_nash_initial",
                reached_pure_nash=True,
                information_assumption=self.information_assumption,
                algorithm_state={
                    "moves": 0,
                    "schedule": controls.schedule,
                    "potential_verified": True,
                },
            )

        moves = 0
        rounds_completed = 0
        termination_reason = "iteration_limit"
        for iteration in range(controls.horizon):
            rounds_completed = iteration + 1
            if controls.schedule == "round_robin":
                agent_index = iteration % game.population
            else:
                agent_index = int(rng.integers(game.population))

            costs = game.counterfactual_costs(agent_index, current)
            current_cost = float(costs[current[agent_index]])
            selected = choose_minimizer(
                costs,
                rng,
                controls.tie_breaking,
                controls.tolerance,
            )
            minimum = float(np.min(costs))
            if controls.strict_improvement:
                should_move = minimum < current_cost - controls.tolerance
            else:
                should_move = selected != current[agent_index] and minimum <= current_cost + controls.tolerance

            previous_potential = potential_value(game, current)
            if should_move:
                updated = list(current)
                updated[agent_index] = selected
                current = game.validate_profile(updated)
                moves += 1
                next_potential = potential_value(game, current)
                if next_potential > previous_potential + controls.tolerance:
                    raise RuntimeError(
                        "asynchronous improving response increased the relevant exact potential"
                    )

            recorder.record(
                current,
                step=rounds_completed,
                action_probabilities=one_hot_probabilities(game, current),
                updated_agent=agent_index,
                action_changed=should_move,
            )
            if game.is_pure_nash(current, tolerance=controls.tolerance):
                termination_reason = "pure_nash"
                break

        reached_pure_nash = game.is_pure_nash(current, tolerance=controls.tolerance)
        return RunResult(
            algorithm=self.name,
            config=controls,
            seed=controls.seed,
            initial_profile=starting_profile,
            trajectory=tuple(recorder.points),
            rounds_completed=rounds_completed,
            termination_reason=termination_reason,
            reached_pure_nash=reached_pure_nash,
            information_assumption=self.information_assumption,
            algorithm_state={
                "moves": moves,
                "schedule": controls.schedule,
                "potential_verified": True,
            },
        )


def run_best_response(
    game: NetworkCongestionGame,
    config: AlgorithmConfig | None = None,
    *,
    initial_profile: Sequence[int] | None = None,
) -> RunResult:
    """Convenience wrapper for :class:`BestResponseDynamics`."""

    return BestResponseDynamics().run(game, config, initial_profile=initial_profile)
