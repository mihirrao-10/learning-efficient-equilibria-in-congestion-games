"""Exact pure-strategy and welfare analysis for finite congestion games.

The general analyzer enumerates labelled action profiles and refuses before doing
work when the requested safety threshold would be exceeded.  A separate
symmetry-reduced analyzer enumerates action-load vectors for games whose agents
have identical origin, destination, and path sets.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import product
from math import comb, inf, isclose, isfinite, prod

from efficient_equilibria.game import NetworkCongestionGame, Profile

DEFAULT_MAX_PROFILES = 250_000
DEFAULT_MAX_LOAD_STATES = 250_000
DEFAULT_TOLERANCE = 1e-9


class ProfileSpaceTooLargeError(RuntimeError):
    """Raised when exact enumeration would exceed its explicit safety limit."""

    def __init__(self, state_count: int, threshold: int, *, kind: str = "profiles") -> None:
        self.state_count = state_count
        self.threshold = threshold
        self.kind = kind
        suggestion = (
            " Use analyze_symmetric_loads for a homogeneous game."
            if kind == "profiles"
            else ""
        )
        super().__init__(
            f"exact enumeration requires {state_count:,} {kind}, exceeding the "
            f"configured limit of {threshold:,}.{suggestion}"
        )


@dataclass(frozen=True, slots=True)
class ProfileSummary:
    """A pure profile together with its readable load and welfare statistics."""

    profile: Profile
    action_names: tuple[str, ...]
    action_loads: tuple[tuple[str, int], ...]
    edge_loads: tuple[tuple[str, int], ...]
    social_latency: float
    total_toll_revenue: float
    total_generalized_cost: float
    exploitability: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""

        return {
            "profile": list(self.profile),
            "action_names": list(self.action_names),
            "action_loads": dict(self.action_loads),
            "edge_loads": dict(self.edge_loads),
            "social_latency": self.social_latency,
            "total_toll_revenue": self.total_toll_revenue,
            "total_generalized_cost": self.total_generalized_cost,
            "exploitability": self.exploitability,
        }


@dataclass(frozen=True, slots=True)
class ExactAnalysis:
    """Complete pure-equilibrium and social-optimum analysis of an instance.

    In ``symmetric_loads`` mode, each stored profile is one canonical labelled
    representative of an action-load vector; permutations of identical agents
    are intentionally collapsed.
    """

    game_name: str
    enumeration_mode: str
    profile_count: int
    enumerated_state_count: int
    equilibria: tuple[ProfileSummary, ...]
    social_optima: tuple[ProfileSummary, ...]
    optimal_social_latency: float
    best_equilibrium_social_latency: float | None
    worst_equilibrium_social_latency: float | None
    price_of_anarchy: float | None
    price_of_stability: float | None
    tolerance: float

    @property
    def equilibrium_profiles(self) -> tuple[Profile, ...]:
        """Return equilibrium profiles (canonical representatives if reduced)."""

        return tuple(summary.profile for summary in self.equilibria)

    @property
    def social_optimum_profiles(self) -> tuple[Profile, ...]:
        """Return socially optimal profiles (canonical representatives if reduced)."""

        return tuple(summary.profile for summary in self.social_optima)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""

        return {
            "game_name": self.game_name,
            "enumeration_mode": self.enumeration_mode,
            "profile_count": self.profile_count,
            "enumerated_state_count": self.enumerated_state_count,
            "equilibrium_count": len(self.equilibria),
            "equilibria": [summary.to_dict() for summary in self.equilibria],
            "social_optimum_count": len(self.social_optima),
            "social_optima": [summary.to_dict() for summary in self.social_optima],
            "optimal_social_latency": self.optimal_social_latency,
            "best_equilibrium_social_latency": self.best_equilibrium_social_latency,
            "worst_equilibrium_social_latency": self.worst_equilibrium_social_latency,
            "price_of_anarchy": self.price_of_anarchy,
            "price_of_stability": self.price_of_stability,
            "tolerance": self.tolerance,
        }


def enumerate_profiles(
    game: NetworkCongestionGame,
    *,
    max_profiles: int = DEFAULT_MAX_PROFILES,
) -> Iterator[Profile]:
    """Yield every labelled pure profile after checking the safety threshold."""

    _validate_threshold(max_profiles, "max_profiles")
    profile_count = prod(game.action_counts)
    if profile_count > max_profiles:
        raise ProfileSpaceTooLargeError(profile_count, max_profiles)
    yield from product(*(range(count) for count in game.action_counts))


def is_pure_nash(
    game: NetworkCongestionGame,
    profile: Sequence[int],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> bool:
    """Return whether no player can improve perceived cost beyond tolerance."""

    _validate_tolerance(tolerance)
    return game.exploitability(profile, tolerance=tolerance) <= tolerance


def summarize_profile(
    game: NetworkCongestionGame,
    profile: Sequence[int],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> ProfileSummary:
    """Build a human- and serialization-friendly summary of one profile."""

    _validate_tolerance(tolerance)
    canonical = game.validate_profile(profile)
    action_names = tuple(
        game.agents[agent_index].actions[action].name
        for agent_index, action in enumerate(canonical)
    )
    action_counts = Counter(action_names)
    loads = game.edge_loads(canonical)
    _, _, generalized = game.profile_costs(canonical)
    return ProfileSummary(
        profile=canonical,
        action_names=action_names,
        action_loads=tuple(sorted(action_counts.items())),
        edge_loads=tuple(
            (edge.edge_id, int(load)) for edge, load in zip(game.edges, loads, strict=True)
        ),
        social_latency=game.social_latency(canonical),
        total_toll_revenue=game.total_toll_revenue(canonical),
        total_generalized_cost=float(generalized.sum()),
        exploitability=game.exploitability(canonical, tolerance=tolerance),
    )


def analyze_exact(
    game: NetworkCongestionGame,
    *,
    max_profiles: int = DEFAULT_MAX_PROFILES,
    tolerance: float = DEFAULT_TOLERANCE,
) -> ExactAnalysis:
    """Enumerate all labelled profiles and compute exact PNE, optimum, PoA, and PoS."""

    _validate_tolerance(tolerance)
    profile_count = prod(game.action_counts)
    # Materialize only after ``enumerate_profiles`` performs its safety check.
    profiles = enumerate_profiles(game, max_profiles=max_profiles)
    return _analyze_states(
        game,
        profiles,
        profile_count=profile_count,
        enumerated_state_count=profile_count,
        enumeration_mode="profiles",
        tolerance=tolerance,
        symmetric=False,
    )


def analyze_symmetric_loads(
    game: NetworkCongestionGame,
    *,
    max_load_states: int = DEFAULT_MAX_LOAD_STATES,
    tolerance: float = DEFAULT_TOLERANCE,
) -> ExactAnalysis:
    """Exactly analyze a homogeneous game by enumerating action-load vectors.

    The method preserves exact welfare and equilibrium results while collapsing
    permutations of structurally identical agents.  It therefore handles the
    two-route Pigou benchmark with hundreds of agents without enumerating
    ``2**N`` labelled profiles.
    """

    _validate_threshold(max_load_states, "max_load_states")
    _validate_tolerance(tolerance)
    _validate_homogeneous_agents(game)
    action_count = game.action_counts[0]
    state_count = comb(game.population + action_count - 1, action_count - 1)
    if state_count > max_load_states:
        raise ProfileSpaceTooLargeError(state_count, max_load_states, kind="load states")
    profiles = (
        _canonical_profile(loads)
        for loads in _weak_compositions(game.population, action_count)
    )
    return _analyze_states(
        game,
        profiles,
        profile_count=prod(game.action_counts),
        enumerated_state_count=state_count,
        enumeration_mode="symmetric_loads",
        tolerance=tolerance,
        symmetric=True,
    )


def _analyze_states(
    game: NetworkCongestionGame,
    profiles: Iterator[Profile],
    *,
    profile_count: int,
    enumerated_state_count: int,
    enumeration_mode: str,
    tolerance: float,
    symmetric: bool,
) -> ExactAnalysis:
    equilibrium_profiles: list[Profile] = []
    optimum_profiles: list[Profile] = []
    optimum = inf

    for profile in profiles:
        social_latency = game.social_latency(profile)
        if social_latency < optimum and not _close(social_latency, optimum, tolerance):
            optimum = social_latency
            optimum_profiles = [profile]
        elif _close(social_latency, optimum, tolerance):
            optimum_profiles.append(profile)
        equilibrium = (
            _is_symmetric_pure_nash(game, profile, tolerance)
            if symmetric
            else is_pure_nash(game, profile, tolerance=tolerance)
        )
        if equilibrium:
            equilibrium_profiles.append(profile)

    if optimum == inf:  # pragma: no cover - a validated game always has a profile
        raise RuntimeError("exact analysis encountered no feasible profiles")

    equilibria = tuple(
        summarize_profile(game, profile, tolerance=tolerance)
        for profile in equilibrium_profiles
    )
    social_optima = tuple(
        summarize_profile(game, profile, tolerance=tolerance) for profile in optimum_profiles
    )
    equilibrium_latencies = [summary.social_latency for summary in equilibria]
    best_equilibrium = min(equilibrium_latencies, default=None)
    worst_equilibrium = max(equilibrium_latencies, default=None)

    return ExactAnalysis(
        game_name=game.name,
        enumeration_mode=enumeration_mode,
        profile_count=profile_count,
        enumerated_state_count=enumerated_state_count,
        equilibria=equilibria,
        social_optima=social_optima,
        optimal_social_latency=optimum,
        best_equilibrium_social_latency=best_equilibrium,
        worst_equilibrium_social_latency=worst_equilibrium,
        price_of_anarchy=_efficiency_ratio(worst_equilibrium, optimum, tolerance),
        price_of_stability=_efficiency_ratio(best_equilibrium, optimum, tolerance),
        tolerance=tolerance,
    )


def _validate_homogeneous_agents(game: NetworkCongestionGame) -> None:
    reference = game.agents[0]
    reference_paths = tuple(action.edges for action in reference.actions)
    for agent in game.agents[1:]:
        paths = tuple(action.edges for action in agent.actions)
        if (
            agent.origin != reference.origin
            or agent.destination != reference.destination
            or paths != reference_paths
        ):
            raise ValueError(
                "symmetric load enumeration requires identical origins, destinations, "
                "and ordered path-action edge sets"
            )


def _is_symmetric_pure_nash(
    game: NetworkCongestionGame, profile: Profile, tolerance: float
) -> bool:
    """Check one representative per occupied action in a canonical load profile."""

    loads = game.edge_loads(profile)
    paths = tuple(
        game.action_edge_indices(0, action)
        for action in range(game.action_counts[0])
    )
    for current_action, count in enumerate(_action_loads(profile, game.action_counts[0])):
        if count == 0:
            continue
        current_path = paths[current_action]
        current_cost = sum(
            game.edge_generalized_cost(edge_index, int(loads[edge_index]))
            for edge_index in current_path
        )
        best_cost = min(
            sum(
                game.edge_generalized_cost(
                    edge_index,
                    int(
                        loads[edge_index]
                        - (edge_index in current_path)
                        + 1
                    ),
                )
                for edge_index in alternative_path
            )
            for alternative_path in paths
        )
        if current_cost - best_cost > tolerance:
            return False
    return True


def _action_loads(profile: Profile, action_count: int) -> tuple[int, ...]:
    counts = [0] * action_count
    for action in profile:
        counts[action] += 1
    return tuple(counts)


def _weak_compositions(total: int, parts: int) -> Iterator[tuple[int, ...]]:
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in _weak_compositions(total - first, parts - 1):
            yield (first, *rest)


def _canonical_profile(action_loads: Sequence[int]) -> Profile:
    return tuple(
        action
        for action, count in enumerate(action_loads)
        for _ in range(count)
    )


def _efficiency_ratio(
    equilibrium_cost: float | None,
    optimum_cost: float,
    tolerance: float,
) -> float | None:
    if equilibrium_cost is None:
        return None
    if _close(optimum_cost, 0.0, tolerance):
        return 1.0 if _close(equilibrium_cost, 0.0, tolerance) else inf
    return equilibrium_cost / optimum_cost


def _validate_threshold(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _validate_tolerance(tolerance: float) -> None:
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")


def _close(left: float, right: float, tolerance: float) -> bool:
    return isclose(left, right, rel_tol=tolerance, abs_tol=tolerance)
