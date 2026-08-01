"""Finite atomic unsplittable network-congestion games."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import prod
from operator import index as integer_index

import numpy as np
from numpy.typing import NDArray

from efficient_equilibria.latency import LatencyFunction
from efficient_equilibria.tolls import NoToll, TollPolicy

Profile = tuple[int, ...]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class EdgeSpec:
    """A directed congestion resource with a unique identifier."""

    edge_id: str
    source: str
    target: str
    latency: LatencyFunction

    def __post_init__(self) -> None:
        if not self.edge_id or not self.source or not self.target:
            raise ValueError("edge id and endpoints must be nonempty")
        if self.source == self.target:
            raise ValueError(f"self-loop is not a valid path edge: {self.edge_id}")


@dataclass(frozen=True, slots=True)
class PathAction:
    """A valid directed path represented by ordered edge identifiers."""

    name: str
    edges: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("path name must be nonempty")
        if not self.edges:
            raise ValueError(f"path {self.name!r} cannot be empty")
        if len(set(self.edges)) != len(self.edges):
            raise ValueError(f"path {self.name!r} repeats an edge")


@dataclass(frozen=True, slots=True)
class AgentSpec:
    """An origin-destination agent with a finite path-action set."""

    agent_id: str
    origin: str
    destination: str
    actions: tuple[PathAction, ...]

    def __post_init__(self) -> None:
        if not self.agent_id or not self.origin or not self.destination:
            raise ValueError("agent id and endpoints must be nonempty")
        if self.origin == self.destination:
            raise ValueError("agent origin and destination must differ")
        if not self.actions:
            raise ValueError(f"agent {self.agent_id!r} needs at least one action")
        names = [action.name for action in self.actions]
        if len(names) != len(set(names)):
            raise ValueError(f"agent {self.agent_id!r} has duplicate action names")


class NetworkCongestionGame:
    """Atomic congestion game with efficient profile and deviation evaluation."""

    def __init__(
        self,
        edges: Sequence[EdgeSpec],
        agents: Sequence[AgentSpec],
        toll_policy: TollPolicy | None = None,
        *,
        name: str = "congestion-game",
    ) -> None:
        if not edges:
            raise ValueError("a game needs at least one edge")
        if not agents:
            raise ValueError("a game needs at least one agent")
        self.name = name
        self.edges = tuple(edges)
        self.agents = tuple(agents)
        self.toll_policy: TollPolicy = toll_policy or NoToll()
        self._edge_index = {edge.edge_id: index for index, edge in enumerate(self.edges)}
        if len(self._edge_index) != len(self.edges):
            raise ValueError("edge identifiers must be unique")
        agent_ids = [agent.agent_id for agent in self.agents]
        if len(agent_ids) != len(set(agent_ids)):
            raise ValueError("agent identifiers must be unique")
        try:
            self._action_edges = tuple(
                tuple(
                    tuple(self._edge_index[edge_id] for edge_id in action.edges)
                    for action in agent.actions
                )
                for agent in self.agents
            )
        except KeyError as error:
            raise ValueError(f"path references unknown edge id {error.args[0]!r}") from error
        self._validate_paths()

    @property
    def population(self) -> int:
        """Number of agents."""

        return len(self.agents)

    @property
    def action_counts(self) -> tuple[int, ...]:
        """Number of actions available to each agent."""

        return tuple(len(agent.actions) for agent in self.agents)

    @property
    def profile_count(self) -> int:
        """Size of the pure action-profile space."""

        return prod(self.action_counts)

    @property
    def is_tolled(self) -> bool:
        """Whether agents pay a nonzero-policy toll."""

        return not isinstance(self.toll_policy, NoToll)

    def with_toll_policy(self, toll_policy: TollPolicy) -> NetworkCongestionGame:
        """Return an equivalent game with another perceived-cost policy."""

        return NetworkCongestionGame(self.edges, self.agents, toll_policy, name=self.name)

    def _validate_paths(self) -> None:
        for agent_index, agent in enumerate(self.agents):
            for action_index, action in enumerate(agent.actions):
                path_edges = [self.edges[index] for index in self._action_edges[agent_index][action_index]]
                if path_edges[0].source != agent.origin or path_edges[-1].target != agent.destination:
                    raise ValueError(
                        f"action {action.name!r} does not connect {agent.origin!r} to {agent.destination!r}"
                    )
                for left, right in pairwise(path_edges):
                    if left.target != right.source:
                        raise ValueError(f"action {action.name!r} is not a continuous directed path")

    def validate_profile(self, profile: Sequence[int]) -> Profile:
        """Validate and canonicalize a pure action profile."""

        if len(profile) != self.population:
            raise ValueError(f"profile has {len(profile)} actions; expected {self.population}")
        canonical_values: list[int] = []
        for agent_index, raw_action in enumerate(profile):
            if isinstance(raw_action, (bool, np.bool_)):
                raise ValueError(f"action for agent {agent_index} must be an integer index")
            try:
                action = integer_index(raw_action)
            except TypeError as error:
                raise ValueError(
                    f"action for agent {agent_index} must be an integer index"
                ) from error
            if action < 0 or action >= self.action_counts[agent_index]:
                raise ValueError(f"invalid action {action} for agent {agent_index}")
            canonical_values.append(action)
        return tuple(canonical_values)

    def edge_loads(self, profile: Sequence[int]) -> IntArray:
        """Return ``n_e(a)`` for every edge."""

        canonical = self.validate_profile(profile)
        loads = np.zeros(len(self.edges), dtype=np.int64)
        for agent_index, action in enumerate(canonical):
            for edge_index in self._action_edges[agent_index][action]:
                loads[edge_index] += 1
        return loads

    def edge_latency(self, edge_index: int, load: int) -> float:
        """Return true latency for one edge and load."""

        return self.edges[edge_index].latency.value(load, self.population)

    def edge_toll(self, edge_index: int, load: int) -> float:
        """Return per-user toll for one edge and load."""

        return self.toll_policy.toll(self.edges[edge_index].latency, load, self.population)

    def edge_generalized_cost(self, edge_index: int, load: int) -> float:
        """Return latency plus toll for one edge and load."""

        return self.edge_latency(edge_index, load) + self.edge_toll(edge_index, load)

    def profile_costs(self, profile: Sequence[int]) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return per-agent true latency, toll payment, and generalized cost."""

        canonical = self.validate_profile(profile)
        loads = self.edge_loads(canonical)
        true = np.zeros(self.population, dtype=np.float64)
        toll = np.zeros(self.population, dtype=np.float64)
        for agent_index, action in enumerate(canonical):
            for edge_index in self._action_edges[agent_index][action]:
                load = int(loads[edge_index])
                true[agent_index] += self.edge_latency(edge_index, load)
                toll[agent_index] += self.edge_toll(edge_index, load)
        return true, toll, true + toll

    def counterfactual_cost(
        self, agent_index: int, action: int, profile: Sequence[int]
    ) -> tuple[float, float, float]:
        """Evaluate one unilateral deviation holding opponents fixed."""

        canonical = self.validate_profile(profile)
        if agent_index < 0 or agent_index >= self.population:
            raise IndexError("agent index out of range")
        if action < 0 or action >= self.action_counts[agent_index]:
            raise ValueError(f"invalid action {action} for agent {agent_index}")
        loads = self.edge_loads(canonical)
        for edge_index in self._action_edges[agent_index][canonical[agent_index]]:
            loads[edge_index] -= 1
        true = 0.0
        toll = 0.0
        for edge_index in self._action_edges[agent_index][action]:
            resulting_load = int(loads[edge_index] + 1)
            true += self.edge_latency(edge_index, resulting_load)
            toll += self.edge_toll(edge_index, resulting_load)
        return true, toll, true + toll

    def counterfactual_costs(self, agent_index: int, profile: Sequence[int]) -> FloatArray:
        """Return generalized costs of every action for one agent."""

        return np.asarray(
            [
                self.counterfactual_cost(agent_index, action, profile)[2]
                for action in range(self.action_counts[agent_index])
            ],
            dtype=np.float64,
        )

    def social_latency(self, profile: Sequence[int]) -> float:
        """Return total true latency ``SC(a)``; tolls are excluded."""

        loads = self.edge_loads(profile)
        return float(
            sum(int(load) * self.edge_latency(edge_index, int(load)) for edge_index, load in enumerate(loads))
        )

    def total_toll_revenue(self, profile: Sequence[int]) -> float:
        """Return total toll transfers, separately from social latency."""

        loads = self.edge_loads(profile)
        return float(
            sum(int(load) * self.edge_toll(edge_index, int(load)) for edge_index, load in enumerate(loads))
        )

    def rosenthal_potential(self, profile: Sequence[int]) -> float:
        """Return Rosenthal's untolled potential."""

        loads = self.edge_loads(profile)
        return float(
            sum(
                self.edge_latency(edge_index, unit)
                for edge_index, load in enumerate(loads)
                for unit in range(1, int(load) + 1)
            )
        )

    def rosental_potential(self, profile: Sequence[int]) -> float:
        """Backward-compatible alias for :meth:`rosenthal_potential`."""

        return self.rosenthal_potential(profile)

    def perceived_potential(self, profile: Sequence[int]) -> float:
        """Return the exact potential induced by generalized edge costs."""

        loads = self.edge_loads(profile)
        return float(
            sum(
                self.edge_generalized_cost(edge_index, unit)
                for edge_index, load in enumerate(loads)
                for unit in range(1, int(load) + 1)
            )
        )

    def exploitability(self, profile: Sequence[int], *, tolerance: float = 1e-12) -> float:
        """Return maximum unilateral generalized-cost improvement."""

        canonical = self.validate_profile(profile)
        generalized = self.profile_costs(canonical)[2]
        gain = max(
            float(generalized[agent_index] - np.min(self.counterfactual_costs(agent_index, canonical)))
            for agent_index in range(self.population)
        )
        return 0.0 if abs(gain) <= tolerance else max(0.0, gain)

    def is_pure_nash(self, profile: Sequence[int], *, tolerance: float = 1e-9) -> bool:
        """Whether the profile is a perceived-cost pure Nash equilibrium."""

        return self.exploitability(profile, tolerance=tolerance) <= tolerance

    def action_edge_indices(self, agent_index: int, action: int) -> tuple[int, ...]:
        """Expose an immutable action-to-edge mapping for algorithms."""

        return self._action_edges[agent_index][action]

    def profile_from_names(self, names: Sequence[str]) -> Profile:
        """Create a profile from per-agent action names."""

        if len(names) != self.population:
            raise ValueError("one action name is required per agent")
        profile: list[int] = []
        for agent, name in zip(self.agents, names, strict=True):
            matches = [
                index for index, action in enumerate(agent.actions) if action.name == name
            ]
            if not matches:
                raise ValueError(
                    f"unknown action name {name!r} for agent {agent.agent_id!r}"
                )
            profile.append(matches[0])
        return tuple(profile)

    def load_dict(self, profile: Sequence[int]) -> dict[str, int]:
        """Return edge loads keyed by public edge identifiers."""

        loads = self.edge_loads(profile)
        return {edge.edge_id: int(loads[index]) for index, edge in enumerate(self.edges)}

    def profile_action_names(self, profile: Sequence[int]) -> tuple[str, ...]:
        """Return action names for a profile."""

        canonical = self.validate_profile(profile)
        return tuple(self.agents[index].actions[action].name for index, action in enumerate(canonical))

    def all_action_edges(self) -> Iterable[tuple[int, int, tuple[int, ...]]]:
        """Iterate over agent/action/edge-index triples."""

        for agent_index, actions in enumerate(self._action_edges):
            for action_index, edge_indices in enumerate(actions):
                yield agent_index, action_index, edge_indices

    def to_dict(self) -> dict[str, object]:
        """Return a human-readable structural description."""

        return {
            "name": self.name,
            "population": self.population,
            "toll_policy": self.toll_policy.name,
            "edges": [
                {
                    "id": edge.edge_id,
                    "source": edge.source,
                    "target": edge.target,
                    "latency": edge.latency.to_dict(),
                }
                for edge in self.edges
            ],
            "agents": [
                {
                    "id": agent.agent_id,
                    "origin": agent.origin,
                    "destination": agent.destination,
                    "actions": [
                        {"name": action.name, "edges": list(action.edges)} for action in agent.actions
                    ],
                }
                for agent in self.agents
            ],
        }
