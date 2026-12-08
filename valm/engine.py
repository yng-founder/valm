"""Constraint-aware paths and simple structural analogies."""

from __future__ import annotations

from dataclasses import dataclass, field
from heapq import heappop, heappush
from math import isfinite
from typing import Iterable, Mapping

import networkx as nx
import numpy as np

from .spectral import compute_auto_phase, valm_interference

ConstraintRange = tuple[float, float]
RELATIONS = frozenset(
    {
        "GENERATES",
        "TRANSFORMS",
        "ABSORBS",
        "DESTROYS",
        "BLOCKS",
        "COMPRESSES",
    }
)


def _validate_range(name: str, bounds: object) -> ConstraintRange:
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError(f"Constraint {name!r} must be a (minimum, maximum) pair")
    low, high = bounds
    if (
        not isinstance(low, (int, float))
        or isinstance(low, bool)
        or not isinstance(high, (int, float))
        or isinstance(high, bool)
        or not isfinite(low)
        or not isfinite(high)
        or low > high
    ):
        raise ValueError(f"Constraint {name!r} must have finite ordered bounds")
    return float(low), float(high)


def _normalize_constraints(
    constraints: Mapping[str, object] | None,
) -> dict[str, ConstraintRange]:
    if constraints is None:
        return {}
    if not isinstance(constraints, Mapping):
        raise ValueError("constraints must be a mapping")
    normalized = {}
    for name, bounds in constraints.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Constraint names must be non-empty strings")
        normalized[name] = _validate_range(name, bounds)
    return normalized


def _normalize_effects(effects: Mapping[str, object] | None) -> dict[str, float]:
    if effects is None:
        return {}
    if not isinstance(effects, Mapping):
        raise ValueError("effects must be a mapping")
    normalized = {}
    for name, value in effects.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not isfinite(value)
        ):
            raise ValueError("Effects must map non-empty names to finite numbers")
        normalized[name] = float(value)
    return normalized


@dataclass(frozen=True)
class Step:
    """A directed transition and the numeric ranges under which it can operate."""

    source: str
    action: str
    target: str
    relation: str = "TRANSFORMS"
    constraints: dict[str, ConstraintRange] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    effects: dict[str, float] = field(default_factory=dict)
    cost: float = 1.0

    def __post_init__(self) -> None:
        for field_name in ("source", "action", "target"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
            object.__setattr__(self, field_name, value.strip())
        if not isinstance(self.relation, str) or self.relation not in RELATIONS:
            raise ValueError(
                f"relation must be one of {', '.join(sorted(RELATIONS))}"
            )
        object.__setattr__(
            self, "constraints", _normalize_constraints(self.constraints)
        )
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dictionary")
        object.__setattr__(self, "metadata", dict(self.metadata))
        object.__setattr__(self, "effects", _normalize_effects(self.effects))
        if (
            not isinstance(self.cost, (int, float))
            or isinstance(self.cost, bool)
            or not isfinite(self.cost)
            or self.cost < 0.0
        ):
            raise ValueError("cost must be a finite non-negative number")
        object.__setattr__(self, "cost", float(self.cost))


class UniversalEngine:
    """Store transitions and find chains with a common feasible operating window."""

    def __init__(self, steps: Iterable[Step] = ()) -> None:
        self.graph = nx.MultiDiGraph()
        self.cartridges: dict[str, tuple[Step, ...]] = {}
        self._manual_steps: tuple[Step, ...] = ()
        initial_steps = tuple(steps)
        if initial_steps:
            self.add_steps(initial_steps)

    def _rebuild_graph(self) -> None:
        graph = nx.MultiDiGraph()
        for steps in (*self.cartridges.values(), self._manual_steps):
            for step in steps:
                graph.add_edge(
                    step.source,
                    step.target,
                    action=step.action,
                    relation=step.relation,
                    weight=1.0,
                    constraints=step.constraints,
                    metadata=step.metadata,
                    step=step,
                )
        self.graph = graph

    def add_steps(self, steps: Iterable[Step]) -> None:
        """Add transitions directly to the engine, outside any cartridge."""
        additions = tuple(steps)
        if any(not isinstance(step, Step) for step in additions):
            raise TypeError("add_steps expects Step instances")
        self._manual_steps += additions
        self._rebuild_graph()

    def load_cartridge(self, cartridge: object) -> None:
        """Load a Cartridge without coupling the engine to its file format."""
        from .cartridge import Cartridge

        if not isinstance(cartridge, Cartridge):
            raise TypeError("load_cartridge expects a Cartridge")
        self.cartridges[cartridge.name] = tuple(cartridge.steps)
        self._rebuild_graph()

    @staticmethod
    def _path_window(
        steps: tuple[Step, ...],
        required: Mapping[str, ConstraintRange],
    ) -> tuple[dict[str, ConstraintRange], dict[str, float]] | None:
        window: dict[str, ConstraintRange] = {}
        cumulative_effects: dict[str, float] = {}

        def intersect(name: str, bounds: ConstraintRange) -> bool:
            if name in window:
                low = max(window[name][0], bounds[0])
                high = min(window[name][1], bounds[1])
                if low > high:
                    return False
                window[name] = (low, high)
            else:
                window[name] = bounds
            return True

        for step in steps:
            for name, bounds in step.constraints.items():
                shift = cumulative_effects.get(name, 0.0)
                shifted = (bounds[0] - shift, bounds[1] - shift)
                if not intersect(name, shifted):
                    return None
            for name, bounds in required.items():
                shift = cumulative_effects.get(name, 0.0)
                shifted = (bounds[0] - shift, bounds[1] - shift)
                if not intersect(name, shifted):
                    return None
            for name, effect in step.effects.items():
                cumulative_effects[name] = (
                    cumulative_effects.get(name, 0.0) + effect
                )
        return window, cumulative_effects

    def find_paths(
        self,
        start: str,
        goal: str,
        max_steps: int = 4,
        required_constraints: Mapping[str, ConstraintRange] | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, object]]:
        """Return cost-ranked paths with state-adjusted feasible ranges."""
        if not isinstance(start, str) or not isinstance(goal, str):
            raise TypeError("start and goal must be strings")
        if (
            not isinstance(max_steps, int)
            or isinstance(max_steps, bool)
            or max_steps < 0
        ):
            raise ValueError("max_steps must be a non-negative integer")
        if top_k is not None and (
            not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0
        ):
            raise ValueError("top_k must be a non-negative integer or None")
        required = _normalize_constraints(required_constraints)
        if start == goal or start not in self.graph or goal not in self.graph:
            return []

        def result_for(
            path_steps: tuple[Step, ...],
        ) -> dict[str, object] | None:
            path_window = self._path_window(path_steps, required)
            if path_window is None:
                return None
            constraints, cumulative_effects = path_window
            return {
                "steps": path_steps,
                "constraints": constraints,
                "effects": cumulative_effects,
                "total_cost": sum(step.cost for step in path_steps),
            }

        if top_k is not None:
            if top_k == 0:
                return []
            frontier = [(0.0, 0, start, frozenset({start}), ())]
            sequence = 0
            matches = []
            while frontier and len(matches) < top_k:
                current_cost, _, node, visited, path_steps = heappop(frontier)
                if node == goal:
                    result = result_for(path_steps)
                    if result is not None:
                        matches.append(result)
                    continue
                if len(path_steps) >= max_steps:
                    continue
                for _, next_node, _, data in self.graph.out_edges(
                    node, keys=True, data=True
                ):
                    if next_node in visited:
                        continue
                    next_steps = (*path_steps, data["step"])
                    if self._path_window(next_steps, required) is None:
                        continue
                    sequence += 1
                    next_cost = current_cost + data["step"].cost
                    heappush(
                        frontier,
                        (
                            next_cost,
                            sequence,
                            next_node,
                            visited | {next_node},
                            next_steps,
                        ),
                    )
            return matches

        matches: list[tuple[int, dict[str, object]]] = []
        sequence = 0

        def walk(
            node: str,
            visited: frozenset[str],
            path_steps: tuple[Step, ...],
        ) -> None:
            nonlocal sequence
            if len(path_steps) >= max_steps:
                return
            for _, next_node, _, data in self.graph.out_edges(
                node, keys=True, data=True
            ):
                if next_node in visited:
                    continue
                next_steps = (*path_steps, data["step"])
                if self._path_window(next_steps, required) is None:
                    continue
                if next_node == goal:
                    result = result_for(next_steps)
                    if result is not None:
                        sequence += 1
                        matches.append((sequence, result))
                else:
                    walk(next_node, visited | {next_node}, next_steps)

        walk(start, frozenset({start}), ())
        matches.sort(key=lambda item: (item[1]["total_cost"], item[0]))
        return [result for _, result in matches]

    @staticmethod
    def _profile(steps: Iterable[Step]) -> tuple[float, ...]:
        graph = nx.MultiDiGraph()
        edge_count = 0
        for step in steps:
            graph.add_edge(step.source, step.target)
            edge_count += 1
        if not edge_count:
            return (0.0,) * 9
        in_degrees = [degree for _, degree in graph.in_degree()]
        out_degrees = [degree for _, degree in graph.out_degree()]
        node_count = max(1, graph.number_of_nodes())
        return (
            *(
                sum(degree == bucket for degree in in_degrees) / node_count
                for bucket in (0, 1)
            ),
            sum(degree >= 2 for degree in in_degrees) / node_count,
            *(
                sum(degree == bucket for degree in out_degrees) / node_count
                for bucket in (0, 1)
            ),
            sum(degree >= 2 for degree in out_degrees) / node_count,
            sum(degree >= 2 for degree in out_degrees) / edge_count,
            sum(degree >= 2 for degree in in_degrees) / edge_count,
            min(1.0, edge_count / max(1, node_count * (node_count - 1))),
        )

    @staticmethod
    def _spectral_graph(steps: Iterable[Step]) -> nx.MultiDiGraph:
        graph = nx.MultiDiGraph()
        for step in steps:
            graph.add_edge(
                step.source,
                step.target,
                relation=step.relation,
                weight=1.0,
            )
        return graph

    @staticmethod
    def _metadata_embedding(steps: Iterable[Step]) -> np.ndarray | None:
        vectors = [
            np.asarray(step.metadata["embedding"], dtype=np.float64)
            for step in steps
            if "embedding" in step.metadata
        ]
        if not vectors:
            return None
        if any(vector.ndim != 1 for vector in vectors):
            raise ValueError("Step metadata embeddings must be one-dimensional")
        if len({vector.size for vector in vectors}) != 1:
            raise ValueError("Step metadata embeddings must have matching dimensions")
        return np.mean(np.stack(vectors), axis=0)

    @classmethod
    def _steps_embedding(cls, steps: Iterable[Step]) -> np.ndarray | None:
        materialized = tuple(steps)
        embedding = cls._metadata_embedding(materialized)
        if embedding is not None:
            return embedding
        from .embeddings import hash_text_embedding

        return hash_text_embedding(
            " ".join(
                f"{step.source} {step.action} {step.target} {step.relation}"
                for step in materialized
            )
        )

    def find_analogies(
        self,
        query_steps: list[Step],
        query_vector: np.ndarray | None = None,
        gamma: float = 5.0,
        q: float = 0.25,
    ) -> list[dict[str, object]]:
        """Rank cartridges by graph shape and signed spectral resonance."""
        if not isinstance(query_steps, list) or any(
            not isinstance(step, Step) for step in query_steps
        ):
            raise TypeError("query_steps must be a list of Step instances")
        if not query_steps:
            return []
        if query_vector is None:
            query_vector = self._steps_embedding(query_steps)
        query = self._profile(query_steps)
        query_graph = self._spectral_graph(query_steps)
        query_relations = [step.relation for step in query_steps]
        analogies = []
        for name, steps in self.cartridges.items():
            if not steps:
                continue
            candidate = self._profile(steps)
            topology_similarity = max(
                0.0,
                1.0
                - sum(abs(left - right) for left, right in zip(query, candidate))
                / len(query),
            )
            candidate_graph = self._spectral_graph(steps)
            candidate_relations = [step.relation for step in steps]
            phase_in = compute_auto_phase(query_relations)
            phase_candidate = compute_auto_phase(candidate_relations)
            phase_cosine = float(np.cos(phase_in - phase_candidate))
            interference = valm_interference(
                query_vector,
                query_graph,
                query_relations,
                self._steps_embedding(steps),
                candidate_graph,
                candidate_relations,
                gamma=gamma,
                q=q,
            )
            analogies.append(
                {
                    "cartridge": name,
                    "similarity": topology_similarity,
                    "topology_similarity": topology_similarity,
                    "interference": interference,
                    "match_score": topology_similarity * abs(interference),
                    "phase_cosine": phase_cosine,
                    "contradiction": phase_cosine < 0.0,
                    "phase_in": phase_in,
                    "phase_candidate": phase_candidate,
                    "query_profile": query,
                    "cartridge_profile": candidate,
                }
            )
        return sorted(
            analogies,
            key=lambda result: (
                result["match_score"],
                result["topology_similarity"],
                result["cartridge"],
            ),
            reverse=True,
        )
