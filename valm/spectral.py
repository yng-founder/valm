"""Magnetic graph spectra and relation-aware wave interference."""

from __future__ import annotations

from math import cos, exp, isfinite, pi
from typing import Iterable

import networkx as nx
import numpy as np

_RELATION_SIGN = {
    "GENERATES": 1.0,
    "TRANSFORMS": 1.0,
    "ABSORBS": 1.0,
    "DESTROYS": -1.0,
    "BLOCKS": -1.0,
    "COMPRESSES": -1.0,
}


def _validate_q(q: float) -> None:
    if not isinstance(q, (int, float)) or isinstance(q, bool) or not isfinite(q):
        raise ValueError("q must be a finite number in [0, 0.5]")
    if not 0.0 <= q <= 0.5:
        raise ValueError("q must be in [0, 0.5]")


def _edge_rows(
    graph: nx.DiGraph | nx.MultiDiGraph,
) -> Iterable[tuple[object, object, dict]]:
    if graph.is_multigraph():
        return (
            (source, target, data)
            for source, target, _, data in graph.edges(keys=True, data=True)
        )
    return graph.edges(data=True)


def _relation_weight(data: dict) -> float:
    relation = data.get("relation", "GENERATES")
    if not isinstance(relation, str) or relation not in _RELATION_SIGN:
        raise ValueError(f"Unsupported relation operator: {relation!r}")
    weight = data.get("weight", _RELATION_SIGN[relation])
    if (
        not isinstance(weight, (int, float))
        or isinstance(weight, bool)
        or not isfinite(weight)
    ):
        raise ValueError("Graph edge weights must be finite numbers")
    return float(weight) * _RELATION_SIGN[relation]


def magnetic_laplacian_spectrum(
    G: nx.DiGraph,
    q: float = 0.25,
    top_k: int = 8,
) -> np.ndarray:
    """Return a fixed-length, permutation-invariant magnetic Laplacian spectrum.

    The magnetic phase follows directed edges with flux ``2*pi*q``. Signed
    operator weights affect the Hermitian adjacency; isolated vertices have
    zero Laplacian eigenvalues.
    """
    _validate_q(q)
    if not isinstance(G, (nx.DiGraph, nx.MultiDiGraph)):
        raise TypeError("G must be a directed NetworkX graph")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    node_count = G.number_of_nodes()
    if node_count == 0:
        return np.zeros(top_k, dtype=np.float64)

    nodes = list(G.nodes)
    indices = {node: index for index, node in enumerate(nodes)}
    magnetic_adjacency = np.zeros((node_count, node_count), dtype=np.complex128)
    flux = 2.0 * pi * q
    for source, target, data in _edge_rows(G):
        weight = _relation_weight(data)
        i, j = indices[source], indices[target]
        magnetic_adjacency[i, j] += weight * np.exp(1j * flux)
        magnetic_adjacency[j, i] += weight * np.exp(-1j * flux)

    degrees = np.sum(np.abs(magnetic_adjacency), axis=1)
    inverse_root = np.zeros_like(degrees, dtype=np.float64)
    nonisolated = degrees > 0.0
    inverse_root[nonisolated] = 1.0 / np.sqrt(degrees[nonisolated])
    normalized = (
        inverse_root[:, np.newaxis]
        * magnetic_adjacency
        * inverse_root[np.newaxis, :]
    )
    laplacian = np.diag(nonisolated.astype(np.float64)) - normalized
    eigenvalues = np.clip(np.linalg.eigvalsh(laplacian).real, 0.0, 2.0)
    source_positions = np.linspace(0.0, 1.0, num=eigenvalues.size)
    target_positions = np.linspace(0.0, 1.0, num=top_k)
    return np.interp(target_positions, source_positions, eigenvalues)


def compute_auto_phase(relations: list[str]) -> float:
    """Map canonical expansive and destructive operators to phase in [0, pi]."""
    if not isinstance(relations, list):
        raise TypeError("relations must be a list of canonical operators")
    if not relations:
        return 0.0
    for relation in relations:
        if not isinstance(relation, str) or relation not in _RELATION_SIGN:
            raise ValueError(f"Unsupported relation operator: {relation!r}")
    tension = sum(_RELATION_SIGN[relation] < 0 for relation in relations)
    return pi * tension / len(relations)


def _unit_vector(
    vector: np.ndarray | None,
    fallback_dimension: int,
) -> np.ndarray:
    if vector is None:
        dimension = max(1, fallback_dimension)
        return np.full(dimension, 1.0 / np.sqrt(dimension), dtype=np.float64)
    result = np.asarray(vector, dtype=np.float64)
    if result.ndim != 1 or result.size == 0 or not np.isfinite(result).all():
        raise ValueError("Embeddings must be finite non-empty one-dimensional vectors")
    norm = float(np.linalg.norm(result))
    if norm == 0.0:
        return np.zeros_like(result)
    return result / norm


def valm_interference(
    v_in: np.ndarray | None,
    G_in: nx.DiGraph,
    rel_in: list[str],
    v_k: np.ndarray | None,
    G_k: nx.DiGraph,
    rel_k: list[str],
    gamma: float = 5.0,
    q: float = 0.25,
) -> float:
    """Compute signed embedding, spectrum, and operator-phase overlap."""
    if not isinstance(gamma, (int, float)) or isinstance(gamma, bool):
        raise ValueError("gamma must be finite and non-negative")
    if not isfinite(gamma) or gamma < 0.0:
        raise ValueError("gamma must be finite and non-negative")
    _validate_q(q)
    fallback_dimension = max(
        1,
        v_in.size if isinstance(v_in, np.ndarray) else 0,
        v_k.size if isinstance(v_k, np.ndarray) else 0,
    )
    incoming = _unit_vector(v_in, fallback_dimension)
    candidate = _unit_vector(v_k, fallback_dimension)
    if incoming.size != candidate.size:
        raise ValueError("Embedding vectors must have matching dimensions")

    cosine_similarity = float(np.dot(incoming, candidate))
    incoming_spectrum = magnetic_laplacian_spectrum(G_in, q=q)
    candidate_spectrum = magnetic_laplacian_spectrum(G_k, q=q)
    spectral_distance = float(
        np.linalg.norm(incoming_spectrum - candidate_spectrum)
    )
    phase_delta = compute_auto_phase(rel_in) - compute_auto_phase(rel_k)
    return (
        cosine_similarity
        * exp(-gamma * spectral_distance)
        * cos(phase_delta)
    )


__all__ = [
    "compute_auto_phase",
    "magnetic_laplacian_spectrum",
    "valm_interference",
]
