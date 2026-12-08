"""Deterministic, dependency-light text embeddings for VALM cartridges."""

from __future__ import annotations

import hashlib
import re

import numpy as np

from .cartridge import Cartridge
from .engine import Step


def hash_text_embedding(text: str, dim: int = 64) -> np.ndarray:
    """Return a normalized, deterministic word and character n-gram vector."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(dim, int) or isinstance(dim, bool) or dim < 1:
        raise ValueError("dim must be a positive integer")

    tokens = re.findall(r"\w+", text.casefold())
    vector = np.zeros(dim, dtype=np.float64)
    features: list[tuple[str, float]] = []
    for token in tokens:
        features.append((f"w:{token}", 1.5))
        bounded = f"^{token}$"
        for size in range(2, 6):
            features.extend(
                (f"c:{bounded[index:index + size]}", 1.0)
                for index in range(len(bounded) - size + 1)
            )
    for size in (2, 3):
        features.extend(
            ("n:" + " ".join(tokens[index:index + size]), 1.25)
            for index in range(len(tokens) - size + 1)
        )

    for feature, weight in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign * weight

    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm
    return vector


def cartridge_with_embeddings(cartridge: Cartridge, dim: int = 64) -> Cartridge:
    """Return a cartridge with hashed text embeddings for steps lacking one."""
    if not isinstance(cartridge, Cartridge):
        raise TypeError("cartridge must be a Cartridge")
    if not isinstance(dim, int) or isinstance(dim, bool) or dim < 1:
        raise ValueError("dim must be a positive integer")
    steps = []
    for step in cartridge.steps:
        metadata = dict(step.metadata)
        if "embedding" not in metadata:
            text = f"{step.source} {step.action} {step.target} {step.relation}"
            metadata["embedding"] = hash_text_embedding(text, dim=dim)
        steps.append(
            Step(
                source=step.source,
                action=step.action,
                target=step.target,
                relation=step.relation,
                constraints=step.constraints,
                metadata=metadata,
                effects=step.effects,
                cost=step.cost,
            )
        )
    return Cartridge(name=cartridge.name, steps=tuple(steps))


__all__ = ["cartridge_with_embeddings", "hash_text_embedding"]
