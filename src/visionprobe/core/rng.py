"""Deterministic seeding helpers.

Every random decision in VisionProbe flows from :func:`derive_seed`, which hashes a tuple of
labels. No module touches the global ``random`` or ``numpy.random`` state.
"""
from __future__ import annotations

import hashlib
import random
from typing import Any

import numpy as np


def derive_seed(*parts: Any) -> int:
    """Hash ``parts`` into a 63-bit integer seed (stable across platforms/processes)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") & ((1 << 63) - 1)


def make_rng(*parts: Any) -> random.Random:
    """Return a stdlib Mersenne-Twister RNG seeded from ``parts``."""
    return random.Random(derive_seed(*parts))


def make_np_rng(*parts: Any) -> np.random.Generator:
    """Return a numpy PCG64 generator seeded from ``parts``."""
    return np.random.default_rng(derive_seed(*parts))
