"""Tiny numpy MLP utilities (no torch needed to *evaluate* a network)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .serialize import State


def mlp_spec(layers: List[int]) -> Dict[str, Tuple[int, ...]]:
    spec: Dict[str, Tuple[int, ...]] = {}
    for i, (a, b) in enumerate(zip(layers[:-1], layers[1:]), start=1):
        spec[f"W{i}"] = (b, a)  # rows = output units
        spec[f"b{i}"] = (b,)
    return spec


def mlp_forward(state: State, x: np.ndarray) -> np.ndarray:
    n = len([k for k in state if k.startswith("W")])
    h = np.asarray(x, dtype=np.float64)
    for i in range(1, n + 1):
        h = h @ state[f"W{i}"].T + state[f"b{i}"]
        if i < n:
            h = np.maximum(h, 0.0)
    return h


def init_mlp(layers: List[int], rng: np.random.Generator, scale: float | None = None) -> State:
    st: State = {}
    for i, (a, b) in enumerate(zip(layers[:-1], layers[1:]), start=1):
        s = scale if scale is not None else np.sqrt(2.0 / a)
        st[f"W{i}"] = rng.normal(0, s, size=(b, a))
        st[f"b{i}"] = np.zeros(b)
    return st
