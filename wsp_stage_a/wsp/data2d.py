"""2D toy classification tasks on [-1, 1]^2 (label 1 / 0)."""
from __future__ import annotations

import numpy as np

TASKS = ["xor", "circle", "spiral", "sine"]


def label(task: str, X: np.ndarray) -> np.ndarray:
    x, y = X[:, 0], X[:, 1]
    if task == "xor":  # opposite quadrants share a label
        return (x * y > 0).astype(np.float64)
    if task == "circle":  # inside a disk of radius sqrt(0.5)
        return (x**2 + y**2 < 0.5).astype(np.float64)
    if task == "spiral":  # one-turn spiral band
        r, th = np.hypot(x, y), np.arctan2(y, x)
        return (np.cos(th - 2 * np.pi * 1.0 * r) > 0).astype(np.float64)
    if task == "sine":  # above / below y = 0.6 sin(3x)
        return (y > 0.6 * np.sin(3.0 * x)).astype(np.float64)
    raise KeyError(task)


def sample(task: str, n: int, rng: np.random.Generator):
    X = rng.uniform(-1, 1, size=(n, 2))
    return X, label(task, X)
