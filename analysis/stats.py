"""Paired percentile bootstrap matching the experiment scripts exactly.

Every script uses np.random.default_rng(seed=42) and draws index matrices of shape
(2000, n) with rng.integers(0, n, (2000, n)); the CI is np.quantile of the resampled
means at [0.025, 0.975]. Scripts differ only in how many draws they take and in what
order, so callers pass a `DrawStream` and consume draws in the script's order.
"""

from __future__ import annotations

import numpy as np

SEED = 42
RESAMPLES = 2000


class DrawStream:
    """Replays rng.integers(0, n, (2000, n)) draws from default_rng(seed) in order."""

    def __init__(self, n: int, seed: int = SEED):
        self.n = n
        self.rng = np.random.default_rng(seed)

    def next(self) -> np.ndarray:
        return self.rng.integers(0, self.n, size=(RESAMPLES, self.n))


def ci(values: np.ndarray, draws: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    return float(lo), float(hi)


def mean_ci(values: np.ndarray, draws: np.ndarray) -> tuple[float, float, float]:
    lo, hi = ci(values, draws)
    return float(np.mean(values)), lo, hi
