"""The local-level model: a hidden level that wanders, measured with noise. Mathematics: docs/kalman.md"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .optimisers import lbfgs

Array = NDArray[np.float64]


@dataclass
class Filtered:
    predicted: Array  # expected level before seeing each value
    predicted_var: Array
    level: Array  # expected level after seeing it
    level_var: Array
    log_likelihood: float


class LocalLevel:
    """``noise`` is the variance of the measurement, ``drift`` the variance of the yearly change in level."""

    def __init__(self, noise: float = 1.0, drift: float = 1.0) -> None:
        self.noise, self.drift = noise, drift

    def filter(self, y: Array) -> Filtered:
        """Go forward once. The first value sets the level, because nothing is known before it.

        Missing values (nan) are allowed: the level stays, and its uncertainty grows.
        """
        n = len(y)
        a, p, m, v = (np.empty(n) for _ in range(4))
        start = int(np.flatnonzero(~np.isnan(y))[0])
        a[: start + 1] = p[: start + 1] = np.nan
        m[:start] = v[:start] = np.nan
        m[start], v[start], total = y[start], self.noise, 0.0
        for t in range(start + 1, n):
            a[t], p[t] = m[t - 1], v[t - 1] + self.drift
            if np.isnan(y[t]):
                m[t], v[t] = a[t], p[t]
                continue
            surprise, spread = y[t] - a[t], p[t] + self.noise
            gain = p[t] / spread
            m[t], v[t] = a[t] + gain * surprise, p[t] * (1 - gain)
            total -= 0.5 * (np.log(2 * np.pi * spread) + surprise**2 / spread)
        return Filtered(a, p, m, v, float(total))

    def smooth(self, y: Array) -> tuple[Array, Array]:
        """The level at each time given the whole series, and its variance."""
        f = self.filter(y)
        level, var = f.level.copy(), f.level_var.copy()
        for t in range(len(y) - 2, -1, -1):
            if np.isnan(f.level[t]):
                level[t], var[t] = level[t + 1], var[t + 1] + self.drift
                continue
            back = f.level_var[t] / f.predicted_var[t + 1]
            level[t] += back * (level[t + 1] - f.predicted[t + 1])
            var[t] += back**2 * (var[t + 1] - f.predicted_var[t + 1])
        return level, var

    def forecast(self, y: Array, steps: int) -> tuple[Array, Array]:
        """The expected next values and their variances, measurement noise included."""
        f = self.filter(y)
        ahead = np.arange(1, steps + 1)
        return np.full(steps, f.level[-1]), f.level_var[-1] + ahead * self.drift + self.noise

    def fit(self, y: Array) -> LocalLevel:
        """Choose both variances by maximum likelihood."""
        scale = float(np.nanvar(y))

        def f(s: Array) -> tuple[float, Array]:
            def value(q: Array) -> float:
                noise, drift = np.exp(q) * scale
                return -LocalLevel(noise, drift).filter(y).log_likelihood

            step = 1e-5 * np.eye(2)
            return value(s), np.array([(value(s + e) - value(s - e)) / 2e-5 for e in step])

        best = lbfgs(f, np.log(np.array([0.5, 0.1])), tol=1e-5, max_steps=100).x
        self.noise, self.drift = (float(v) for v in np.exp(best) * scale)
        return self
