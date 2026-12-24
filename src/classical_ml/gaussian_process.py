"""Gaussian-process regression with learned kernel settings. Mathematics: docs/gaussian_process.md"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_solve, cholesky, solve_triangular

from .optimisers import lbfgs

Array = NDArray[np.float64]


class Smooth:
    """Nearby inputs give similar outputs. Settings: height, length."""

    names = ("height", "length")

    def __call__(self, a: Array, b: Array, log_settings: Array) -> tuple[Array, list[Array]]:
        """The covariance and its derivative for each log setting."""
        height, length = np.exp(log_settings)
        d2 = (a[:, None] - b[None]) ** 2 / length**2
        k = height**2 * np.exp(-d2 / 2)
        return k, [2 * k, k * d2]


class Seasonal:
    """A pattern with a fixed period that may change slowly. Settings: height, roughness length, memory."""

    names = ("height", "length", "memory")

    def __init__(self, period: float) -> None:
        self.period = period

    def __call__(self, a: Array, b: Array, log_settings: Array) -> tuple[Array, list[Array]]:
        height, length, memory = np.exp(log_settings)
        d = a[:, None] - b[None]
        wave, drift = 4 * np.sin(np.pi * d / self.period) ** 2 / length**2, d**2 / memory**2
        k = height**2 * np.exp(-wave / 2 - drift / 2)
        return k, [2 * k, k * wave, k * drift]


class GaussianProcess:
    """One input. The kernels are added together, and independent noise is added to the data."""

    def __init__(
        self, kernels: Sequence[Smooth | Seasonal], settings: Sequence[Sequence[float]], noise: float
    ) -> None:
        self.kernels = kernels
        self.log_settings = np.log(np.array([v for s in settings for v in s] + [noise], dtype=float))

    def _covariance(self, a: Array, b: Array, log_settings: Array) -> tuple[Array, list[Array]]:
        total, grads, i = np.zeros((len(a), len(b))), [], 0
        for kernel in self.kernels:
            k, g = kernel(a, b, log_settings[i : i + len(kernel.names)])
            total, i = total + k, i + len(kernel.names)
            grads += g
        return total, grads

    def log_likelihood(self, x: Array, y: Array, log_settings: Array) -> tuple[float, Array]:
        """How well the settings explain the data, and the slope for each log setting."""
        k, grads = self._covariance(x, x, log_settings)
        noise = np.exp(2 * log_settings[-1]) * np.eye(len(x))
        try:
            low = cholesky(k + noise, lower=True)
        except np.linalg.LinAlgError:
            return -np.inf, np.zeros_like(log_settings)
        alpha = cho_solve((low, True), y)
        value = -0.5 * y @ alpha - np.log(np.diag(low)).sum() - 0.5 * len(x) * np.log(2 * np.pi)
        pull = np.outer(alpha, alpha) - cho_solve((low, True), np.eye(len(x)))
        return float(value), np.array([0.5 * np.sum(pull * g) for g in [*grads, 2 * noise]])

    def fit(self, x: Array, y: Array, *, learn: bool = True, tol: float = 1e-3) -> GaussianProcess:
        self.x, self.mean = x, float(y.mean())
        centred = y - self.mean
        if learn:

            def f(s: Array) -> tuple[float, Array]:
                value, grad = self.log_likelihood(x, centred, s)
                return -value, -grad

            self.log_settings = lbfgs(f, self.log_settings, tol=tol, max_steps=200).x
        k, _ = self._covariance(x, x, self.log_settings)
        self._low = cholesky(k + np.exp(2 * self.log_settings[-1]) * np.eye(len(x)), lower=True)
        self._alpha = cho_solve((self._low, True), centred)
        return self

    def predict(self, x: Array) -> tuple[Array, Array]:
        """The mean and the standard deviation of a new measurement, noise included."""
        k, _ = self._covariance(x, self.x, self.log_settings)
        v = solve_triangular(self._low, k.T, lower=True)
        i, prior = 0, np.exp(2 * self.log_settings[-1])
        for kernel in self.kernels:
            prior, i = prior + np.exp(2 * self.log_settings[i]), i + len(kernel.names)
        return self.mean + k @ self._alpha, np.sqrt(np.maximum(prior - (v**2).sum(0), 0))
