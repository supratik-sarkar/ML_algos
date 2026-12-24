"""Three ways down a smooth convex function: gradient steps, L-BFGS and Newton. Mathematics: docs/logistic.md"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
ValueGrad = Callable[[Array], tuple[float, Array]]


@dataclass
class Result:
    x: Array
    value: float
    values: list[float] = field(default_factory=list)  # one per step, starting point included
    converged: bool = False


def _backtrack(f: ValueGrad, x: Array, value: float, grad: Array, step: Array) -> tuple[Array, float, Array]:
    """Halve the step until it brings a fair share of the promised decrease (Armijo's rule).

    Near the bottom the decrease is smaller than rounding error. There a flatter slope decides.
    """
    slope, t = float(grad @ step), 1.0
    while True:
        new = x + t * step
        new_value, new_grad = f(new)
        flat = abs(new_value - value) <= 1e-12 * abs(value) and abs(float(new_grad @ step)) <= abs(slope)
        if new_value <= value + 1e-4 * t * slope or flat or t < 1e-12:
            return new, new_value, new_grad
        t /= 2


def gradient_descent(
    f: ValueGrad, x: Array, rate: float, *, momentum: bool = False, tol: float = 1e-8, max_steps: int = 10_000
) -> Result:
    """Fixed steps against the gradient.

    ``momentum=True`` adds Nesterov's look-ahead, and drops the momentum when it points uphill.
    """
    ahead, t, (value, _) = x.copy(), 1.0, f(x)
    out = Result(x, value, [value])
    for _ in range(max_steps):
        _, grad = f(ahead)
        if np.abs(grad).max() < tol:
            out.converged = True
            break
        new = ahead - rate * grad
        if momentum and float(grad @ (new - x)) > 0:
            t = 1.0
        t_new = (1 + (1 + 4 * t * t) ** 0.5) / 2 if momentum else 1.0
        ahead = new + (t - 1) / t_new * (new - x)
        x, t = new, t_new
        out.values.append(f(x)[0])
    out.x, out.value = ahead if out.converged else x, f(ahead if out.converged else x)[0]
    return out


def lbfgs(f: ValueGrad, x: Array, *, memory: int = 10, tol: float = 1e-8, max_steps: int = 500) -> Result:
    """Newton-like steps built from the last few changes in position and gradient."""
    value, grad = f(x)
    out = Result(x, value, [value])
    pairs: deque[tuple[Array, Array, float]] = deque(maxlen=memory)
    for _ in range(max_steps):
        if np.abs(grad).max() < tol:
            out.converged = True
            break
        q, alphas = grad.copy(), []
        for s, y, rho in reversed(pairs):
            a = rho * float(s @ q)
            alphas.append(a)
            q -= a * y
        if pairs:
            s, y, rho = pairs[-1]
            q /= rho * float(y @ y)
        else:
            q /= max(1.0, float(np.linalg.norm(grad)))
        for (s, y, rho), a in zip(pairs, reversed(alphas), strict=True):
            q += (a - rho * float(y @ q)) * s
        new, value, new_grad = _backtrack(f, x, value, grad, -q)
        s, y = new - x, new_grad - grad
        if float(s @ y) > 1e-12 * float(np.linalg.norm(s) * np.linalg.norm(y)):
            pairs.append((s, y, 1 / float(s @ y)))
        x, grad = new, new_grad
        out.values.append(value)
    out.x, out.value = x, value
    return out


def newton(
    f: ValueGrad, hessian: Callable[[Array], Array], x: Array, *, tol: float = 1e-8, max_steps: int = 50
) -> Result:
    """Solve for the bottom of the local parabola, step there, repeat."""
    value, grad = f(x)
    out = Result(x, value, [value])
    for _ in range(max_steps):
        if np.abs(grad).max() < tol:
            out.converged = True
            break
        x, value, grad = _backtrack(f, x, value, grad, -np.linalg.solve(hessian(x), grad))
        out.values.append(value)
    out.x, out.value = x, value
    return out
