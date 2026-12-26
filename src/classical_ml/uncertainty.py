"""How sure may a method be? Bands that hold what they promise, and probabilities that mean what they say."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from .logistic import LogisticRegression

Array = NDArray[np.float64]


def conformal_width(errors: Array, level: float) -> float:
    """The distance that holds a new error with at least probability ``level``.

    The errors must come from data that the method has not learned from, in the same way as the new one.
    """
    ordered = np.sort(np.abs(errors))
    rank = int(np.ceil((len(ordered) + 1) * level))
    return float(ordered[rank - 1]) if rank <= len(ordered) else float("inf")


def track(errors: Array, level: float, start: float, rate: float = 1.0) -> Array:
    """The width for each step, corrected after every miss and every hit. Nothing is assumed about the errors.

    A miss widens the band by ``rate * level``, a hit narrows it by ``rate * (1 - level)``. In the long run the
    share of hits has to become ``level``, because otherwise the width would grow or shrink for ever.
    """
    widths = np.empty(len(errors))
    width = start
    for i, error in enumerate(np.abs(errors)):
        widths[i] = width
        width += rate * (level if error > width else level - 1)
    return widths


def coverage(truth: Array, centre: Array, width: Array | float) -> float:
    """The share of values inside the band."""
    return float((np.abs(truth - centre) <= width).mean())


def platt(scores: Array, y: NDArray[np.integer]) -> Callable[[Array], Array]:
    """Learn two numbers that turn a score into a probability."""
    model = LogisticRegression(penalty=1e-6).fit(scores[:, None], y)
    return lambda new: model.predict_proba(new[:, None])


def isotonic(scores: Array, y: NDArray[np.integer]) -> Callable[[Array], Array]:
    """The best probabilities that never fall when the score rises, by merging neighbours that are out of order."""
    order = np.argsort(scores, kind="stable")
    x, first = np.unique(scores[order], return_index=True)
    total = np.add.reduceat(y[order].astype(float), first)
    count = np.diff(np.append(first, len(y))).astype(float)
    blocks: list[tuple[float, float, int]] = []  # sum, count, number of different scores
    for t, c in zip(total, count, strict=True):
        width = 1
        while blocks and blocks[-1][0] * c >= t * blocks[-1][1]:
            before = blocks.pop()
            t, c, width = t + before[0], c + before[1], width + before[2]
        blocks.append((t, c, width))
    fitted = np.concatenate([np.full(w, t / c) for t, c, w in blocks])
    return lambda new: np.interp(new, x, fitted)


def calibration_error(p: Array, y: NDArray[np.integer], bins: int = 10) -> float:
    """Average distance between what is said and what happens, over groups with similar probabilities."""
    group = np.minimum((p * bins).astype(int), bins - 1)
    gaps = [
        abs(float(p[group == b].mean() - y[group == b].mean())) * (group == b).mean()
        for b in np.unique(group)
    ]
    return float(sum(gaps))


def brier(p: Array, y: NDArray[np.integer]) -> float:
    """Squared error of a probability. It falls when probabilities get sharper or more honest."""
    return float(((p - y) ** 2).mean())
