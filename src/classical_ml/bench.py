"""Run each method on a public data set, next to a standard library and a simple rule.

The data sets ship with scikit-learn and statsmodels, so nothing is downloaded.
"""

from __future__ import annotations

import platform
import statistics
import time
import warnings
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import scipy
import sklearn
import statsmodels
import statsmodels.api as sm
from numpy.typing import NDArray
from sklearn import datasets
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression as SkLogistic
from sklearn.linear_model import RidgeCV
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture as SkMixture
from sklearn.model_selection import train_test_split
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .boosting import GradientBoosting
from .gaussian_process import GaussianProcess, Seasonal, Smooth
from .kalman import LocalLevel
from .linear import Ridge
from .logistic import LogisticRegression
from .mixture import GaussianMixture, kmeans

Array = NDArray[np.float64]
Outcome = dict[str, Any]


def _ms(run: Callable[[], object], repeats: int = 7) -> float:
    """Median milliseconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(1000 * (time.perf_counter() - start))
    return round(statistics.median(times), 2)


def _standardise(x: Array) -> Array:
    return (x - x.mean(0)) / x.std(0)


def linear() -> Outcome:
    x, y = datasets.load_diabetes(return_X_y=True, scaled=False)
    x = _standardise(x)
    penalties = np.logspace(-2, 4, 61)
    fits = [Ridge(p).fit(x, y) for p in penalties]
    errors = [float(np.sqrt((m.leave_one_out_errors() ** 2).mean())) for m in fits]
    best = int(np.argmin(errors))

    def refit() -> list[float]:
        rows = np.arange(len(y))
        return [
            float(y[i] - Ridge(penalties[best]).fit(x[rows != i], y[rows != i]).predict(x[i])) for i in rows
        ]

    return {
        "data": "diabetes, 442 patients, 10 measurements (scikit-learn)",
        "best_penalty": float(penalties[best]),
        "penalty_chosen_by_scikit_learn": float(RidgeCV(alphas=penalties).fit(x, y).alpha_),
        "error": {
            "ridge, best penalty": errors[best],
            "no penalty": float(np.sqrt((Ridge().fit(x, y).leave_one_out_errors() ** 2).mean())),
            "always the average": float(y.std() * len(y) / (len(y) - 1)),
        },
        "ms_formula": _ms(lambda: Ridge(penalties[best]).fit(x, y).leave_one_out_errors()),
        "ms_refitting": _ms(refit, 3),
        "curve": {
            "penalty": penalties.tolist(),
            "error": errors,
            "weights": [m.weights.tolist() for m in fits],
        },
    }


def logistic() -> Outcome:
    x, y = datasets.load_breast_cancer(return_X_y=True)
    x = _standardise(x)
    exact = LogisticRegression(optimiser="newton").fit(x, y, tol=1e-10).result.value
    out: Outcome = {"data": "breast cancer, 569 samples, 30 measurements (scikit-learn)", "optimisers": {}}
    for name, label in (
        ("gradient", "gradient steps"),
        ("momentum", "with momentum"),
        ("lbfgs", "L-BFGS"),
        ("newton", "Newton"),
    ):
        values = (
            LogisticRegression(optimiser=name)
            .fit(x, y, max_steps=3000 if name == "gradient" else None)
            .result.values
        )
        gaps = [max((v - exact) / exact, 0.0) for v in values]
        steps = next((i for i, g in enumerate(gaps) if g < 1e-6), None)
        out["optimisers"][label] = {
            "steps_to_one_millionth": steps,
            "ms": _ms(partial(LogisticRegression(optimiser=name).fit, x, y, max_steps=steps or 3000), 5),
            "gaps": gaps[:301],
        }
    out["ms_scikit_learn"] = _ms(lambda: SkLogistic(tol=1e-6, max_iter=1000).fit(x, y))
    return out


def boosting(splits: int = 5, repeats: int = 3) -> Outcome:
    x, digit = datasets.load_digits(return_X_y=True)
    y = digit % 2
    scores: dict[str, list[float]] = {}
    curves = []
    for seed in range(splits):
        a, b, ya, yb = train_test_split(x, y, test_size=0.3, random_state=seed, stratify=digit)
        ours = GradientBoosting("logistic", trees=150, depth=3).fit(a, ya)
        staged = ((ours.staged_scores(b) > 0) == yb).mean(1)
        curves.append(staged.tolist())
        mean, sd = a.mean(0), a.std(0) + 1e-9
        for name, accuracy in (
            ("boosted trees", staged[-1]),
            (
                "boosted trees, scikit-learn",
                GradientBoostingClassifier(n_estimators=150, random_state=0).fit(a, ya).score(b, yb),
            ),
            (
                "logistic regression",
                (
                    (LogisticRegression(1.0).fit((a - mean) / sd, ya).predict_proba((b - mean) / sd) > 0.5)
                    == yb
                ).mean(),
            ),
        ):
            scores.setdefault(name, []).append(float(accuracy))
    return {
        "data": "digits, 1,797 images of 8 by 8 pixels: is the digit odd? (scikit-learn)",
        "splits": splits,
        "accuracy": {
            k: {"mean": float(np.mean(v)), "lowest": min(v), "highest": max(v)} for k, v in scores.items()
        },
        "ms_fit": _ms(lambda: GradientBoosting("logistic", trees=150, depth=3).fit(a, ya), repeats),
        "ms_fit_scikit_learn": _ms(
            lambda: GradientBoostingClassifier(n_estimators=150, random_state=0).fit(a, ya), repeats
        ),
        "curve": np.mean(curves, axis=0).tolist(),
    }


def gaussian_process() -> Outcome:
    series = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
    t = series.index.year.to_numpy() + (series.index.month.to_numpy() - 0.5) / 12
    y = series.to_numpy(float)
    known = t < 1992
    model = GaussianProcess([Smooth(), Smooth(), Seasonal(1.0)], [(50, 50), (1, 2), (2.5, 1.3, 100)], 0.3)
    mean, sd = model.fit(t[known], y[known]).predict(t)
    late = ~known
    truth, count = y[late], int(late.sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        smoothing = (
            ExponentialSmoothing(y[known], trend="add", seasonal="add", seasonal_periods=12)
            .fit()
            .forecast(count)
        )
    last_year = np.resize(y[known][-12:], count)
    inside = np.abs(truth - mean[late]) < 1.96 * sd[late]
    return {
        "data": "monthly carbon dioxide at Mauna Loa, learned until 1991, judged on 1992 to 2001 (statsmodels)",
        "average_error_ppm": {
            "Gaussian process": float(np.abs(truth - mean[late]).mean()),
            "exponential smoothing, statsmodels": float(np.abs(truth - smoothing).mean()),
            "repeat the last year": float(np.abs(truth - last_year).mean()),
        },
        "inside_95_band": float(inside.mean()),
        "settings": dict(
            zip(
                [
                    "trend_height",
                    "trend_years",
                    "wiggle_height",
                    "wiggle_years",
                    "season_height",
                    "season_roughness",
                    "season_memory_years",
                    "noise",
                ],
                np.exp(model.log_settings).tolist(),
                strict=True,
            )
        ),
        "curve": {"year": t.tolist(), "measured": y.tolist(), "mean": mean.tolist(), "sd": sd.tolist()},
    }


def mixture() -> Outcome:
    x, kind = datasets.load_wine(return_X_y=True)
    x = _standardise(x)[:, [0, 6, 9, 12]]
    bic = {
        k: min(GaussianMixture(k).fit(x, np.random.default_rng(s)).bic(x) for s in range(10))
        for k in range(1, 7)
    }
    fits = [GaussianMixture(3).fit(x, np.random.default_rng(s)) for s in range(10)]
    best = max(fits, key=lambda m: m.log_likelihood(x))
    groups = [kmeans(x, 3, np.random.default_rng(s)) for s in range(10)]
    tight = min(groups, key=lambda g: ((x - g[0][g[1]]) ** 2).sum())
    return {
        "data": "wine, 178 bottles from 3 growers, 4 of 13 measurements (scikit-learn). The grower is never shown",
        "bic": bic,
        "chosen_groups": min(bic, key=lambda k: bic[k]),
        "agreement_with_growers": {
            "Gaussian mixture": float(adjusted_rand_score(kind, best.predict(x))),
            "Gaussian mixture, scikit-learn": float(
                adjusted_rand_score(kind, SkMixture(3, n_init=10, random_state=0).fit(x).predict(x))
            ),
            "k-means": float(adjusted_rand_score(kind, tight[1])),
            "k-means, scikit-learn": float(
                adjusted_rand_score(kind, KMeans(3, n_init=10, random_state=0).fit(x).labels_)
            ),
        },
        "points": x[:, [2, 1]].tolist(),
        "group": best.predict(x).tolist(),
        "grower": kind.tolist(),
        "means": best.means[:, [2, 1]].tolist(),
        "covariances": best.covariances[:, [2, 1]][:, :, [2, 1]].tolist(),
    }


def kalman() -> Outcome:
    y = sm.datasets.nile.load_pandas().data["volume"].to_numpy(float)
    model = LocalLevel().fit(y)
    f = model.filter(y)
    level, var = model.smooth(y)
    late = np.arange(20, len(y))
    spread = np.sqrt(f.predicted_var + model.noise)
    running = np.array([y[:t].mean() for t in late])

    def rmse(guess: Array) -> float:
        return float(np.sqrt(((y[late] - guess) ** 2).mean()))

    return {
        "data": "yearly flow of the Nile at Aswan, 1871 to 1970 (statsmodels). Next-year guesses from 1891 on",
        "noise_variance": model.noise,
        "drift_variance": model.drift,
        "next_year_error": {
            "local level": rmse(f.predicted[late]),
            "same as this year": rmse(y[late - 1]),
            "average so far": rmse(running),
        },
        "inside_95_band": float((np.abs(y - f.predicted)[late] < 1.96 * spread[late]).mean()),
        "curve": {
            "year": list(range(1871, 1971)),
            "flow": y.tolist(),
            "level": level.tolist(),
            "sd": np.sqrt(var).tolist(),
        },
    }


METHODS: dict[str, Callable[[], Outcome]] = {
    "linear": linear,
    "logistic": logistic,
    "boosting": boosting,
    "gaussian_process": gaussian_process,
    "mixture": mixture,
    "kalman": kalman,
}


def environment() -> dict[str, str]:
    return {
        "machine": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
    }
