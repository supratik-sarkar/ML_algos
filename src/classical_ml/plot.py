"""Draw one figure per method from the recorded results, for light and dark pages."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Ellipse

THEMES = {
    "light": {
        "back": "#ffffff",
        "ink": "#1f2328",
        "soft": "#59636e",
        "grid": "#d8dee4",
        "a": "#2a78d6",
        "b": "#eb6834",
        "c": "#1baf7a",
    },
    "dark": {
        "back": "#0d1117",
        "ink": "#f0f6fc",
        "soft": "#9ba6b1",
        "grid": "#30363d",
        "a": "#3987e5",
        "b": "#d95926",
        "c": "#199e70",
    },
}
Theme = dict[str, str]


def linear(ax: Axes, r: dict[str, Any], c: Theme) -> str:
    p, e = np.array(r["curve"]["penalty"]), np.array(r["curve"]["error"])
    ax.plot(p, e, color=c["a"], lw=2)
    i = int(e.argmin())
    ax.plot(p[i], e[i], "o", color=c["a"], ms=9, mec=c["back"], mew=2)
    ax.annotate(
        f"best: {e[i]:.2f}", (p[i], e[i]), (0, 12), textcoords="offset points", ha="center", color=c["ink"]
    )
    ax.axhline(r["error"]["always the average"], color=c["soft"], lw=1, ls=(0, (4, 4)))
    ax.text(
        p[0], r["error"]["always the average"] - 0.5, "always guess the average", va="top", color=c["soft"]
    )
    ax.set(xscale="log", xlabel="Penalty on large weights", ylabel="Leave-one-out error")
    return "Ridge regression: a little penalty helps a little"


def logistic(ax: Axes, r: dict[str, Any], c: Theme) -> str:
    ends = {
        "gradient steps": (300, "a"),
        "with momentum": (300, "b"),
        "L-BFGS": (25, "c"),
        "Newton": (7, "ink"),
    }
    for name, (stop, colour) in ends.items():
        gap = np.maximum(np.array(r["optimisers"][name]["gaps"][: stop + 1]), 1e-9)
        ax.plot(gap, color=c[colour], lw=2)
        at = len(gap) - 1
        ax.annotate(
            name,
            (at, gap[-1]),
            (2, -14) if name == "Newton" else (6, 6 if name == "L-BFGS" else 0),
            textcoords="offset points",
            va="center",
            color=c["ink"],
        )
    ax.set(yscale="log", xlim=(0, 400), ylim=(3e-9, 30), xlabel="Steps", ylabel="Distance from the best loss")
    ax.set_xticks([0, 100, 200, 300])
    return "Four optimisers on the same problem"


def boosting(ax: Axes, r: dict[str, Any], c: Theme) -> str:
    curve = 100 * np.array(r["curve"])
    ax.plot(np.arange(1, len(curve) + 1), curve, color=c["a"], lw=2)
    ax.annotate(
        f"boosted trees {curve[-1]:.1f}%",
        (len(curve), curve[-1]),
        (0, 9),
        textcoords="offset points",
        ha="right",
        color=c["ink"],
    )
    flat = 100 * r["accuracy"]["logistic regression"]["mean"]
    ax.axhline(flat, color=c["b"], lw=2)
    ax.text(len(curve), flat - 0.7, f"logistic regression {flat:.1f}%", ha="right", va="top", color=c["ink"])
    ax.set(xlabel="Trees", ylabel="Correct on unseen images (%)", ylim=(None, 101))
    return "Is the handwritten digit odd?"


def gaussian_process(ax: Axes, r: dict[str, Any], c: Theme) -> str:
    year, y, m, s = (np.array(r["curve"][k]) for k in ("year", "measured", "mean", "sd"))
    late = year >= 1988
    year, y, m, s = year[late], y[late], m[late], s[late]
    band = ax.fill_between(year, m - 1.96 * s, m + 1.96 * s, color=c["a"], alpha=0.25, lw=0)
    (line,) = ax.plot(year, m, color=c["a"], lw=2)
    (dots,) = ax.plot(year, y, ".", color=c["ink"], ms=4)
    handles: list[tuple[Any, str]] = [(dots, "measured"), ((band, line), "Gaussian process, 95% band")]
    ax.axvline(1992, color=c["soft"], lw=1, ls=(0, (4, 4)))
    ax.text(1992.3, y.min(), "learned until here, then a forecast", color=c["soft"])
    ax.legend(*zip(*handles, strict=True), frameon=False, labelcolor=c["ink"], loc="upper left")
    ax.set(ylabel="Carbon dioxide (ppm)")
    return "Gaussian process: close, but too sure of itself"


def mixture(ax: Axes, r: dict[str, Any], c: Theme) -> str:
    points, group, grower = np.array(r["points"]), np.array(r["group"]), np.array(r["grower"])
    for g, colour in enumerate(("a", "b", "c")):
        ax.plot(
            *points[grower == g].T, "o", color=c[colour], ms=6, mec=c["back"], mew=1, label=f"grower {g + 1}"
        )
    for mean, cov in zip(np.array(r["means"]), np.array(r["covariances"]), strict=True):
        size, axis = np.linalg.eigh(cov)
        ax.add_patch(
            Ellipse(
                tuple(mean),
                *(2 * 2.45 * np.sqrt(size)),
                angle=np.degrees(np.arctan2(axis[1, 0], axis[0, 0])),
                fill=False,
                ec=c["ink"],
                lw=1.2,
            )
        )
    ax.legend(frameon=False, labelcolor=c["ink"], loc="upper right", handletextpad=0.2)
    ax.set(xlabel="Colour intensity (standardised)", ylabel="Flavonoids (standardised)")
    assert len(group) == len(points)
    return "Mixture: three clouds, found without the growers"


def kalman(ax: Axes, r: dict[str, Any], c: Theme) -> str:
    year, y, level, sd = (np.array(r["curve"][k]) for k in ("year", "flow", "level", "sd"))
    ax.plot(year, y, ".", color=c["soft"], ms=5)
    ax.fill_between(year, level - 1.96 * sd, level + 1.96 * sd, color=c["a"], alpha=0.25, lw=0)
    ax.plot(year, level, color=c["a"], lw=2)
    ax.axvline(1898, color=c["soft"], lw=1, ls=(0, (4, 4)))
    ax.text(1899, 1370, "1898: work on the\nfirst Aswan dam starts", color=c["soft"], va="top")
    ax.text(1944, 560, "estimated level, 95% band", ha="center", color=c["ink"])
    ax.set(ylabel="Flow of the Nile (10⁸ m³ a year)")
    return "Kalman filter: the level behind noisy measurements"


def uncertainty(ax: Axes, r: dict[str, Any], c: Theme) -> str:
    bands = r["inside_band"]
    process = bands["Gaussian process"]
    rows = [
        ("ridge regression", bands["ridge regression"]["own"], "a"),
        ("Kalman filter", bands["Kalman filter"]["own"], "a"),
        ("Gaussian process", process["own"], "a"),
        ("  corrected with an earlier decade", process["corrected"], "b"),
        ("  corrected after every month", process["corrected every month"], "b"),
    ]
    ax.axvline(95, color=c["soft"], lw=1, ls=(0, (4, 4)))
    ax.text(94, -0.75, "promised: 95%", ha="right", va="center", color=c["soft"])
    for y, (_, share, tone) in enumerate(rows):
        ax.plot(100 * share, y, "o", color=c[tone], ms=10, mec=c["back"], mew=2, zorder=3)
        ax.annotate(
            f"{share:.0%}", (100 * share, y), (0, 9), textcoords="offset points", ha="center", color=c["ink"]
        )
    ax.set_yticks(range(len(rows)), [name for name, _, _ in rows])
    ax.set(xlim=(0, 106), ylim=(len(rows) - 0.5, -1.1), xlabel="New values inside the 95% band (%)")
    ax.grid(axis="x", color=c["grid"], lw=0.8)
    return "Does a 95% band hold 95%?"


FIGURES: dict[str, Callable[[Axes, dict[str, Any], Theme], str]] = {
    "linear": linear,
    "logistic": logistic,
    "boosting": boosting,
    "gaussian_process": gaussian_process,
    "mixture": mixture,
    "kalman": kalman,
    "uncertainty": uncertainty,
}


def draw(results: dict[str, Any], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
    for name, figure in FIGURES.items():
        for theme, c in THEMES.items():
            fig, ax = plt.subplots(figsize=(6.2, 3.9), facecolor=c["back"])
            ax.set_facecolor(c["back"])
            title = figure(ax, results[name], c)
            ax.grid(axis="y", color=c["grid"], lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, which="both", colors=c["soft"])
            ax.xaxis.label.set_color(c["soft"])
            ax.yaxis.label.set_color(c["soft"])
            ax.spines[:].set_visible(False)
            fig.text(0.02, 0.94, title, color=c["ink"], size=13)
            fig.tight_layout(rect=(0, 0, 1, 0.94))
            fig.savefig(
                folder / f"{name}-{theme}.png", dpi=180, facecolor=c["back"], metadata={"Software": None}
            )
            plt.close(fig)
