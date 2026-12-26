"""Draw the animated result panel of the README from the stored results: python docs/images/panel.py

Every number and every mark comes from a result file. There is one layout for wide pages and one for phones, and
someone who has asked their system for less motion sees the finished picture.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {
    "dark": {"back": "#0b1220", "edge": "#24324a", "ink": "#f1f5f9", "soft": "#9fb0c8", "rest": "#26354d"}
    | {"good": "#2dd4bf", "bad": "#fb7185", "warm": "#fbbf24", "blue": "#60a5fa"},
    "light": {"back": "#ffffff", "edge": "#d5dde8", "ink": "#0f172a", "soft": "#526077", "rest": "#dfe6ef"}
    | {"good": "#0d9488", "bad": "#e11d48", "warm": "#d97706", "blue": "#2563eb"},
}


class Panel:
    """An SVG picture that plays in a loop and rests on its final state."""

    def __init__(self, theme: str, height: int, seconds: float, label: str, width: int = 860) -> None:
        self.color, self.height, self.seconds, self.label = THEMES[theme], height, seconds, label
        self.width = width
        self.parts: list[str] = []
        self.frames: dict[str, str] = {}

    def _name(self, frames: str, rest: str = "") -> str:
        """A class for these key frames. Equal ones share a class."""
        return self.frames.setdefault(frames + "|" + rest, f"a{len(self.frames)}")

    def _at(self, seconds: float) -> str:
        return f"{100 * seconds / self.seconds:.2f}%"

    def show(self, start: float, end: float | None = None, fade: float = 0.12) -> str:
        """Appear at ``start``. With an ``end`` it goes away again and is not part of the final state."""
        a, b = self._at(start), self._at(start + fade)
        if end is None:
            return self._name(f"0%,{a}{{opacity:0}}{b},97%{{opacity:1}}100%{{opacity:0}}")
        hold = "animation-timing-function:step-end"
        early = f"0%{{opacity:0;{hold}}}" if start else ""
        return self._name(f"{early}{a}{{opacity:1;{hold}}}{self._at(end)},100%{{opacity:0}}", "opacity:0")

    def add(self, tag: str, motion: str = "", inside: str = "", **values: object) -> None:
        cls = f' class="{motion}"' if motion else ""
        rest = "".join(f' {k.replace("_", "-")}="{self.color.get(str(v), v)}"' for k, v in values.items())
        self.parts.append(f"<{tag}{cls}{rest}>{inside}</{tag}>" if inside else f"<{tag}{cls}{rest}/>")

    def text(
        self, x: float, y: float, words: str, size: int = 16, fill: str = "ink", bold: bool = False,
        anchor: str = "start", motion: str = "",
    ) -> None:  # fmt: skip
        self.add(
            "text", motion, escape(words), x=round(x, 1), y=y, font_size=size, fill=fill,
            font_weight=700 if bold else 400, text_anchor=anchor,
        )  # fmt: skip

    def counter(self, x: float, y: float, steps: list[tuple[float, str]], **look: object) -> None:
        """Show each text from its moment until the next one. The last one stays."""
        for (start, words), after in zip(steps, [*steps[1:], None], strict=True):
            self.text(x, y, words, motion=self.show(start, after[0] if after else None, 0.01), **look)  # type: ignore[arg-type]

    def save(self, name: str) -> None:
        css = "".join(
            f".{n}{{animation:{n} {self.seconds}s linear infinite;{rest}}}@keyframes {n}{{{frames}}}"
            for n, (frames, rest) in ((n, key.split("|")) for key, n in self.frames.items())
        )
        size = f'width="{self.width}" height="{self.height}" viewBox="0 0 {self.width} {self.height}"'
        frame = f'<rect x="1" y="1" width="{self.width - 2}" height="{self.height - 2}" rx="16" '
        frame += f'fill="{self.color["back"]}" '
        frame += f'stroke="{self.color["edge"]}" stroke-width="1.5"/>'
        (HERE / name).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" {size} role="img" font-family="{FONT}">'
            f"<title>{escape(self.label)}</title><style>text{{font-variant-numeric:tabular-nums}}{css}"
            f"@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}</style>{frame}"
            + "".join(self.parts)
            + "</svg>\n",
            encoding="utf-8",
        )


def stored(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


LABEL = "Ten years of carbon dioxide forecasts and the band that should hold 95% of them"
BANDS = [
    ("What the model claims", "own", "bad"),
    ("Corrected after every month", "corrected every month", "good"),
]


def forecasts() -> tuple[list[tuple[float, float]], dict[str, list[float]]]:
    """For each month: measured minus forecast, and the spread. And the width of both bands, in spreads."""
    curve = stored("docs/results/benchmark.json")["gaussian_process"]["curve"]
    rows = zip(*(curve[k] for k in ("year", "measured", "mean", "sd")), strict=True)
    months = [(measured - mean, sd) for year, measured, mean, sd in rows if year >= 1992]
    corrected, width = [], 1.96
    for miss, sd in months:  # the rule of classical_ml.uncertainty.track
        corrected.append(width)
        width += 0.95 if abs(miss) / sd > width else -0.05
    return months, {"own": [1.96] * len(months), "corrected every month": corrected}


def band(
    p: Panel, key: str, left: float, middle: float, pitch: float, scale: float
) -> list[tuple[float, str]]:
    """The band and one dot for each month. Returns what the counter shows, and when."""
    months, widths = forecasts()
    xs = [left + i * pitch for i in range(len(months))]
    edge = [w * sd * scale for w, (_, sd) in zip(widths[key], months, strict=True)]
    top = [f"{x:.1f} {middle - e:.1f}" for x, e in zip(xs, edge, strict=True)]
    low = [f"{x:.1f} {middle + e:.1f}" for x, e in zip(xs, edge, strict=True)]
    p.add("path", d="M" + " L".join(top + low[::-1]) + "Z", fill="blue", fill_opacity=0.2)
    p.add("line", x1=left, x2=round(xs[-1], 1), y1=middle, y2=middle, stroke="soft", stroke_width=1)
    inside, steps = 0, [(0.0, "0%")]
    for i, ((miss, sd), w) in enumerate(zip(months, widths[key], strict=True)):
        hit, at = abs(miss) <= w * sd, 0.6 + i * 0.05
        inside += hit
        spot = {"cx": round(xs[i], 1), "cy": round(middle - miss * scale, 1)}
        p.add("circle", p.show(at), r=3.4, fill="good" if hit else "bad", **spot)
        steps.append((at, f"{100 * inside / (i + 1):.0f}%"))
    share = stored("docs/results/benchmark.json")["uncertainty"]["inside_band"]["Gaussian process"]
    if abs(inside / len(months) - share[key]) > 1e-9:
        raise ValueError("the drawing does not agree with the stored result")
    return steps


def draw(theme: str) -> None:
    p = Panel(theme, 480, 14, LABEL)
    p.text(36, 50, "“95% sure.” Is it?", 29, bold=True)
    p.text(
        36,
        78,
        "Ten years of carbon dioxide forecasts. Each dot is a month: measured minus forecast.",
        16,
        "soft",
    )
    for n, (words, key, fill) in enumerate(BANDS):
        middle = 186 + n * 172
        p.text(40, middle - 62, words, 18, bold=True)
        steps = band(p, key, 40, middle, 5.05, 10.5)
        p.counter(824, middle + 8, steps, size=46, fill=fill, bold=True, anchor="end")
        p.text(824, middle + 34, "inside the band", 16, "soft", anchor="end")
    p.add("circle", cx=42, cy=451, r=4, fill="good")
    p.text(54, 456, "inside", 15, "soft")
    p.add("circle", cx=118, cy=451, r=4, fill="bad")
    p.text(
        130,
        456,
        "outside. The corrected band learns from every miss, so it needs each new month.",
        15,
        "soft",
    )
    p.save(f"panel-{theme}.svg")


def draw_phone(theme: str) -> None:
    p = Panel(theme, 590, 14, LABEL, 400)
    p.text(20, 44, "“95% sure.” Is it?", 28, bold=True)
    p.text(20, 74, "Ten years of carbon dioxide forecasts.", 17, "soft")
    p.text(20, 97, "Each dot is a month: how far off it was.", 17, "soft")
    for n, (words, key, fill) in enumerate(BANDS):
        y = 142 + n * 196
        p.text(20, y, words, 18, bold=True)
        steps = band(p, key, 22, y + 74, 2.98, 10.5)
        p.counter(380, y + 8, steps, size=36, fill=fill, bold=True, anchor="end")
    p.add("circle", cx=26, cy=505, r=5, fill="good")
    p.text(40, 511, "inside the band", 17)
    p.add("circle", cx=196, cy=505, r=5, fill="bad")
    p.text(210, 511, "outside", 17)
    p.text(20, 544, "The corrected band learns from every", 16, "soft")
    p.text(20, 566, "miss, so it needs each new month.", 16, "soft")
    p.save(f"panel-phone-{theme}.svg")


if __name__ == "__main__":
    for theme in THEMES:
        draw(theme)
        draw_phone(theme)
