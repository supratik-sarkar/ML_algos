"""classical-ml demo | bench | plot"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RESULTS = Path("docs/results/benchmark.json")


def demo() -> None:
    """Six methods on six public data sets, each next to a simpler rule."""
    from . import bench

    r = bench.linear()["error"]
    print("Ridge regression, diabetes          error, leave one out")
    print(
        f"  best penalty {r['ridge, best penalty']:.2f}   no penalty {r['no penalty']:.2f}   always the average {r['always the average']:.2f}"
    )
    s = bench.logistic()["optimisers"]
    print("Logistic regression, breast cancer  steps to within a millionth of the best")
    print("  " + "   ".join(f"{k} {v['steps_to_one_millionth'] or 'over 3000'}" for k, v in s.items()))
    a = bench.boosting(splits=1, repeats=1)["accuracy"]
    print("Boosted trees, is the digit odd?    correct on unseen images")
    print(
        f"  boosted trees {a['boosted trees']['mean']:.1%}   logistic regression {a['logistic regression']['mean']:.1%}"
    )
    g = bench.gaussian_process()
    e = g["average_error_ppm"]
    print("Gaussian process, carbon dioxide    average error over ten unseen years")
    print(
        f"  Gaussian process {e['Gaussian process']:.1f} ppm   repeat the last year {e['repeat the last year']:.1f} ppm"
    )
    print(f"  its 95% band held only {g['inside_95_band']:.0%} of the measurements")
    m = bench.mixture()
    print("Gaussian mixture, wine              agreement with the three growers, 1 is perfect")
    print(
        f"  mixture {m['agreement_with_growers']['Gaussian mixture']:.2f}   k-means {m['agreement_with_growers']['k-means']:.2f}"
    )
    k = bench.kalman()["next_year_error"]
    print("Kalman filter, the Nile             error of next year's guess")
    print(
        f"  local level {k['local level']:.0f}   same as this year {k['same as this year']:.0f}   average so far {k['average so far']:.0f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "command",
        choices=["demo", "bench", "plot"],
        help="demo prints a summary; bench measures and saves; plot draws the figures",
    )
    command = parser.parse_args().command
    if command == "demo":
        demo()
    elif command == "bench":
        from . import bench

        out = {"environment": bench.environment(), **{name: run() for name, run in bench.METHODS.items()}}
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {RESULTS}")
    else:
        from .plot import draw

        if not RESULTS.exists():
            parser.error(f"{RESULTS} is missing: run 'classical-ml bench' in the project folder first")
        draw(json.loads(RESULTS.read_text(encoding="utf-8")), Path("docs/images"))
        print("wrote docs/images")


if __name__ == "__main__":
    main()
