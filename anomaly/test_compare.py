import json
from pathlib import Path

import pandas as pd
import pytest

from compare import SERIES_DETECTORS, TABLE_DETECTORS, compare, judge
from non_time_series_anomaly import load_tabular, synth_tabular
from time_series_anomaly import load_timeseries, synth_timeseries


def test_made_up_data_repeats_and_has_the_right_share_of_anomalies():
    y, labels = synth_timeseries(n=500, seed=3)
    again, _ = synth_timeseries(n=500, seed=3)
    pd.testing.assert_series_equal(y, again)
    assert labels.sum() == 15
    x, labels = synth_tabular(n=500, d=4, seed=3)
    assert x.shape == (500, 4) and labels.sum() == 15


@pytest.mark.parametrize("name", SERIES_DETECTORS)
def test_every_series_detector_beats_guessing(name):
    y, labels = synth_timeseries(n=600, seed=11)
    assert judge(SERIES_DETECTORS[name](y), labels) > 0.06


@pytest.mark.parametrize("name", TABLE_DETECTORS)
def test_every_table_detector_scores_every_row(name):
    x, _ = synth_tabular(n=300, seed=11)
    scores = TABLE_DETECTORS[name](x)
    assert scores.index.equals(x.index) and scores.notna().all()


def test_saved_results_can_be_repeated():
    saved = json.loads((Path(__file__).parent / "results.json").read_text())
    again = compare(3)
    for kind in ("series", "table"):
        assert set(again[kind]) == set(saved[kind])
        for name, value in again[kind].items():
            assert saved[kind][name]["lowest"] - 0.01 <= value["median"]
            assert value["median"] <= saved[kind][name]["highest"] + 0.01


def test_files_are_read(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("day,name,value\n2024-01-02,b,2\n2024-01-01,a,1\n")
    assert load_timeseries(path=str(path), time_col="day").tolist() == [1.0, 2.0]
    assert load_tabular(path=str(path)).columns.tolist() == ["value"]
    with pytest.raises(FileNotFoundError):
        load_tabular(path=str(tmp_path / "missing.csv"))
