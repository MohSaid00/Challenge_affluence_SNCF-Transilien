import numpy as np
import pandas as pd

from sncf.features import FEATURES, build_features
from sncf.metrics import mape, network_wape, wape


def _panel(with_future_y=False, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-01-01", "2023-06-30")
    rows = []
    for st in ("A", "B"):
        y = 1000 + np.arange(len(dates)) + rng.normal(0, 5, len(dates))
        rows.append(pd.DataFrame({"date": dates, "station": st, "job": (dates.dayofweek < 5).astype(int),
                                  "ferie": 0, "vacances": 0, "y": y}))
    df = pd.concat(rows, ignore_index=True)
    if not with_future_y:
        df.loc[df["date"] >= "2023-01-01", "y"] = np.nan
    return df


def test_lag364_matches_source():
    df = _panel()
    fr = build_features(df)
    row = fr[(fr["date"] == "2021-06-15") & (fr["station"] == "A")].iloc[0]
    src = df[(df["date"] == pd.Timestamp("2021-06-15") - pd.Timedelta(days=364)) & (df["station"] == "A")]["y"].iloc[0]
    assert row["y_lag_364"] == src


def test_no_short_lag_leak():
    assert not any(c in FEATURES for c in ("y_lag_1", "y_lag_7", "y_lag_28"))
    assert "y" not in FEATURES


def test_test_period_has_features():
    fr = build_features(_panel())
    te = fr[fr["date"] >= "2023-01-01"]
    for c in ("y_lag_364", "y_lag_728", "lvl28_origin", "lvl365_origin"):
        assert te[c].notna().all(), c


def test_features_do_not_depend_on_future_y():
    """Les features du S1 2023 ne changent pas si les y du S1 2023 sont connus ou non : pas de fuite."""
    a = build_features(_panel(with_future_y=False))
    b = build_features(_panel(with_future_y=True))
    cols = [c for c in FEATURES if c != "station_id"]
    sel = lambda f: f[f["date"] >= "2023-01-01"].sort_values(["station", "date"])[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(sel(a), sel(b))


def test_metrics():
    assert mape([0, 100], [5, 90]) == 0.1
    assert wape([100, 300], [110, 270]) == 40 / 400
    df = pd.DataFrame({"date": ["d1", "d1", "d2"], "y": [100, 100, 50], "pred": [90, 120, 50]})
    assert network_wape(df) == 10 / 250