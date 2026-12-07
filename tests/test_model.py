import numpy as np
import pandas as pd

from sncf.config import K_STRIKE, MAX_PRED
from sncf.model import finalize


def test_finalize_caps_predictions():
    out = finalize([50.0, 5000.0], pd.to_datetime(["2023-05-02", "2023-05-02"]))
    assert list(out) == [50, MAX_PRED]


def test_finalize_reduces_strike_days():
    normal, strike = finalize([100.0, 100.0], pd.to_datetime(["2023-05-02", "2023-03-15"]))
    assert normal == 100 and strike == round(100 * K_STRIKE)


def test_finalize_minimum_one():
    assert np.all(finalize([0.0, 0.2], pd.to_datetime(["2023-05-02", "2023-05-03"])) >= 1)