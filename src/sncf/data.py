"""Chargement et assemblage des fichiers du challenge."""
from pathlib import Path

import numpy as np
import pandas as pd


def make_index(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d") + "_" + df["station"]


def load_panel(data_dir: Path) -> pd.DataFrame:
    """Train + test empilés (y = NaN en test). Colonnes : date, station, job, ferie, vacances, index, y."""
    x_tr = pd.read_csv(data_dir / "x_train.csv", parse_dates=["date"])
    y_tr = pd.read_csv(data_dir / "y_train.csv")
    x_te = pd.read_csv(data_dir / "x_test.csv", parse_dates=["date"])
    for d in (x_tr, x_te):
        d["index"] = make_index(d)
    tr = x_tr.merge(y_tr[["index", "y"]], on="index", how="left")
    return pd.concat([tr, x_te.assign(y=np.nan)], ignore_index=True)