"""Génère un jeu factice au format du challenge (pour tests/CI/démo sans données réelles)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make(out: Path, n_stations=12, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", "2023-06-30")
    rows = []
    for k in range(n_stations):
        station = f"S{k:02d}"
        base = rng.uniform(500, 20000)
        growth = rng.uniform(0.02, 0.06)
        for d in dates:
            job = int(d.dayofweek < 5)
            ferie = int(rng.random() < 0.03)
            vac = int(d.month in (7, 8) or (d.month == 2 and d.day > 10 and d.day < 25))
            t = (d - dates[0]).days / 365.25
            y = base * (1 + growth) ** t * (1.0 if job else 0.45) * (0.7 if vac else 1.0) * (0.4 if ferie else 1.0)
            y *= np.exp(rng.normal(0, 0.06))
            rows.append((d, station, job, ferie, vac, max(int(y), 0)))
    df = pd.DataFrame(rows, columns=["date", "station", "job", "ferie", "vacances", "y"])
    df["index"] = df["date"].dt.strftime("%Y-%m-%d") + "_" + df["station"]
    train, test = df[df["date"] < "2023-01-01"], df[df["date"] >= "2023-01-01"]
    out.mkdir(exist_ok=True, parents=True)
    cols = ["date", "station", "job", "ferie", "vacances"]
    train[cols].to_csv(out / "x_train.csv", index=False)
    train[["index", "y"]].to_csv(out / "y_train.csv", index=False)
    test[cols].to_csv(out / "x_test.csv", index=False)
    test[["index"]].assign(y=0).to_csv(out / "sample_submission.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data_synthetic"))
    ap.add_argument("--stations", type=int, default=12)
    a = ap.parse_args()
    make(a.out, a.stations)
    print("ok ->", a.out)
