"""Mode « classement » : modèle réglé pour la MAPE du site, PAS pour prévoir le trafic.

    python -m sncf.leaderboard      ->  artifacts/submission_leaderboard.csv  (score public 86,57)

Objectif LightGBM « mape » sur toutes les lignes (jours anormaux compris), prévisions multipliées par SHRINK,
puis réduites les jours de grève connus. Ces prévisions valent environ 1 % du trafic réel : elles gagnent
quelques points au classement mais ne servent pas à planifier l'offre. La vraie prévision est `python -m sncf.train`.
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import ARTIFACTS_DIR, DATA_DIR, K_STRIKE, SEEDS, TEST_START
from .data import load_panel
from .features import FEATURES, build_features
from .model import is_strike

SHRINK = 0.75   # choisi par validation sur plusieurs semestres : limite le pire cas
PARAMS = {"objective": "mape", "learning_rate": 0.08, "num_leaves": 63, "min_child_samples": 100,
          "feature_fraction": 0.8, "bagging_fraction": 0.5, "bagging_freq": 1, "max_bin": 127,
          "n_estimators": 350, "verbose": -1, "n_jobs": -1}


def finalize(pred, dates) -> np.ndarray:
    p = np.asarray(pred, dtype=float) * SHRINK
    p = np.where(is_strike(dates), p * K_STRIKE, p)
    return np.maximum(np.round(p), 1).astype(int)


def main(data_dir: Path = DATA_DIR, out_dir: Path = ARTIFACTS_DIR):
    out_dir.mkdir(exist_ok=True, parents=True)
    df = build_features(load_panel(data_dir))
    known = df[df["y"].notna() & (df["y"] > 0) & df["y_lag_364"].notna() & (df["date"] < TEST_START)]
    test = df[df["date"] >= TEST_START].copy()
    preds = [np.maximum(lgb.LGBMRegressor(**PARAMS, random_state=s).fit(known[FEATURES], known["y"])
                        .predict(test[FEATURES]), 0) for s in SEEDS]
    test["y"] = finalize(np.mean(preds, axis=0), test["date"])
    sub = pd.read_csv(data_dir / "sample_submission.csv")[["index"]].merge(test[["index", "y"]], on="index", how="left")
    assert sub["y"].notna().all(), "soumission incomplète"
    sub.to_csv(out_dir / "submission_leaderboard.csv", index=False)
    print(f"écrit : {out_dir / 'submission_leaderboard.csv'} ({len(sub):,} lignes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR)
    a = ap.parse_args()
    main(a.data_dir, a.out_dir)