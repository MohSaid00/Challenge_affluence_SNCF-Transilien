"""LightGBM de prévision réelle (log y, perte L1) + plafond MAX + jours de grève connus."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import K_STRIKE, MAX_PRED, SEEDS, STRIKE_DAYS
from .features import FEATURES

PARAMS = {"objective": "regression_l1", "learning_rate": 0.08, "num_leaves": 63, "min_child_samples": 100,
          "feature_fraction": 0.8, "bagging_fraction": 0.5, "bagging_freq": 1, "max_bin": 127,
          "n_estimators": 300, "verbose": -1, "n_jobs": -1}


def training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Lignes dont y est connu. 'normal' = y >= 15 % du niveau annuel de la gare (jours anormaux exclus du fit)."""
    known = df[df["y"].notna() & (df["y"] > 0) & df["y_lag_364"].notna()].copy()
    base = known["lvl365_origin"].where(known["lvl365_origin"] > 1).fillna(known["y_lag364_roll28"]).fillna(1)
    known["normal"] = known["y"] >= 0.15 * base.clip(lower=1)
    return known


def fit(train: pd.DataFrame, seeds=SEEDS) -> list:
    train = train[train["normal"]]
    return [lgb.LGBMRegressor(**PARAMS, random_state=s).fit(train[FEATURES], np.log(train["y"])) for s in seeds]


def predict_raw(models: list, target: pd.DataFrame) -> np.ndarray:
    """Prévision réaliste (niveau typique, avant plafond)."""
    return np.mean([np.exp(m.predict(target[FEATURES])) for m in models], axis=0)


def is_strike(dates) -> np.ndarray:
    return pd.DatetimeIndex(dates).isin(STRIKE_DAYS)


def finalize(raw, dates, max_pred: float = MAX_PRED) -> np.ndarray:
    """Valeur soumise au challenge : plafond, puis réduction les jours de grève, puis entiers >= 1."""
    p = np.minimum(np.asarray(raw, dtype=float), max_pred)
    p = np.where(is_strike(dates), p * K_STRIKE, p)
    return np.maximum(np.round(p), 1).astype(int)