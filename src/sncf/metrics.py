import numpy as np
import pandas as pd


def mape(y_true, y_pred) -> float:
    """MAPE du challenge. Les y_true == 0 sont ignorés (division par zéro)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true > 0
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / y_true[mask]))


def wape(y_true, y_pred) -> float:
    """Erreur pondérée par le volume : somme des erreurs absolues / somme du réel."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.abs(y_pred - y_true).sum() / y_true.sum())


def network_wape(df: pd.DataFrame, true="y", pred="pred") -> float:
    """Erreur sur le total du réseau, jour par jour (colonnes date, y, pred)."""
    tot = df.groupby("date")[[true, pred]].sum()
    return wape(tot[true], tot[pred])