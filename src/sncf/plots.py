"""Graphique réel vs prédiction sur toute la période, avec séparation entraînement / validation / test."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import TEST_START, VAL_START


def overview(allp: pd.DataFrame, station: str | None = None):
    """allp : colonnes date, station, y, pred, split. Deux panneaux : total réseau + une gare."""
    if station is None:
        lvl = allp[allp["split"] == "train"].groupby("station")["y"].median().sort_values()
        station = lvl.index[len(lvl) // 2]
    panels = [("Total de toutes les gares", allp), (f"Gare {station}", allp[allp["station"] == station])]
    fig, axes = plt.subplots(2, 1, figsize=(15, 9.6))
    for ax, (title, d) in zip(axes, panels):
        g = d.groupby("date")[["y", "pred"]].sum(min_count=1).sort_index()
        g.loc[g.index >= TEST_START, "y"] = np.nan
        r = g.rolling(7, min_periods=1).mean()
        ax.plot(r.index, r["y"], color="#1f77b4", lw=1.6, label="réel (moyenne 7 jours)")
        ax.plot(r.index, r["pred"], color="#d62728", lw=1.4, label="prédiction (moyenne 7 jours)")
        for x, txt in [(VAL_START, "début validation"), (TEST_START, "début test")]:
            ax.axvline(x, color="black", ls="--", lw=1)
            ax.text(x, ax.get_ylim()[1], " " + txt, va="top", fontsize=9)
        v = g[(g.index >= VAL_START) & (g.index < TEST_START)].dropna()
        err = (v["pred"] - v["y"]).abs().sum() / v["y"].sum()
        ax.set_title(f"{title}  |  erreur sur la validation (WAPE) : {err:.1%}")
        lo = ax.get_ylim()[0]
        for x, txt in [(g.index.min() + (VAL_START - g.index.min()) / 2, "ENTRAÎNEMENT"),
                       (VAL_START + (TEST_START - VAL_START) / 2, "VALIDATION"),
                       (TEST_START + pd.Timedelta(days=90), "TEST")]:
            ax.text(x, lo, txt, ha="center", va="bottom", color="gray", fontsize=10)
        ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig