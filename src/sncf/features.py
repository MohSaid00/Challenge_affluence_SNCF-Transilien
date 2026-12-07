"""Features « sûres pour l'horizon ».

Le test couvre 181 jours sans aucune valeur de y : des lags courts (1, 7, 28 j) seraient NaN en test
alors qu'ils sont remplis à l'entraînement. On n'utilise donc que :
 - des informations vieilles d'au moins 364 jours (même jour de semaine, N-1 / N-2) ;
 - l'état de chaque gare à l'origine du bloc de 6 mois (1er janv. / 1er juil.), connu au moment de prédire ;
 - le calendrier (fériés, vacances, ponts).
"""
import numpy as np
import pandas as pd

from .config import LAGS, ROLL_WINDOW

FEATURES = [
    "station_id", "dow", "month", "day", "doy", "week", "t_years", "job", "ferie", "vacances",
    *[f"y_lag_{lag}" for lag in LAGS],
    "y_lag364_roll28", "yoy_trend", "station_level",
    "days_since_origin", "lvl7_origin", "lvl28_origin", "lvl365_origin", "ratio28_prev", "ratio28_365",
    "ferie_prev", "ferie_next", "pont", "dist_ferie",
]


def _long(wide: pd.DataFrame, name: str) -> pd.DataFrame:
    return wide.rename_axis("date").reset_index().melt(id_vars="date", var_name="station", value_name=name)


def _wide(df: pd.DataFrame) -> pd.DataFrame:
    wide = df.pivot(index="date", columns="station", values="y")
    return wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendrier + y décalé d'AU MOINS 364 jours (même jour de semaine l'an dernier / il y a 2 ans)."""
    df = df.sort_values(["station", "date"]).reset_index(drop=True)
    d = df["date"]
    df["dow"], df["month"], df["day"], df["doy"] = d.dt.dayofweek, d.dt.month, d.dt.day, d.dt.dayofyear
    df["week"] = d.dt.isocalendar().week.astype(int)
    df["t_years"] = (d - pd.Timestamp("2015-01-01")).dt.days / 365.25
    df["station_id"] = df["station"].astype("category")

    wide = _wide(df)
    roll = wide.rolling(ROLL_WINDOW, min_periods=7, center=True).mean()
    level = wide.rolling(365, min_periods=60).mean()
    feats = {f"y_lag_{lag}": wide.shift(lag) for lag in LAGS}
    feats.update({"y_lag364_roll28": roll.shift(364), "station_level": level.shift(364),
                  "yoy_trend": (roll.shift(364) / roll.shift(728)).clip(0.2, 5)})
    for name, w in feats.items():
        df = df.merge(_long(w, name), on=["date", "station"], how="left")
    return df


def add_origin_features(df: pd.DataFrame) -> pd.DataFrame:
    """État de chaque gare juste avant le début du bloc de 6 mois (origine = 1er janv. ou 1er juil.)."""
    d = df["date"]
    df["origin"] = pd.to_datetime({"year": d.dt.year, "month": np.where(d.dt.month <= 6, 1, 7), "day": 1})
    df["days_since_origin"] = (d - df["origin"]).dt.days
    wide = _wide(df)
    day, parts = pd.Timedelta(days=1), []
    for o in sorted(df["origin"].unique()):
        o = pd.Timestamp(o)
        f = pd.DataFrame({"lvl7_origin": wide.loc[o - 7 * day:o - day].mean(),
                          "lvl28_origin": wide.loc[o - 28 * day:o - day].mean(),
                          "lvl365_origin": wide.loc[o - 365 * day:o - day].mean(),
                          "prev28": wide.loc[o - 392 * day:o - 365 * day].mean()})
        f["origin"] = o
        parts.append(f.rename_axis("station").reset_index())
    df = df.merge(pd.concat(parts, ignore_index=True), on=["station", "origin"], how="left")

    def clean(s):
        return s.replace([np.inf, -np.inf], np.nan)

    df["ratio28_prev"] = clean(df["lvl28_origin"] / df["prev28"]).clip(0.05, 20)
    df["ratio28_365"] = clean(df["lvl28_origin"] / df["lvl365_origin"]).clip(0, 20)
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Veille / lendemain de férié, pont, distance au férié le plus proche (le férié lui-même est fourni)."""
    cal = df.groupby("date")["ferie"].max().sort_index()
    cal = cal.reindex(pd.date_range(cal.index.min(), cal.index.max())).fillna(0).to_frame("ferie")
    cal["ferie_prev"], cal["ferie_next"] = cal["ferie"].shift(1).fillna(0), cal["ferie"].shift(-1).fillna(0)
    dow = cal.index.dayofweek
    cal["pont"] = (((dow == 4) & (cal["ferie_prev"] == 1)) | ((dow == 0) & (cal["ferie_next"] == 1))).astype(int)
    pos = np.arange(len(cal))
    feries = pos[cal["ferie"].to_numpy() == 1]
    cal["dist_ferie"] = np.minimum(np.abs(pos[:, None] - feries[None, :]).min(axis=1), 10) if len(feries) else 10
    cols = ["ferie_prev", "ferie_next", "pont", "dist_ferie"]
    return df.merge(cal[cols], left_on="date", right_index=True, how="left")


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """panel : train + test empilés (y = NaN en test) -> une ligne par (gare, jour) avec toutes les FEATURES."""
    return add_calendar_features(add_origin_features(add_lag_features(panel)))