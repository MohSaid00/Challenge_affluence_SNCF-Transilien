"""Service de prévision partagé par l'API : lit la prévision S1 2023 produite par l'entraînement."""
from pathlib import Path

import pandas as pd

from .config import ARTIFACTS_DIR


class Predictor:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        fc = pd.read_csv(Path(artifacts_dir) / "forecast_2023.csv", parse_dates=["date"])
        self.table = fc.set_index(["station", "date"]).sort_index()
        self.start, self.end = fc["date"].min(), fc["date"].max()

    @property
    def stations(self) -> list[str]:
        return sorted(self.table.index.get_level_values("station").unique())

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        """rows : colonnes station, date -> colonnes forecast (réaliste), submitted (plafonnée), is_strike."""
        rows = rows[["station", "date"]].copy()
        rows["date"] = pd.to_datetime(rows["date"])
        unknown = set(rows["station"]) - set(self.stations)
        if unknown:
            raise ValueError(f"Gares inconnues : {sorted(unknown)[:5]}")
        if (rows["date"] < self.start).any() or (rows["date"] > self.end).any():
            raise ValueError(f"Dates hors de la période prévue ({self.start.date()} -> {self.end.date()}).")
        out = self.table.loc[list(zip(rows["station"], rows["date"]))]
        return out.rename(columns={"pred_raw": "forecast", "pred_submitted": "submitted"})[
            ["forecast", "submitted", "is_strike"]].reset_index(drop=True)