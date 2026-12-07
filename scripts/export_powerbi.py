"""Exporte des tables propres pour Power BI (Obtenir des données > Texte/CSV)."""
import pandas as pd

from sncf.config import ARTIFACTS_DIR, REPORTS_DIR
from sncf.metrics import wape

REPORTS_DIR.mkdir(exist_ok=True)
val = pd.read_csv(ARTIFACTS_DIR / "validation_predictions.csv", parse_dates=["date"])
val["ape"] = (val["y"] - val["pred"]).abs() / val["y"]
val["mois"] = val["date"].dt.to_period("M").astype(str)
val.to_csv(REPORTS_DIR / "powerbi_validation.csv", index=False)

by_station = pd.DataFrame(
    [{"station": s, "wape": wape(g["y"], g["pred"]), "y_moyen": g["y"].mean()} for s, g in val.groupby("station")])
by_station.to_csv(REPORTS_DIR / "powerbi_par_gare.csv", index=False)

pd.read_csv(ARTIFACTS_DIR / "forecast_2023.csv").to_csv(REPORTS_DIR / "powerbi_previsions_2023.csv", index=False)
print("Exports écrits dans", REPORTS_DIR)