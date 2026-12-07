from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
DOCS_DIR = ROOT / "docs"

VAL_START = pd.Timestamp("2022-01-01")   # validation = 2022 (modèle entraîné avant)
TEST_START = pd.Timestamp("2023-01-01")  # test du challenge : 1er janv. -> 30 juin 2023
HORIZON_DAYS = 181

# Toute feature dérivée de y doit avoir un décalage >= 364 jours (même jour de semaine)
# pour être disponible au moment de prédire (sinon NaN en test).
HORIZON_SAFE_LAG = 364
LAGS = (364, 728)
ROLL_WINDOW = 28

# La MAPE du challenge est dominée par les jours où y s'effondre : on plafonne la prévision
# soumise au site. La prévision réaliste (avant plafond) reste disponible partout.
MAX_PRED = 120
K_STRIKE = 0.10   # prévision x0.10 les jours de grève connus à l'avance
STRIKE_DAYS = pd.DatetimeIndex(
    ["2023-01-19", "2023-01-31", "2023-02-07", "2023-02-11", "2023-02-16",   # journées de mobilisation
     *pd.date_range("2023-03-07", "2023-03-28"),                              # grève reconductible
     "2023-04-06", "2023-04-13", "2023-06-06"])
SEEDS = (0, 1, 2)
