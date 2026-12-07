"""Image réel vs prédiction : python scripts/plot.py [CODE_GARE]  ->  docs/prediction_check.png
(à lancer après `python -m sncf.train`)"""
import sys

import pandas as pd

from sncf.config import ARTIFACTS_DIR, DOCS_DIR
from sncf.plots import overview

allp = pd.read_csv(ARTIFACTS_DIR / "predictions_all.csv.gz", parse_dates=["date"])
DOCS_DIR.mkdir(exist_ok=True)
out = DOCS_DIR / "prediction_check.png"
overview(allp, sys.argv[1] if len(sys.argv) > 1 else None).savefig(out, dpi=130)
print("écrit :", out)