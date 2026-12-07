"""Entraînement + validation + suivi MLflow.

Validation : modèle entraîné AVANT 2022, évalué sur 2022 (jamais vu). Puis modèle final entraîné jusqu'au
31/12/2022 pour prévoir le test (S1 2023). Écrit dans artifacts/ : model.joblib, metrics.json,
predictions_all.csv.gz (réel + prédiction, toute la période), validation_predictions.csv,
forecast_2023.csv, submission.csv.
    python -m sncf.train [--data-dir data] [--out-dir artifacts]
"""
import argparse
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

from . import __version__
from .config import ARTIFACTS_DIR, DATA_DIR, MAX_PRED, TEST_START, VAL_START
from .data import load_panel
from .features import FEATURES, build_features
from .metrics import mape, network_wape, wape
from .model import PARAMS, finalize, fit, is_strike, predict_raw, training_rows


def validate(known: pd.DataFrame):
    """Modèle entraîné avant 2022 : prédit tout l'historique <2023 (déjà vu avant 2022, jamais vu en 2022)."""
    models = fit(known[known["date"] < VAL_START], seeds=(0,))
    pool = known[known["date"] < TEST_START]
    pred = pool[["date", "station", "y"]].copy()
    pred["pred"] = predict_raw(models, pool)
    pred["split"] = np.where(pred["date"] < VAL_START, "train", "validation")
    va = pred[pred["split"] == "validation"].copy()
    va["pred_capped"] = finalize(va["pred"], va["date"])

    pool_va = pool.loc[va.index]
    naive = pool_va["y_lag_364"].fillna(pool_va["y_lag364_roll28"])
    res = {
        "wape_validation": wape(va["y"], va["pred"]),
        "wape_naive_n1": wape(va["y"], naive),
        "wape_network_total": network_wape(va),
        "mape_submitted": mape(va["y"], va["pred_capped"]),
        "mape_unconstrained": mape(va["y"], va["pred"]),
        "n_train": int((known["date"] < VAL_START).sum()), "n_val": len(va),
    }
    return res, pred, va


def main(data_dir: Path = DATA_DIR, out_dir: Path = ARTIFACTS_DIR, experiment="sncf-affluence"):
    out_dir.mkdir(exist_ok=True, parents=True)
    df = build_features(load_panel(data_dir))
    known = training_rows(df)

    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"lgbm-v{__version__}"):
        mlflow.log_params({**{k: v for k, v in PARAMS.items() if k != "verbose"},
                           "max_pred": MAX_PRED, "n_features": len(FEATURES)})
        res, pred_all, va = validate(known)
        mlflow.log_metrics({k: v for k, v in res.items() if isinstance(v, float)})
        print(json.dumps(res, indent=2))

        # Modèle final : entraîné jusqu'au 31/12/2022, prévision du test
        models = fit(known[known["date"] < TEST_START])
        test = df[df["date"] >= TEST_START].copy()
        test["pred_raw"] = predict_raw(models, test)
        test["pred_submitted"] = finalize(test["pred_raw"], test["date"])
        test["is_strike"] = is_strike(test["date"])

        test_rows = test[["date", "station", "y"]].assign(pred=test["pred_raw"], split="test")
        allp = pd.concat([pred_all, test_rows], ignore_index=True)
        allp["pred"] = allp["pred"].round(1)

        joblib.dump({"models": models, "features": FEATURES}, out_dir / "model.joblib")
        allp.to_csv(out_dir / "predictions_all.csv.gz", index=False)
        va.assign(pred=va["pred"].round(1)).to_csv(out_dir / "validation_predictions.csv", index=False)
        fc = test[["index", "date", "station", "pred_raw", "pred_submitted", "is_strike"]]
        fc.assign(pred_raw=fc["pred_raw"].round(1)).to_csv(out_dir / "forecast_2023.csv", index=False)
        sub = pd.DataFrame({"index": test["index"], "y": test["pred_submitted"]})
        sample = data_dir / "sample_submission.csv"
        if sample.exists():
            sub = pd.read_csv(sample)[["index"]].merge(sub, on="index", how="left")
            assert sub["y"].notna().all(), "soumission incomplète"
        sub.to_csv(out_dir / "submission.csv", index=False)
        (out_dir / "metrics.json").write_text(json.dumps(res, indent=2))
        mlflow.log_artifacts(str(out_dir))
        print(f"submission.csv écrit ({len(sub):,} lignes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR)
    a = ap.parse_args()
    main(a.data_dir, a.out_dir)