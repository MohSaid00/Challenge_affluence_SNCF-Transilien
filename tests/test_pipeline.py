import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from make_synthetic_data import make

    from sncf import model, train

    root = tmp_path_factory.mktemp("run")
    make(root / "data", n_stations=4)
    model.PARAMS["n_estimators"] = 60
    train.main(root / "data", root / "artifacts", experiment="ci")
    return root


def test_training_beats_naive(trained):
    m = json.loads((trained / "artifacts" / "metrics.json").read_text())
    assert m["wape_validation"] < 0.25
    assert m["wape_validation"] <= m["wape_naive_n1"] * 1.5
    assert (trained / "artifacts" / "submission.csv").exists()


def test_api(trained, monkeypatch):
    import main as api_main

    from sncf import predictor

    monkeypatch.setattr(api_main, "Predictor", lambda: predictor.Predictor(trained / "artifacts"))
    with TestClient(api_main.app) as c:
        assert c.get("/health").json()["status"] == "ok"
        body = [{"station": "S00", "date": "2023-03-14"}]
        r = c.post("/predict", json=body)
        assert r.status_code == 200
        out = r.json()[0]
        assert out["forecast"] > 0 and out["submitted"] <= 120 and out["is_strike"] is True
        assert c.post("/predict", json=[{"station": "ZZZ", "date": "2023-03-14"}]).status_code == 422
        assert c.post("/predict", json=[{"station": "S00", "date": "2024-03-14"}]).status_code == 422