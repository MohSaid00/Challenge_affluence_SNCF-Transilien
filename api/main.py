from contextlib import asynccontextmanager
from datetime import date

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sncf.predictor import Predictor

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["predictor"] = Predictor()
    yield
    state.clear()


app = FastAPI(title="SNCF-Transilien : API d'affluence", version="0.2.0", lifespan=lifespan)


class Item(BaseModel):
    station: str = Field(examples=["7RP"])
    date: date


class Prediction(BaseModel):
    station: str
    date: date
    forecast: int = Field(description="Prévision réaliste des validations (avant plafond)")
    submitted: int = Field(description="Valeur envoyée au challenge (plafonnée, grèves réduites)")
    is_strike: bool = Field(description="Jour de grève connu à l'avance")


@app.get("/health")
def health():
    p = state["predictor"]
    return {"status": "ok", "stations": len(p.stations),
            "forecast_start": str(p.start.date()), "forecast_end": str(p.end.date())}


@app.get("/stations")
def stations():
    return state["predictor"].stations


@app.post("/predict", response_model=list[Prediction])
def predict(items: list[Item]):
    if not items:
        return []
    df = pd.DataFrame([i.model_dump() for i in items])
    try:
        out = state["predictor"].predict(df)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return [Prediction(station=i.station, date=i.date, forecast=round(r.forecast),
                       submitted=int(r.submitted), is_strike=bool(r.is_strike))
            for i, r in zip(items, out.itertuples())]