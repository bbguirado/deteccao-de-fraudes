from functools import lru_cache
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from .data import ROOT, FEATURES

app = FastAPI(title="Detecção de fraude")


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    Time: float = Field(ge=0)
    V: list[float] = Field(min_length=28, max_length=28)
    Amount: float = Field(ge=0)


@lru_cache
def winner():
    name = pd.read_csv(ROOT/"reports/teste.csv").modelo.iloc[0]
    model, cut = joblib.load(ROOT/f"models/{name}.joblib")
    return name, model, cut


@app.post("/prever")
def predict(item: Transaction):
    name, model, cut = winner()
    frame = pd.DataFrame([[item.Time, *item.V, item.Amount]], columns=FEATURES)
    score = float(model.predict_proba(frame)[0, 1])
    return dict(modelo=name, escore=score, corte=cut, alerta=score >= cut)
