"""API оценки риска ИБС: uvicorn app.main:app"""
import json
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features import encode

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
model = joblib.load(MODEL_DIR / "model.joblib")
meta = json.loads((MODEL_DIR / "meta.json").read_text())

DISCLAIMER = ("Это не диагноз. Учебная модель оценки риска ИБС на данных UCI Heart Disease (1980-е). "
              "Решение принимает врач.")

app = FastAPI(title="Heart disease risk API", version=meta["version"])


class Patient(BaseModel):
    age: int = Field(ge=18, le=100)
    sex: Literal["Male", "Female"]
    cp: Literal["asymptomatic", "atypical angina", "non-anginal", "typical angina"]
    trestbps: float = Field(ge=60, le=250, description="давление в покое, мм рт. ст.")
    chol: float = Field(ge=80, le=700, description="холестерин, мг/дл; 0 не принимается")
    fbs: bool
    restecg: Literal["lv hypertrophy", "normal", "st-t abnormality"]
    thalch: float = Field(ge=50, le=250, description="максимальный пульс на нагрузке")
    exang: bool
    oldpeak: float = Field(ge=-5, le=10, description="депрессия ST при нагрузке")


class Prediction(BaseModel):
    probability: float
    risk: Literal["high", "low"]
    threshold: float
    model_version: str
    disclaimer: str


@app.get("/health")
def health():
    return {"status": "ok", "model_version": meta["version"]}


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient):
    p = float(model.predict_proba(encode(pd.DataFrame([patient.model_dump()])))[0, 1])
    threshold = meta["threshold_female"] if patient.sex == "Female" else meta["threshold"]
    return Prediction(probability=round(p, 4), risk="high" if p >= threshold else "low",
                      threshold=threshold, model_version=meta["version"], disclaimer=DISCLAIMER)
