"""Кодировка пациента в признаки модели (та же, что в ноутбуках)."""
import pandas as pd

NUM = ["age", "trestbps", "chol", "thalch", "oldpeak"]
CP = ["asymptomatic", "atypical angina", "non-anginal", "typical angina"]
ECG = ["lv hypertrophy", "normal", "st-t abnormality"]
FEAT = NUM + ["sex", "fbs", "exang"] + [f"cp_{c}" for c in CP] + [f"restecg_{c}" for c in ECG]


def encode(df: pd.DataFrame) -> pd.DataFrame:
    f = df[NUM].astype(float).copy()
    f["sex"] = (df["sex"] == "Male").astype(int)
    f["fbs"] = df["fbs"].astype(bool).astype(int)
    f["exang"] = df["exang"].astype(bool).astype(int)
    # категории задаём явно, чтобы один пациент кодировался так же, как весь датасет
    for c in CP:
        f[f"cp_{c}"] = (df["cp"] == c).astype(int)
    for c in ECG:
        f[f"restecg_{c}"] = (df["restecg"] == c).astype(int)
    return f[FEAT]
