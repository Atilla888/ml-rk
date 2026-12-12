"""Обучение модели риска: python -m src.train

Сохраняет models/model.joblib, models/meta.json, models/reference.csv,
старую версию кладёт в models/archive/, параметры и метрики пишет в MLflow (./mlruns).
"""
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEAT, NUM, encode

SEED = 42
THRESHOLD = 0.5
THRESHOLD_FEMALE = 0.25  # из этапа 3: выравнивает TPR мужчин и женщин
MODELS = Path("models")


def tpr(y, pred):
    return float(pred[y == 1].mean())


def main():
    clean = pd.read_csv("data/clean.csv")
    train, test = train_test_split(clean, test_size=0.3, stratify=clean["target"], random_state=SEED)

    model = make_pipeline(
        ColumnTransformer([("num", StandardScaler(), NUM)], remainder="passthrough"),
        LogisticRegression(max_iter=1000),
    )
    model.fit(encode(train), train["target"])

    p = model.predict_proba(encode(test))[:, 1]
    female = (test["sex"] == "Female").values
    pred = (p >= np.where(female, THRESHOLD_FEMALE, THRESHOLD)).astype(int)
    y = test["target"].values
    metrics = {
        "auc": roc_auc_score(y, p),
        "accuracy": float((pred == y).mean()),
        "tpr_gap_sex": tpr(y[~female], pred[~female]) - tpr(y[female], pred[female]),
    }

    # архив текущей версии — для отката
    MODELS.mkdir(exist_ok=True)
    if (MODELS / "model.joblib").exists():
        old = json.loads((MODELS / "meta.json").read_text())["version"]
        (MODELS / "archive").mkdir(exist_ok=True)
        shutil.copy(MODELS / "model.joblib", MODELS / "archive" / f"model_{old}.joblib")
        shutil.copy(MODELS / "meta.json", MODELS / "archive" / f"meta_{old}.json")

    version = datetime.now().strftime("%Y%m%d-%H%M%S")
    joblib.dump(model, MODELS / "model.joblib")
    meta = {"version": version, "features": FEAT, "threshold": THRESHOLD,
            "threshold_female": THRESHOLD_FEMALE, "metrics": metrics}
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    train[NUM].to_csv(MODELS / "reference.csv", index=False)  # эталон для мониторинга дрейфа

    # файловое хранилище MLflow (без базы данных) — достаточно для учебного проекта
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("heart-risk")
    with mlflow.start_run(run_name=version):
        mlflow.log_params({"model": "LogisticRegression", "threshold": THRESHOLD,
                           "threshold_female": THRESHOLD_FEMALE, "seed": SEED})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(MODELS / "meta.json"))

    print(version, {k: round(v, 3) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
