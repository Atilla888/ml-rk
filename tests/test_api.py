from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

PATIENT = {"age": 58, "sex": "Male", "cp": "asymptomatic", "trestbps": 140, "chol": 260,
           "fbs": False, "restecg": "normal", "thalch": 120, "exang": True, "oldpeak": 2.0}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_ok():
    r = client.post("/predict", json=PATIENT)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1
    assert body["risk"] in ("high", "low")
    assert "не диагноз" in body["disclaimer"]


def test_high_risk_patient():
    # ишемия при нагрузке — должен быть высокий риск
    assert client.post("/predict", json=PATIENT).json()["risk"] == "high"


def test_female_threshold():
    r = client.post("/predict", json={**PATIENT, "sex": "Female"})
    assert r.json()["threshold"] == 0.25


def test_zero_cholesterol_rejected():
    # 0 в данных означал пропуск — API его не принимает
    assert client.post("/predict", json={**PATIENT, "chol": 0}).status_code == 422


def test_unknown_category_rejected():
    assert client.post("/predict", json={**PATIENT, "cp": "headache"}).status_code == 422


def test_missing_field_rejected():
    body = {k: v for k, v in PATIENT.items() if k != "age"}
    assert client.post("/predict", json=body).status_code == 422
