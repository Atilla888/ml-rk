import numpy as np
import pandas as pd

from src.drift import drift_report, psi
from src.features import FEAT, encode

rng = np.random.default_rng(0)


def test_psi_same_distribution_small():
    x = rng.normal(0, 1, 5000)
    assert psi(x, rng.normal(0, 1, 5000)) < 0.05


def test_psi_shift_large():
    assert psi(rng.normal(0, 1, 5000), rng.normal(1, 1, 5000)) > 0.2


def test_report_flags_shifted_feature():
    ref = pd.DataFrame({"a": rng.normal(0, 1, 1000), "b": rng.normal(0, 1, 1000)})
    cur = pd.DataFrame({"a": rng.normal(0, 1, 1000), "b": rng.normal(2, 1, 1000)})
    rep = drift_report(ref, cur)
    assert rep.loc["b", "alert"] and not rep.loc["a", "alert"]


def test_encode_single_patient():
    df = pd.DataFrame([{"age": 50, "sex": "Female", "cp": "non-anginal", "trestbps": 120, "chol": 200,
                        "fbs": False, "restecg": "normal", "thalch": 150, "exang": False, "oldpeak": 0.0}])
    f = encode(df)
    assert list(f.columns) == FEAT
    assert f["cp_non-anginal"].iloc[0] == 1 and f[[c for c in FEAT if c.startswith("cp_")]].sum(axis=1).iloc[0] == 1
