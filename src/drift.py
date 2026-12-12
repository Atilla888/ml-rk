"""Мониторинг дрейфа: PSI и KS-тест."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_ALERT = 0.2   # PSI > 0.2 — сильный сдвиг
KS_ALPHA = 0.01   # p < 0.01 — распределения различаются


def psi(ref, cur, bins=10):
    """Population Stability Index; бины — квантили эталона."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ref.columns:
        ks = ks_2samp(ref[col], cur[col])
        value = psi(ref[col], cur[col])
        rows.append({"feature": col, "PSI": value, "KS": ks.statistic, "KS_p": ks.pvalue,
                     "alert": value > PSI_ALERT or ks.pvalue < KS_ALPHA})
    return pd.DataFrame(rows).set_index("feature")


if __name__ == "__main__":
    # python -m src.drift new_batch.csv
    import sys

    ref = pd.read_csv("models/reference.csv")
    cur = pd.read_csv(sys.argv[1])
    print(drift_report(ref, cur[ref.columns]).round(3))
