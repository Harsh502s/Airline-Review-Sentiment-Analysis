"""Shared loading, metrics and report writing."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score

ROOT = Path(__file__).resolve().parents[3]
CLEAN_PATH = ROOT / "data" / "clean" / "reviews.parquet"
MODEL_DIR = ROOT / "data" / "models"
REPORTS = ROOT / "reports"
ASPECTS = ["seat_comfort", "cabin_staff", "food", "entertainment", "ground_service", "value"]
SEED = 42


def load_clean(path: str | Path = CLEAN_PATH) -> pd.DataFrame:
    """Read the clean review table."""
    return pd.read_parquet(path)


def model_text(df: pd.DataFrame) -> pd.Series:
    """Title and body as one string, which is what the text models read."""
    return (df["title"].fillna("") + "\n" + df["text"]).str.strip()


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """Binary metrics from true labels and positive-class probabilities."""
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    out = {
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
        "macro_f1": float(f1_score(y, p >= 0.5, average="macro", labels=[0, 1], zero_division=0)),
        "accuracy": float(((p >= 0.5) == y).mean()),
        "brier": float(brier_score_loss(y, p, pos_label=1)),
    }
    if 0 < y.sum() < len(y):
        out["pr_auc_positive"] = float(average_precision_score(y, p))
        out["pr_auc_negative"] = float(average_precision_score(1 - y, 1 - p))
    return out


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error of the positive probability, and the bin table."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            conf, acc = float(p[mask].mean()), float(y[mask].mean())
            ece += mask.mean() * abs(conf - acc)
            table.append({"bin": b, "n": int(mask.sum()), "mean_predicted": conf, "observed": acc})
    return float(ece), table


def bootstrap(y: np.ndarray, p: np.ndarray, p_base: np.ndarray | None = None,
              n_boot: int = 1000, seed: int = SEED) -> dict:
    """95% percentile intervals. With `p_base`, intervals are for the paired difference p - p_base."""
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    keys = ["macro_f1", "pr_auc_positive", "pr_auc_negative"]
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        m = metrics(y[i], p[i])
        base = metrics(y[i], np.asarray(p_base)[i]) if p_base is not None else {}
        for k in keys:
            if k in m:
                draws[k].append(m[k] - base.get(k, 0.0))
    return {k: [float(v) for v in np.percentile(d, [2.5, 97.5])] for k, d in draws.items() if d}


def write_json(name: str, obj: object) -> Path:
    """Write `obj` to reports/<name> (REPORTS_DIR overrides the folder)."""
    path = Path(os.environ.get("REPORTS_DIR", REPORTS)) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return path
