"""Multi-task aspect baseline: one shared TF-IDF, one ridge head per aspect, missing values masked.

Usage: python -m airline_reviews.models.aspects
"""

import os

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .baselines import make_vectorizer
from .common import ASPECTS, MODEL_DIR, ROOT, load_clean, model_text, write_json


class AspectModel:
    """Predict the six 1-5 ratings from text."""

    def __init__(self, alphas: tuple = (0.3, 1.0, 3.0, 10.0), min_df: int = 3):
        self.alphas, self.vec, self.heads = alphas, make_vectorizer(min_df), {}

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> "AspectModel":
        """Fit the vocabulary on train; pick each head's alpha by val MAE."""
        x_tr, x_va = self.vec.fit_transform(model_text(train)), self.vec.transform(model_text(val))
        for a in ASPECTS:
            m_tr, m_va = train[a].notna().to_numpy(), val[a].notna().to_numpy()
            fits = [Ridge(alpha=al).fit(x_tr[m_tr], train[a][m_tr]) for al in self.alphas]
            self.heads[a] = min(fits, key=lambda f: np.abs(
                np.clip(f.predict(x_va[m_va]), 1, 5) - val[a][m_va]).mean())
        return self

    def predict(self, texts) -> pd.DataFrame:
        """One column per aspect, clipped to 1-5."""
        x = self.vec.transform(texts)
        return pd.DataFrame({a: np.clip(h.predict(x), 1, 5) for a, h in self.heads.items()})


def score(model: AspectModel, train: pd.DataFrame, val: pd.DataFrame, part: pd.DataFrame) -> dict:
    """MAE and within-one-star rate per aspect, next to predicting the train mean or val median."""
    pred = model.predict(model_text(part))
    out = {}
    for a in ASPECTS:
        mask = part[a].notna().to_numpy()
        err = np.abs(pred[a].to_numpy()[mask] - part[a].to_numpy()[mask])
        out[a] = {"n": int(mask.sum()), "mae": float(err.mean()), "within_1": float((err <= 1).mean()),
                  "mae_train_mean": float(np.abs(part[a][mask] - train[a].mean()).mean()),
                  "mae_val_median": float(np.abs(part[a][mask] - val[a].median()).mean())}
    return out


def main() -> None:
    """Train on source A, report val and test."""
    from airline_reviews.models.aspects import AspectModel  # picklable path, not __main__

    df = load_clean()
    train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))
    model = AspectModel().fit(train, val)
    report = {"val": score(model, train, val, val), "test": score(model, train, val, test),
              "alpha": {a: h.alpha for a, h in model.heads.items()}}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "aspects.joblib")
    write_json("aspect_baseline.json", report)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI",
                                           f"sqlite:///{(ROOT / 'data' / 'mlflow.db').as_posix()}"))
    mlflow.set_experiment("aspect-baseline")
    with mlflow.start_run(run_name="tfidf-ridge"):
        mlflow.log_metrics({f"{s}_mae_{a}": v["mae"] for s in ("val", "test")
                            for a, v in report[s].items()})
    for a, v in report["test"].items():
        print(a, v)


if __name__ == "__main__":
    main()
