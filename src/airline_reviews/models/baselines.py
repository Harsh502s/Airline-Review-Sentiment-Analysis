"""TF-IDF + logistic regression / linear SVM. Fit on train, tune and calibrate on val.

Usage: python -m airline_reviews.models.baselines
"""

import os

import joblib
import mlflow
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .common import MODEL_DIR, ROOT, SEED, load_clean, metrics, model_text, write_json

GRID = {"logreg": [0.3, 1.0, 3.0, 10.0], "linear_svm": [0.03, 0.1, 0.3, 1.0]}


def make_vectorizer(min_df: int = 3) -> TfidfVectorizer:
    """Word 1-2 grams. No stop-word list: "not" and "no" carry the sentiment."""
    return TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, max_features=200_000,
                           sublinear_tf=True, strip_accents="unicode")


def train(df: pd.DataFrame, min_df: int = 3, grid: dict = GRID) -> dict:
    """Return {name: (model with predict_proba on raw strings, C, val metrics)}."""
    df = df[df["label"].notna()]
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    vec = make_vectorizer(min_df)
    x_tr, x_va = vec.fit_transform(model_text(tr)), vec.transform(model_text(va))
    y_tr, y_va = tr["label"].astype(int), va["label"].astype(int)
    out = {}
    for name, cs in grid.items():
        best = None
        for c in cs:
            clf = (LogisticRegression(C=c, max_iter=2000) if name == "logreg"
                   else LinearSVC(C=c, random_state=SEED)).fit(x_tr, y_tr)
            score = f1_score(y_va, clf.predict(x_va), average="macro")
            if best is None or score > best[0]:
                best = (score, c, clf)
        _, c, clf = best
        pipe = Pipeline([("tfidf", vec), ("clf", clf)])
        if name == "linear_svm":  # Platt scaling on val turns margins into probabilities
            pipe = CalibratedClassifierCV(FrozenEstimator(pipe)).fit(model_text(va).to_numpy(), y_va)
        out[name] = (pipe, c, metrics(y_va, pipe.predict_proba(model_text(va).to_numpy())[:, 1]))
    return out


def main() -> None:
    """Train both baselines, log to MLflow, save models and predictions, then evaluate."""
    from .evaluate import evaluate

    df = load_clean()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI",
                                           f"sqlite:///{(ROOT / 'data' / 'mlflow.db').as_posix()}"))
    mlflow.set_experiment("sentiment-baselines")
    models = train(df)
    scored = df[df["label"].notna() & df["split"].isin(["val", "test", "external"])]
    preds = scored[["review_id", "split", "label"]].copy()
    texts = model_text(scored).to_numpy()
    for name, (model, c, val) in models.items():
        preds[name] = model.predict_proba(texts)[:, 1]
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")
    champion = max(models, key=lambda n: models[n][2]["macro_f1"])  # chosen on val only
    joblib.dump(models[champion][0], MODEL_DIR / "sentiment.joblib")
    preds.to_parquet(MODEL_DIR / "baseline_predictions.parquet", index=False)

    report = evaluate(df, preds, champion, [n for n in models if n != champion][0])
    report["champion"] = champion
    report["tuned_C"] = {n: c for n, (_, c, _) in models.items()}
    write_json("sentiment_baselines.json", report)
    for name, (_, c, val) in models.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"C": c, "ngram": "1-2", "train_rows": int((df["split"] == "train").sum())})
            mlflow.log_metrics({f"val_{k}": v for k, v in val.items()})
            for split in ("test", "external"):
                mlflow.log_metrics({f"{split}_{k}": v for k, v in report["results"][name][split].items()
                                    if isinstance(v, (int, float))})
    for name, res in report["results"].items():
        print(name, {s: round(res[s]["macro_f1"], 4) for s in ("val", "test", "external")})
    print("champion", champion)


if __name__ == "__main__":
    main()
