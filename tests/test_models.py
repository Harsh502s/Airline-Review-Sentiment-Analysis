"""Models and evaluation on small made-up data."""

import numpy as np
import pandas as pd

from airline_reviews.models.aspects import AspectModel, score
from airline_reviews.models.baselines import train
from airline_reviews.models.common import ASPECTS, bootstrap, metrics, model_text, reliability
from airline_reviews.models.evaluate import evaluate


def make_reviews(n: int = 120) -> pd.DataFrame:
    """Alternating good and bad reviews in date order, one split per third."""
    good = np.arange(n) % 2 == 0
    split = np.repeat(["train", "val", "test", "external"], n // 4)
    df = pd.DataFrame({
        "review_id": [f"a-{i}" for i in range(n)],
        "airline": "Test Air", "cabin": "economy", "language": "en",
        "review_date": pd.date_range("2020-01-01", periods=n, freq="7D"),
        "title": None,
        "text": np.where(good, "great friendly crew lovely flight", "awful delay rude staff never again"),
        "label": pd.array(good.astype(int), dtype="Int8"), "split": split})
    for a in ASPECTS:
        df[a] = np.where(good, 5.0, 1.0)
    df.loc[::5, "food"] = np.nan
    return df


def test_metrics_and_calibration():
    y, p = np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])
    m = metrics(y, p)
    assert m["macro_f1"] == 1.0 and m["pr_auc_negative"] == 1.0
    assert abs(reliability(y, p)[0] - 0.15) < 1e-9


def test_paired_bootstrap_of_identical_models_is_zero():
    y = np.array([0, 1] * 20)
    p = np.random.default_rng(0).random(40)
    assert bootstrap(y, p, p, n_boot=20)["macro_f1"] == [0.0, 0.0]


def test_baselines_learn_and_evaluate(tmp_path, monkeypatch):
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))
    df = make_reviews()
    models = train(df, min_df=1, grid={"logreg": [1.0], "linear_svm": [1.0]})
    preds = df[df["split"] != "train"][["review_id", "split", "label"]].copy()
    for name, (model, _, val) in models.items():
        assert val["macro_f1"] == 1.0
        preds[name] = model.predict_proba(model_text(df.loc[preds.index]).to_numpy())[:, 1]
    report = evaluate(df, preds, "logreg", "linear_svm", n_boot=10)
    assert report["results"]["logreg"]["external"]["macro_f1"] == 1.0
    assert set(report["paired_difference"]) == {"comparison", "test", "external"}
    assert (tmp_path / "errors_test.json").exists()


def test_aspects_ignore_missing_and_beat_mean():
    df = make_reviews()
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    model = AspectModel(alphas=(0.1,), min_df=1).fit(tr, va)
    res = score(model, tr, va, va)
    assert res["food"]["mae_val_median"] == np.abs(va["food"].dropna() - va["food"].median()).mean()
    assert res["food"]["n"] == va["food"].notna().sum()
    assert res["food"]["mae"] < res["food"]["mae_train_mean"]
