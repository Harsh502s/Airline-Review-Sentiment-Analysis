"""Which aspect ratings go with "recommended": LightGBM with SHAP, and logistic odds ratios.

These are associations in self-selected reviews, not causal effects.
Usage: python -m airline_reviews.analytics.drivers
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..models.common import ASPECTS, SEED, load_clean, metrics, write_json


def drivers(train: pd.DataFrame, test: pd.DataFrame, min_child: int = 50) -> dict:
    """Fit on train; importance and fit quality are measured on test."""
    x_tr, x_te = train[ASPECTS].astype(float), test[ASPECTS].astype(float)
    y_tr, y_te = train["label"].astype(int), test["label"].astype(int)
    gbm = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31,
                             min_child_samples=min_child, random_state=SEED, verbose=-1).fit(x_tr, y_tr)
    shap = gbm.predict(x_te, pred_contrib=True)[:, :-1]  # exact TreeSHAP, log-odds units
    logit = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                          LogisticRegression(max_iter=1000)).fit(x_tr, y_tr)
    return {
        "test_lightgbm": metrics(y_te, gbm.predict_proba(x_te)[:, 1]),
        "test_logistic": metrics(y_te, logit.predict_proba(x_te)[:, 1]),
        "mean_abs_shap": dict(sorted(zip(ASPECTS, np.abs(shap).mean(0).tolist()), key=lambda kv: -kv[1])),
        "odds_ratio_per_sd": dict(zip(ASPECTS, np.exp(logit[-1].coef_[0][:6]).tolist())),
        "missing_rate_train": train[ASPECTS].isna().mean().to_dict(),
    }


def main() -> None:
    """Overall and per-cabin drivers on source A."""
    df = load_clean()
    a = df[(df["source"] == "A") & df["label"].notna()]
    train, test = a[a["split"] == "train"], a[a["split"] == "test"]
    out = {"note": "association, not cause", "overall": drivers(train, test), "by_cabin": {}}
    for cabin, g in train.groupby("cabin"):
        t = test[test["cabin"] == cabin]
        if len(g) >= 1000 and t["label"].nunique() == 2:
            out["by_cabin"][str(cabin)] = drivers(g, t)
    write_json("drivers.json", out)
    print(out["overall"]["mean_abs_shap"], out["overall"]["test_lightgbm"])


if __name__ == "__main__":
    main()
