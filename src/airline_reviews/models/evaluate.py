"""Metrics, calibration, bootstrap intervals, slices and error samples."""

import pandas as pd

from .common import bootstrap, metrics, reliability, write_json

MIN_SLICE = 100


def slice_metrics(df: pd.DataFrame, column: str, min_n: int = MIN_SLICE) -> list[dict]:
    """Metrics per value of `column` for groups with at least `min_n` rows. Needs `label`, `p`."""
    groups = df.groupby(df[column].astype("string").fillna("unknown"))
    rows = [{column: str(key), **metrics(g["label"], g["p"])} for key, g in groups if len(g) >= min_n]
    return sorted(rows, key=lambda r: r["macro_f1"])


def error_samples(df: pd.DataFrame, k: int = 15) -> list[dict]:
    """The `k` most confident mistakes of each kind, with a short excerpt."""
    wrong = df[(df["p"] >= 0.5) != (df["label"] == 1)]
    picks = pd.concat([wrong[wrong["label"] == 0].nlargest(k, "p"),
                       wrong[wrong["label"] == 1].nsmallest(k, "p")])
    return [{"review_id": r.review_id, "airline": r.airline, "language": r.language,
             "label": int(r.label), "p_positive": round(float(r.p), 4), "excerpt": r.text[:200]}
            for r in picks.itertuples()]


def evaluate(df: pd.DataFrame, preds: pd.DataFrame, champion: str, other: str | None = None,
             n_boot: int = 1000) -> dict:
    """Full report for the model columns in `preds`; slices and errors for `champion`."""
    names = [c for c in preds.columns if c not in ("review_id", "split", "label")]
    results = {}
    for name in names:
        results[name] = {}
        for split, g in preds.groupby("split"):
            y, p = g["label"].astype(int).to_numpy(), g[name].to_numpy()
            res = metrics(y, p)
            if split != "val":
                res["ci95"] = bootstrap(y, p, n_boot=n_boot)
                res["ece"], res["reliability"] = reliability(y, p)
            results[name][split] = res
    report = {"results": results, "slices": {}}
    if other:
        report["paired_difference"] = {"comparison": f"{champion} minus {other}"}
    for split, g in preds[preds["split"] != "val"].groupby("split"):
        if other:
            report["paired_difference"][split] = bootstrap(g["label"].astype(int), g[champion],
                                                           g[other], n_boot=n_boot)
        full = df.merge(g[["review_id", champion]], on="review_id").rename(columns={champion: "p"})
        full["year"] = full["review_date"].dt.year
        full["english"] = full["language"].eq("en").map({True: "en", False: "non-en"})
        report["slices"][split] = {c: slice_metrics(full, c)
                                   for c in ("airline", "cabin", "year", "language", "english")}
        write_json(f"errors_{split}.json", error_samples(full))
    return report
