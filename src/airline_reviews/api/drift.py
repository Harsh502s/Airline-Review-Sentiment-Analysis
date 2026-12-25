"""Weekly data drift check: newest source B reviews against the ones before them.

    python -m airline_reviews.api.drift [--days 90] [--output drift.json]

Population stability index per feature; above 0.2 counts as drift. Exit code 1 means the
check could not run or too many scraped rows failed the data contract. Drift itself only warns.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THRESHOLD = 0.2
MAX_QUARANTINE = 0.05


def psi(reference: pd.Series, current: pd.Series) -> float:
    """Population stability index of two categorical samples."""
    ref, cur = reference.value_counts(normalize=True), current.value_counts(normalize=True)
    keys = ref.index.union(cur.index)
    r = ref.reindex(keys, fill_value=0).to_numpy() + 1e-4
    c = cur.reindex(keys, fill_value=0).to_numpy() + 1e-4
    return float(np.sum((c - r) * np.log(c / r)))


def features(df: pd.DataFrame) -> dict[str, pd.Series]:
    """The categorical views of a review frame that are compared."""
    words = df["text"].str.split().str.len()
    return {
        "length": pd.cut(words, [0, 30, 60, 100, 160, 260, np.inf]).astype(str),
        "sentiment_label": df["label"].astype("str").fillna("none"),
        "cabin": df["cabin"].astype("str").fillna("none"),
        "language": pd.Series(np.where(df["language"] == "en", "en", "other"), index=df.index),
    }


def check(df: pd.DataFrame, days: int = 90, min_rows: int = 100) -> dict:
    """Compare the last `days` of source B with all earlier source B rows."""
    b = df[df["source"] == "B"]
    cut = b["review_date"].max() - pd.Timedelta(days=days)
    old, new = b[b["review_date"] <= cut], b[b["review_date"] > cut]
    if len(old) < min_rows or len(new) < min_rows:
        raise ValueError(f"too few rows: {len(old)} reference, {len(new)} current")
    f_old, f_new = features(old), features(new)
    scores = {name: round(psi(f_old[name], f_new[name]), 4) for name in f_old}
    return {"current_from": str(cut.date()), "reference_rows": len(old), "current_rows": len(new),
            "threshold": THRESHOLD, "psi": scores,
            "drifted": [n for n, v in scores.items() if v > THRESHOLD]}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default="data/clean/reviews.parquet")
    parser.add_argument("--quarantine", default="data/quarantine/quarantine.csv")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--output", default="data/drift.json")
    args = parser.parse_args(argv)
    df = pd.read_parquet(args.input)
    report = check(df, args.days)
    bad = pd.read_csv(args.quarantine, usecols=["source"])
    scraped = int((df["source"] == "B").sum())
    rejected = int((bad["source"] == "B").sum())
    report["quarantine_share"] = round(rejected / (scraped + rejected), 4)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2), "utf-8")
    print(json.dumps(report, indent=2))
    if report["drifted"]:
        print(f"::warning::data drift in {', '.join(report['drifted'])}")
    if report["quarantine_share"] > MAX_QUARANTINE:
        print("::error::too many scraped rows failed the data contract")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
