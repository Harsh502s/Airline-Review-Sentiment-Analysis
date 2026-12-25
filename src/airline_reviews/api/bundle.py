"""Build or download the serving bundle, the only data the service needs.

    python -m airline_reviews.api.bundle build [--index-limit 3000]
    python -m airline_reviews.api.bundle fetch      # needs SERVING_REPO, and HF_TOKEN if private

`build` reads data/clean/reviews.parquet and data/models/ and writes data/serving/:
models, reviews.parquet without any review text (for SQL), stats.json and a local
Qdrant index of the newest source B reviews (those have a source link).
"""
import argparse
import json
import logging
import os
import shutil
from pathlib import Path

import pandas as pd

from airline_reviews.api.scoring import Scorer, export_aspects, export_sentiment
from airline_reviews.api.services import serving_dir
from airline_reviews.contracts import ASPECTS

log = logging.getLogger("bundle")
SQL_COLUMNS = ["review_id", "source", "airline", "review_date", "cabin", "route", "language",
               "label", "split", *ASPECTS]
FILES = ["sentiment.npz", "aspects.npz", "reviews.parquet", "stats.json"]


def _round(value, digits: int = 3):
    return None if pd.isna(value) else round(float(value), digits)


def build_stats(df: pd.DataFrame, min_reviews: int = 50) -> dict:
    """Aggregates for airlines with at least `min_reviews` reviews. No review text."""
    from airline_reviews.analytics.monthly import monthly

    counts = df["airline"].value_counts()
    df = df[df["airline"].isin(counts[counts >= min_reviews].index)]
    out = {"data_through": {s: str(g["review_date"].max().date()) for s, g in df.groupby("source")},
           "airlines": {}, "monthly": {}, "yearly_aspects": {}}
    for airline, g in df.groupby("airline"):
        entry = {}
        for name, part in g.groupby("source"):
            labelled = part["label"].dropna()  # earlier source B ratings carry no label
            entry[name.lower()] = {"n": len(labelled), "positive_share": _round(labelled.mean())}
            if name == "A":
                entry["a"]["aspects"] = {a: _round(part[a].mean(), 2) for a in ASPECTS}
        out["airlines"][airline] = entry
        rated = g[g["source"] == "A"]
        out["yearly_aspects"][airline] = [
            {"year": int(year), "n": len(part), **{a: _round(part[a].mean(), 2) for a in ASPECTS}}
            for year, part in rated.groupby(rated["review_date"].dt.year) if len(part) >= 10]
    for name, part in df.groupby("source"):
        for r in monthly(part).to_dict("records"):
            if r["n"]:
                out["monthly"].setdefault(r["airline"], []).append(
                    {"month": str(r["month"]), "source": name, "n": int(r["n"]),
                     "positive_share": _round(r["positive_share"])})
    return out


def export_models(model_dir: Path, out: Path, sample: list[str]) -> None:
    """Write the numpy models and check them against the originals on `sample`."""
    import joblib
    import numpy as np

    sentiment = joblib.load(model_dir / "sentiment.joblib")
    aspects = joblib.load(model_dir / "aspects.joblib")
    export_sentiment(sentiment, out / "sentiment.npz")
    export_aspects(aspects, out / "aspects.npz")
    light, heads = Scorer(out / "sentiment.npz"), Scorer(out / "aspects.npz")
    p = sentiment.predict_proba(sample)[:, 1]
    x = aspects.vec.transform(sample)
    ratings = np.column_stack([h.predict(x) for h in aspects.heads.values()])
    gap = max(np.abs(p - [light.probability(t) for t in sample]).max(),
              np.abs(ratings - [heads.raw(t) for t in sample]).max())
    if gap > 1e-4:
        raise ValueError(f"numpy models differ from the originals by {gap}")
    log.info("models exported; largest difference on %d reviews: %.2g", len(sample), gap)


def build_index(df: pd.DataFrame, path: Path, limit: int) -> int:
    """Index the newest `limit` reviews that have a source link into a local store."""
    from qdrant_client import QdrantClient

    from airline_reviews.rag.embed import FastEmbedder
    from airline_reviews.rag.store import Store

    rows = df[df["url"].notna()].sort_values("review_date", ascending=False).head(limit)
    shutil.rmtree(path, ignore_errors=True)
    client = QdrantClient(path=str(path))
    try:
        chunks = Store(client, FastEmbedder()).index(rows)
    finally:
        client.close()
    log.info("indexed %d chunks from %d reviews", chunks, len(rows))
    return chunks


def build(clean: str, model_dir: str, out: Path, index_limit: int) -> None:
    """Write the bundle. index_limit 0 skips the index (when using Qdrant Cloud)."""
    df = pd.read_parquet(clean)
    out.mkdir(parents=True, exist_ok=True)
    from airline_reviews.models.common import model_text

    sample = df.sample(min(len(df), 500), random_state=0)
    export_models(Path(model_dir), out, model_text(sample).tolist())
    df[SQL_COLUMNS].to_parquet(out / "reviews.parquet", index=False)
    (out / "stats.json").write_text(json.dumps(build_stats(df)), "utf-8")
    if index_limit:
        build_index(df, out / "qdrant", index_limit)


def fetch(out: Path | None = None) -> None:
    """Download the bundle from SERVING_REPO unless it is already there."""
    out = out or serving_dir()
    if all((out / f).exists() for f in FILES):
        return
    repo = os.getenv("SERVING_REPO")
    if not repo:
        log.warning("bundle incomplete and SERVING_REPO is not set; some endpoints will return 503")
        return
    from huggingface_hub import snapshot_download

    snapshot_download(repo, repo_type="dataset", local_dir=out, token=os.getenv("HF_TOKEN") or None,
                      revision=os.getenv("SERVING_REVISION") or None)


def main() -> None:
    """CLI entry point."""
    from dotenv import find_dotenv, load_dotenv

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["build", "fetch"])
    parser.add_argument("--input", default="data/clean/reviews.parquet")
    parser.add_argument("--models", default="data/models")
    parser.add_argument("--index-limit", type=int, default=3000)
    args = parser.parse_args()
    load_dotenv(find_dotenv(usecwd=True))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "fetch":
        fetch()
    else:
        build(args.input, args.models, serving_dir(), args.index_limit)


if __name__ == "__main__":
    main()
