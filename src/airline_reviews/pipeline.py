"""Build data/clean/reviews.parquet: stage, quarantine, dedupe, label, detect language, split.

Usage (from the repo root): python -m airline_reviews.pipeline
"""

import argparse
import logging
import os
from pathlib import Path

import pandas as pd
from py3langid.langid import MODEL_FILE, LanguageIdentifier

from airline_reviews.contracts import CLEAN, CLEAN_COLUMNS, quarantine
from airline_reviews.data import time_split
from airline_reviews.ingest import load_source_a, load_source_b

log = logging.getLogger("pipeline")
PREFIX_CHARS = 100  # cross-source match length: catches copies with edited endings
SHORT_KEY = 30      # shorter texts ("Very bad") only match within one airline and day
B_TEN_POINT_FROM = "2019-02-09"  # no earlier B rating exceeds 7: a different scale, so unlabelled


def text_key(text: pd.Series) -> pd.Series:
    """Lower-cased letters and digits only, for matching repeated reviews."""
    return text.str.lower().str.replace(r"[\W_]+", "", regex=True)


def dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop repeats within each source (oldest kept), then B reviews already in A."""
    df = df.sort_values(["review_date", "review_id"], kind="stable")
    key = text_key(df["text"])
    context = (df["airline"] + df["review_date"].astype(str)).where(key.str.len() < SHORT_KEY, "")
    within = pd.DataFrame({"s": df["source"], "k": key, "c": context}).duplicated()
    df, key = df[~within], key[~within]
    prefix = key.str[:PREFIX_CHARS]
    in_a = set(prefix[(df["source"] == "A") & (key.str.len() >= SHORT_KEY)])
    across = (df["source"] == "B") & prefix.isin(in_a)
    stats = {"within_source": int(within.sum()), "cross_source": int(across.sum())}
    return df[~across].sort_index(), stats


def label(df: pd.DataFrame) -> pd.Series:
    """A: Recommended yes/no. B from B_TEN_POINT_FROM: rating 0-4 negative, 5-6 none, 7-10 positive.

    Earlier B reviews get no label. Rating 0 is a real score: those texts are as negative as rating 1 (see report).
    """
    out = pd.Series(pd.NA, index=df.index, dtype="Int8")
    a, b = df["source"] == "A", df["source"] == "B"
    b &= df["review_date"] >= B_TEN_POINT_FROM
    out[(a & (df["recommended"] == "yes")) | (b & (df["rating"] >= 7))] = 1
    out[(a & (df["recommended"] == "no")) | (b & (df["rating"] <= 4))] = 0
    return out


def detect_language(texts: pd.Series) -> list[str]:
    """ISO 639-1 code per text (py3langid on the first 1000 characters)."""
    identifier = LanguageIdentifier.from_model_file(MODEL_FILE)
    identifier.set_languages([c for c in identifier.nb_classes if len(c) == 2])
    return [identifier.classify(t[:1000])[0] for t in texts]


def assign_splits(df: pd.DataFrame) -> pd.Series:
    """Source A by date into train/val/test; source B is external."""
    out = pd.Series("external", index=df.index, dtype="str")
    for name, part in zip(("train", "val", "test"), time_split(df[df["source"] == "A"])):
        out[part.index] = name
    return out


def build(staged: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Turn staged rows into (clean table, quarantined rows, dedup counts)."""
    good, bad = quarantine(staged)
    good, stats = dedupe(good)
    good = good.reset_index(drop=True)
    if set(good["source"]) != {"A", "B"}:
        raise ValueError(f"expected rows from both sources, got {sorted(set(good['source']))}")
    good["label"] = label(good)
    good["language"] = detect_language(good["text"])
    good["split"] = assign_splits(good)
    return CLEAN.validate(good[CLEAN_COLUMNS]), bad, stats


def _write(df: pd.DataFrame, path: Path) -> None:
    """Write atomically, so a failed run keeps the previous file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix == ".parquet":
        df.to_parquet(tmp, index=False)
    else:
        df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)


def report(clean: pd.DataFrame) -> str:
    """Row counts per source, split and label."""
    labels = clean["label"].astype("str").fillna("unlabelled").replace("<NA>", "unlabelled")
    table = pd.crosstab([clean["source"], clean["split"]], labels, margins=True)
    return f"{table}\n\nlanguages: {clean['language'].value_counts().head(8).to_dict()}"


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-a", default="airline_df.csv")
    parser.add_argument("--source-b", default="data/raw/airlineratings_reviews.csv")
    parser.add_argument("--data-dir", default="data", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    staged = pd.concat([load_source_a(args.source_a), load_source_b(args.source_b)], ignore_index=True)
    log.info("staged: %s", staged["source"].value_counts().to_dict())
    clean, bad, stats = build(staged)
    _write(bad, args.data_dir / "quarantine" / "quarantine.csv")
    _write(clean, args.data_dir / "clean" / "reviews.parquet")
    log.info("quarantined %d rows: %s", len(bad), bad.groupby(["source", "reason"]).size().to_dict())
    log.info("duplicates removed: %s", stats)
    log.info("wrote %d rows\n%s", len(clean), report(clean))


if __name__ == "__main__":
    main()
