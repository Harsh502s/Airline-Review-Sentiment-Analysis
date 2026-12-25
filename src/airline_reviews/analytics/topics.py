"""BERTopic on a sample of negative reviews (CPU), with yearly trends.

Usage: python -m airline_reviews.analytics.topics [sample_size]
"""

import re
import sys

import pandas as pd

from ..models.common import SEED, load_clean, write_json


def topic_trends(years: pd.Series, topics: pd.Series) -> dict:
    """Share of each year's sampled reviews that fall in each topic."""
    tab = pd.crosstab(years.to_numpy(), topics.to_numpy(), normalize="index")
    return {int(y): {int(t): float(v) for t, v in row.items()} for y, row in tab.iterrows()}


def sample_negative(df: pd.DataFrame, size: int) -> pd.DataFrame:
    """Random English negative reviews from both sources."""
    neg = df[(df["label"] == 0) & (df["language"] == "en")]
    return neg.sample(min(size, len(neg)), random_state=SEED).reset_index(drop=True)


def mask_names(texts: pd.Series, names: pd.Series) -> pd.Series:
    """Remove airline and city names, otherwise topics group by carrier or route, not complaint."""
    words = {w for name in names.dropna().unique() for w in re.findall(r"[^\W\d_]{2,}", name.lower())}
    words -= {"air", "airlines", "airways", "to", "via", "and", "of", "the"}  # keep "air conditioning"
    pattern = r"\b(?:" + "|".join(sorted(map(re.escape, words))) + r"|airlines?|airways)\b"
    return texts.str.replace(pattern, " ", case=False, regex=True)


def main(size: int = 8000) -> None:
    """Fit topics and write reports/topics.json."""
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
    from umap import UMAP

    s = sample_negative(load_clean(), size)
    docs = mask_names(s["text"], pd.concat([s["airline"], s["route"]])).tolist()
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    emb = encoder.encode(docs, batch_size=64, show_progress_bar=False)
    model = BERTopic(
        embedding_model=encoder,
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED),
        hdbscan_model=HDBSCAN(min_cluster_size=60, min_samples=10, prediction_data=True,
                              cluster_selection_method="leaf"),
        vectorizer_model=CountVectorizer(stop_words=[*ENGLISH_STOP_WORDS, "flight", "flights", "fly", "flew"], ngram_range=(1, 2), min_df=5),
    )
    topics = pd.Series(model.fit_transform(docs, emb)[0])
    info = [{"topic": int(t), "n": int((topics == t).sum()),
             "words": [w for w, _ in model.get_topic(t)[:8]]}
            for t in sorted(topics.unique()) if t != -1]
    years = s["review_date"].dt.year
    keep = years.isin(years.value_counts()[lambda c: c >= 100].index)
    write_json("topics.json", {
        "sample_size": len(s), "population": "English negative reviews, both sources, airline and route names removed",
        "outlier_share": float((topics == -1).mean()), "topics": info,
        "yearly_share": topic_trends(years[keep], topics[keep])})
    print(len(info), "topics, outliers", round(float((topics == -1).mean()), 3))
    for t in sorted(info, key=lambda t: -t["n"])[:15]:
        print(t["topic"], t["n"], ", ".join(t["words"][:6]))


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
