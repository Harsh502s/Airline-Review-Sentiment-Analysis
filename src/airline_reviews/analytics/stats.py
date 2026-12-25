"""Distributions, A-vs-B shift, corrected hypothesis tests and airline similarity.

Usage: python -m airline_reviews.analytics.stats
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest

from ..models.common import ASPECTS, load_clean, write_json


def group_tests(df: pd.DataFrame, column: str, min_n: int = 100) -> list[dict]:
    """Each group's positive rate against all other rows, Holm-corrected two-proportion z-tests."""
    d = df[df["label"].notna() & df[column].notna()]
    total, pos = len(d), int(d["label"].sum())
    g = d.groupby(column)["label"].agg(["size", "sum"])
    g = g[(g["size"] >= min_n) & (g["size"] < total)]
    if g.empty:
        return []
    p = [proportions_ztest([s, pos - s], [n, total - n])[1] for n, s in zip(g["size"], g["sum"])]
    reject, adj, _, _ = multipletests(p, method="holm")
    rows = [{column: str(k), "n": int(n), "positive_rate": float(s / n),
             "difference_vs_rest": float(s / n - (pos - s) / (total - n)),
             "p_holm": float(q), "significant": bool(r)}
            for k, n, s, q, r in zip(g.index, g["size"], g["sum"], adj, reject)]
    return sorted(rows, key=lambda r: r["difference_vs_rest"])


def similar_airlines(df: pd.DataFrame, k: int = 3, min_n: int = 200) -> dict:
    """Nearest airlines by cosine similarity of standardised mean aspect ratings."""
    g = df.groupby("airline")
    prof = g[ASPECTS].mean()[g.size() >= min_n].dropna()
    z = ((prof - prof.mean()) / prof.std()).to_numpy()
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    sim = z @ z.T
    np.fill_diagonal(sim, -np.inf)
    return {name: [{"airline": prof.index[j], "similarity": float(sim[i, j])}
                   for j in np.argsort(sim[i])[::-1][:k]] for i, name in enumerate(prof.index)}


def main() -> None:
    """Write reports/eda_stats.json."""
    df = load_clean()
    a, b = df[df["source"] == "A"], df[df["source"] == "B"]
    length = df["text"].str.split().str.len()
    cabin = df[df["cabin"].notna() & df["label"].notna()]
    table = pd.crosstab(cabin["cabin"], cabin["label"].astype(int))
    chi2, p, _, _ = chi2_contingency(table)
    ks = ks_2samp(length[df["source"] == "A"], length[df["source"] == "B"])
    summary = {s: {"rows": int(len(g)), "labelled": int(g["label"].notna().sum()),
                   "positive_rate": float(g["label"].mean()), "airlines": int(g["airline"].nunique()),
                   "median_words": float(length[g.index].median()),
                   "date_min": g["review_date"].min(), "date_max": g["review_date"].max(),
                   "cabin_share": g["cabin"].value_counts(normalize=True, dropna=False).to_dict(),
                   "top_languages": g["language"].value_counts(normalize=True).head(5).to_dict()}
               for s, g in (("A", a), ("B", b))}
    write_json("eda_stats.json", {
        "sources": summary,
        "split_positive_rate": df.groupby("split")["label"].mean().astype(float).to_dict(),
        "a_vs_b_length_ks": {"statistic": float(ks.statistic), "p": float(ks.pvalue)},
        "cabin_vs_label_chi2": {"chi2": float(chi2), "p": float(p),
                                "cramers_v": float(np.sqrt(chi2 / table.values.sum()))},
        "airline_tests": group_tests(a, "airline"), "cabin_tests": group_tests(a, "cabin"),
        "similar_airlines": similar_airlines(a)})
    print({s: (v["rows"], round(v["positive_rate"], 3)) for s, v in summary.items()})


if __name__ == "__main__":
    main()
