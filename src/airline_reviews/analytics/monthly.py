"""Monthly per-airline series used by forecasting and change-point detection."""

import pandas as pd


def monthly(df: pd.DataFrame, min_reviews: int = 5) -> pd.DataFrame:
    """Rows per airline and month: n, negatives, positive_share (NaN below `min_reviews`).

    Every month between an airline's first and last labelled review is present.
    """
    d = df[df["label"].notna()]
    g = d.groupby(["airline", d["review_date"].dt.to_period("M").rename("month")])["label"]
    out = g.agg(n="size", positive="sum").astype("int64")
    frames = []
    for airline, s in out.groupby(level=0):
        s = s.droplevel(0)
        s = s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"), fill_value=0)
        s["airline"] = airline
        frames.append(s.rename_axis("month").reset_index())
    res = pd.concat(frames, ignore_index=True)
    res["negative"] = res["n"] - res["positive"]
    res["positive_share"] = (res["positive"] / res["n"]).where(res["n"] >= min_reviews)
    return res
