"""Change points in monthly negative-review share and negative-review volume (PELT).

Usage: python -m airline_reviews.analytics.changepoints
"""

import numpy as np
import pandas as pd
import ruptures as rpt

from ..models.common import load_clean, write_json
from .monthly import monthly


def change_points(values: pd.Series, penalty: float = 5.0, min_size: int = 6) -> list[dict]:
    """Mean shifts in `values` (NaNs dropped), with the mean before and after each.

    The signal is scaled by a noise estimate from month-to-month differences and
    the penalty is `penalty * log(n)`, a BIC-style choice.
    """
    y = values.dropna()
    if len(y) < 2 * min_size:
        return []
    x = y.to_numpy(dtype=float)
    noise = np.median(np.abs(np.diff(x))) / (0.6745 * np.sqrt(2)) or x.std() or 1.0
    ends = rpt.Pelt(model="l2", min_size=min_size, jump=1).fit(x / noise).predict(
        pen=penalty * np.log(len(x)))
    starts = [0, *ends[:-1]]
    return [{"month": str(y.index[s]), "before": float(x[starts[i]:s].mean()),
             "after": float(x[s:ends[i + 1]].mean())}
            for i, s in enumerate(starts[1:])]


def main() -> None:
    """Detect shifts for every airline with enough months (source A)."""
    df = load_clean()
    series = monthly(df[df["source"] == "A"])
    out = {"negative_share": {}, "negative_volume": {}}
    for airline, g in series.groupby("airline"):
        g = g.set_index("month")
        if g["positive_share"].notna().sum() < 36:
            continue
        for key, s in (("negative_share", 1 - g["positive_share"]),
                       ("negative_volume", np.sqrt(g["negative"]))):  # sqrt steadies count variance
            points = change_points(s)
            if key == "negative_volume":
                points = [{**p, "before": p["before"] ** 2, "after": p["after"] ** 2} for p in points]
            out[key][airline] = points
    write_json("changepoints.json", out)
    for key, v in out.items():
        print(key, len(v), "airlines,", sum(map(len, v.values())), "change points")


if __name__ == "__main__":
    main()
