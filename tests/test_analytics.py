"""Analytics on small made-up data."""

import numpy as np
import pandas as pd

from airline_reviews.analytics.changepoints import change_points
from airline_reviews.analytics.drivers import drivers
from airline_reviews.analytics.forecast import arima, backtest, eligible, mean12, naive
from airline_reviews.analytics.monthly import monthly
from airline_reviews.analytics.stats import group_tests, similar_airlines
from airline_reviews.analytics.topics import mask_names, sample_negative, topic_trends
from airline_reviews.models.common import ASPECTS


def months(values) -> pd.Series:
    return pd.Series(values, index=pd.period_range("2015-01", periods=len(values), freq="M"))


def test_monthly_fills_gaps_and_masks_thin_months():
    df = pd.DataFrame({"airline": "X", "label": pd.array([1, 0, 1], dtype="Int8"),
                       "review_date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-03-01"])})
    m = monthly(df, min_reviews=2)
    assert m["n"].tolist() == [2, 0, 1] and m["negative"].tolist() == [1, 0, 0]
    assert m["positive_share"].iloc[0] == 0.5 and m["positive_share"].iloc[1:].isna().all()


def test_backtest_never_sees_the_future():
    y = months(np.linspace(0, 1, 30))
    seen = []

    def spy(train, h):
        seen.append(train.index[-1])
        return naive(train, h)

    errors = backtest(y, {"spy": spy}, folds=2, h=3)
    assert seen == [y.index[-4], y.index[-5]]
    assert np.allclose(errors[errors["h"] == 1]["abs_error"], 1 / 29)


def test_forecasters_on_constant_series_with_gap():
    y = months([0.4] * 30)
    y.iloc[10] = np.nan
    for fn in (naive, mean12, arima):
        assert np.allclose(fn(y, 3), 0.4, atol=1e-3)


def test_eligible_needs_recent_coverage():
    idx = pd.period_range("2018-01", periods=24, freq="M")
    s = pd.concat([pd.DataFrame({"airline": "full", "month": idx, "positive_share": 0.5}),
                   pd.DataFrame({"airline": "old", "month": idx[:12], "positive_share": 0.5})])
    assert eligible(s, months=12) == ["full"]


def test_change_point_found_where_level_shifts():
    noise = np.random.default_rng(0).normal(0, 0.02, 48)
    found = change_points(months(np.r_[np.full(24, 0.2), np.full(24, 0.8)] + noise))
    assert [c["month"] for c in found] == ["2017-01"]
    assert change_points(months(0.2 + noise)) == []


def test_drivers_rank_the_informative_aspect_first():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.integers(1, 6, (400, 6)).astype(float), columns=ASPECTS)
    df["label"] = (df["value"] >= 3).astype(int)
    df.loc[::7, "food"] = np.nan
    out = drivers(df[:300], df[300:], min_child=5)
    assert next(iter(out["mean_abs_shap"])) == "value"


def test_group_tests_and_similarity():
    df = pd.DataFrame({"airline": ["good"] * 200 + ["bad"] * 200 + ["good2"] * 200,
                       "label": [1] * 200 + [0] * 200 + [1] * 200})
    for i, a in enumerate(ASPECTS):
        df[a] = np.where(df["airline"] == "bad", 1.0 + i * 0.1, 4.0 + (i % 2) * 0.5)
    tests = group_tests(df, "airline")
    assert tests[0]["airline"] == "bad" and tests[0]["significant"]
    assert similar_airlines(df, k=1)["good"][0]["airline"] == "good2"


def test_topic_helpers():
    df = pd.DataFrame({"label": pd.array([0, 0, 1], dtype="Int8"), "language": ["en", "fr", "en"]})
    assert len(sample_negative(df, 10)) == 1
    shares = topic_trends(pd.Series([2020, 2020]), pd.Series([0, 1]))
    assert shares == {2020: {0: 0.5, 1: 0.5}}


def test_airline_names_are_masked():
    out = mask_names(pd.Series(["Delta Air Lines lost my bag, air con broken"]), pd.Series(["Delta Air Lines"]))
    assert "Delta" not in out[0] and "air con" in out[0]
