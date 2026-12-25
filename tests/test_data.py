import pandas as pd
import pytest

from airline_reviews.data import split_review_prefix, time_split


@pytest.mark.parametrize(
    "text, expected",
    [
        ("✅ Trip Verified |  Late flight.", (True, "Late flight.")),
        ("✅ Verified Review | Fine.", (True, "Fine.")),
        ("c✅ Trip Verified | Fine.", (True, "Fine.")),
        ("Not Verified |  Bad.", (False, "Bad.")),
        ("❎ Unverified | Bad.", (False, "Bad.")),
        ("NotVerified | Bad.", (False, "Bad.")),
        ("No prefix here.", (False, "No prefix here.")),
        ("Seat 2A | window was fine.", (False, "Seat 2A | window was fine.")),
    ],
)
def test_split_review_prefix(text, expected):
    assert split_review_prefix(text) == expected


def frame(days):
    return pd.DataFrame({"review_date": pd.to_datetime([f"2023-01-{d:02d}" for d in days])})


def test_time_split_is_70_15_15_oldest_first():
    train, val, test = time_split(frame([9, 1, 5, 3, 7, 2, 8, 4, 6, 10, 19, 11, 15, 13, 17, 12, 18, 14, 16, 20]))
    assert (len(train), len(val), len(test)) == (14, 3, 3)
    assert train.review_date.max() < val.review_date.min()
    assert val.review_date.max() < test.review_date.min()


def test_time_split_never_splits_one_day():
    parts = time_split(frame([1, 2, 3, 4, 5, 6, 7, 7, 7, 8]))
    days = [set(p.review_date) for p in parts]
    assert not (days[0] & days[1] or days[1] & days[2] or days[0] & days[2])
    assert sum(map(len, parts)) == 10
