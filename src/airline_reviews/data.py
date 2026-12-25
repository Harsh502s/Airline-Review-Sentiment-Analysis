"""Text prefix parsing and the leakage-free time split."""

import re

import pandas as pd

_PREFIX = re.compile(r"^[^|]{0,12}?(?:trip verified|verified review|not\s?verified|unverified)\s*\|\s*",
                     re.IGNORECASE)


def split_review_prefix(text: str) -> tuple[bool, str]:
    """Split '✅ Trip Verified | body' into (is_verified, body).

    Text without a verification tag is returned unchanged with False.
    """
    match = _PREFIX.match(text)
    if not match:
        return False, text
    tag = match.group(0).lower()
    return "not" not in tag and "unverified" not in tag, text[match.end():]


def time_split(df: pd.DataFrame, val_fraction: float = 0.15, test_fraction: float = 0.15,
               date_column: str = "review_date") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, val, test), oldest to newest, with no day in two splits.

    The cut dates are read at the fraction positions, so sizes are approximate:
    every review of a cut day goes to the newer side.
    """
    dates = df[date_column].dt.normalize()
    ordered = dates.sort_values().reset_index(drop=True)
    val_start = ordered[round(len(df) * (1 - val_fraction - test_fraction))]
    test_start = ordered[round(len(df) * (1 - test_fraction))]
    return (df[dates < val_start],
            df[(dates >= val_start) & (dates < test_start)],
            df[dates >= test_start])
