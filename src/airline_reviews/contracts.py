"""Pandera data contracts: staged rows (row-level quarantine) and the clean table."""

import pandas as pd
import pandera.pandas as pa

ASPECTS = ["seat_comfort", "cabin_staff", "food", "entertainment", "ground_service", "value"]
CABINS = ["economy", "premium-economy", "business", "first"]
SPLITS = ["train", "val", "test", "external"]
CLEAN_COLUMNS = ["review_id", "source", "airline", "review_date", "title", "text", "verified",
                 "cabin", "route", "language", "label", "split", *ASPECTS, "url"]
# A link plus an advert phrase; a link alone is common in genuine reviews.
_SPAM = r"(?is)^(?=.*(?:https?://|www\.))(?=.*(?:cheap flights?|cheap flight tickets|best deals))"


def _aspect() -> pa.Column:
    return pa.Column(float, pa.Check.in_range(1, 5), nullable=True)


STAGED = pa.DataFrameSchema(
    {
        "airline": pa.Column(str, pa.Check.str_length(min_value=1)),
        "review_date": pa.Column("datetime64[ns]", pa.Check(
            lambda s: (s >= "2000-01-01") & (s <= pd.Timestamp.now()), name="date_in_range"), coerce=True),
        "text": pa.Column(str, [
            pa.Check.str_length(min_value=3),
            pa.Check(lambda s: ~s.str.contains(_SPAM, regex=True), name="spam"),
        ]),
        "cabin": pa.Column(str, pa.Check.isin(CABINS), nullable=True),
        "recommended": pa.Column(str, pa.Check.isin(["yes", "no"]), nullable=True),
        "rating": pa.Column(float, pa.Check.in_range(0, 10), nullable=True),
        **{a: _aspect() for a in ASPECTS},
    },
    checks=[
        pa.Check(lambda d: (d["source"] != "A") | d["recommended"].notna(), name="a_needs_recommended"),
        pa.Check(lambda d: (d["source"] != "B") | d["rating"].notna(), name="b_needs_rating"),
    ],
)

CLEAN = pa.DataFrameSchema(
    {
        "review_id": pa.Column(str, pa.Check.str_matches(r"^[ab]-\d+$"), unique=True),
        "source": pa.Column(str, pa.Check.isin(["A", "B"])),
        "airline": pa.Column(str),
        "review_date": pa.Column("datetime64[ns]", coerce=True),
        "title": pa.Column(str, nullable=True),
        "text": pa.Column(str),
        "verified": pa.Column("boolean", nullable=True),
        "cabin": pa.Column(str, pa.Check.isin(CABINS), nullable=True),
        "route": pa.Column(str, nullable=True),
        "language": pa.Column(str, pa.Check.str_length(2, 2)),
        "label": pa.Column("Int8", pa.Check.isin([0, 1]), nullable=True),
        "split": pa.Column(str, pa.Check.isin(SPLITS)),
        **{a: _aspect() for a in ASPECTS},
        "url": pa.Column(str, nullable=True),
    },
    strict=True,
    ordered=True,
)


def quarantine(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split staged rows into (good, bad); `bad` gains a `reason` column.

    A missing column or wrong dtype is not a row problem, so it raises.
    """
    df = df.reset_index(drop=True)
    try:
        return STAGED.validate(df, lazy=True), df.iloc[0:0].assign(reason=pd.Series(dtype=str))
    except pa.errors.SchemaErrors as errors:
        cases = errors.failure_cases
        if cases["index"].isna().any():
            raise ValueError(f"schema-level contract failure:\n{cases[cases['index'].isna()]}") from errors
        reason = cases.assign(reason=cases["column"].astype(str) + ": " + cases["check"].astype(str))
        # Dataframe-wide checks report one case per cell; keep the check name only.
        wide = reason["schema_context"] == "DataFrameSchema"
        reason.loc[wide, "reason"] = reason.loc[wide, "check"].astype(str)
        reason = reason.groupby("index")["reason"].agg(lambda s: "; ".join(sorted(set(s))))
        reason.index = reason.index.astype(int)
        bad = df.loc[reason.index].assign(reason=reason)
        return STAGED.validate(df.drop(reason.index)), bad
