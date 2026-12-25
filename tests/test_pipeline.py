import pandas as pd
import pytest

from airline_reviews.contracts import CLEAN_COLUMNS, quarantine
from airline_reviews.ingest import load_source_a, load_source_b, remove_names, split_title
from airline_reviews.pipeline import build, label, main

GOOD = "The crew were friendly and the flight left on time, would happily fly again soon."
BAD = "Lost our bags and nobody at the desk would help us at all during the whole night."


def a_row(review, date="2023-01-02", recommended="yes", airline="Qantas Airways"):
    return {"Airline": airline, "Review": review, "Date_Published": date, "Type of Traveller": None,
            "Seat Type": "Economy Class", "Route": "X to Y", "Seat Comfort": 4.0, "Cabin Staff Service": 5.0,
            "Food & Beverages": None, "Inflight Entertainment": None, "Ground Service": None,
            "Value for Money": 4.0, "Recommended": recommended}


def b_row(i, review, rating=8, reviewer="Jane Citizen"):
    return {"id": i, "airline": "Qantas", "reviewer": reviewer, "cabin": "Economy", "rating": rating,
            "title": f"Qantas economy class review: by {reviewer}", "review": review, "date_flown": None,
            "created_at": "2024-03-04T10:00:00.000Z", "aircraft": None, "origin": "Perth",
            "destination": None, "url": f"https://example.test/{i}"}


@pytest.fixture
def paths(tmp_path):
    a = [a_row(f"✅ Trip Verified | {GOOD} Trip {d}.", f"2023-01-{d:02d}") for d in range(1, 11)]
    a.append(a_row(f"Not Verified | {BAD}", "2023-02-01", "no"))
    a.append(a_row(f"Not Verified | {BAD}", "2023-02-02", "no"))  # repeat
    a.append(a_row("Maybe maybe maybe, unsure about it.", recommended="maybe"))
    b = [b_row(1, BAD, 2),  # already in A
         b_row(2, "Seats were broken. Regards, Jane Citizen, call +1 844-203-2954 or j@x.com", 0),
         b_row(3, "Average flight, nothing to report either way.", 5),
         b_row(4, None),
         b_row(5, "Excellent service from start to end.", 99)]
    pd.DataFrame(a).to_csv(tmp_path / "a.csv", index=False)
    pd.DataFrame(b).to_csv(tmp_path / "b.csv", index=False, encoding="utf-8-sig")
    return tmp_path / "a.csv", tmp_path / "b.csv"


def test_build_quarantines_dedupes_labels_and_splits(paths):
    staged = pd.concat([load_source_a(paths[0]), load_source_b(paths[1])], ignore_index=True)
    clean, bad, stats = build(staged)
    assert list(clean.columns) == CLEAN_COLUMNS
    assert stats == {"within_source": 1, "cross_source": 1}
    assert sorted(bad.review_id) == ["a-12", "b-4", "b-5"]
    assert bad.reason.str.len().min() > 0
    b = clean[clean.source == "B"].set_index("review_id")
    assert b.label["b-2"] == 0 and pd.isna(b.label["b-3"]) and set(b.split) == {"external"}
    assert set(clean[clean.source == "A"].split) == {"train", "val", "test"}
    assert set(clean.airline) == {"Qantas"}
    assert clean.verified.dropna().sum() == 10 and b.verified.isna().all()


def test_no_reviewer_names_or_contacts_survive(paths):
    staged = load_source_b(paths[1])
    everything = staged.to_csv()
    assert "Citizen" not in everything and "844-203" not in everything and "j@x.com" not in everything
    assert staged.title[0] == "Qantas economy class review"


def test_split_title_and_single_word_names():
    assert split_title("KLM review by Brian 2016-01-02") == ("KLM review", "Brian")
    assert remove_names("Bill was wrong.\nThanks, Bill", ["Bill"]) == "Bill was wrong.\nThanks, [name]"


def test_contract_rejects_bad_aspect(paths):
    staged = load_source_a(paths[0])
    staged.loc[0, "food"] = 9.0
    good, bad = quarantine(staged)
    assert "a-0" in set(bad.review_id) and "a-0" not in set(good.review_id)


def test_failed_run_keeps_previous_output(paths, tmp_path):
    out = tmp_path / "out" / "clean" / "reviews.parquet"
    args = ["--source-a", str(paths[0]), "--source-b", str(paths[1]), "--data-dir", str(tmp_path / "out")]
    main(args)
    before = out.read_bytes()
    pd.DataFrame(columns=list(b_row(1, "x"))).to_csv(paths[1], index=False)
    with pytest.raises(ValueError):
        main(args)
    assert out.read_bytes() == before


def test_b_is_labelled_only_from_the_ten_point_scale():
    df = pd.DataFrame({"source": ["B"] * 4 + ["A"], "recommended": [None] * 4 + ["yes"],
                       "rating": [7.0, 2.0, 7.0, 2.0, float("nan")],
                       "review_date": pd.to_datetime(["2019-02-08", "2018-01-01", "2019-02-09",
                                                      "2020-01-01", "2016-01-01"])})
    assert label(df).astype("object").where(lambda s: s.notna(), None).tolist() == [None, None, 1, 0, 1]
