"""Load both raw sources into one staged schema, without reviewer names or contact details."""

import html
import re
from pathlib import Path

import pandas as pd

from airline_reviews.contracts import ASPECTS
from airline_reviews.data import split_review_prefix

# Source spellings mapped to one display name.
AIRLINE_ALIASES = {
    "ANA All Nippon Airways": "All Nippon Airways (ANA)", "Aeroflot Russian Airlines": "Aeroflot",
    "AirAsia Malaysia": "AirAsia", "Cathay Pacific Airways": "Cathay Pacific",
    "China Eastern Airlines": "China Eastern", "China Southern Airlines": "China Southern",
    "Jet2.com": "Jet2", "Jetblue Airways": "JetBlue Airways", "Jetstar Airways": "Jetstar",
    "KLM Royal Dutch Airlines": "KLM", "Qantas Airways": "Qantas", "SAS Scandinavian": "SAS",
    "Swiss Intl Air Lines": "Swiss International Air Lines", "Vueling Airlines": "Vueling",
    "WestJet Airlines": "WestJet", "Wizz Air": "Wizz",
}
CABIN_ALIASES = {"economy class": "economy", "business class": "business",
                 "premium economy": "premium-economy", "first class": "first"}
_A_ASPECTS = ["Seat Comfort", "Cabin Staff Service", "Food & Beverages",
              "Inflight Entertainment", "Ground Service", "Value for Money"]
_A_REQUIRED = ["Airline", "Review", "Date_Published", "Seat Type", "Route", "Recommended", *_A_ASPECTS]
_B_REQUIRED = ["id", "airline", "reviewer", "cabin", "rating", "title", "review", "created_at",
               "origin", "destination", "url"]
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)")
# Generated titles end "... review[: route] by <name> [date]".
_TITLE_BY = re.compile(r"^(?P<head>.*?\breview\b.*?)\s*\bby\s+(?P<name>.*?)(?:\s+\d{4}-\d\d-\d\d)?\s*$",
                       re.IGNORECASE)


def redact(text: str) -> str:
    """Decode HTML entities and mask e-mail addresses and phone numbers."""
    text = html.unescape(text).strip()
    return _PHONE.sub("[phone]", _EMAIL.sub("[email]", text))


def split_title(title: str) -> tuple[str | None, str | None]:
    """Return (title without the author, author name or None)."""
    match = _TITLE_BY.match(title)
    if not match:
        return title.strip() or None, None
    return match["head"].rstrip(" :") or None, match["name"].strip() or None


def remove_names(text: str, names: list[str | None]) -> str:
    """Remove a reviewer's own name: full names anywhere, single words only as a sign-off."""
    for name in names:
        name = (name or "").strip()
        if len(name) < 3:
            continue
        pattern = re.escape(name)
        if " " in name and len(name) >= 6:
            text = re.sub(rf"(?<!\w){pattern}(?!\w)", "[name]", text, flags=re.IGNORECASE)
        else:
            text = re.sub(rf"(?<=[\n,.!-])(\s*){pattern}\W*$", r"\1[name]", text, flags=re.IGNORECASE)
    return text


def _require(df: pd.DataFrame, columns: list[str], path: str | Path) -> None:
    if missing := [c for c in columns if c not in df.columns]:
        raise ValueError(f"{path}: missing columns {missing}")
    if df.empty:
        raise ValueError(f"{path}: no rows")


def _clean_str(series: pd.Series) -> pd.Series:
    """Strip strings and turn blanks into nulls."""
    return series.astype("string").str.strip().replace("", pd.NA).astype("str")


def _cabin(series: pd.Series) -> pd.Series:
    return _clean_str(series).str.lower().replace(CABIN_ALIASES)


def load_source_a(path: str | Path) -> pd.DataFrame:
    """Stage source A (airline_df.csv). `review_id` is the CSV row number."""
    raw = pd.read_csv(path)
    _require(raw, _A_REQUIRED, path)
    parts = [split_review_prefix(t) for t in raw["Review"].fillna("")]
    tagged = [body != original for (_, body), original in zip(parts, raw["Review"].fillna(""))]
    out = pd.DataFrame({
        "review_id": "a-" + raw.index.astype(str),
        "source": "A",
        "airline": _clean_str(raw["Airline"]).replace(AIRLINE_ALIASES),
        "review_date": pd.to_datetime(raw["Date_Published"], format="%Y-%m-%d", errors="coerce"),
        "title": pd.Series(None, index=raw.index, dtype="str"),
        "text": [redact(body) for _, body in parts],
        "verified": pd.array([v if t else None for (v, _), t in zip(parts, tagged)], dtype="boolean"),
        "cabin": _cabin(raw["Seat Type"]),
        "route": _clean_str(raw["Route"]),
        "url": pd.Series(None, index=raw.index, dtype="str"),
        "recommended": _clean_str(raw["Recommended"]),
        "rating": float("nan"),
    })
    for source_name, name in zip(_A_ASPECTS, ASPECTS):
        out[name] = pd.to_numeric(raw[source_name], errors="coerce").astype(float)
    return out


def load_source_b(path: str | Path) -> pd.DataFrame:
    """Stage source B (airlineratings.com scrape). Reviewer names are removed here."""
    raw = pd.read_csv(path, encoding="utf-8-sig", dtype={"reviewer": str, "title": str, "review": str})
    _require(raw, _B_REQUIRED, path)
    raw = raw.drop_duplicates(subset="id").reset_index(drop=True)
    titles, texts = [], []
    for title, text, reviewer in zip(raw["title"].fillna(""), raw["review"].fillna(""),
                                     raw["reviewer"].fillna("")):
        head, author = split_title(title)
        if head and len(reviewer) >= 3 and reviewer.lower() in head.lower():
            head = None
        titles.append(redact(head) if head else None)
        texts.append(remove_names(redact(text), [reviewer, author]))
    origin, destination = _clean_str(raw["origin"]), _clean_str(raw["destination"])
    dates = pd.to_datetime(raw["created_at"], errors="coerce", utc=True, format="ISO8601")
    out = pd.DataFrame({
        "review_id": "b-" + raw["id"].astype(str),
        "source": "B",
        "airline": _clean_str(raw["airline"]).replace(AIRLINE_ALIASES),
        "review_date": dates.dt.tz_localize(None).dt.normalize(),
        "title": pd.Series(titles, dtype="str"),
        "text": texts,
        "verified": pd.array([None] * len(raw), dtype="boolean"),
        "cabin": _cabin(raw["cabin"]),
        "route": origin + " to " + destination,
        "url": _clean_str(raw["url"]),
        "recommended": pd.Series(None, index=raw.index, dtype="str"),
        "rating": pd.to_numeric(raw["rating"], errors="coerce").astype(float),
    })
    for name in ASPECTS:
        out[name] = float("nan")
    return out
