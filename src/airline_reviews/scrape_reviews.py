"""Scrape all passenger reviews from airlineratings.com into a CSV (stdlib only).

The site is a Next.js app: the reviews table is filled by a server action
(``GetPassengerReviews``). Its action id changes on every deploy, so it is
discovered from the site's JS bundles on each run instead of being hardcoded.

Usage: python -m airline_reviews.scrape_reviews [-o reviews.csv] [--incremental]
Without --incremental the whole list is fetched again (backfill). With it, only
pages holding review ids not yet in the output file are fetched. Either way the
result is merged into the output file by id, so no review is ever dropped.
Exit codes: 0 ok, 1 incomplete/failed.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.request

BASE = "https://www.airlineratings.com"
ACTION_NAME = "GetPassengerReviews"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"
COLUMNS = ["id", "airline", "reviewer", "cabin", "rating", "title", "review",
           "date_flown", "created_at", "aircraft", "origin", "destination", "url"]
log = logging.getLogger("scrape_reviews")


class ScrapeError(RuntimeError):
    """Raised when the scrape cannot produce a complete dataset."""


def _http(url: str, data: bytes | None = None, headers: dict | None = None,
          retries: int = 5, timeout: int = 60) -> bytes:
    """GET/POST with exponential backoff on network errors, 429 and 5xx."""
    h = {"User-Agent": UA, "Accept-Encoding": "identity", **(headers or {})}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=h)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
        wait = 2 ** attempt * 2
        log.warning("retry %s in %ss (%s)", url[-40:], wait, attempt + 1)
        time.sleep(wait)
    raise AssertionError("unreachable")


def discover_action_id() -> str:
    """Find the current server-action id by scanning the page's JS chunks."""
    html = _http(f"{BASE}/reviews").decode("utf-8", "replace")
    chunks = sorted(set(re.findall(r'/_next/static/[^"\']+?\.js', html)))
    pat = re.compile(r'createServerReference\)?\("([0-9a-f]{40,})"[^)]*?"%s"' % ACTION_NAME)
    for c in chunks:
        m = pat.search(_http(BASE + c).decode("utf-8", "replace"))
        if m:
            return m.group(1)
    raise ScrapeError(f"server action {ACTION_NAME} not found in {len(chunks)} chunks")


def parse_flight(buf: bytes) -> dict[str, str]:
    """Split a React Server Components response into {chunk_id: text}.

    Rows are ``id:payload\\n``; long strings are ``id:T<hexlen>,<bytes>``
    where the length is in UTF-8 bytes.
    """
    out, p = {}, 0
    while p < len(buf):
        c = buf.index(b":", p)
        cid, p = buf[p:c].decode(), c + 1
        if buf[p:p + 1] == b"T":
            q = buf.index(b",", p)
            n = int(buf[p + 1:q], 16)
            out[cid], p = buf[q + 1:q + 1 + n].decode("utf-8"), q + 1 + n
        else:
            q = buf.find(b"\n", p)
            q = len(buf) if q < 0 else q
            out[cid], p = buf[p:q].decode("utf-8"), q
        if buf[p:p + 1] == b"\n":
            p += 1
    return out


def fetch_page(action: str, page: int, limit: int) -> dict:
    """Call the server action for one page; returns the decoded payload."""
    body = json.dumps([{"airlines": [], "search": "", "limit": limit, "page": page, "cabin": ""}])
    raw = _http(f"{BASE}/reviews?limit={limit}&page={page}", body.encode(), {
        "next-action": action, "Accept": "text/x-component",
        "Content-Type": "text/plain;charset=UTF-8"})
    chunks = parse_flight(raw)
    if "1" not in chunks:
        raise ScrapeError(f"page {page}: unexpected response {raw[:120]!r}")
    payload = json.loads(chunks["1"])
    if "data" not in payload:
        raise ScrapeError(f"page {page}: no data ({chunks['1'][:120]})")

    payload["data"] = [resolve(d, chunks) for d in payload["data"]]
    return payload


def resolve(value, chunks: dict[str, str]):
    """Decode React Server Components strings: "$$x" is a literal "$x", "$a" points at chunk a."""
    if isinstance(value, dict):
        return {k: resolve(v, chunks) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, chunks) for v in value]
    if isinstance(value, str) and value.startswith("$$"):
        return value[1:]
    if isinstance(value, str) and re.fullmatch(r"\$[0-9a-f]+", value) and value[1:] in chunks:
        return chunks[value[1:]]
    return value


def to_row(d: dict) -> dict:
    """Flatten one API review into a CSV row."""
    return {"id": d["id"], "airline": (d.get("airline") or {}).get("name"),
            "reviewer": (d.get("created_by") or {}).get("name"), "cabin": d.get("cabin"),
            "rating": d.get("rating"), "title": d.get("title"), "review": d.get("comment"),
            "date_flown": d.get("date_flown"), "created_at": d.get("created_at"),
            "aircraft": d.get("aircraft"), "origin": d.get("origin"),
            "destination": d.get("destination"), "url": f"{BASE}/reviews/{d['id']}"}


def scrape(limit: int = 500, delay: float = 0.5, passes: int = 3, workers: int = 4) -> list[dict]:
    """Return all reviews (deduped, newest id first); raise ScrapeError if incomplete."""
    action = discover_action_id()
    log.info("action id %s…", action[:10])
    rows: dict[int, dict] = {}
    total = 0
    tol = 2  # the site's total can include a review its list never returns
    for attempt in range(1, passes + 1):
        first = fetch_page(action, 1, limit)
        total = int(first["info"]["total"])
        pages = math.ceil(total / limit)
        for d in first["data"]:
            rows[d["id"]] = to_row(d)
        def get(p: int) -> list[dict]:
            time.sleep(delay)  # per-request pause, so total rate <= workers/delay
            return fetch_page(action, p, limit)["data"]
        with ThreadPoolExecutor(workers) as ex:
            for data in ex.map(get, range(2, pages + 1)):
                for d in data:
                    rows[d["id"]] = to_row(d)
        log.info("pass %d: %d pages, %d rows", attempt, pages, len(rows))
        # reviews added/removed mid-run shift page boundaries; repeat until complete
        if total - len(rows) <= tol:
            break
    missing = total - len(rows)
    if missing > tol:
        raise ScrapeError(f"incomplete: {len(rows)}/{total} reviews")
    if missing:
        log.warning("%d of %d reviews not captured (site shifted during run)", missing, total)
    return sorted(rows.values(), key=lambda r: -r["id"])


def read_csv(path: str) -> list[dict]:
    """Return the rows of an earlier run ([] if there is no file); raise if it is malformed."""
    if not os.path.exists(path):
        return []
    csv.field_size_limit(10_000_000)
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ScrapeError(f"{path}: unexpected columns {reader.fieldnames}")
        try:
            return [{**r, "id": int(r["id"])} for r in reader]
        except (TypeError, ValueError) as e:
            raise ScrapeError(f"{path}: bad id ({e})") from e


def scrape_new(known: set[int], limit: int = 100, delay: float = 0.5) -> list[dict]:
    """Return reviews whose id is not in `known`, reading pages newest first.

    Stops after two pages in a row with nothing new, so a slightly unordered
    list does not end the run early.
    """
    action = discover_action_id()
    new: dict[int, dict] = {}
    page, pages, stale = 1, 1, 0
    while page <= pages and stale < 2:
        payload = fetch_page(action, page, limit)
        if not payload["data"]:
            raise ScrapeError(f"page {page}: empty page")
        pages = math.ceil(int(payload["info"]["total"]) / limit)
        unseen = [d for d in payload["data"] if d["id"] not in known]
        new.update((d["id"], to_row(d)) for d in unseen)
        stale = 0 if unseen else stale + 1
        log.info("page %d: %d new", page, len(unseen))
        page += 1
        time.sleep(delay)
    return list(new.values())


def merge(old: list[dict], new: list[dict]) -> list[dict]:
    """Merge by id (new wins), newest id first."""
    rows = {r["id"]: r for r in [*old, *new]}
    return sorted(rows.values(), key=lambda r: -r["id"])


MIN_FILL_BATCH = 50  # fill rates of smaller incremental batches are too noisy to judge


def check_rows(rows: list[dict], previous: int = 0) -> None:
    """Raise ScrapeError if the result is empty, malformed or much smaller than before."""
    if not rows:
        raise ScrapeError("no reviews")
    if len(rows) < previous * 0.95:
        raise ScrapeError(f"only {len(rows)} reviews, the file already has {previous}")
    for column in ("airline", "review", "rating", "created_at"):
        filled = sum(r.get(column) not in (None, "") for r in rows)
        if filled < len(rows) * 0.9:
            raise ScrapeError(f"column {column!r} filled in only {filled}/{len(rows)} rows")


def write_csv(rows: list[dict], path: str) -> None:
    """Write atomically so a failed run never leaves a half-written file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--output", default="data/raw/airlineratings_reviews.csv")
    ap.add_argument("--incremental", action="store_true", help="fetch only ids not in the output file")
    ap.add_argument("--limit", type=int, default=500, help="reviews per request (max 500)")
    ap.add_argument("--delay", type=float, default=0.5, help="seconds each worker waits before a request")
    ap.add_argument("--workers", type=int, default=4, help="parallel requests (keep <=6 to avoid blocks)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        old = read_csv(a.output)
        if a.incremental and old:
            new = scrape_new({r["id"] for r in old}, min(a.limit, 100), a.delay)
            log.info("%d new reviews", len(new))
            if not new:
                return 0
            if len(new) >= MIN_FILL_BATCH:
                check_rows(new)
        else:
            new = scrape(a.limit, a.delay, workers=a.workers)
            check_rows(new)
        rows = merge(old, new)  # reviews the site no longer lists are kept
        check_rows(rows, len(old))
    except (ScrapeError, urllib.error.URLError, TimeoutError, json.JSONDecodeError,
            KeyError, ValueError) as e:
        log.error("failed, %s left unchanged: %s", a.output, e)
        return 1
    write_csv(rows, a.output)
    log.info("wrote %d reviews to %s", len(rows), a.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
