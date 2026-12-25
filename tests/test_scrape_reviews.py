import json

import pytest

from airline_reviews import scrape_reviews as sr
from airline_reviews.scrape_reviews import parse_flight, to_row


def test_parse_flight_counts_utf8_bytes_and_resolves_text_chunks():
    text = "héllo\nworld"  # multibyte char + newline inside a T chunk
    n = len(text.encode())
    buf = f'0:{{"a":1}}\n2:T{n:x},{text}1:{{"data":[]}}\n'.encode()
    ch = parse_flight(buf)
    assert ch["2"] == text and json.loads(ch["1"]) == {"data": []}


def test_to_row_flattens():
    r = to_row({"id": 7, "airline": {"name": "X"}, "created_by": {"name": "Y"}, "comment": "c"})
    assert (r["id"], r["airline"], r["reviewer"], r["review"]) == (7, "X", "Y", "c")


def row(i):
    return {**dict.fromkeys(sr.COLUMNS, "x"), "id": i}


def test_csv_round_trip_and_merge(tmp_path):
    path = str(tmp_path / "raw" / "r.csv")
    assert sr.read_csv(path) == []
    sr.write_csv([row(2), row(1)], path)
    merged = sr.merge(sr.read_csv(path), [row(3), {**row(1), "title": "new"}])
    assert [r["id"] for r in merged] == [3, 2, 1] and merged[2]["title"] == "new"


@pytest.mark.parametrize("rows, previous", [([], 0), ([row(1)], 10), ([{**row(1), "review": ""}], 0)])
def test_check_rows_rejects_bad_results(rows, previous):
    with pytest.raises(sr.ScrapeError):
        sr.check_rows(rows, previous)


def test_incremental_stops_after_two_known_pages(monkeypatch):
    pages = {1: [5, 4], 2: [3, 2], 3: [1, 0], 4: [-1]}
    asked = []

    def fetch(action, page, limit):
        asked.append(page)
        return {"data": [{"id": i} for i in pages[page]], "info": {"total": 8}}

    monkeypatch.setattr(sr, "discover_action_id", lambda: "a" * 40)
    monkeypatch.setattr(sr, "fetch_page", fetch)
    assert [r["id"] for r in sr.scrape_new({3, 2, 1, 0}, limit=2, delay=0)] == [5, 4]
    assert asked == [1, 2, 3]


@pytest.mark.parametrize("error", [sr.ScrapeError("boom"), []])
def test_failed_or_empty_scrape_keeps_the_file(tmp_path, monkeypatch, error):
    path = tmp_path / "r.csv"
    sr.write_csv([row(1)], str(path))
    before = path.read_bytes()

    def scrape(*args, **kwargs):
        if isinstance(error, Exception):
            raise error
        return error

    monkeypatch.setattr(sr, "scrape", scrape)
    assert sr.main(["-o", str(path)]) == 1
    assert path.read_bytes() == before


def fake_site(monkeypatch, rows):
    monkeypatch.setattr(sr, "scrape", lambda *a, **k: rows)
    monkeypatch.setattr(sr, "scrape_new", lambda *a, **k: rows)


def test_small_incremental_batch_may_have_blank_fields(tmp_path, monkeypatch):
    path = str(tmp_path / "r.csv")
    sr.write_csv([row(i) for i in range(1, 21)], path)
    fake_site(monkeypatch, [{**row(21), "rating": ""}])
    assert sr.main(["-o", path, "--incremental"]) == 0
    assert len(sr.read_csv(path)) == 21


def test_large_incremental_batch_with_blank_fields_is_rejected(tmp_path, monkeypatch):
    path = str(tmp_path / "r.csv")
    sr.write_csv([row(i) for i in range(1, 1001)], path)
    fake_site(monkeypatch, [{**row(i), "rating": ""} for i in range(1001, 1051)])
    assert sr.main(["-o", path, "--incremental"]) == 1
    assert len(sr.read_csv(path)) == 1000


def test_full_scrape_merges_with_the_old_file(tmp_path, monkeypatch):
    path = str(tmp_path / "r.csv")
    sr.write_csv([row(2), row(1)], path)
    fake_site(monkeypatch, [row(3), {**row(2), "title": "new"}])
    assert sr.main(["-o", path]) == 0
    merged = sr.read_csv(path)
    assert [r["id"] for r in merged] == [3, 2, 1] and merged[1]["title"] == "new"


def test_fetch_page_decodes_escaped_dollar(monkeypatch):
    data = {"data": [{"id": 1, "title": "$$45 bag", "comment": "$a", "airline": {"name": "$$X"}}]}
    buf = f"a:T3,$$y\n1:{json.dumps(data)}\n".encode()
    monkeypatch.setattr(sr, "_http", lambda *a, **k: buf)
    d = sr.fetch_page("x", 1, 10)["data"][0]
    assert (d["title"], d["comment"], d["airline"]["name"]) == ("$45 bag", "$$y", "$X")
