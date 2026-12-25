"""API, rate limit, bundle, drift and tracing tests. Offline, made-up data."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).parent))

from rag_fixtures import fake_llm, make_store

from airline_reviews import llm
from airline_reviews.agents.sql import SQLTool
from airline_reviews.agents.tools import Tools
from airline_reviews.api import bundle, drift, scoring
from airline_reviews.api.app import Limiter, create_app
from airline_reviews.api.services import Services, excerpt, source
from airline_reviews.contracts import ASPECTS
from airline_reviews.models.aspects import AspectModel
from airline_reviews.models.baselines import make_vectorizer


def table(n=120) -> pd.DataFrame:
    """A small clean table with both sources."""
    df = pd.DataFrame({
        "review_id": [f"a-{i}" for i in range(n)],
        "source": ["A", "B"] * (n // 2),
        "airline": "Testair",
        "review_date": pd.date_range("2024-01-01", periods=n, freq="D"),
        "cabin": "economy", "route": None, "language": "en",
        "label": pd.array(np.random.default_rng(0).integers(0, 2, n), dtype="Int8"),
        "split": "train", "url": None,
        "text": ["good friendly flight", "bad late flight"] * (n // 2),
    })
    for aspect in ASPECTS:
        df[aspect] = np.where(df["source"] == "A", 3.0, np.nan)
    return df


def aspect_model(texts) -> AspectModel:
    """A tiny fitted aspect model."""
    model = AspectModel(min_df=1)
    x = model.vec.fit_transform(texts)
    model.heads = {a: Ridge().fit(x, [5, 1] * (len(texts) // 2)) for a in ASPECTS}
    return model


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """A serving folder with tiny models, stats and the SQL table."""
    out = tmp_path_factory.mktemp("serving")
    texts, y = ["good friendly flight", "bad late flight"] * 5, [1, 0] * 5
    model = make_pipeline(make_vectorizer(1), LogisticRegression()).fit(texts, y)
    scoring.export_sentiment(model, out / "sentiment.npz")
    scoring.export_aspects(aspect_model(texts), out / "aspects.npz")
    df = table()
    df[bundle.SQL_COLUMNS].to_parquet(out / "reviews.parquet", index=False)
    (out / "stats.json").write_text(json.dumps(bundle.build_stats(df)))
    (out / "forecast.json").write_text(json.dumps({
        "target": "share", "best_model": "mean12", "mae": {"mean12": 0.1, "naive": 0.2},
        "mae_by_airline": {"Testair": {"mean12": 0.1}},
        "forecasts": {"Testair": {"2025-01": 0.5}}}))
    return out


def services(data, tmp_path, *replies) -> Services:
    model, _ = fake_llm(tmp_path, *replies)
    tools = Tools(make_store(), SQLTool(str(data / "reviews.parquet")))
    return Services(data, data, tools, model)


def client(data, tmp_path, *replies, limiter=None) -> TestClient:
    return TestClient(create_app(services(data, tmp_path, *replies), limiter))


def test_numpy_scorer_matches_sklearn(tmp_path):
    texts = ["CafÃ© crew were great, great flight", "bad late flight, lost my bag"] * 6
    svm = make_pipeline(make_vectorizer(1), LinearSVC()).fit(texts, [1, 0] * 6)
    model = CalibratedClassifierCV(FrozenEstimator(svm)).fit(np.array(texts), [1, 0] * 6)
    scoring.export_sentiment(model, tmp_path / "s.npz")
    heads = aspect_model(texts)
    scoring.export_aspects(heads, tmp_path / "a.npz")
    new = ["cafe CREW great great great", "unknown words only xyz", "", "a late, late bag"]
    light = scoring.Scorer(tmp_path / "s.npz")
    np.testing.assert_allclose([light.probability(t) for t in new],
                               model.predict_proba(np.array(new))[:, 1], atol=1e-6)
    ratings = scoring.Scorer(tmp_path / "a.npz")
    x = heads.vec.transform(new)
    np.testing.assert_allclose([ratings.raw(t) for t in new],
                               np.column_stack([h.predict(x) for h in heads.heads.values()]), atol=1e-5)


def test_predict_and_validation(data, tmp_path):
    api = client(data, tmp_path)
    good, bad = api.post("/predict", json={"reviews": [
        {"text": "good friendly flight"}, {"text": "bad late flight"}]}).json()["predictions"]
    assert good["sentiment"] == "positive" and bad["sentiment"] == "negative"
    assert set(good["aspects"]) == set(ASPECTS) and 1 <= good["aspects"]["food"] <= 5
    for body in ({"reviews": []}, {"reviews": [{"text": "  "}]}, {"reviews": [{"text": "x" * 5001}]},
                 {"reviews": [{"text": "fine flight"}] * 17}):
        assert api.post("/predict", json=body).status_code == 422
    assert api.get("/search", params={"q": "bags", "cabin": "throne"}).status_code == 422
    assert api.get("/search", params={"q": "bags", "date_from": "2025-02-01",
                                      "date_to": "2025-01-01"}).status_code == 422
    assert api.post("/ask", json={"question": "x" * 301}).status_code == 422


def test_search_and_ask_cite_sources(data, tmp_path):
    api = client(data, tmp_path, {"route": "search"}, {"query": "baggage"},
                 {"sentences": [{"text": "Bags get lost.", "citations": ["a-2"]}]})
    found = api.get("/search", params={"q": "lost baggage", "airline": "Testair"}).json()["results"]
    assert {r["review_id"] for r in found} == {"a-2"}  # keyword match, Testair only
    assert all(r["excerpt"] is None for r in found)  # no source link, so no text
    body = api.post("/ask", json={"question": "lost bags?"}).json()
    assert body["answer"] == "Bags get lost. [a-2]"
    assert [s["review_id"] for s in body["sources"]] == ["a-2"]


def test_ask_sql_and_llm_failure(data, tmp_path):
    api = client(data, tmp_path, {"route": "sql"}, {"sql": "SELECT count(*) AS n FROM reviews"})
    body = api.post("/ask", json={"question": "how many reviews?"}).json()
    assert "120" in body["answer"] and body["sources"] == []
    broken = services(data, tmp_path)
    broken._llm = llm.LLM([], tmp_path)
    response = TestClient(create_app(broken)).post("/ask", json={"question": "anything?"})
    assert response.status_code == 503


def test_trends_forecast_health_and_missing_bundle(data, tmp_path):
    api = client(data, tmp_path)
    assert api.get("/trends").json()["airlines"]["Testair"]["a"]["n"] == 60
    assert api.get("/trends", params={"airline": "Testair"}).json()["monthly"]
    assert api.get("/trends", params={"airline": "Nope"}).status_code == 404
    assert api.get("/forecast", params={"airline": "Testair"}).json()["forecast"] == {"2025-01": 0.5}
    assert api.get("/forecast", params={"airline": "Nope"}).status_code == 404
    empty = TestClient(create_app(Services(tmp_path / "none", tmp_path / "none")))
    assert empty.get("/health").json()["status"] == "degraded"
    assert empty.get("/trends").status_code == 503
    assert empty.post("/predict", json={"reviews": [{"text": "hello there"}]}).status_code == 503


def test_rate_limit(data, tmp_path):
    now = [0.0]
    api = client(data, tmp_path, *[{"route": "refuse"}] * 6, limiter=Limiter(lambda: now[0]))
    ask = lambda i: api.post("/ask", json={"question": f"question {i}"})
    assert [ask(i).status_code for i in range(6)] == [200] * 5 + [429]
    assert int(ask(6).headers["Retry-After"]) > 0
    now[0] = 61
    assert ask(7).status_code == 200


def test_excerpts_are_short_and_only_with_a_link():
    assert len(excerpt("word " * 500)) <= 243
    assert source("b-1", "X", None, "2025-01-01", None, "text")["excerpt"] is None
    assert source("b-1", "X", None, "2025-01-01", "https://x.example", "text")["excerpt"] == "text"


def test_bundle_stats_and_sql_table_have_no_text():
    assert "text" not in bundle.SQL_COLUMNS and "title" not in bundle.SQL_COLUMNS
    stats = bundle.build_stats(pd.concat([table(), table(4).assign(airline="Tiny")]))
    assert list(stats["airlines"]) == ["Testair"]
    assert {m["source"] for m in stats["monthly"]["Testair"]} == {"A", "B"}


def test_drift():
    df = table(1200).assign(source="B")
    assert drift.check(df, days=365)["drifted"] == []
    shifted = df.copy()
    recent = shifted["review_date"] > shifted["review_date"].max() - pd.Timedelta(days=365)
    shifted.loc[recent, "cabin"] = "business"
    assert drift.check(shifted, days=365)["drifted"] == ["cabin"]
    with pytest.raises(ValueError, match="too few"):
        drift.check(df, days=3)


def test_tracing_keeps_reply_and_hides_error_message(monkeypatch):
    seen = []

    class Span:
        def __enter__(self):
            return self

        def __exit__(self, kind, *_):
            seen.append(("exit", kind))

        def update(self, **kwargs):
            seen.append(("update", kwargs))

    fake = type(sys)("langfuse")
    fake.get_client = lambda: type("C", (), {"start_as_current_observation": lambda *a, **k: Span()})()
    monkeypatch.setitem(sys.modules, "langfuse", fake)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "x")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "x")
    assert llm._traced("p:m", lambda *a: "hi")("q", "", False) == "hi"

    def boom(*_):
        raise RuntimeError("secret")

    with pytest.raises(RuntimeError):
        llm._traced("p:m", boom)("q", "", False)
    assert ("update", {"level": "ERROR", "status_message": "RuntimeError"}) in seen
    assert all(kind is None for name, kind in seen if name == "exit")
