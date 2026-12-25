"""What the endpoints need: models, aggregates, search tools and the agent, loaded on first use."""
import json
import os
import threading
from functools import cached_property
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient

from airline_reviews.agents.sql import SQLTool
from airline_reviews.agents.tools import Tools
from airline_reviews.api.scoring import Scorer
from airline_reviews.llm import LLM
from airline_reviews.rag.embed import DENSE_MODEL, FastEmbedder

EXCERPT_CHARS = 240


class Unavailable(RuntimeError):
    """A file or index the request needs is not there."""


def serving_dir() -> Path:
    """Folder with the serving bundle (see airline_reviews.api.bundle)."""
    return Path(os.getenv("SERVING_DIR") or "data/serving")


def excerpt(text: str, limit: int = EXCERPT_CHARS) -> str:
    """The start of a review, cut at a word boundary."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


class LeanEmbedder(FastEmbedder):
    """FastEmbedder on one thread without onnxruntime's memory arena, to save RAM."""

    @cached_property
    def dense(self):
        """The bge-small model, loaded only for dense or hybrid search."""
        from fastembed import TextEmbedding

        return TextEmbedding(DENSE_MODEL, threads=1, enable_cpu_mem_arena=False)


def source(review_id: str, airline: str, cabin: str | None, date: str, url: str | None,
           text: str) -> dict:
    """Public form of one retrieved review: text is shown only next to its source link."""
    return {"review_id": review_id, "airline": airline, "cabin": cabin, "date": date,
            "url": url, "excerpt": excerpt(text) if url else None}


class Services:
    """Lazy, shared resources. Pass replacements in tests."""

    def __init__(self, data: str | Path | None = None, reports: str | Path | None = None,
                 tools: Tools | None = None, llm: LLM | None = None):
        """Defaults come from the environment."""
        self.data = Path(data or serving_dir())
        self.reports = Path(reports or os.getenv("REPORTS_DIR") or "reports")
        self._tools, self._llm = tools, llm
        self._lock = threading.RLock()

    def _path(self, path: Path) -> Path:
        if not path.exists():
            raise Unavailable(f"{path.name} is missing; build or fetch the serving bundle")
        return path

    def ready(self) -> dict[str, bool]:
        """Which parts of the bundle are present. Loads nothing."""
        return {
            "models": all((self.data / n).exists() for n in ("sentiment.npz", "aspects.npz")),
            "stats": (self.data / "stats.json").exists(),
            "index": bool(os.getenv("QDRANT_URL")) or (self.data / "qdrant").exists(),
            "llm": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GROQ_API_KEY")),
        }

    @cached_property
    def stats(self) -> dict:
        """Per-airline aggregates."""
        return json.loads(self._path(self.data / "stats.json").read_text("utf-8"))

    @cached_property
    def forecasts(self) -> dict:
        """The forecasting report."""
        return json.loads(self._path(self.reports / "forecast.json").read_text("utf-8"))

    @cached_property
    def _models(self) -> tuple:
        return (Scorer(self._path(self.data / "sentiment.npz")),
                Scorer(self._path(self.data / "aspects.npz")))

    def predict(self, reviews: list[dict]) -> list[dict]:
        """Sentiment probability and six aspect ratings for each {text, title}."""
        sentiment, aspects = self._models
        out = []
        for review in reviews:
            text = f"{review.get('title') or ''}\n{review['text']}".strip()  # as models.common
            p = sentiment.probability(text)
            ratings = np.clip(aspects.raw(text), 1, 5)
            out.append({"positive_probability": round(p, 4),
                        "sentiment": "positive" if p >= 0.5 else "negative",
                        "aspects": {a: round(float(v), 2) for a, v in zip(aspects.names, ratings)}})
        return out

    @property
    def tools(self) -> Tools:
        """Search and SQL over the bundle, or Qdrant Cloud when QDRANT_URL is set."""
        with self._lock:
            if self._tools is None:
                from airline_reviews.rag.store import Store, client_from_env

                client = (client_from_env() if os.getenv("QDRANT_URL")
                          else QdrantClient(path=str(self._path(self.data / "qdrant"))))
                sql = SQLTool(str(self._path(self.data / "reviews.parquet")))
                # The bundled local index is always "reviews"; the variable names a Cloud collection.
                name = os.getenv("QDRANT_URL") and os.getenv("QDRANT_COLLECTION")
                store = Store(client, LeanEmbedder(), name or "reviews")
                if not client.collection_exists(store.collection):
                    raise Unavailable("Qdrant has no such collection; index the reviews first")
                self._tools = Tools(store, sql)
        return self._tools

    @cached_property
    def llm(self) -> LLM:
        """Groq with Gemini fallback."""
        return self._llm or LLM()

    @cached_property
    def agent(self):
        """The LangGraph agent."""
        from airline_reviews.agents.graph import build_agent

        return build_agent(self.llm, self.tools)

    def search(self, query: str, **filters) -> list[dict]:
        """Search results in public form."""
        return [source(h.review_id, h.airline, h.cabin, h.review_date, h.url, h.text)
                for h in self.tools.search(query, **filters)]

    def cited(self, ids: list[str]) -> list[dict]:
        """The cited reviews, in citation order."""
        if not ids:
            return []
        found = {
            p["review_id"]: source(p["review_id"], p["airline"], p["cabin"],
                                   (p["review_date"] or "")[:10], p["url"], p["text"])
            for p in self.tools.store.payloads(ids)}
        return [found[i] for i in ids if i in found]
