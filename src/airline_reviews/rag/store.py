"""Qdrant store with BM25 (default), dense or hybrid search and metadata filters.

BM25 beat the other two in reports/retrieval_comparison.json.
"""
import logging
import os
import time
import uuid
from dataclasses import dataclass

import pandas as pd
from qdrant_client import QdrantClient, models

log = logging.getLogger(__name__)
COLLECTION = "reviews"
MODES = ("bm25", "dense", "hybrid")
UPSERT_ATTEMPTS = 5
# Word-based chunks keep passages under the 512-token limit of bge-small.
CHUNK_WORDS, OVERLAP_WORDS = 250, 40


@dataclass
class Hit:
    """One retrieved review (its best matching chunk)."""

    review_id: str
    text: str
    airline: str
    cabin: str | None
    review_date: str
    url: str | None
    score: float


def chunk(text: str) -> list[str]:
    """Split a long review into overlapping word windows."""
    words = text.split()
    step = CHUNK_WORDS - OVERLAP_WORDS
    return [
        " ".join(words[i : i + CHUNK_WORDS])
        for i in range(0, max(len(words) - OVERLAP_WORDS, 1), step)
    ] if words else []


def point_id(review_id: str, n: int = 0) -> str:
    """Stable id of the n-th chunk of a review."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{review_id}:{n}"))


def client_from_env() -> QdrantClient:
    """Qdrant Cloud if QDRANT_URL is set, else an on-disk local store."""
    if url := os.getenv("QDRANT_URL"):
        return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"), timeout=60)
    return QdrantClient(path=os.getenv("QDRANT_PATH") or "data/qdrant")


def collection_from_env() -> str:
    """QDRANT_COLLECTION names a Cloud collection; a local index is always "reviews"."""
    return (os.getenv("QDRANT_URL") and os.getenv("QDRANT_COLLECTION")) or COLLECTION


class Store:
    """Index reviews and search them."""

    def __init__(self, client: QdrantClient, embedder, collection: str = COLLECTION,
                 mode: str = "bm25"):
        """`embedder` needs `dim`, `documents`, `dense_query` and `sparse_query`."""
        if mode not in MODES:
            raise ValueError(f"search mode must be one of {MODES}")
        self.client, self.embedder, self.collection = client, embedder, collection
        self.mode = mode

    def ensure_collection(self) -> None:
        """Create the collection and its payload indexes if missing."""
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={
                "dense": models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        if os.getenv("QDRANT_URL"):  # local mode has no payload indexes
            for name, kind in (("airline", "keyword"), ("cabin", "keyword"), ("review_date", "datetime")):
                self.client.create_payload_index(self.collection, name, kind)

    def index(self, df: pd.DataFrame, batch_size: int = 64) -> int:
        """Upsert the reviews of a clean-table frame; return the number of chunks."""
        self.ensure_collection()
        rows = []
        for r in df.to_dict("records"):
            r = {k: (None if pd.api.types.is_scalar(v) and pd.isna(v) else v) for k, v in r.items()}
            for n, part in enumerate(chunk(r["text"] or "")):
                payload = {
                    "review_id": r["review_id"],
                    "airline": r["airline"],
                    "cabin": r.get("cabin"),
                    "review_date": pd.Timestamp(r["review_date"]).strftime("%Y-%m-%dT%H:%M:%SZ")
                    if r["review_date"] is not None else None,
                    "title": r.get("title"),
                    "url": r.get("url"),
                    "text": part,
                }
                rows.append((point_id(r["review_id"], n), payload))
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            vectors = self.embedder.documents(
                [f"{p['title'] or ''} {p['text']}".strip() for _, p in batch]
            )
            self._upsert([
                models.PointStruct(id=i, payload=p, vector={"dense": d, "bm25": s})
                for (i, p), (d, s) in zip(batch, vectors)
            ])
        return len(rows)

    def _upsert(self, points: list[models.PointStruct]) -> None:
        """Upsert, retrying with backoff: a hosted cluster can drop a connection."""
        for attempt in range(1, UPSERT_ATTEMPTS + 1):
            try:
                self.client.upsert(self.collection, points)
                return
            except Exception as error:  # transport and server errors share no base class
                if attempt == UPSERT_ATTEMPTS:
                    raise
                log.warning("upsert failed (%s), attempt %d", type(error).__name__, attempt)
                time.sleep(2 ** attempt)

    def payloads(self, review_ids: list[str]) -> list[dict]:
        """First-chunk payloads of these reviews. Looks up by point id: needs no payload index."""
        return [p.payload for p in
                self.client.retrieve(self.collection, [point_id(i) for i in review_ids])]

    def airlines(self) -> list[str]:
        """Airline names present in the index."""
        hits = self.client.facet(self.collection, key="airline", limit=1000).hits
        return sorted(h.value for h in hits)

    def search(
        self,
        query: str,
        k: int = 8,
        airline: str | None = None,
        cabin: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[Hit]:
        """Search in this store's mode; dates are inclusive YYYY-MM-DD."""
        must = [
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in (("airline", airline), ("cabin", cabin))
            if value
        ]
        if date_from or date_to:
            must.append(
                models.FieldCondition(
                    key="review_date",
                    range=models.DatetimeRange(
                        gte=f"{date_from}T00:00:00Z" if date_from else None,
                        lte=f"{date_to}T23:59:59Z" if date_to else None,
                    ),
                )
            )
        where = models.Filter(must=must) if must else None
        limit = k * 4  # several chunks can belong to one review
        if self.mode == "hybrid":  # both rankings fused with RRF
            request = {
                "prefetch": [
                    models.Prefetch(query=self.embedder.dense_query(query), using="dense",
                                    filter=where, limit=limit),
                    models.Prefetch(query=self.embedder.sparse_query(query), using="bm25",
                                    filter=where, limit=limit),
                ],
                "query": models.FusionQuery(fusion=models.Fusion.RRF),
            }
        else:
            embed = self.embedder.sparse_query if self.mode == "bm25" else self.embedder.dense_query
            request = {"query": embed(query), "using": self.mode, "query_filter": where}
        points = self.client.query_points(self.collection, limit=limit, **request).points
        hits: dict[str, Hit] = {}
        for point in points:
            p = point.payload
            hits.setdefault(
                p["review_id"],
                Hit(p["review_id"], p["text"], p["airline"], p["cabin"],
                    (p["review_date"] or "")[:10], p["url"], point.score),
            )
        return list(hits.values())[:k]
