"""Optional cross-encoder reranking, enabled with RAG_RERANK=1."""
import os
from functools import lru_cache

MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def _encoder():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(MODEL)


def cross_encoder_scores(query: str, texts: list[str]) -> list[float]:
    """Relevance score of each text for the query."""
    return list(_encoder().rerank(query, texts))


def reranker_from_env():
    """The scorer if RAG_RERANK=1, else None."""
    return cross_encoder_scores if os.getenv("RAG_RERANK") == "1" else None


def rerank(query: str, hits: list, scorer, k: int) -> list:
    """Return the k hits the scorer ranks highest."""
    if not hits:
        return []
    scores = scorer(query, [h.text for h in hits])
    order = sorted(range(len(hits)), key=lambda i: scores[i], reverse=True)
    return [hits[i] for i in order[:k]]
