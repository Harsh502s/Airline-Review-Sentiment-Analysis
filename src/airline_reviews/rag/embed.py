"""Sparse (BM25) and dense (bge-small) embeddings from fastembed."""
from functools import cached_property

from qdrant_client import models

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"


class FastEmbedder:
    """Local CPU embeddings; each model is loaded (and downloaded) on first use.

    BM25 search only calls sparse_query, so it never loads the dense model.
    """

    dim = 384

    @cached_property
    def dense(self):
        """The bge-small model."""
        from fastembed import TextEmbedding

        return TextEmbedding(DENSE_MODEL)

    @cached_property
    def sparse(self):
        """The BM25 model."""
        from fastembed import SparseTextEmbedding

        return SparseTextEmbedding(SPARSE_MODEL)

    def documents(self, texts: list[str]) -> list[tuple[list[float], models.SparseVector]]:
        """Embed passages for indexing."""
        return [
            (d.tolist(), models.SparseVector(**s.as_object()))
            for d, s in zip(self.dense.embed(texts), self.sparse.embed(texts))
        ]

    def dense_query(self, text: str) -> list[float]:
        """Dense vector of a search query."""
        return next(iter(self.dense.query_embed(text))).tolist()

    def sparse_query(self, text: str) -> models.SparseVector:
        """BM25 vector of a search query."""
        return models.SparseVector(**next(iter(self.sparse.query_embed(text))).as_object())
