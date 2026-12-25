"""The two tools shared by the agent and the MCP server."""
from functools import cached_property

from airline_reviews.agents.sql import SQLTool
from airline_reviews.rag.answer import retrieve
from airline_reviews.rag.query import QueryPlan
from airline_reviews.rag.rerank import reranker_from_env
from airline_reviews.rag.store import Hit, Store, collection_from_env


class Tools:
    """Review search and read-only SQL; real backends are built on first use."""

    def __init__(self, store: Store | None = None, sql: SQLTool | None = None, scorer=None):
        """Pass fakes in tests; leave empty to configure from the environment."""
        if store is not None:
            self.store = store
        if sql is not None:
            self.sql = sql
        self.scorer = scorer or reranker_from_env()

    @cached_property
    def store(self) -> Store:
        """Qdrant store from env vars."""
        from airline_reviews.rag.embed import FastEmbedder
        from airline_reviews.rag.store import client_from_env

        return Store(client_from_env(), FastEmbedder(), collection_from_env())

    @cached_property
    def sql(self) -> SQLTool:
        """SQL tool over the clean parquet file."""
        return SQLTool()

    def search(self, query: str, airline: str | None = None, cabin: str | None = None,
               date_from: str | None = None, date_to: str | None = None, k: int = 8) -> list[Hit]:
        """Search reviews; k is clamped to 1..20."""
        plan = QueryPlan(query, airline, cabin, date_from, date_to)
        return retrieve(plan, self.store, max(1, min(k, 20)), self.scorer)
