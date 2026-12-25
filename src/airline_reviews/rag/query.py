"""Rewrite a question into a search query and metadata filters."""
from dataclasses import dataclass
from datetime import date

from airline_reviews.llm import LLM, parse_json

CABINS = ("economy", "premium-economy", "business", "first")

SYSTEM = """You turn a question about airline passenger reviews into a search request.
Reply with JSON only: {"query": str, "airline": str|null, "cabin": str|null,
"date_from": "YYYY-MM-DD"|null, "date_to": "YYYY-MM-DD"|null}.
"query" is the topic rewritten for keyword search. Write it in English, translating if the
question is in another language: the reviews are searched by English words. cabin is one of economy, premium-economy,
business, first. Set a filter only if the question states it. Use the airline spelling from the list."""


@dataclass
class QueryPlan:
    """A search query with optional filters."""

    query: str
    airline: str | None = None
    cabin: str | None = None
    date_from: str | None = None
    date_to: str | None = None


def _iso(value) -> str | None:
    try:
        return date.fromisoformat(value).isoformat()
    except (TypeError, ValueError):
        return None


def plan_query(question: str, llm: LLM, airlines: list[str]) -> QueryPlan:
    """Extract the plan; invalid cabin or date values are ignored.

    An airline that is not in the index stays as a filter, so the search finds
    nothing instead of answering from other airlines.
    """
    prompt = f"Today: {date.today()}\nAirlines: {', '.join(airlines)}\nQuestion: {question}"
    reply = parse_json(llm.complete(prompt, SYSTEM, as_json=True))
    airline = reply.get("airline")
    if isinstance(airline, str) and airline.strip():
        airline = next((a for a in airlines if a.casefold() == airline.strip().casefold()), airline)
    else:
        airline = None
    cabin = reply.get("cabin")
    query = reply.get("query")
    return QueryPlan(
        query=query if isinstance(query, str) and query.strip() else question,
        airline=airline,
        cabin=cabin if cabin in CABINS else None,
        date_from=_iso(reply.get("date_from")),
        date_to=_iso(reply.get("date_to")),
    )
