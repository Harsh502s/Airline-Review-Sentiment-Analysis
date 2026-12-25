"""Recall@k and MRR: python -m evals.retrieval evals/golden/retrieval.jsonl [-k 10] [--rerank]."""
import argparse
import json


def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """Share of relevant ids found in the first k results."""
    return len(set(retrieved[:k]) & set(relevant)) / len(set(relevant))


def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    """1 / rank of the first relevant result, 0 if none."""
    return next((1 / i for i, r in enumerate(retrieved, 1) if r in set(relevant)), 0.0)


def evaluate(cases: list[dict], search, k: int = 10) -> dict:
    """Average both metrics; `search(query, k=..., **filters)` returns hits.

    Cases without relevant ids test "no data" and are skipped here.
    """
    scored = []
    for case in cases:
        if case["relevant_ids"]:
            hits = search(case.get("query") or case["question"], k=k, **case.get("filters", {}))
            ids = [h.review_id for h in hits]
            scored.append((recall_at_k(ids, case["relevant_ids"], k),
                           reciprocal_rank(ids, case["relevant_ids"])))
    if not scored:
        raise ValueError("no cases with relevant ids")
    return {"cases": len(scored), f"recall@{k}": sum(r for r, _ in scored) / len(scored),
            "mrr": sum(m for _, m in scored) / len(scored)}


def main() -> None:
    """Evaluate the configured store."""
    from airline_reviews.agents.tools import Tools
    from airline_reviews.rag.rerank import cross_encoder_scores
    from evals.golden import load_golden

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("golden")
    parser.add_argument("-k", type=int, default=10)
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()
    tools = Tools(scorer=cross_encoder_scores if args.rerank else None)
    print(json.dumps(evaluate(load_golden(args.golden), tools.search, args.k), indent=2))


if __name__ == "__main__":
    main()
