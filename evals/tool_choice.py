"""Routing accuracy: python -m evals.tool_choice evals/golden/tools.jsonl (needs an API key)."""
import argparse
import json
from pathlib import Path

from airline_reviews.agents.graph import choose_route
from airline_reviews.llm import LLM
from evals.faithfulness import patient

ROUTES = ("search", "sql", "refuse")


def load_cases(path: str | Path) -> list[dict]:
    """Read and validate a JSONL file of {id, question, route}."""
    cases = [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x.strip()]
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("duplicate id")
    if bad := [c["id"] for c in cases if not c.get("question") or c.get("route") not in ROUTES]:
        raise ValueError(f"need a question and a route in {ROUTES}: {bad}")
    return cases


def evaluate(cases: list[dict], llm: LLM) -> dict:
    """Share of questions routed to the expected tool, per route and overall."""
    wrong, totals, right = [], dict.fromkeys(ROUTES, 0), dict.fromkeys(ROUTES, 0)
    for case in cases:
        got = patient(lambda: choose_route(case["question"], llm))
        totals[case["route"]] += 1
        if got == case["route"]:
            right[case["route"]] += 1
        else:
            wrong.append({"id": case["id"], "expected": case["route"], "got": got})
    return {"cases": len(cases), "accuracy": sum(right.values()) / len(cases),
            "by_route": {r: right[r] / totals[r] for r in ROUTES if totals[r]}, "wrong": wrong}


def main() -> None:
    """Score the router on a golden file."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("golden")
    parser.add_argument("--out", help="also write the scores to this file")
    args = parser.parse_args()
    report = json.dumps(evaluate(load_cases(args.golden), LLM()), indent=2)
    print(report)
    if args.out:
        Path(args.out).write_text(report + "\n", "utf-8")


if __name__ == "__main__":
    main()
