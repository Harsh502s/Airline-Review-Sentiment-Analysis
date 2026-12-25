"""Golden-set format: one JSON object per line.

{"id": "r001", "question": "...", "query": "search text",
 "filters": {"airline": "...", "cabin": "...", "date_from": "...", "date_to": "..."},
 "relevant_ids": ["a-1", "b-2"]}

`query` and `filters` are optional. An empty `relevant_ids` means the correct
reply is "no data".
"""
import json
from pathlib import Path

FILTERS = {"airline", "cabin", "date_from", "date_to"}


def load_golden(path: str | Path) -> list[dict]:
    """Read and validate a JSONL golden set."""
    cases, seen = [], set()
    for number, line in enumerate(Path(path).read_text("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        case = json.loads(line)
        ids = case.get("relevant_ids")
        if not (case.get("id") and case.get("question") and isinstance(ids, list)):
            raise ValueError(f"line {number}: need id, question and relevant_ids")
        if case["id"] in seen:
            raise ValueError(f"line {number}: duplicate id {case['id']}")
        if extra := set(case.get("filters", {})) - FILTERS:
            raise ValueError(f"line {number}: unknown filters {sorted(extra)}")
        seen.add(case["id"])
        cases.append(case)
    return cases
