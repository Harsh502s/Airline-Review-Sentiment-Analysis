"""The golden files parse, and the routing scorer counts correctly."""
from collections import Counter

from evals.golden import load_golden
from evals.tool_choice import ROUTES, evaluate, load_cases


def test_golden_files_are_valid():
    assert len(load_golden("evals/golden/retrieval.jsonl")) == 50
    routes = Counter(c["route"] for c in load_cases("evals/golden/tools.jsonl"))
    assert routes == dict.fromkeys(ROUTES, 10)


def test_routing_accuracy():
    class Always:
        def complete(self, prompt, system="", as_json=False):
            return '{"route": "sql"}'

    cases = [{"id": "1", "question": "a", "route": "sql"},
             {"id": "2", "question": "b", "route": "refuse"}]
    result = evaluate(cases, Always())
    assert result["accuracy"] == 0.5
    assert result["wrong"] == [{"id": "2", "expected": "refuse", "got": "sql"}]
