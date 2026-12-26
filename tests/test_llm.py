import pytest

from airline_reviews.llm import LLM, LLMError, LLMQuotaError, env_providers, parse_json


class Quota(Exception):
    code = 429


def boom(error):
    def call(*_):
        raise error

    return call


def test_fallback_then_cache(tmp_path):
    calls = []
    llm = LLM([("gemini", boom(Quota())), ("groq", lambda *a: calls.append(a) or "hi")], tmp_path)
    assert llm.complete("q") == "hi"
    assert llm.complete("q") == "hi"
    assert len(calls) == 1


def test_quota_and_other_errors_are_clear_and_hide_messages(tmp_path):
    with pytest.raises(LLMQuotaError, match="quota"):
        LLM([("a", boom(Quota("secret"))), ("b", boom(Quota()))], tmp_path).complete("q")
    with pytest.raises(LLMError) as info:
        LLM([("a", boom(Quota())), ("b", boom(RuntimeError("key=secret")))], tmp_path).complete("q")
    assert not isinstance(info.value, LLMQuotaError) and "secret" not in str(info.value)
    assert not list(tmp_path.iterdir())


def test_env_config(monkeypatch, tmp_path):
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "GEMINI_MODELS", "GROQ_MODELS"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        LLM(cache_dir=tmp_path).complete("q")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GROQ_MODELS", "custom, other")
    assert [n for n, _ in env_providers()] == ["groq:custom", "groq:other"]


def test_parse_json():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json("nope") == parse_json("{bad}") == {}


def test_groq_is_tried_before_gemini(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    vendors = [name.split(":")[0] for name, _ in env_providers()]
    assert vendors == ["groq"] * 3 + ["gemini"] * 5


def test_every_model_is_tried_and_failed_ones_go_last(tmp_path):
    tried = []

    def model(name, reply):
        def call(*_):
            tried.append(name)
            if reply is None:
                raise Quota()
            return reply

        return name, call

    llm = LLM([model("a", None), model("b", None), model("c", "<think>x</think>hi")], tmp_path)
    assert llm.complete("q1") == "hi" and tried == ["a", "b", "c"]
    tried.clear()
    assert llm.complete("q2") == "hi" and tried == ["c"]


def test_stops_starting_models_after_the_budget(tmp_path, monkeypatch):
    monkeypatch.setattr("airline_reviews.llm.BUDGET_S", -1)
    with pytest.raises(LLMQuotaError):
        LLM([("a", boom(Quota())), ("b", lambda *_: "hi")], tmp_path).complete("q")
