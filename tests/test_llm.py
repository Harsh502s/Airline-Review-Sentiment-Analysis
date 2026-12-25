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
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "GEMINI_MODEL", "GROQ_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        LLM(cache_dir=tmp_path).complete("q")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GROQ_MODEL", "custom")
    assert [n for n, _ in env_providers()] == ["groq:custom"]


def test_parse_json():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json("nope") == parse_json("{bad}") == {}


def test_groq_is_tried_before_gemini(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert [name.split(":")[0] for name, _ in env_providers()] == ["groq", "gemini"]
