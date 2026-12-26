"""One LLM interface: a chain of Groq models, then Gemini models, with a disk cache."""
import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

# Tried in this order. Listed for our keys on 2026-12-26; override with comma-separated env vars.
GROQ_DEFAULTS = "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b"
GEMINI_DEFAULTS = "gemini-3.5-flash-lite,gemini-3.8-flash,gemini-3.7-flash,gemini-3.6-flash,gemini-3.5-flash"
# A provider that stalls must not block the request; the next one is tried instead.
TIMEOUT_S = 15
# No further model is started after this long.
BUDGET_S = 60


class LLMError(RuntimeError):
    """No model could answer."""


class LLMQuotaError(LLMError):
    """Every configured provider rejected the call for quota or rate limits."""


def _gemini(model: str, key: str) -> Callable[[str, str, bool], str]:
    def call(prompt: str, system: str, as_json: bool) -> str:
        from google import genai
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system or None,
            temperature=0,
            response_mime_type="application/json" if as_json else None,
        )
        client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT_S * 1000))
        return client.models.generate_content(model=model, contents=prompt, config=config).text

    return call


def _groq(model: str, key: str) -> Callable[[str, str, bool], str]:
    def call(prompt: str, system: str, as_json: bool) -> str:
        from groq import Groq

        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        extra = {"response_format": {"type": "json_object"}} if as_json else {}
        response = Groq(api_key=key, timeout=TIMEOUT_S, max_retries=0).chat.completions.create(
            model=model, messages=messages, temperature=0, **extra
        )
        return response.choices[0].message.content

    return call


def _traced(name: str, call: Callable[[str, str, bool], str]) -> Callable[[str, str, bool], str]:
    """Record each call in Langfuse if its keys are set and the package is installed."""
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return call
    try:
        from langfuse import get_client
    except ImportError:
        return call

    def traced(prompt: str, system: str, as_json: bool) -> str:
        with get_client().start_as_current_observation(
            name="llm", as_type="generation", model=name.split(":", 1)[1],
            input={"system": system, "prompt": prompt},
        ) as span:
            try:
                text = call(prompt, system, as_json)
            except Exception as error:
                # Raised outside the span, so SDK error messages are not exported.
                span.update(level="ERROR", status_message=type(error).__name__)
                failure = error
            else:
                span.update(output=text)
                return text
        raise failure

    return traced


def _cooldown(error: Exception) -> int:
    """Seconds to try other models first after this failure."""
    code = getattr(error, "code", None) or getattr(error, "status_code", None)
    if isinstance(error, ValueError) or code in (400, 413, 422):
        return 0  # about this request, not the model
    return 3600 if code in (401, 403, 404) else 60


def _strip_thinking(text: str) -> str:
    """Some reasoning models put their thoughts in the reply."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def env_providers() -> list[tuple[str, Callable[[str, str, bool], str]]]:
    """Every model whose provider has an API key in the environment, in fallback order."""
    providers = []
    for vendor, make, defaults in (("groq", _groq, GROQ_DEFAULTS), ("gemini", _gemini, GEMINI_DEFAULTS)):
        if not (key := os.getenv(f"{vendor.upper()}_API_KEY")):
            continue
        for model in (os.getenv(f"{vendor.upper()}_MODELS") or defaults).split(","):
            name = f"{vendor}:{model.strip()}"
            providers.append((name, _traced(name, make(model.strip(), key))))
    return providers


class LLM:
    """Call models in order and cache successful replies on disk."""

    def __init__(self, providers=None, cache_dir: str | Path | None = None):
        """`providers` is a list of (name, fn(prompt, system, as_json)); default from env."""
        self.providers = env_providers() if providers is None else providers
        self.cache_dir = Path(cache_dir or os.getenv("LLM_CACHE_DIR") or "data/cache/llm")
        self.cooling: dict[str, float] = {}  # model name -> time it is preferred again

    def complete(self, prompt: str, system: str = "", as_json: bool = False) -> str:
        """Return the model's text reply."""
        if not self.providers:
            raise LLMError("No LLM configured: set GEMINI_API_KEY or GROQ_API_KEY.")
        key = json.dumps([[n for n, _ in self.providers], system, prompt, as_json])
        path = self.cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
        if path.exists():
            return json.loads(path.read_text("utf-8"))["text"]
        failures, quota = [], []
        start = time.monotonic()
        # Models that failed recently go last, so they are still tried before giving up.
        for name, call in sorted(self.providers, key=lambda p: self.cooling.get(p[0], 0) > start):
            if failures and time.monotonic() - start > BUDGET_S:
                break
            try:
                text = _strip_thinking(call(prompt, system, as_json))
                if not text:
                    raise ValueError("empty reply")
            except Exception as error:  # SDKs raise unrelated types; any failure falls back
                code = getattr(error, "code", None) or getattr(error, "status_code", None)
                # Only the type and status: SDK messages can echo request details.
                failures.append(f"{name}: {type(error).__name__} {code or ''}".strip())
                quota.append(code == 429)
                self.cooling[name] = time.monotonic() + _cooldown(error)
                continue
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"provider": name, "text": text}), "utf-8")
            return text
        if all(quota):
            raise LLMQuotaError("Free-tier quota exhausted, retry later. " + "; ".join(failures))
        raise LLMError("All LLM models failed. " + "; ".join(failures))


def parse_json(text: str) -> dict:
    """Parse a JSON object from a model reply; {} if there is none."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return {}
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}
