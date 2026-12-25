"""One LLM interface: Groq first, Gemini as fallback, with a disk cache."""
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path

# Checked against the providers' model pages on 2026-12-25; override with env vars.
GEMINI_DEFAULT = "gemini-3.5-flash-lite"
GROQ_DEFAULT = "openai/gpt-oss-120b"
# A provider that stalls must not block the request; the next one is tried instead.
TIMEOUT_S = 15


class LLMError(RuntimeError):
    """No provider could answer."""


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
        response = Groq(api_key=key, timeout=TIMEOUT_S, max_retries=1).chat.completions.create(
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


def env_providers() -> list[tuple[str, Callable[[str, str, bool], str]]]:
    """Providers that have an API key in the environment, in fallback order."""
    providers = []
    if key := os.getenv("GROQ_API_KEY"):
        model = os.getenv("GROQ_MODEL") or GROQ_DEFAULT
        providers.append((f"groq:{model}", _traced(f"groq:{model}", _groq(model, key))))
    if key := os.getenv("GEMINI_API_KEY"):
        model = os.getenv("GEMINI_MODEL") or GEMINI_DEFAULT
        providers.append((f"gemini:{model}", _traced(f"gemini:{model}", _gemini(model, key))))
    return providers


class LLM:
    """Call providers in order and cache successful replies on disk."""

    def __init__(self, providers=None, cache_dir: str | Path | None = None):
        """`providers` is a list of (name, fn(prompt, system, as_json)); default from env."""
        self.providers = env_providers() if providers is None else providers
        self.cache_dir = Path(cache_dir or os.getenv("LLM_CACHE_DIR") or "data/cache/llm")

    def complete(self, prompt: str, system: str = "", as_json: bool = False) -> str:
        """Return the model's text reply."""
        if not self.providers:
            raise LLMError("No LLM configured: set GEMINI_API_KEY or GROQ_API_KEY.")
        key = json.dumps([[n for n, _ in self.providers], system, prompt, as_json])
        path = self.cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
        if path.exists():
            return json.loads(path.read_text("utf-8"))["text"]
        failures, quota = [], []
        for name, call in self.providers:
            try:
                text = call(prompt, system, as_json)
                if not text:
                    raise ValueError("empty reply")
            except Exception as error:  # SDKs raise unrelated types; any failure falls back
                code = getattr(error, "code", None) or getattr(error, "status_code", None)
                # Only the type and status: SDK messages can echo request details.
                failures.append(f"{name}: {type(error).__name__} {code or ''}".strip())
                quota.append(code == 429)
                continue
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"provider": name, "text": text}), "utf-8")
            return text
        if all(quota):
            raise LLMQuotaError("Free-tier quota exhausted, retry later. " + "; ".join(failures))
        raise LLMError("All LLM providers failed. " + "; ".join(failures))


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
