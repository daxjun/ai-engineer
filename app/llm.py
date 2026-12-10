
import os
import json
import hashlib
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from litellm import completion


# Load environment variables from project-root .env
load_dotenv()


class LLMError(Exception):
    """Raised when the LLM request fails."""


def _get_cache_path() -> Path:
    return Path(os.getenv("LLM_CACHE_PATH", "artifacts/llm_cache.json"))


def _load_cache() -> dict:
    """Load previously cached LLM responses."""
    cache_path = _get_cache_path()

    if not cache_path.exists():
        return {}

    try:
        with cache_path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_cache(cache: dict) -> None:
    """Persist cached responses to disk."""
    cache_path = _get_cache_path()
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = cache_path.with_suffix(".tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(cache, file, indent=2)

    temp_path.replace(cache_path)


def _make_cache_key(
    model: str,
    system_prompt: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """Generate a unique key for an LLM request."""
    content = json.dumps(
        {
            "model": model,
            "system": system_prompt,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        sort_keys=True,
    )

    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def call_llm(
    prompt: str,
    system_prompt: str = "You are a helpful IT support assistant.",
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    use_cache: bool = True,
) -> str:
    """
    Send a prompt to the configured LLM and return its response.

    Uses disk caching to avoid repeating identical requests.
    Raises LLMError if the provider request fails.
    """

    model = model or os.getenv("LLM_MODEL")

    if not model:
        raise LLMError("LLM_MODEL is not configured in .env")

    temperature = (
        temperature
        if temperature is not None
        else float(os.getenv("LLM_TEMPERATURE", "0.2"))
    )

    max_tokens = (
        max_tokens
        if max_tokens is not None
        else int(os.getenv("LLM_MAX_TOKENS", "1200"))
    )

    cache_key = _make_cache_key(
        model,
        system_prompt,
        prompt,
        temperature,
        max_tokens,
    )

    cache = _load_cache() if use_cache else {}

    # Return cached response when available.
    if use_cache and cache_key in cache:
        return cache[cache_key]

    try:
        response = completion(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        result = response.choices[0].message.content

        if not isinstance(result, str) or not result.strip():
            raise LLMError("The LLM returned an empty response.")

        # Cache successful responses only.
        if use_cache:
            cache[cache_key] = result
            _save_cache(cache)

        return result

    except LLMError:
        raise
    except Exception as error:
        raise LLMError(f"LLM request failed: {error}") from error
