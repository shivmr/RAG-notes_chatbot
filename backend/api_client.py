"""Resilient Gemini API client with key rotation, exponential backoff, and usage tracking."""

import os
from pathlib import Path
import random
import threading
import time
from typing import Any, Callable, TypeVar

from google import genai

from config import (
    API_MAX_RETRIES,
    API_RETRY_BASE_SECONDS,
    GEMINI_API_KEYS,
    load_project_env,
)

T = TypeVar("T")


class ApiCallError(RuntimeError):
    """Normalized API error with actionable guidance."""

    def __init__(self, message: str, category: str = "api_error") -> None:
        super().__init__(message)
        self.category = category


class UsageMonitor:
    """Thread-safe API usage, retry, and estimated token counter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.embed_calls: int = 0
        self.embed_texts: int = 0
        self.generate_calls: int = 0
        self.estimated_input_tokens: int = 0
        self.estimated_output_tokens: int = 0
        self.retries: int = 0
        self.rate_limit_hits: int = 0
        self.key_rotations: int = 0
        self.errors: int = 0

    def record_embed(self, texts: list[str]) -> None:
        est_tokens = sum(max(1, len(t) // 4) for t in texts)
        with self._lock:
            self.embed_calls += 1
            self.embed_texts += len(texts)
            self.estimated_input_tokens += est_tokens

    def record_generate(self, prompt: str, output: str) -> None:
        with self._lock:
            self.generate_calls += 1
            self.estimated_input_tokens += max(1, len(prompt) // 4)
            self.estimated_output_tokens += max(1, len(output) // 4)

    def record_retry(self, rate_limited: bool = False) -> None:
        with self._lock:
            self.retries += 1
            if rate_limited:
                self.rate_limit_hits += 1

    def record_rotation(self) -> None:
        with self._lock:
            self.key_rotations += 1

    def record_error(self) -> None:
        with self._lock:
            self.errors += 1

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "embed_calls": self.embed_calls,
                "embed_texts": self.embed_texts,
                "generate_calls": self.generate_calls,
                "estimated_input_tokens": self.estimated_input_tokens,
                "estimated_output_tokens": self.estimated_output_tokens,
                "retries": self.retries,
                "rate_limit_hits": self.rate_limit_hits,
                "key_rotations": self.key_rotations,
                "errors": self.errors,
            }


USAGE_MONITOR = UsageMonitor()


def _load_keys(env_path: Path | None = None) -> list[str]:
    load_project_env(env_path=env_path)
    raw_multi = os.getenv("GEMINI_API_KEYS", "")
    keys = [k.strip() for k in raw_multi.split(",") if k.strip()]
    if not keys:
        single = os.getenv("GEMINI_API_KEY", "").strip()
        if single:
            keys = [single]
    if not keys and GEMINI_API_KEYS:
        keys = list(GEMINI_API_KEYS)
    if not keys:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Set GEMINI_API_KEY (or GEMINI_API_KEYS) in .env."
        )
    return keys


class KeyManager:
    """Rotates across configured Gemini API keys when exhausted or revoked."""

    def __init__(self, keys: list[str] | None = None, env_path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._keys = keys if keys is not None else _load_keys(env_path=env_path)
        self._index = 0

    @property
    def key_count(self) -> int:
        return len(self._keys)

    def current_client(self) -> genai.Client:
        with self._lock:
            return genai.Client(api_key=self._keys[self._index])

    def rotate(self) -> bool:
        """Advance to the next key if more than one key is configured."""
        with self._lock:
            if len(self._keys) <= 1:
                return False
            self._index = (self._index + 1) % len(self._keys)
            USAGE_MONITOR.record_rotation()
            return True


def _classify_exception(exc: Exception) -> tuple[str, bool]:
    """Return (category, is_retryable) for an API exception."""
    msg = str(exc).lower()
    if "429" in msg or "rate" in msg or "quota" in msg or "resource_exhausted" in msg:
        return "rate_limit", True
    if "401" in msg or "403" in msg or "api key not valid" in msg or "revoked" in msg or "permission" in msg:
        return "auth", False
    if "timeout" in msg or "timed out" in msg or "deadline" in msg or isinstance(exc, TimeoutError):
        return "timeout", True
    if "500" in msg or "502" in msg or "503" in msg or "504" in msg or "unavailable" in msg:
        return "transient", True
    return "unknown", False


def call_with_resilience(
    operation: Callable[[Any], T],
    client: Any | None = None,
    key_manager: KeyManager | None = None,
    max_retries: int = API_MAX_RETRIES,
    base_delay: float = API_RETRY_BASE_SECONDS,
) -> T:
    """Execute a Gemini SDK operation with exponential backoff and key rotation."""
    manager = key_manager if (client is None and key_manager is not None) else None
    if client is None and manager is None:
        manager = KeyManager()

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        active_client = client if client is not None else manager.current_client()  # type: ignore[union-attr]
        try:
            return operation(active_client)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            category, retryable = _classify_exception(exc)

            if category in {"rate_limit", "auth"} and manager is not None and manager.rotate():
                retryable = True

            if not retryable or attempt >= max_retries:
                USAGE_MONITOR.record_error()
                if category == "rate_limit":
                    raise ApiCallError(
                        "Gemini API rate limit or quota exceeded. Please wait a moment or add backup keys to GEMINI_API_KEYS.",
                        category="rate_limit",
                    ) from exc
                if category == "auth":
                    raise ApiCallError(
                        "Gemini API key was rejected or revoked. Check GEMINI_API_KEY in .env.",
                        category="auth",
                    ) from exc
                if category == "timeout":
                    raise ApiCallError(
                        "Gemini API request timed out. Please try again.",
                        category="timeout",
                    ) from exc
                raise ApiCallError(str(exc) or "Gemini API request failed.", category=category) from exc

            USAGE_MONITOR.record_retry(rate_limited=(category == "rate_limit"))
            jitter = random.uniform(0.0, 0.25 * base_delay)
            time.sleep(base_delay * (2**attempt) + jitter)

    raise ApiCallError(str(last_exc) if last_exc else "Gemini API request failed.")
