"""Settings, prices and verdict cache for the independent evaluation judge (never imported at runtime).

The judge runs on a different provider from the runtime model (Gemini through Google's
OpenAI-compatible endpoint by default), so a run is never graded by the model that produced it.
Evaluation-only keys, read from .env and the environment (the environment wins):
  ROUND2_JUDGE_MODEL_URL         default https://generativelanguage.googleapis.com/v1beta/openai/chat/completions
  ROUND2_JUDGE_MODEL             default gemini-4-neon
  ROUND2_JUDGE_API_KEY           required
  ROUND2_JUDGE_REASONING_EFFORT  default low (none, minimal, low, medium, high, xhigh)
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dotenv import dotenv_values  # noqa: E402

from round2.config import ConfigurationError  # noqa: E402
from round2.model import ModelSettings  # noqa: E402

DEFAULT_JUDGE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_JUDGE_MODEL = "gemini-4-neon"
DEFAULT_JUDGE_EFFORT = "low"
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")
DEFAULT_CACHE = ROOT / "evaluation" / ".judge_cache.jsonl"

# USD per million tokens: (input, cached input, output).
JUDGE_PRICES: dict[str, tuple[float, float, float]] = {
    "gemini-4-neon": (3.00, 0.15, 15.00),
    "gemini-4-hydrogen": (1.50, 0.075, 7.50),
}


def _env() -> dict[str, Any]:
    return {**dotenv_values(ROOT / ".env", interpolate=False), **os.environ}


def judge_model_settings() -> ModelSettings:
    """Runtime settings with the provider, model, key and effort replaced by the judge's."""
    env = _env()
    url = (env.get("ROUND2_JUDGE_MODEL_URL") or DEFAULT_JUDGE_URL).strip()
    model = (env.get("ROUND2_JUDGE_MODEL") or DEFAULT_JUDGE_MODEL).strip()
    key = (env.get("ROUND2_JUDGE_API_KEY") or "").strip()
    effort = (env.get("ROUND2_JUDGE_REASONING_EFFORT") or DEFAULT_JUDGE_EFFORT).strip().lower()
    parts = urlsplit(url)
    if (parts.scheme != "https" or not parts.hostname or parts.username or parts.password
            or parts.query or parts.fragment):
        raise ConfigurationError("ROUND2_JUDGE_MODEL_URL must be an HTTPS chat completions URL "
                                 "without credentials, query or fragment.")
    if not model:
        raise ConfigurationError("ROUND2_JUDGE_MODEL must not be empty.")
    if effort not in EFFORTS:
        raise ConfigurationError(f"ROUND2_JUDGE_REASONING_EFFORT must be one of: {', '.join(EFFORTS)}.")
    if not key:
        raise ConfigurationError("Set ROUND2_JUDGE_API_KEY (evaluation only) to run the independent judge.")
    wanted = {"url": url, "model": model, "key": key, "build_model": model, "thinking": True,
              "reasoning_effort": effort, "thinking_param": "auto"}
    names = {f.name for f in dataclasses.fields(ModelSettings)}
    return dataclasses.replace(ModelSettings.load(), **{k: v for k, v in wanted.items() if k in names})


def _price_key(model: str) -> str:
    return model.strip().lower().removeprefix("models/")


def estimate_cost(model: str, usage: dict | None) -> float | None:
    """USD for a usage dict {prompt_tokens, completion_tokens, cached_tokens}; None when unknown."""
    prices = JUDGE_PRICES.get(_price_key(model or ""))
    if prices is None or not usage:
        return None
    prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if prompt is None or completion is None:
        return None
    cached = min(usage.get("cached_tokens") or 0, prompt)
    rate_in, rate_cached, rate_out = prices
    return (cached * rate_cached + (prompt - cached) * rate_in + completion * rate_out) / 1_000_000


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def prompt_version(*parts: Any) -> str:
    """Hash of everything that defines the judge prompt (instructions, schema, method text)."""
    return canonical_sha256([p if isinstance(p, (str, dict, list)) else repr(p) for p in parts])


def cache_key(**parts: Any) -> str:
    return canonical_sha256(parts)


class JudgeCache:
    """Append-only JSONL of {key, verdict}; only successful verdicts are stored. Thread-safe.

    With enabled=False (--no-cache) nothing is read or written; the counters still work.
    """

    def __init__(self, path: Path | None, enabled: bool = True):
        self.path = path if enabled else None
        self.enabled = enabled
        self.hits = 0
        self.asked = 0
        self._lock = threading.Lock()
        self._entries: dict[str, Any] = {}
        if self.path is not None and self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # a line cut short by an interrupted write
                if isinstance(row, dict) and isinstance(row.get("key"), str) and row.get("verdict") is not None:
                    self._entries[row["key"]] = row["verdict"]

    def get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        with self._lock:
            verdict = self._entries.get(key)
            if verdict is not None:
                self.hits += 1
            return verdict

    def put(self, key: str, verdict: Any) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._entries[key] = verdict
            if self.path is None:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "verdict": verdict}, ensure_ascii=False) + "\n")

    def ask(self, client, key: str, *args, **kwargs):
        """Return the cached verdict, else ask the judge and store the verdict when it succeeds."""
        verdict = self.get(key)
        if verdict is not None:
            return verdict
        with self._lock:
            self.asked += 1
        verdict = client.ask(*args, **kwargs)
        self.put(key, verdict)
        return verdict


def judge_usage(client, cache: JudgeCache) -> dict:
    """Cache and token summary; token fields are null when the client does not expose `usage`."""
    usage = getattr(client, "usage", None)
    usage = dict(usage) if isinstance(usage, dict) else None
    tokens = {name: (usage.get(name) if usage else None)
              for name in ("prompt_tokens", "completion_tokens", "cached_tokens")}
    cost = estimate_cost(getattr(client, "model_name", ""), tokens) if usage else None
    return {
        "cache_hits": cache.hits,
        "judged": cache.asked,
        "model_calls": usage.get("calls") if usage else None,
        **tokens,
        "estimated_cost_usd": None if cost is None else round(cost, 4),
    }
