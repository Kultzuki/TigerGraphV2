"""Client-side request and token budgets that follow the provider's per-minute limits."""

import time
from collections.abc import Mapping
from threading import Lock
from typing import Any

RATELIMIT_HEADERS = {
    "limit_requests": "x-ratelimit-limit-requests",
    "remaining_requests": "x-ratelimit-remaining-requests",
    "limit_tokens": "x-ratelimit-limit-tokens",
    "remaining_tokens": "x-ratelimit-remaining-tokens",
}


def _header_int(headers: Any, name: str) -> int | None:
    try:
        value = headers.get(name)
    except Exception:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str) and value.strip().isdecimal():
        return int(value.strip())
    return None


def parse_ratelimit_headers(headers: Any) -> dict[str, int] | None:
    """The provider's rate-limit headers as integers, or None when it sent none of them."""
    values = {key: _header_int(headers, name) for key, name in RATELIMIT_HEADERS.items()}
    present = {key: value for key, value in values.items() if value is not None}
    return present or None


class RateLimiter:
    """Two continuously refilled buckets: requests per minute and tokens per minute.

    A bucket with capacity 0 is unlimited; with both at 0 the limiter is disabled.
    """

    def __init__(self, rpm: int, tpm: int, *, clock=time.monotonic, sleep=time.sleep):
        if rpm < 0 or tpm < 0:
            raise ValueError("Rate limits must be nonnegative.")
        self.rpm = int(rpm)
        self.tpm = int(tpm)
        self.enabled = self.rpm > 0 or self.tpm > 0
        self._clock = clock
        self._sleep = sleep
        self._lock = Lock()
        self._requests = float(self.rpm)
        self._tokens = float(self.tpm)
        self._last = clock()

    @classmethod
    def from_settings(cls, cfg) -> "RateLimiter":
        return cls(getattr(cfg, "rpm", 0), getattr(cfg, "tpm", 0))

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._last)
        self._last = now
        if self.rpm:
            self._requests = min(float(self.rpm), self._requests + elapsed * self.rpm / 60.0)
        if self.tpm:
            self._tokens = min(float(self.tpm), self._tokens + elapsed * self.tpm / 60.0)

    def _needs(self, requests: int, tokens: int) -> tuple[float, float]:
        # One request can never need more than a full bucket, so it can never wait forever.
        return (float(min(max(0, requests), self.rpm)), float(min(max(0, tokens), self.tpm)))

    def _delay_locked(self, requests: int, tokens: int) -> float:
        need_requests, need_tokens = self._needs(requests, tokens)
        delay = 0.0
        if self.rpm and need_requests > self._requests:
            delay = max(delay, (need_requests - self._requests) * 60.0 / self.rpm)
        if self.tpm and need_tokens > self._tokens:
            delay = max(delay, (need_tokens - self._tokens) * 60.0 / self.tpm)
        return delay

    def delay(self, requests: int = 1, tokens: int = 0) -> float:
        """Seconds until that much is available, without waiting or consuming."""
        if not self.enabled:
            return 0.0
        with self._lock:
            self._refill()
            return self._delay_locked(requests, tokens)

    def _wait(self, requests: int, tokens: int, consume: bool) -> float:
        if not self.enabled:
            return 0.0
        waited = 0.0
        while True:
            with self._lock:
                self._refill()
                delay = self._delay_locked(requests, tokens)
                if delay <= 0:
                    if consume:
                        need_requests, need_tokens = self._needs(requests, tokens)
                        if self.rpm:
                            self._requests -= need_requests
                        if self.tpm:
                            self._tokens -= need_tokens
                    return waited
            self._sleep(delay)
            waited += delay

    def acquire(self, requests: int = 1, tokens: int = 0) -> float:
        """Wait until both buckets allow the request, consume it, and return the seconds waited."""
        return self._wait(requests, tokens, consume=True)

    def wait_until_available(self, requests: int, tokens: int) -> float:
        """Wait until that much is available without consuming it; return the seconds waited."""
        return self._wait(requests, tokens, consume=False)

    def observe(self, headers: Mapping[str, str]) -> None:
        """Lower the local levels to the server's remaining counts; never raise them."""
        if not self.enabled:
            return
        observed = parse_ratelimit_headers(headers) or {}
        remaining_requests = observed.get("remaining_requests")
        remaining_tokens = observed.get("remaining_tokens")
        if remaining_requests is None and remaining_tokens is None:
            return
        with self._lock:
            self._refill()
            if self.rpm and remaining_requests is not None:
                self._requests = min(self._requests, float(remaining_requests))
            if self.tpm and remaining_tokens is not None:
                self._tokens = min(self._tokens, float(remaining_tokens))
