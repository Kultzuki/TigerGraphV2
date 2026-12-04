"""Probe the runtime provider (Baseten) with a few small requests; writes outputs/probe-baseten.json.

Usage: uv run --locked python scripts/probe_provider.py

Uses the runtime settings (ModelSettings.load(): ROUND2_MODEL_URL, ROUND2_MODEL, ROUND2_MODEL_API_KEY).
Records only status, latency, finish_reason, served model, token usage, rate-limit headers and short
error messages. Request headers, the key and full bodies are never recorded or printed.
Expected cost: well under $0.01.
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from round2.model import ModelSettings  # noqa: E402

OUT = ROOT / "outputs" / "probe-baseten.json"
LIMITS_URL = "https://api.baseten.co/v1/model_apis/{model}"
RATE_HEADERS = ("x-ratelimit-limit-requests", "x-ratelimit-limit-tokens",
                "x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens")
QUESTION = "In one sentence, what is a graph database?"
EXTRACT = "Extract the city and the country from this sentence: The conference took place in Lyon, France."
CITY_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
    "required": ["city", "country"],
    "additionalProperties": False,
}
# About 3,000 tokens of neutral text that stays identical between the two cache requests.
FILLER = "\n".join(f"Line {i:03d}: The quiet river flows past the old stone bridge every morning."
                   for i in range(1, 181))


def _messages(user: str, system: str = "You are a concise assistant.") -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _error_text(response: requests.Response, body) -> str:
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        error = error.get("message") or json.dumps(error)
    return str(error or (body.get("message") if isinstance(body, dict) else None) or response.text)[:200]


def _record(label: str, response: requests.Response | None, latency_ms: int, parse: str | None,
            exc: Exception | None = None) -> dict:
    row = {"label": label, "status": None, "latency_ms": latency_ms, "finish_reason": None, "served_model": None,
           "usage": None, "has_reasoning_content": None, "arguments_parse_ok": None, "ratelimit": {}}
    if response is None:
        row["error"] = f"{type(exc).__name__}: {exc}"[:200]
        return row
    row["status"] = response.status_code
    row["ratelimit"] = {name: response.headers.get(name) for name in RATE_HEADERS}
    try:
        body = response.json()
    except ValueError:
        body = None
    if response.status_code != 200 or not isinstance(body, dict):
        row["error"] = _error_text(response, body)
        return row
    row["served_model"] = body.get("model")
    counts = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    prompt_details = counts.get("prompt_tokens_details") or {}
    completion_details = counts.get("completion_tokens_details") or {}
    row["usage"] = {"prompt": counts.get("prompt_tokens"), "completion": counts.get("completion_tokens"),
                    "cached": prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None,
                    "reasoning": (completion_details.get("reasoning_tokens")
                                  if isinstance(completion_details, dict) else None)}
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    row["finish_reason"] = choice.get("finish_reason")
    row["has_reasoning_content"] = bool(message.get("reasoning_content") or message.get("reasoning"))
    if parse:
        try:
            raw = (message["tool_calls"][0]["function"]["arguments"] if parse == "tool"
                   else message["content"])
            row["arguments_parse_ok"] = isinstance(json.loads(raw), dict)
        except (KeyError, IndexError, TypeError, ValueError):
            row["arguments_parse_ok"] = False
    return row


def _post(session: requests.Session, settings: ModelSettings, label: str, payload: dict,
          parse: str | None = None, affinity: str | None = None) -> dict:
    headers = {"Authorization": f"Bearer {settings.key}"}
    if affinity:
        headers["x-session-affinity"] = affinity
    body = {"model": settings.model, "temperature": 0, **payload}
    start = time.monotonic()
    try:
        response = session.post(settings.url, json=body, headers=headers, timeout=max(60, settings.timeout),
                                allow_redirects=False)
    except requests.RequestException as exc:
        return _record(label, None, round(1000 * (time.monotonic() - start)), parse, exc)
    return _record(label, response, round(1000 * (time.monotonic() - start)), parse)


def _rate_limits(session: requests.Session, settings: ModelSettings) -> dict:
    url = LIMITS_URL.format(model=quote(settings.model, safe="/"))
    result = {"status": None, "auth_scheme": None, "limits": []}
    for scheme in ("Bearer", "Api-Key"):
        try:
            response = session.get(url, headers={"Authorization": f"{scheme} {settings.key}"}, timeout=30,
                                   allow_redirects=False)
        except requests.RequestException as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"[:200]
            return result
        result["status"], result["auth_scheme"] = response.status_code, scheme
        if response.status_code not in (401, 403):
            break
    try:
        body = response.json()
    except ValueError:
        body = None
    if response.status_code != 200 or not isinstance(body, dict):
        result["error"] = _error_text(response, body)
        return result
    for team in body.get("team_details") or []:
        for limit in (team.get("rate_limits") or []) if isinstance(team, dict) else []:
            if isinstance(limit, dict):
                result["limits"].append({k: limit.get(k) for k in ("type", "unit", "threshold")})
    return result


def main() -> int:
    settings = ModelSettings.load()
    session = requests.Session()
    off = {"reasoning_effort": "none"}
    affinity = str(uuid.uuid4())
    tool = {"type": "function", "function": {"name": "record_city", "strict": True, "parameters": CITY_SCHEMA}}
    cache_messages = _messages("Reply with the word ready.", system="Reference text follows.\n" + FILLER)
    results = [
        _post(session, settings, "1_reasoning_none", {**off, "max_tokens": 200, "messages": _messages(QUESTION)}),
        _post(session, settings, "2_reasoning_default", {"max_tokens": 800, "messages": _messages(QUESTION)}),
        _post(session, settings, "3_strict_function",
              {**off, "max_tokens": 200, "messages": _messages(EXTRACT), "tools": [tool],
               "tool_choice": {"type": "function", "function": {"name": "record_city"}}}, parse="tool"),
        _post(session, settings, "4_response_format_json_schema",
              {**off, "max_tokens": 200, "messages": _messages(EXTRACT),
               "response_format": {"type": "json_schema", "json_schema": {
                   "name": "record_city", "schema": CITY_SCHEMA, "strict": True}}}, parse="content"),
        _post(session, settings, "5a_cache_prefix_first", {**off, "max_tokens": 20, "messages": cache_messages},
              affinity=affinity),
        _post(session, settings, "5b_cache_prefix_second", {**off, "max_tokens": 20, "messages": cache_messages},
              affinity=affinity),
        _post(session, settings, "6_seed_2028", {**off, "max_tokens": 200, "seed": 2028,
                                                 "messages": _messages(QUESTION)}),
    ]
    limits = _rate_limits(session, settings)

    def tokens(row, name):
        return (row["usage"] or {}).get(name) or 0

    prompt = sum(tokens(r, "prompt") for r in results)
    cached = sum(min(tokens(r, "cached"), tokens(r, "prompt")) for r in results)
    completion = sum(tokens(r, "completion") for r in results)
    cost = ((prompt - cached) * settings.input_price_per_m + cached * settings.cache_hit_price_per_m
            + completion * settings.output_price_per_m) / 1_000_000
    by_label = {r["label"]: r for r in results}
    report = {
        "url": settings.url, "model": settings.model, "results": results, "rate_limits": limits,
        "prompt_tokens_function_vs_response_format": [tokens(by_label["3_strict_function"], "prompt"),
                                                      tokens(by_label["4_response_format_json_schema"], "prompt")],
        "tokens": {"prompt": prompt, "cached": cached, "completion": completion},
        "estimated_cost_usd": round(cost, 6),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for r in results:
        u = r["usage"] or {}
        print(f"{r['label']:32} {r['status']} {r['latency_ms']:>6} ms finish={r['finish_reason']} "
              f"model={r['served_model']} prompt={u.get('prompt')} completion={u.get('completion')} "
              f"cached={u.get('cached')} reasoning={u.get('reasoning')} "
              f"reasoning_content={r['has_reasoning_content']} parse_ok={r['arguments_parse_ok']}"
              + (f" error={r['error']!r}" if r.get("error") else ""))
    print(f"rate limits: status={limits['status']} {limits['limits']}"
          + (f" error={limits['error']!r}" if limits.get("error") else ""))
    print(f"estimated cost: ${cost:.6f} at {settings.input_price_per_m}/{settings.cache_hit_price_per_m}/"
          f"{settings.output_price_per_m} per M; report: {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
