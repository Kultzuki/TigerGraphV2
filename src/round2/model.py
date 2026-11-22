"""Schema-constrained inference and per-run limits. Only one provider is used per run."""

import json
import os
from dataclasses import dataclass, field
from time import sleep
from urllib.parse import urlsplit

import requests
from dotenv import dotenv_values

from .config import ROOT, ConfigurationError
from .trace import TraceRecorder

GOEDEL_MODEL_URL = "https://api.goedelmachines.com/v1/chat/completions"
GOEDEL_MODEL = "deepseek/deepseek-v4.1-flash"


class AgentError(RuntimeError):
    pass


class InvalidDecision(ValueError):
    pass


class DecisionError(AgentError):
    """The provider ran successfully but exhausted retries for an invalid decision."""


class RetryableProviderError(ValueError):
    def __init__(self, code, retry_after):
        super().__init__(f"Model endpoint returned retryable HTTP {code}.")
        self.delay = int(retry_after) if retry_after and retry_after.isdecimal() else (5 if code == 429 else 1)


@dataclass(frozen=True)
class ModelSettings:
    model: str
    url: str
    key: str = field(repr=False)
    max_model_calls: int
    max_tool_calls: int
    max_graph_calls: int
    retries: int
    timeout: int
    followups: bool = True
    thinking: bool = False
    passage_rank: str = "bm25"
    seed: int | None = None

    @classmethod
    def load(cls):
        env = {**dotenv_values(ROOT / ".env", interpolate=False), **os.environ}

        def integer(key, default, minimum):
            try:
                value = int(env.get(key) or default)
                if not minimum <= value <= 1000:
                    raise ValueError
                return value
            except ValueError:
                raise ConfigurationError(f"{key} must be an integer from {minimum} to 1000.") from None

        def boolean(key, default):
            value = (env.get(key) or default).strip().lower()
            if value not in ("true", "false"):
                raise ConfigurationError(f"{key} must be true or false.")
            return value == "true"

        url = (env.get("ROUND2_MODEL_URL") or GOEDEL_MODEL_URL).strip()
        parts = urlsplit(url)
        provider_default = GOEDEL_MODEL if parts.hostname == "api.goedelmachines.com" else ""
        model = (env.get("ROUND2_MODEL") or provider_default).strip()
        key = env.get("ROUND2_MODEL_API_KEY") or ""
        if (not model or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment
                or (parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in
                                                      {"localhost", "127.0.0.1", "::1"}))):
            raise ConfigurationError("Set ROUND2_MODEL and a valid HTTPS chat completions URL (HTTP on localhost).")
        rank = (env.get("ROUND2_PASSAGE_RANK") or "bm25").strip().lower()
        if rank not in ("bm25", "diverse"):
            raise ConfigurationError("ROUND2_PASSAGE_RANK must be bm25 or diverse.")
        seed = (integer("ROUND2_SEED", 42, 0) if parts.hostname == "api.goedelmachines.com"
                or env.get("ROUND2_SEED") else None)
        return cls(model, url, key, integer("ROUND2_MAX_MODEL_CALLS", 36, 1),
                   integer("ROUND2_MAX_TOOL_CALLS", 20, 1), integer("ROUND2_MAX_GRAPH_CALLS", 80, 1),
                   integer("ROUND2_RETRIES", 3, 0), integer("ROUND2_MODEL_TIMEOUT", 35, 1),
                   boolean("ROUND2_FOLLOWUPS", "true"), boolean("ROUND2_THINKING", "false"), rank,
                   seed)


def obj(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def text(*options):
    return {"type": "string", **({"enum": list(options)} if options else {})}


def array(items):
    return {"type": "array", "items": items}


def validate(schema, value):
    kind = schema["type"]
    if kind == "object" and isinstance(value, dict) and value.keys() == schema["properties"].keys():
        for key, subschema in schema["properties"].items():
            validate(subschema, value[key])
    elif kind == "array" and isinstance(value, list):
        for item in value:
            validate(schema["items"], item)
    elif kind == "string" and isinstance(value, str) and ("enum" not in schema or value in schema["enum"]):
        return
    else:
        raise InvalidDecision("The response did not match the requested schema.")


class Model:
    def __init__(self, settings: ModelSettings, trace: TraceRecorder):
        self.settings = settings
        self.trace = trace
        self.calls = 0

    def _generate(self, name, instructions, prompt, schema, usage):
        cfg = self.settings
        thinking = ({"thinking": {"type": "enabled" if cfg.thinking else "disabled"}}
                    if urlsplit(cfg.url).hostname == "api.deepseek.com"
                    else {"chat_template_kwargs": {"thinking": cfg.thinking}})
        payload = {
            "model": cfg.model, "temperature": 0, "max_tokens": 4096 if cfg.thinking else 2048, **thinking,
            "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": prompt}],
            "tools": [{"type": "function", "function": {"name": name, "strict": True, "parameters": schema}}],
            "tool_choice": {"type": "function", "function": {"name": name}},
        }
        if cfg.seed is not None:
            payload["seed"] = cfg.seed
        response = requests.post(cfg.url, timeout=cfg.timeout, allow_redirects=False,
                                 headers={"Authorization": f"Bearer {cfg.key}"} if cfg.key else {},
                                 json=payload)
        try:
            body = response.json()
        except ValueError:
            body = {}
        counts = body.get("usage") if isinstance(body, dict) else None
        if isinstance(counts, dict):
            usage.report(counts.get("prompt_tokens"), counts.get("completion_tokens"))
            details = counts.get("completion_tokens_details")
            reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
            if type(reasoning) is int and 0 <= reasoning <= counts["completion_tokens"]:
                usage.reasoning_tokens = reasoning
        if response.status_code in (408, 429) or response.status_code >= 500:
            raise RetryableProviderError(response.status_code, response.headers.get("Retry-After"))
        if response.status_code != 200:
            raise AgentError(f"Model endpoint returned HTTP {response.status_code}. Check model access and schema support.")
        if not isinstance(body, dict) or not body.get("choices"):
            raise InvalidDecision("Model generation was refused or incomplete.")
        choice = body["choices"][0]
        message = choice["message"]
        if not cfg.thinking and (usage.reasoning_tokens or message.get("reasoning") or message.get("reasoning_content")):
            raise AgentError("The model provider returned reasoning with ROUND2_THINKING disabled.")
        calls = message.get("tool_calls") or []
        if (choice.get("finish_reason") not in ("stop", "tool_calls") or len(calls) != 1
                or calls[0]["function"]["name"] != name):
            raise InvalidDecision("Return exactly one call to the specified function.")
        try:
            return json.loads(calls[0]["function"]["arguments"])
        except json.JSONDecodeError as exc:
            raise InvalidDecision("Return valid JSON for the specified function.") from exc

    def ask(self, name, instructions, data, schema, check=None):
        prompt = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        for attempt in range(self.settings.retries + 1):
            if self.calls >= self.settings.max_model_calls:
                raise AgentError("Question reached ROUND2_MAX_MODEL_CALLS.")
            self.calls += 1
            try:
                with self.trace.llm_call(name) as usage:
                    value = self._generate(name, instructions, prompt, schema, usage)
                    validate(schema, value)
                    return check(value) if check else value
            except (ValueError, KeyError, IndexError, TypeError, requests.RequestException) as exc:
                if attempt == self.settings.retries:
                    reason = str(exc) if isinstance(exc, (InvalidDecision, RetryableProviderError)) else type(exc).__name__
                    error = DecisionError if isinstance(exc, InvalidDecision) else AgentError
                    raise error(f"{name} failed after {attempt + 1} attempt(s): {reason}") from None
                if isinstance(exc, InvalidDecision):
                    prompt += "\nCorrection: " + str(exc)
                elif isinstance(exc, RetryableProviderError):
                    with self.trace.stage("model_backoff"):
                        sleep(min(60, max(exc.delay, 2 ** min(attempt, 5))))
        raise AssertionError
