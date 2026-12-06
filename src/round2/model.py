"""Schema-constrained inference and per-run limits. Only one provider is used per run."""

import json
import math
import os
import threading
from copy import deepcopy
from dataclasses import dataclass, field
from time import sleep
from typing import Any
from urllib.parse import urlsplit

import requests
from dotenv import dotenv_values

from .config import ROOT, ConfigurationError
from .ratelimit import RateLimiter, parse_ratelimit_headers
from .trace import TraceRecorder

DEEPSEEK_MODEL_URL = "https://api.deepseek.com/v1/chat/completions"
DEEPSEEK_MODEL = "deepseek-flash"
# ROUND2_THINKING_PARAM values: "thinking" sends {"thinking": {"type": "enabled"|"disabled"}} (DeepSeek
# API form), "chat_template_kwargs" sends {"chat_template_kwargs": {"thinking": bool}} (vLLM/SGLang),
# "reasoning_effort" sends an effort level (Gemini's own mapping on Gemini hosts; elsewhere "none" turns
# thinking off, as Baseten documents), "none" sends nothing.
THINKING_PARAMS = ("auto", "thinking", "chat_template_kwargs", "reasoning_effort", "none")
BASETEN_HOST = "inference.baseten.co"
SESSION_AFFINITY_MODES = ("run", "off")
BILLING_ERROR = "Model endpoint returned HTTP 402: billing or credits exhausted."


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
    build_model: str = ""
    max_agent_turns: int = 7
    temperature: float = 0.0
    input_price_per_m: float = 0.30
    cache_hit_price_per_m: float = 0.006
    output_price_per_m: float = 1.20
    reasoning_effort: str = ""
    # Request field that carries the thinking switch; "auto" picks it from the host and model.
    thinking_param: str = "auto"
    # "run": related requests share one x-session-affinity value (Baseten prompt caching); "off": none.
    session_affinity: str = "run"
    # Client-side requests and tokens per minute; 0 disables that budget.
    rpm: int = 0
    tpm: int = 0
    # ROUND2_COMPOSER (load() defaults to true): after a first ReAct turn that retrieved evidence, one
    # forced submit_answer call composes the answer from the observations instead of a second ReAct
    # turn, falling back to the loop. Directly constructed settings keep the plain ReAct loop.
    composer: bool = False
    # ROUND2_FOLLOWUP_ROUNDS (load() defaults to 2): compact retrieval rounds after a first composition
    # that did not settle, each followed by a composition (followup.py). Directly constructed settings
    # keep 0, the plain ReAct loop after the composer.
    followup_rounds: int = 0
    # ROUND2_AGENT (load() defaults to v5): v5 = plan, expand, compose (src/round2/v5); v4 = the ReAct
    # agent with a composer (react_agent.py). Directly constructed settings keep v4.
    agent: str = "v4"

    @classmethod
    def load(cls):
        env = {**dotenv_values(ROOT / ".env", interpolate=False), **os.environ}

        def integer(key, default, minimum, maximum=1000):
            try:
                value = int(env.get(key) or default)
                if not minimum <= value <= maximum:
                    raise ValueError
                return value
            except ValueError:
                raise ConfigurationError(f"{key} must be an integer from {minimum} to {maximum}.") from None

        def floating(key, default, minimum, maximum):
            raw = env.get(key)
            text_val = default if raw is None or not str(raw).strip() else str(raw).strip()
            try:
                value = float(text_val)
                if not minimum <= value <= maximum:
                    raise ValueError
                return value
            except ValueError:
                raise ConfigurationError(f"{key} must be a number from {minimum} to {maximum}.") from None

        def boolean(key, default):
            value = (env.get(key) or default).strip().lower()
            if value not in ("true", "false"):
                raise ConfigurationError(f"{key} must be true or false.")
            return value == "true"

        url = (env.get("ROUND2_MODEL_URL") or DEEPSEEK_MODEL_URL).strip()
        parts = urlsplit(url)
        provider_default = DEEPSEEK_MODEL if parts.hostname == "api.deepseek.com" else ""
        model = (env.get("ROUND2_MODEL") or provider_default).strip()
        key = env.get("ROUND2_MODEL_API_KEY") or ""
        if (not model or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment
                or (parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in
                                                      {"localhost", "127.0.0.1", "::1"}))):
            raise ConfigurationError("Set ROUND2_MODEL and a valid HTTPS chat completions URL (HTTP on localhost).")
        rank = (env.get("ROUND2_PASSAGE_RANK") or "bm25").strip().lower()
        if rank not in ("bm25", "diverse"):
            raise ConfigurationError("ROUND2_PASSAGE_RANK must be bm25 or diverse.")
        raw_seed = env.get("ROUND2_SEED")
        if raw_seed is None or not str(raw_seed).strip():
            seed = 2028
        elif str(raw_seed).strip().lower() == "none":
            seed = None
        else:
            seed = integer("ROUND2_SEED", 2028, 0, maximum=2_147_483_647)
        build_model = (env.get("ROUND2_BUILD_MODEL") or model).strip()
        reasoning_effort = (env.get("ROUND2_REASONING_EFFORT") or "").strip().lower()
        if reasoning_effort and reasoning_effort not in {"none", "minimal", "low", "medium", "high", "xhigh"}:
            raise ConfigurationError(
                "ROUND2_REASONING_EFFORT must be one of: none, minimal, low, medium, high, xhigh."
            )
        thinking_param = (env.get("ROUND2_THINKING_PARAM") or "auto").strip().lower()
        if thinking_param not in THINKING_PARAMS:
            raise ConfigurationError(f"ROUND2_THINKING_PARAM must be one of: {', '.join(THINKING_PARAMS)}.")
        agent = (env.get("ROUND2_AGENT") or "v5").strip().lower()
        if agent not in ("v4", "v5"):
            raise ConfigurationError("ROUND2_AGENT must be v5 or v4.")
        session_affinity = (env.get("ROUND2_SESSION_AFFINITY") or "run").strip().lower()
        if session_affinity not in SESSION_AFFINITY_MODES:
            raise ConfigurationError("ROUND2_SESSION_AFFINITY must be run or off.")
        return cls(model, url, key, integer("ROUND2_MAX_MODEL_CALLS", 20, 1),
                   integer("ROUND2_MAX_TOOL_CALLS", 20, 1), integer("ROUND2_MAX_GRAPH_CALLS", 40, 1),
                   integer("ROUND2_RETRIES", 3, 0), integer("ROUND2_MODEL_TIMEOUT", 60, 1),
                   boolean("ROUND2_FOLLOWUPS", "true"), boolean("ROUND2_THINKING", "false"), rank,
                   seed, build_model, integer("ROUND2_MAX_AGENT_TURNS", 7, 1, 50),
                   floating("ROUND2_TEMPERATURE", "0", 0.0, 2.0),
                   floating("ROUND2_INPUT_PRICE_PER_M", "0.30", 0.0, 1000.0),
                   floating("ROUND2_CACHE_HIT_PRICE_PER_M", "0.006", 0.0, 1000.0),
                   floating("ROUND2_OUTPUT_PRICE_PER_M", "1.20", 0.0, 1000.0),
                   reasoning_effort, thinking_param, session_affinity,
                   integer("ROUND2_RPM", 0, 0, maximum=100_000),
                   integer("ROUND2_TPM", 0, 0, maximum=100_000_000),
                   boolean("ROUND2_COMPOSER", "true"),
                   integer("ROUND2_FOLLOWUP_ROUNDS", 1, 0, maximum=5),
                   agent)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments_raw: str


@dataclass(frozen=True)
class ChatTurnResult:
    content: str
    tool_calls: tuple[ToolCall, ...]
    finish_reason: str
    raw_message: dict[str, Any]


def obj(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def text(*options):
    return {"type": "string", **({"enum": list(options)} if options else {})}


def array(items):
    return {"type": "array", "items": items}


def validate(schema, value):
    kind = schema["type"]
    if isinstance(kind, list):
        for option in kind:
            try:
                validate({**schema, "type": option}, value)
                return
            except InvalidDecision:
                continue
        raise InvalidDecision("The response did not match the requested union schema.")
    if kind == "object" and isinstance(value, dict):
        if "properties" not in schema:
            return  # a free-form object accepts any keys and values
        expected_keys = schema["properties"].keys()
        if value.keys() != expected_keys:
            extra = sorted(value.keys() - expected_keys)
            missing = sorted(expected_keys - value.keys())
            parts = []
            if extra:
                parts.append(f"unexpected keys {extra}")
            if missing:
                parts.append(f"missing keys {missing}")
            raise InvalidDecision("Object schema mismatch: " + ", ".join(parts) + ".")
        for key, subschema in schema["properties"].items():
            validate(subschema, value[key])
    elif kind == "array" and isinstance(value, list):
        for item in value:
            validate(schema["items"], item)
    elif kind == "string" and isinstance(value, str) and ("enum" not in schema or value in schema["enum"]):
        return
    elif kind == "null" and value is None:
        return
    elif kind == "boolean" and type(value) is bool:
        return
    elif kind == "integer" and type(value) is int:
        return
    else:
        raise InvalidDecision("The response did not match the requested schema.")


_HTTP_LOCAL = threading.local()


def _http_session() -> requests.Session:
    session = getattr(_HTTP_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        _HTTP_LOCAL.session = session
    return session


def _is_gemini_host(url: str) -> bool:
    return (urlsplit(url).hostname or "") == "generativelanguage.googleapis.com"


def _gemini_reasoning_effort(cfg: ModelSettings, model_name: str) -> str | None:
    if cfg.reasoning_effort:
        return cfg.reasoning_effort
    if cfg.thinking:
        return None
    m = model_name.strip().lower().removeprefix("models/")
    if m.startswith("gemini-2.5-") or m == "gemini-2.5":
        return "none"
    if m.startswith("gemini-3-") or m.startswith("gemini-3."):
        return "minimal"
    if m.startswith("gemini-4-") or m.startswith("gemini-4."):
        return "low"
    return "low"


def _thinking_param(cfg: ModelSettings, model: str) -> str:
    """The request field that switches thinking: the configured one, else the host's or model's own."""
    if cfg.thinking_param != "auto":
        return cfg.thinking_param
    host = urlsplit(cfg.url).hostname or ""
    if host == "api.deepseek.com":
        return "thinking"
    if host in ("generativelanguage.googleapis.com", BASETEN_HOST):
        return "reasoning_effort"
    if "deepseek" in model.lower():
        return "chat_template_kwargs"
    return "none"


def _reasoning_effort(cfg: ModelSettings, model: str) -> str | None:
    """Gemini keeps its own mapping; other hosts (Baseten) reason by default, so "none" turns it off."""
    if _is_gemini_host(cfg.url):
        return _gemini_reasoning_effort(cfg, model)
    if not cfg.thinking:
        return "none"
    return cfg.reasoning_effort or "high"


def _provider_extra_params(cfg: ModelSettings, model_name: str | None = None) -> dict[str, Any]:
    model = (model_name or cfg.model).strip()
    style = _thinking_param(cfg, model)
    if style == "thinking":
        # DeepSeek API form; OpenAI-compatible routers serving DeepSeek models can accept it too.
        return {"thinking": {"type": "enabled" if cfg.thinking else "disabled"}}
    if style == "reasoning_effort":
        effort = _reasoning_effort(cfg, model)
        return {"reasoning_effort": effort} if effort else {}
    if style == "chat_template_kwargs":
        return {"chat_template_kwargs": {"thinking": cfg.thinking}}
    return {}


def _request_headers(cfg: ModelSettings, session_id: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {cfg.key}"} if cfg.key else {}
    if session_id and cfg.session_affinity == "run" and (urlsplit(cfg.url).hostname or "") == BASETEN_HOST:
        headers["x-session-affinity"] = session_id
    return headers


def _record_provenance(body: Any, response: Any, usage) -> None:
    """Record which model answered, its fingerprint, and the rate-limit headers on the usage."""
    if isinstance(body, dict):
        if isinstance(body.get("model"), str):
            usage.served_model = body["model"]
        if isinstance(body.get("system_fingerprint"), str):
            usage.system_fingerprint = body["system_fingerprint"]
    usage.ratelimit = parse_ratelimit_headers(getattr(response, "headers", None))


def _provider_supports_seed(url: str) -> bool:
    return not _is_gemini_host(url)


def _sanitize_gemini_schema(node: Any) -> Any:
    if isinstance(node, dict):
        cleaned: dict[str, Any] = {}
        for k, v in node.items():
            if k == "additionalProperties" and v is False:
                continue
            cleaned[k] = _sanitize_gemini_schema(v)
        return cleaned
    if isinstance(node, list):
        return [_sanitize_gemini_schema(item) for item in node]
    return node


def _prepare_tools_for_provider(url: str, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not _is_gemini_host(url):
        return tools
    prepared = deepcopy(tools)
    for tool in prepared:
        fn = tool.get("function")
        if isinstance(fn, dict):
            fn.pop("strict", None)
            if "parameters" in fn:
                fn["parameters"] = _sanitize_gemini_schema(fn["parameters"])
    return prepared


def _record_usage(counts: dict[str, Any], usage: Any, *, thinking: bool = True) -> None:
    """Record prompt, completion, reasoning, and cache-hit tokens from a provider usage dict."""
    prompt, completion = counts.get("prompt_tokens"), counts.get("completion_tokens")
    details = counts.get("completion_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    total_tokens = counts.get("total_tokens")
    unreported = 0
    if type(prompt) is int and type(completion) is int and type(total_tokens) is int:
        # Some providers (Gemini's OpenAI endpoint) leave thinking out of completion_tokens and count it
        # only in total_tokens. Thinking is billed as output, so it is added to the output tokens.
        unreported = max(0, total_tokens - prompt - completion)
    usage.report(prompt, completion + unreported if type(completion) is int else completion)
    if unreported and thinking:
        usage.reasoning_tokens = unreported
    elif not unreported:
        max_reasoning = counts["completion_tokens"]
        if type(total_tokens) is int and total_tokens >= counts["prompt_tokens"]:
            max_reasoning = max(max_reasoning, total_tokens - counts["prompt_tokens"])
        if type(reasoning) is int and 0 <= reasoning <= max_reasoning:
            usage.reasoning_tokens = reasoning
    cached = counts.get("prompt_cache_hit_tokens")
    if type(cached) is not int:
        prompt_details = counts.get("prompt_tokens_details")
        cached = prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None
    if type(cached) is int and 0 <= cached <= counts["prompt_tokens"]:
        usage.cache_hit_tokens = cached


def _estimated_tokens(payload: dict[str, Any]) -> int:
    """A conservative token estimate for the rate limiter: payload characters / 3.5 plus max_tokens."""
    size = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    max_tokens = payload.get("max_tokens")
    return math.ceil(size / 3.5) + (max_tokens if type(max_tokens) is int else 0)


class Model:
    def __init__(self, settings: ModelSettings, trace: TraceRecorder, session: requests.Session | None = None,
                 *, session_id: str | None = None, limiter: RateLimiter | None = None):
        self.settings = settings
        self.trace = trace
        self.calls = 0
        self._session = session or _http_session()
        self.session_id = session_id
        self.limiter = limiter

    def _throttle(self, payload: dict[str, Any]) -> None:
        """Wait for the rate limiter before a request; a wait is a trace stage so step times add up."""
        limiter = self.limiter
        if limiter is None or not limiter.enabled:
            return
        tokens = _estimated_tokens(payload)
        delay = limiter.delay(1, tokens)
        if delay > 0:
            with self.trace.stage("rate_limit_wait", wait_ms=int(math.ceil(delay * 1000))):
                limiter.acquire(1, tokens)
        else:
            limiter.acquire(1, tokens)

    def _post(self, payload: dict[str, Any], usage) -> dict[str, Any]:
        """Send one request; record usage and provenance on any response, then check the HTTP status."""
        cfg = self.settings
        response = self._session.post(cfg.url, timeout=cfg.timeout, allow_redirects=False,
                                      headers=_request_headers(cfg, self.session_id), json=payload)
        try:
            body = response.json()
        except ValueError:
            body = {}
        counts = body.get("usage") if isinstance(body, dict) else None
        if isinstance(counts, dict):
            _record_usage(counts, usage, thinking=cfg.thinking)
        _record_provenance(body, response, usage)
        if self.limiter is not None:
            self.limiter.observe(response.headers)
        if response.status_code == 402:
            raise AgentError(BILLING_ERROR)
        if response.status_code in (408, 429) or response.status_code >= 500:
            raise RetryableProviderError(response.status_code, response.headers.get("Retry-After"))
        if response.status_code != 200:
            raise AgentError(f"Model endpoint returned HTTP {response.status_code}. Check model access and schema support.")
        return body

    def _ask_payload(self, name, instructions, prompt, schema, max_tokens=None) -> dict[str, Any]:
        cfg = self.settings
        tools = _prepare_tools_for_provider(
            cfg.url,
            [{"type": "function", "function": {"name": name, "strict": True, "parameters": schema}}],
        )
        payload = {
            "model": cfg.model, "temperature": 0,
            "max_tokens": max_tokens if max_tokens is not None else (8192 if cfg.thinking else 2048),
            **_provider_extra_params(cfg),
            "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": prompt}],
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": name}},
        }
        if cfg.seed is not None and _provider_supports_seed(cfg.url):
            payload["seed"] = cfg.seed
        return payload

    def _generate(self, name, payload, usage):
        cfg = self.settings
        body = self._post(payload, usage)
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

    def ask(self, name, instructions, data, schema, check=None, *, max_tokens: int | None = None):
        prompt = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        for attempt in range(self.settings.retries + 1):
            if self.calls >= self.settings.max_model_calls:
                raise AgentError("Question reached ROUND2_MAX_MODEL_CALLS.")
            self.calls += 1
            try:
                payload = self._ask_payload(name, instructions, prompt, schema, max_tokens)
                self._throttle(payload)
                with self.trace.llm_call(name) as usage:
                    value = self._generate(name, payload, usage)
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
                elif isinstance(exc, requests.RequestException):
                    # A dropped connection or timeout: wait before retrying instead of failing the run.
                    with self.trace.stage("model_backoff", error=type(exc).__name__):
                        sleep(min(60, 5 * 2 ** min(attempt, 3)))
        raise AssertionError

    def _chat_payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str | dict[str, Any],
        max_tokens: int | None,
    ) -> dict[str, Any]:
        cfg = self.settings
        payload: dict[str, Any] = {
            "model": cfg.model,
            "temperature": cfg.temperature,
            "max_tokens": max_tokens or (8192 if cfg.thinking else 2048),
            **_provider_extra_params(cfg),
            "messages": messages,
        }
        if tools:
            payload["tools"] = _prepare_tools_for_provider(cfg.url, tools)
            payload["tool_choice"] = tool_choice
        if cfg.seed is not None and _provider_supports_seed(cfg.url):
            payload["seed"] = cfg.seed
        return payload

    def _chat_turn_request(
        self,
        payload: dict[str, Any],
        tool_choice: str | dict[str, Any],
        usage,
    ) -> ChatTurnResult:
        cfg = self.settings
        body = self._post(payload, usage)
        if not isinstance(body, dict) or not body.get("choices"):
            raise InvalidDecision("Model generation was refused or incomplete.")
        choice = body["choices"][0]
        finish_reason = choice.get("finish_reason")
        if finish_reason not in ("stop", "tool_calls"):
            raise InvalidDecision(f"Unexpected finish_reason: {finish_reason!r}.")
        message = choice.get("message")
        if not isinstance(message, dict):
            raise InvalidDecision("Model response is missing a message object.")
        if not cfg.thinking and (usage.reasoning_tokens or message.get("reasoning") or message.get("reasoning_content")):
            raise AgentError("The model provider returned reasoning with ROUND2_THINKING disabled.")
        content = message.get("content")
        if content is None:
            content = ""
        elif not isinstance(content, str):
            raise InvalidDecision("Model message content must be a string or null.")
        raw_calls = message.get("tool_calls") or []
        if not isinstance(raw_calls, list):
            raise InvalidDecision("Model tool_calls must be a list.")
        parsed_calls: list[ToolCall] = []
        canonical_raw_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(raw_calls):
            if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
                raise InvalidDecision("Malformed tool call entry from model.")
            fn = tc["function"]
            fn_name = fn.get("name")
            fn_args = fn.get("arguments")
            if not isinstance(fn_name, str) or not fn_name.strip() or not isinstance(fn_args, str):
                raise InvalidDecision("Tool call must provide string function name and JSON arguments.")
            tc_id = tc.get("id")
            if not isinstance(tc_id, str) or not tc_id.strip():
                tc_id = f"call_{self.calls}_{idx}"
            parsed_calls.append(ToolCall(id=tc_id, name=fn_name, arguments_raw=fn_args))
            call_entry: dict[str, Any] = {
                "id": tc_id,
                "type": "function",
                "function": {"name": fn_name, "arguments": fn_args},
            }
            if "extra_content" in tc:
                call_entry["extra_content"] = tc["extra_content"]
            canonical_raw_calls.append(call_entry)
        raw_message: dict[str, Any] = {"role": "assistant", "content": content}
        if "extra_content" in message:
            raw_message["extra_content"] = message["extra_content"]
        if canonical_raw_calls:
            raw_message["tool_calls"] = canonical_raw_calls
        if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            required_name = tool_choice["function"]["name"]
            if not parsed_calls or any(tc.name != required_name for tc in parsed_calls):
                raise InvalidDecision(f"Call only the required function '{required_name}'.")
        elif tool_choice == "required" and not parsed_calls:
            raise InvalidDecision("Return at least one tool call.")
        return ChatTurnResult(
            content=content,
            tool_calls=tuple(parsed_calls),
            finish_reason=finish_reason,
            raw_message=raw_message,
        )

    def chat_turn(
        self,
        step_name: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        tool_choice: str | dict[str, Any] = "auto",
        max_tokens: int | None = None,
    ) -> ChatTurnResult:
        """Execute one multi-turn native tool-calling model step with retries and token accounting."""
        request_messages = list(messages)
        for attempt in range(self.settings.retries + 1):
            if self.calls >= self.settings.max_model_calls:
                raise AgentError("Question reached ROUND2_MAX_MODEL_CALLS.")
            self.calls += 1
            try:
                payload = self._chat_payload(request_messages, tools, tool_choice, max_tokens)
                self._throttle(payload)
                with self.trace.llm_call(step_name) as usage:
                    return self._chat_turn_request(payload, tool_choice, usage)
            except (ValueError, KeyError, IndexError, TypeError, requests.RequestException) as exc:
                if attempt == self.settings.retries:
                    reason = str(exc) if isinstance(exc, (InvalidDecision, RetryableProviderError)) else type(exc).__name__
                    error = DecisionError if isinstance(exc, InvalidDecision) else AgentError
                    raise error(f"{step_name} failed after {attempt + 1} attempt(s): {reason}") from None
                if isinstance(exc, InvalidDecision):
                    request_messages = [*request_messages, {"role": "user", "content": f"Correction: {exc}"}]
                elif isinstance(exc, RetryableProviderError):
                    with self.trace.stage("model_backoff"):
                        sleep(min(60, max(exc.delay, 2 ** min(attempt, 5))))
                elif isinstance(exc, requests.RequestException):
                    # A dropped connection or timeout: wait before retrying instead of failing the run.
                    with self.trace.stage("model_backoff", error=type(exc).__name__):
                        sleep(min(60, 5 * 2 ** min(attempt, 3)))
        raise AssertionError


class BuildModelClient:
    """Offline build-time structured LLM client with exponential backoff and corrective retries."""

    def __init__(self, settings: ModelSettings, session: requests.Session | None = None) -> None:
        self.settings = settings
        self.model_name = settings.build_model or settings.model
        self._session = session or _http_session()
        # Provider-reported usage summed over every HTTP response, shared by threads using this client.
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
        self._usage_lock = threading.Lock()

    def _add_usage(self, counts: Any) -> None:
        with self._usage_lock:
            self.usage["calls"] += 1
            if not isinstance(counts, dict):
                return
            prompt, completion = counts.get("prompt_tokens"), counts.get("completion_tokens")
            total = counts.get("total_tokens")
            prompt = prompt if type(prompt) is int and prompt >= 0 else 0
            completion = completion if type(completion) is int and completion >= 0 else 0
            # As in _record_usage: tokens only in total_tokens (Gemini thinking) are billed as output.
            unreported = max(0, total - prompt - completion) if type(total) is int else 0
            cached = counts.get("prompt_cache_hit_tokens")
            if type(cached) is not int:
                details = counts.get("prompt_tokens_details")
                cached = details.get("cached_tokens") if isinstance(details, dict) else None
            self.usage["prompt_tokens"] += prompt
            self.usage["completion_tokens"] += completion + unreported
            if type(cached) is int and 0 <= cached <= prompt:
                self.usage["cached_tokens"] += cached

    def _generate(self, name: str, instructions: str, prompt: str, schema: dict,
                  max_tokens: int = 4096) -> dict:
        cfg = self.settings
        tools = _prepare_tools_for_provider(
            cfg.url,
            [{"type": "function", "function": {"name": name, "strict": True, "parameters": schema}}],
        )
        payload = {
            "model": self.model_name,
            "temperature": 0,
            "max_tokens": max_tokens,
            **_provider_extra_params(cfg, self.model_name),
            "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": prompt}],
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": name}},
        }
        if cfg.seed is not None and _provider_supports_seed(cfg.url):
            payload["seed"] = cfg.seed
        response = self._session.post(
            cfg.url,
            timeout=max(60, cfg.timeout),
            allow_redirects=False,
            headers=_request_headers(cfg),
            json=payload,
        )
        try:
            body = response.json()
        except ValueError:
            body = {}
        self._add_usage(body.get("usage") if isinstance(body, dict) else None)
        if response.status_code == 402:
            raise AgentError(BILLING_ERROR)
        if response.status_code in (408, 429) or response.status_code >= 500:
            raise RetryableProviderError(response.status_code, response.headers.get("Retry-After"))
        if response.status_code != 200:
            raise AgentError(f"Build model endpoint returned HTTP {response.status_code}.")
        if not isinstance(body, dict) or not body.get("choices"):
            raise InvalidDecision("Build model generation was refused or incomplete.")
        choice = body["choices"][0]
        calls = choice["message"].get("tool_calls") or []
        if choice.get("finish_reason") not in ("stop", "tool_calls") or len(calls) != 1 or calls[0]["function"]["name"] != name:
            raise InvalidDecision("Return exactly one call to the specified function.")
        try:
            return json.loads(calls[0]["function"]["arguments"])
        except json.JSONDecodeError as exc:
            raise InvalidDecision("Return valid JSON for the specified function.") from exc

    def ask(self, name: str, instructions: str, data: dict, schema: dict, check=None, *,
            max_tokens: int | None = None):
        prompt = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        # Only pass max_tokens when given, so replacements of _generate with the old signature still work.
        extra = {} if max_tokens is None else {"max_tokens": max_tokens}
        for attempt in range(self.settings.retries + 1):
            try:
                value = self._generate(name, instructions, prompt, schema, **extra)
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
                    sleep(min(60, max(exc.delay, 2 ** min(attempt, 5))))
                elif isinstance(exc, requests.RequestException):
                    sleep(min(60, 5 * 2 ** min(attempt, 3)))
        raise AssertionError
