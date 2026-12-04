"""Offline checks of the Baseten provider path: thinking switch, affinity, errors, usage and provenance."""

import json
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from round2.model import (
    AgentError,
    BuildModelClient,
    Model,
    ModelSettings,
    _provider_extra_params,
    obj,
    text,
    validate,
)
from round2.config import ConfigurationError
from round2.tool_schemas import ALL_TOOLS, SUBMIT_ANSWER_TOOL
from round2.trace import TraceRecorder

BASETEN_URL = "https://inference.baseten.co/v1/chat/completions"
BASETEN_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


def reply(body=None, status=200, headers=None):
    response = MagicMock(status_code=status, headers=headers or {})
    response.json.return_value = body if body is not None else {}
    return response


def ask_body(name="check", arguments='{"key":"yes"}', **extra):
    return {"usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                {"function": {"name": name, "arguments": arguments}}]}}], **extra}


def chat_body(**extra):
    return {"usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}], **extra}


class BasetenProviderTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.trace = TraceRecorder("unit", Path(temp.name) / "log.jsonl")
        self.cfg = ModelSettings(BASETEN_MODEL, BASETEN_URL, "k", 10, 10, 10, 3, 30)

    def test_auto_thinking_switch_sends_reasoning_effort_to_baseten(self):
        self.assertEqual(_provider_extra_params(self.cfg), {"reasoning_effort": "none"})
        # Thinking off always sends "none", whatever effort is configured.
        self.assertEqual(_provider_extra_params(replace(self.cfg, reasoning_effort="low")),
                         {"reasoning_effort": "none"})
        self.assertEqual(_provider_extra_params(replace(self.cfg, thinking=True)), {"reasoning_effort": "high"})
        self.assertEqual(_provider_extra_params(replace(self.cfg, thinking=True, reasoning_effort="low")),
                         {"reasoning_effort": "low"})
        explicit = replace(self.cfg, thinking_param="reasoning_effort")
        self.assertEqual(_provider_extra_params(explicit), {"reasoning_effort": "none"})
        with patch("requests.Session.post", return_value=reply(ask_body())) as post:
            Model(self.cfg, self.trace).ask("check", "choose", {}, obj(key=text("yes")))
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertNotIn("chat_template_kwargs", payload)
        self.assertEqual(payload["max_tokens"], 2048)

    def test_gemini_payload_is_unchanged(self):
        gemini = ModelSettings("gemini-4-hydrogen", GEMINI_URL, "k", 10, 10, 10, 0, 30, seed=42)
        self.assertEqual(_provider_extra_params(gemini), {"reasoning_effort": "low"})
        self.assertEqual(_provider_extra_params(replace(gemini, thinking=True)), {})
        self.assertEqual(_provider_extra_params(replace(gemini, model="gemini-2.5-flash")), {"reasoning_effort": "none"})
        with patch("requests.Session.post", return_value=reply(chat_body())) as post:
            Model(gemini, self.trace, session_id="abc").chat_turn("t1", [{"role": "user", "content": "q"}], ALL_TOOLS)
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertNotIn("seed", payload)
        self.assertEqual(post.call_args.kwargs["headers"], {"Authorization": "Bearer k"})

    def test_session_affinity_header_only_for_baseten_with_run(self):
        with patch("requests.Session.post", side_effect=[reply(chat_body()), reply(ask_body()),
                                                         reply(chat_body())]) as post:
            model = Model(self.cfg, self.trace, session_id="run-1")
            model.chat_turn("t1", [{"role": "user", "content": "q"}], ALL_TOOLS)
            model.ask("check", "choose", {}, obj(key=text("yes")))
            Model(self.cfg, self.trace, session_id="run-2").chat_turn("t2", [{"role": "user", "content": "q"}], [])
        headers = [call.kwargs["headers"] for call in post.call_args_list]
        self.assertEqual([h["x-session-affinity"] for h in headers], ["run-1", "run-1", "run-2"])
        self.assertTrue(all(h["Authorization"] == "Bearer k" for h in headers))
        with patch("requests.Session.post", return_value=reply(chat_body())) as post:
            Model(replace(self.cfg, session_affinity="off"), self.trace, session_id="run-1").chat_turn(
                "t3", [{"role": "user", "content": "q"}], [])
            Model(self.cfg, self.trace).chat_turn("t4", [{"role": "user", "content": "q"}], [])
            Model(replace(self.cfg, url="https://example.invalid/v1"), self.trace, session_id="run-1").chat_turn(
                "t5", [{"role": "user", "content": "q"}], [])
        for call in post.call_args_list:
            self.assertNotIn("x-session-affinity", call.kwargs["headers"])

    def test_session_affinity_setting_is_validated(self):
        base = {"ROUND2_MODEL_URL": BASETEN_URL, "ROUND2_MODEL": BASETEN_MODEL}
        with patch.dict("os.environ", base, clear=True), patch("round2.model.dotenv_values", return_value={}):
            loaded = ModelSettings.load()
            self.assertEqual((loaded.session_affinity, loaded.rpm, loaded.tpm), ("run", 0, 0))
        with patch.dict("os.environ", {**base, "ROUND2_SESSION_AFFINITY": "OFF", "ROUND2_RPM": "110",
                                       "ROUND2_TPM": "2000000"}, clear=True), \
                patch("round2.model.dotenv_values", return_value={}):
            loaded = ModelSettings.load()
            self.assertEqual((loaded.session_affinity, loaded.rpm, loaded.tpm), ("off", 110, 2_000_000))
        for key, value in (("ROUND2_SESSION_AFFINITY", "sometimes"), ("ROUND2_RPM", "-1"),
                           ("ROUND2_TPM", "100000001")):
            with patch.dict("os.environ", {**base, key: value}, clear=True), \
                    patch("round2.model.dotenv_values", return_value={}):
                with self.assertRaises(ConfigurationError):
                    ModelSettings.load()

    def test_billing_error_is_not_retried(self):
        with (patch("requests.Session.post", return_value=reply({"error": "credits"}, status=402)) as post,
              patch("round2.model.sleep") as backoff):
            with self.assertRaisesRegex(AgentError, "402: billing or credits exhausted"):
                Model(self.cfg, self.trace).ask("check", "choose", {}, obj(key=text("yes")))
            self.assertEqual(post.call_count, 1)
            with self.assertRaisesRegex(AgentError, "402"):
                Model(self.cfg, self.trace).chat_turn("t1", [{"role": "user", "content": "q"}], ALL_TOOLS)
            self.assertEqual(post.call_count, 2)
            with self.assertRaisesRegex(AgentError, "402"):
                BuildModelClient(self.cfg).ask("check", "choose", {}, obj(key=text("yes")))
            self.assertEqual(post.call_count, 3)
        backoff.assert_not_called()

    def test_rate_limit_and_overload_back_off_with_retry_after(self):
        responses = [reply(status=429, headers={"Retry-After": "7"}), reply(status=529), reply(chat_body())]
        with (patch("requests.Session.post", side_effect=responses) as post,
              patch("round2.model.sleep") as backoff):
            Model(self.cfg, self.trace).chat_turn("t1", [{"role": "user", "content": "q"}], ALL_TOOLS)
        self.assertEqual(post.call_count, 3)
        self.assertEqual([call.args[0] for call in backoff.call_args_list], [7, 2])
        self.assertEqual([s["tool"] for s in self.trace.steps],
                         ["t1", "model_backoff", "t1", "model_backoff", "t1"])

    def test_cached_tokens_read_from_prompt_tokens_details(self):
        body = chat_body()
        body["usage"] = {"prompt_tokens": 3000, "completion_tokens": 20,
                         "prompt_tokens_details": {"cached_tokens": 2816}}
        with patch("requests.Session.post", return_value=reply(body)):
            Model(self.cfg, self.trace).chat_turn("t1", [{"role": "user", "content": "q"}], ALL_TOOLS)
        self.assertEqual(self.trace.steps[-1]["cache_hit_tokens"], 2816)

    def test_provenance_and_rate_limit_headers_land_on_the_step(self):
        headers = {"x-ratelimit-limit-requests": "120", "x-ratelimit-remaining-requests": "119",
                   "x-ratelimit-limit-tokens": "2097154", "x-ratelimit-remaining-tokens": "2090000"}
        failed = reply({"model": BASETEN_MODEL}, status=429, headers={**headers, "Retry-After": "1"})
        ok = reply(chat_body(model="deepseek-ai/DeepSeek-V4.1-Flash-1017", system_fingerprint="fp-1"),
                   headers=headers)
        with patch("requests.Session.post", side_effect=[failed, ok]), patch("round2.model.sleep"):
            Model(self.cfg, self.trace).chat_turn("t1", [{"role": "user", "content": "q"}], ALL_TOOLS)
        first, _, second = self.trace.steps
        expected = {"limit_requests": 120, "remaining_requests": 119,
                    "limit_tokens": 2097154, "remaining_tokens": 2090000}
        self.assertEqual((first["served_model"], first["ratelimit"], first["error"]),
                         (BASETEN_MODEL, expected, "RetryableProviderError"))
        self.assertNotIn("system_fingerprint", first)
        self.assertEqual((second["served_model"], second["system_fingerprint"], second["ratelimit"]),
                         ("deepseek-ai/DeepSeek-V4.1-Flash-1017", "fp-1", expected))
        # A response without those fields adds nothing to the step.
        with patch("requests.Session.post", return_value=reply(ask_body())):
            Model(self.cfg, self.trace).ask("check", "choose", {}, obj(key=text("yes")))
        for key in ("served_model", "system_fingerprint", "ratelimit"):
            self.assertNotIn(key, self.trace.steps[-1])

    def test_requests_carry_only_function_tools(self):
        for tool in [*ALL_TOOLS, SUBMIT_ANSWER_TOOL]:
            self.assertEqual(tool["type"], "function")
        submit = ask_body("submit_answer", "{}")
        with patch("requests.Session.post", side_effect=[reply(chat_body()), reply(submit)]) as post:
            model = Model(self.cfg, self.trace)
            model.chat_turn("t1", [{"role": "user", "content": "q"}], ALL_TOOLS)
            model.chat_turn("t2", [{"role": "user", "content": "q"}], [SUBMIT_ANSWER_TOOL],
                            tool_choice={"type": "function", "function": {"name": "submit_answer"}})
        with patch("requests.Session.post", return_value=reply(ask_body())) as ask_post:
            Model(self.cfg, self.trace).ask("check", "choose", {}, obj(key=text("yes")))
        for call in [*post.call_args_list, *ask_post.call_args_list]:
            tools = call.kwargs["json"]["tools"]
            self.assertTrue(tools)
            self.assertEqual({tool["type"] for tool in tools}, {"function"})

    def test_ask_max_tokens_override_and_default(self):
        with patch("requests.Session.post", return_value=reply(ask_body())) as post:
            model = Model(self.cfg, self.trace)
            model.ask("check", "choose", {}, obj(key=text("yes")), max_tokens=700)
            model.ask("check", "choose", {}, obj(key=text("yes")))
            Model(replace(self.cfg, thinking=True), self.trace).ask("check", "choose", {}, obj(key=text("yes")))
        self.assertEqual([c.kwargs["json"]["max_tokens"] for c in post.call_args_list], [700, 2048, 8192])

    def test_validate_accepts_free_form_object(self):
        schema = obj(tool=text(), args={"type": "object"})
        validate(schema, {"tool": "films", "args": {"title": "x", "nested": {"a": [1, 2]}}})
        validate(schema, {"tool": "films", "args": {}})
        with self.assertRaises(ValueError):
            validate(schema, {"tool": "films", "args": "not an object"})
        with self.assertRaises(ValueError):
            validate(schema, {"tool": "films"})

    def test_build_client_usage_accumulates(self):
        bodies = [
            {"usage": {"prompt_tokens": 100, "completion_tokens": 10,
                       "prompt_tokens_details": {"cached_tokens": 64}}, "choices": []},
            ask_body(usage={"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 70,
                            "prompt_cache_hit_tokens": 20}),
        ]
        client = BuildModelClient(self.cfg)
        with patch("requests.Session.post", side_effect=[reply(b) for b in bodies]) as post, \
                patch("round2.model.sleep"):
            self.assertEqual(client.ask("check", "choose", {}, obj(key=text("yes"))), {"key": "yes"})
        self.assertEqual(post.call_count, 2)
        self.assertEqual(client.usage, {"calls": 2, "prompt_tokens": 150, "completion_tokens": 30,
                                        "cached_tokens": 84})
        self.assertEqual(client.model_name, self.cfg.model)
        self.assertEqual(BuildModelClient(replace(self.cfg, build_model="deepseek-flash")).model_name,
                         "deepseek-flash")

    def test_build_client_usage_is_thread_safe(self):
        client = BuildModelClient(self.cfg)

        def add():
            for _ in range(500):
                client._add_usage({"prompt_tokens": 2, "completion_tokens": 1})

        threads = [threading.Thread(target=add) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual((client.usage["calls"], client.usage["prompt_tokens"]), (2000, 4000))

    def test_trace_step_is_json_serializable_with_provenance(self):
        ok = reply(chat_body(model=BASETEN_MODEL), headers={"x-ratelimit-remaining-tokens": "5"})
        with patch("requests.Session.post", return_value=ok):
            Model(self.cfg, self.trace).chat_turn("t1", [{"role": "user", "content": "q"}], [])
        step = self.trace.steps[-1]
        self.assertEqual(step["ratelimit"], {"remaining_tokens": 5})
        json.dumps(step, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
