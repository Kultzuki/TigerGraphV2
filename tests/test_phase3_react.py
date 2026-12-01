"""Offline unit tests for Phase 3 V3 native tool-calling ReAct agent, tool schemas, and runner."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from round2.config import ROOT, ConfigurationError
from round2.graph import GraphError
from round2.model import (
    AgentError,
    BuildModelClient,
    ChatTurnResult,
    Model,
    ModelSettings,
    ToolCall,
    _prepare_tools_for_provider,
    obj,
    text,
)
from round2.react_agent import ReActAgent
from round2.runner import run_questions
from round2.tool_results import Coverage, Gap, ToolResult
from round2.tool_schemas import (
    ALL_TOOLS,
    SUBMIT_ANSWER_TOOL,
    TIGERGRAPH_TOOL_NAMES,
    _TOOL_ALLOWED_KEYS,
    canonical_tool_call,
    extract_doc_ids,
    format_tool_observation,
    query_excerpt,
    share_passage_budget,
)
from round2.tools import CorpusCatalog, load_corpus_catalog
from round2.trace import GraphCallLimit, TraceRecorder

if str(ROOT / "evaluation") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation"))
from public_eval import validate_run


def _tool_call(tc_id: str, name: str, args: dict) -> ToolCall:
    return ToolCall(id=tc_id, name=name, arguments_raw=json.dumps(args))


def _turn(*calls: ToolCall, content: str = "") -> ChatTurnResult:
    raw = {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments_raw}}
            for c in calls
        ],
    }
    return ChatTurnResult(content=content, tool_calls=calls, finish_reason="tool_calls", raw_message=raw)


class ModelSettingsAndChatTurnTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.trace = TraceRecorder("unit-p3", self.dir / "requests.jsonl")
        self.cfg = ModelSettings("deepseek-flash", "https://api.deepseek.com/v1/chat/completions", "k", 6, 5, 10, 1, 30)

    def test_positional_backward_compat_and_defaults(self):
        cfg = ModelSettings("m", "https://example.invalid/v1", "k", 5, 4, 1, 1, 10)
        self.assertEqual(cfg.max_agent_turns, 7)
        self.assertEqual(cfg.temperature, 0.0)

    def test_load_agent_turns_and_temperature(self):
        env = {
            "ROUND2_MODEL_URL": "https://api.deepseek.com/v1/chat/completions",
            "ROUND2_MODEL": "deepseek-flash",
            "ROUND2_MODEL_API_KEY": "k",
            "ROUND2_MAX_AGENT_TURNS": "9",
            "ROUND2_TEMPERATURE": "0.25",
        }
        with patch.dict(os.environ, env, clear=False), patch("round2.model.dotenv_values", return_value={}):
            cfg = ModelSettings.load()
        self.assertEqual(cfg.max_agent_turns, 9)
        self.assertEqual(cfg.temperature, 0.25)

        bad_env = {**env, "ROUND2_MAX_AGENT_TURNS": "999"}
        with patch.dict(os.environ, bad_env, clear=False), patch("round2.model.dotenv_values", return_value={}):
            with self.assertRaises(ConfigurationError):
                ModelSettings.load()

        bad_temp = {**env, "ROUND2_TEMPERATURE": "-0.1"}
        with patch.dict(os.environ, bad_temp, clear=False), patch("round2.model.dotenv_values", return_value={}):
            with self.assertRaises(ConfigurationError):
                ModelSettings.load()

    def test_load_pricing_and_cache_hit_accounting(self):
        env = {
            "ROUND2_MODEL_URL": "https://api.deepseek.com/v1/chat/completions",
            "ROUND2_MODEL": "deepseek-flash",
            "ROUND2_MODEL_API_KEY": "k",
            "ROUND2_INPUT_PRICE_PER_M": "0.30",
            "ROUND2_CACHE_HIT_PRICE_PER_M": "0.006",
            "ROUND2_OUTPUT_PRICE_PER_M": "1.20",
        }
        with patch.dict(os.environ, env, clear=False), patch("round2.model.dotenv_values", return_value={}):
            cfg = ModelSettings.load()
        self.assertEqual((cfg.input_price_per_m, cfg.cache_hit_price_per_m, cfg.output_price_per_m), (0.30, 0.006, 1.20))

        bad_price = {**env, "ROUND2_CACHE_HIT_PRICE_PER_M": "-0.1"}
        with patch.dict(os.environ, bad_price, clear=False), patch("round2.model.dotenv_values", return_value={}):
            with self.assertRaises(ConfigurationError):
                ModelSettings.load()

        ds_resp = MagicMock(status_code=200)
        ds_resp.json.return_value = {
            "usage": {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 800, "completion_tokens": 50},
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        }
        oai_resp = MagicMock(status_code=200)
        oai_resp.json.return_value = {
            "usage": {"prompt_tokens": 500, "prompt_tokens_details": {"cached_tokens": 300}, "completion_tokens": 25},
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        }
        model = Model(cfg, self.trace)
        with patch("requests.Session.post", side_effect=[ds_resp, oai_resp]):
            model.chat_turn("t1", [{"role": "user", "content": "q"}], ALL_TOOLS)
            model.chat_turn("t2", [{"role": "user", "content": "q"}], ALL_TOOLS)
        self.assertEqual(self.trace.steps[0]["cache_hit_tokens"], 800)
        self.assertEqual(self.trace.steps[1]["cache_hit_tokens"], 300)

    def test_seed_defaults_and_disable_via_none(self):
        for url, model in (
            ("https://api.deepseek.com/v1/chat/completions", "deepseek-flash"),
            ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "gemini-4-hydrogen"),
            ("https://example.invalid/v1/chat/completions", "custom-model"),
        ):
            clean_env = {k: v for k, v in os.environ.items() if k != "ROUND2_SEED"}
            clean_env.update({"ROUND2_MODEL_URL": url, "ROUND2_MODEL": model, "ROUND2_MODEL_API_KEY": "k"})
            with patch.dict(os.environ, clean_env, clear=True), patch("round2.model.dotenv_values", return_value={}):
                self.assertEqual(ModelSettings.load().seed, 2028)

        base_env = {
            "ROUND2_MODEL_URL": "https://api.deepseek.com/v1/chat/completions",
            "ROUND2_MODEL": "deepseek-flash",
            "ROUND2_MODEL_API_KEY": "k",
        }
        for raw_none in ("none", "NONE", " None "):
            with patch.dict(os.environ, {**base_env, "ROUND2_SEED": raw_none}, clear=True), patch("round2.model.dotenv_values", return_value={}):
                self.assertIsNone(ModelSettings.load().seed)

        with patch.dict(os.environ, {**base_env, "ROUND2_SEED": "12345"}, clear=True), patch("round2.model.dotenv_values", return_value={}):
            self.assertEqual(ModelSettings.load().seed, 12345)

        for bad_seed in ("-1", "abc"):
            with patch.dict(os.environ, {**base_env, "ROUND2_SEED": bad_seed}, clear=True), patch("round2.model.dotenv_values", return_value={}):
                with self.assertRaises(ConfigurationError):
                    ModelSettings.load()

    def test_chat_turn_parallel_calls_and_usage(self):
        resp = MagicMock(status_code=200)
        resp.json.return_value = {
            "usage": {"prompt_tokens": 120, "completion_tokens": 35},
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "events", "arguments": '{"year":2024}'}},
                        {"id": "c2", "type": "function", "function": {"name": "films", "arguments": '{"title":"Swades"}'}},
                    ],
                },
            }],
        }
        model = Model(self.cfg, self.trace)
        with patch("requests.Session.post", return_value=resp) as post:
            res = model.chat_turn("agent_turn_1", [{"role": "user", "content": "hi"}], ALL_TOOLS, tool_choice="required")
        self.assertEqual(len(res.tool_calls), 2)
        self.assertEqual(res.tool_calls[0].name, "events")
        self.assertEqual(res.tool_calls[1].name, "films")
        self.assertEqual(self.trace.steps[-1]["input_tokens"], 120)
        self.assertEqual(self.trace.steps[-1]["output_tokens"], 35)
        self.assertEqual(post.call_args.kwargs["json"]["thinking"], {"type": "disabled"})

    def test_chat_turn_429_backoff_and_thinking_guard(self):
        rate = MagicMock(status_code=429, headers={"Retry-After": "3"})
        rate.json.return_value = {}
        ok = MagicMock(status_code=200)
        ok.json.return_value = {
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "events", "arguments": "{}"}}],
                },
            }],
        }
        model = Model(self.cfg, self.trace)
        with patch("requests.Session.post", side_effect=[rate, ok]), patch("round2.model.sleep") as slp:
            model.chat_turn("agent_turn_1", [{"role": "user", "content": "q"}], ALL_TOOLS)
        slp.assert_called_once_with(3)
        self.assertEqual([s["tool"] for s in self.trace.steps], ["agent_turn_1", "model_backoff", "agent_turn_1"])

        bad_think = MagicMock(status_code=200)
        bad_think.json.return_value = {
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "choices": [{
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hi", "reasoning_content": "secret"},
            }],
        }
        with patch("requests.Session.post", return_value=bad_think):
            with self.assertRaises(AgentError):
                Model(self.cfg, self.trace).chat_turn("agent_turn_2", [{"role": "user", "content": "q"}], ALL_TOOLS)

    def test_chat_turn_enforces_max_model_calls(self):
        tiny = ModelSettings("m", "https://example.invalid/v1", "k", 1, 5, 10, 0, 10)
        ok = MagicMock(status_code=200)
        ok.json.return_value = {
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        }
        model = Model(tiny, self.trace)
        with patch("requests.Session.post", return_value=ok):
            model.chat_turn("t1", [{"role": "user", "content": "q"}], ALL_TOOLS)
            with self.assertRaises(AgentError):
                model.chat_turn("t2", [{"role": "user", "content": "q"}], ALL_TOOLS)

    def test_chat_turn_rejects_wrong_tool_when_forced_and_retries(self):
        wrong = MagicMock(status_code=200)
        wrong.json.return_value = {
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [{"id": "w1", "type": "function", "function": {"name": "events", "arguments": "{}"}}],
                },
            }],
        }
        right = MagicMock(status_code=200)
        right.json.return_value = {
            "usage": {"prompt_tokens": 12, "completion_tokens": 6},
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [{"id": "s1", "type": "function", "function": {
                        "name": "submit_answer",
                        "arguments": '{"status":"not_in_corpus","answer":"none","explanation":"none","citations":[]}',
                    }}],
                },
            }],
        }
        model = Model(self.cfg, self.trace)
        with patch("requests.Session.post", side_effect=[wrong, right]):
            res = model.chat_turn(
                "agent_turn_final",
                [{"role": "user", "content": "q"}],
                ALL_TOOLS,
                tool_choice={"type": "function", "function": {"name": "submit_answer"}},
            )
        self.assertEqual(res.tool_calls[0].name, "submit_answer")
        self.assertEqual(self.trace.steps[0]["error"], "InvalidDecision")
        self.assertEqual(sum(s["input_tokens"] for s in self.trace.steps), 22)

    def test_gemini_payload_omits_chat_template_kwargs_and_seed_and_sanitizes_schemas(self):
        gemini_cfg = ModelSettings(
            "gemini-4-hydrogen",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "k",
            10, 10, 10, 0, 30,
            thinking=False,
            seed=42,
        )
        ok = MagicMock(status_code=200)
        ok.json.return_value = {
            "usage": {
                "prompt_tokens": 400,
                "prompt_tokens_details": {"cached_tokens": 250},
                "completion_tokens": 20,
                "total_tokens": 430,
            },
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "g1",
                        "type": "function",
                        "function": {"name": "films", "arguments": '{"title":"Swades"}'},
                        "extra_content": {"google": {"thought_signature": "sig123"}},
                    }],
                },
            }],
        }
        model = Model(gemini_cfg, self.trace)
        with patch("requests.Session.post", return_value=ok) as post:
            res = model.chat_turn("agent_turn_1", [{"role": "user", "content": "q"}], ALL_TOOLS, tool_choice="required")
        payload = post.call_args.kwargs["json"]
        self.assertNotIn("chat_template_kwargs", payload)
        self.assertNotIn("seed", payload)
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertEqual(self.trace.steps[-1]["cache_hit_tokens"], 250)
        self.assertEqual(
            res.raw_message["tool_calls"][0]["extra_content"],
            {"google": {"thought_signature": "sig123"}},
        )

        # Tool schemas for Gemini strip strict and additionalProperties: False, but keep column_filters map & untyped answer
        by_name = {t["function"]["name"]: t["function"] for t in payload["tools"]}
        self.assertNotIn("strict", by_name["films"])
        self.assertNotIn("additionalProperties", by_name["films"]["parameters"])
        self.assertEqual(
            by_name["inspect_tables"]["parameters"]["properties"]["column_filters"]["additionalProperties"],
            {"type": "string"},
        )
        self.assertNotIn("type", by_name["submit_answer"]["parameters"]["properties"]["answer"])

        # DeepSeek schemas remain untouched
        self.assertEqual(_prepare_tools_for_provider(self.cfg.url, ALL_TOOLS), ALL_TOOLS)

        # thinking=True omits reasoning_effort on Gemini; _generate and BuildModelClient also omit seed/chat_template_kwargs
        gemini_think_cfg = ModelSettings(
            "gemini-4-hydrogen",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "k",
            10, 10, 10, 0, 30,
            thinking=True,
            seed=42,
        )
        gen_ok = MagicMock(status_code=200)
        gen_ok.json.return_value = {
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {"tool_calls": [{"function": {"name": "probe", "arguments": '{"k":"v"}'}}]},
            }],
        }
        with patch("requests.Session.post", return_value=gen_ok) as post_gen:
            Model(gemini_think_cfg, self.trace).ask("probe", "inst", {"a": 1}, obj(k=text("v")))
            BuildModelClient(gemini_think_cfg).ask("probe", "inst", {"a": 1}, obj(k=text("v")))
        for call in post_gen.call_args_list:
            p = call.kwargs["json"]
            self.assertNotIn("chat_template_kwargs", p)
            self.assertNotIn("seed", p)
            self.assertNotIn("reasoning_effort", p)
            self.assertNotIn("strict", p["tools"][0]["function"])
            self.assertNotIn("additionalProperties", p["tools"][0]["function"]["parameters"])

    def test_persistent_session_reuse_deepseek_params_and_reasoning_effort(self):
        from dataclasses import replace
        from round2.model import _provider_extra_params

        ds_cfg = replace(self.cfg, seed=2028)
        m1 = Model(ds_cfg, self.trace)
        m2 = Model(ds_cfg, self.trace)
        b1 = BuildModelClient(ds_cfg)
        self.assertIs(m1._session, m2._session)
        self.assertIs(m1._session, b1._session)

        ok = MagicMock(status_code=200)
        ok.json.return_value = {
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        }
        with patch("requests.Session.post", return_value=ok) as post:
            m1.chat_turn("t1", [{"role": "user", "content": "q1"}], ALL_TOOLS)
            m2.chat_turn("t2", [{"role": "user", "content": "q2"}], ALL_TOOLS)
        self.assertEqual(post.call_count, 2)
        for call in post.call_args_list:
            payload = call.kwargs["json"]
            self.assertEqual(payload["thinking"], {"type": "disabled"})
            self.assertEqual(payload["seed"], 2028)
            self.assertNotIn("reasoning_effort", payload)

        # ROUND2_REASONING_EFFORT validation and provider_extra_params behavior
        base_env = {
            "ROUND2_MODEL_URL": "https://api.deepseek.com/v1/chat/completions",
            "ROUND2_MODEL": "deepseek-flash",
            "ROUND2_MODEL_API_KEY": "k",
        }
        with patch.dict(os.environ, {**base_env, "ROUND2_REASONING_EFFORT": "minimal"}, clear=True), patch("round2.model.dotenv_values", return_value={}):
            loaded = ModelSettings.load()
            self.assertEqual(loaded.reasoning_effort, "minimal")
            self.assertEqual(_provider_extra_params(loaded), {"thinking": {"type": "disabled"}})

        with patch.dict(os.environ, {**base_env, "ROUND2_REASONING_EFFORT": "bogus"}, clear=True), patch("round2.model.dotenv_values", return_value={}):
            with self.assertRaises(ConfigurationError):
                ModelSettings.load()

        gem_url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        self.assertEqual(_provider_extra_params(ModelSettings("gemini-2.5-flash", gem_url, "k", 5, 5, 5, 0, 10)), {"reasoning_effort": "none"})
        self.assertEqual(_provider_extra_params(ModelSettings("gemini-3-flash", gem_url, "k", 5, 5, 5, 0, 10)), {"reasoning_effort": "minimal"})
        self.assertEqual(_provider_extra_params(ModelSettings("gemini-4-hydrogen", gem_url, "k", 5, 5, 5, 0, 10)), {"reasoning_effort": "low"})
        self.assertEqual(_provider_extra_params(ModelSettings("gemini-4-hydrogen", gem_url, "k", 5, 5, 5, 0, 10, reasoning_effort="medium")), {"reasoning_effort": "medium"})


class ToolSchemasAndFormattersTests(unittest.TestCase):
    def test_all_15_tigergraph_tools_and_submit_registered(self):
        from round2.evidence_tools import EvidenceTools

        self.assertEqual(len(TIGERGRAPH_TOOL_NAMES), 15)
        self.assertNotIn("passages_by_id", TIGERGRAPH_TOOL_NAMES)
        self.assertNotIn("claim_events", TIGERGRAPH_TOOL_NAMES)
        self.assertTrue(callable(EvidenceTools.claim_events))
        with self.assertRaises(ValueError):
            canonical_tool_call("claim_events", {"doc_ids": ["D1"]})
        names = [t["function"]["name"] for t in ALL_TOOLS]
        self.assertEqual(len(names), 16)
        self.assertEqual(len(set(names)), 16)
        self.assertIn(SUBMIT_ANSWER_TOOL, ALL_TOOLS)

    def test_canonical_tool_call_validation(self):
        tg_args, extra = canonical_tool_call("medal_results", {"sport": "judo", "years": [2012, 2016], "noc": "jpn", "min_count": 2})
        self.assertEqual(tg_args["scope"].years, (2012, 2016))
        self.assertEqual(extra, {"noc": "JPN", "min_count": 2})

        with self.assertRaises(ValueError):
            canonical_tool_call("events", {"bogus_arg": 1})
        with self.assertRaises(ValueError):
            canonical_tool_call("events", {"relative_edition": "next", "year": 2024})
        with self.assertRaises(ValueError):
            canonical_tool_call("athlete_results", {"year": 2024})

    def test_medal_results_observation_rollups(self):
        rows = [
            {
                "id": "a1", "year": 2012, "event_label": "Men's +100 kg", "series_id": "judo-100",
                "color": "gold", "noc_code": "FRA", "award_kind": "individual", "state": "reported",
                "claims": [{"recipients": [{"person_id": "p1", "name": "Teddy Riner"}]}],
                "references": [{"doc_id": "D1"}],
            },
            {
                "id": "a2", "year": 2016, "event_label": "Men's +100 kg", "series_id": "judo-100",
                "color": "gold", "noc_code": "FRA", "award_kind": "individual", "state": "reported",
                "claims": [{"recipients": [{"person_id": "p1", "name": "Teddy Riner"}]}],
                "references": [{"doc_id": "D2"}],
            },
        ]
        res = ToolResult(rows, Coverage({}, "event", 2, 2, 2, "fixture"))
        obs = format_tool_observation("medal_results", res)
        self.assertEqual(len(obs["summary"]["repeated_gold_winners"]), 1)
        self.assertEqual(obs["summary"]["repeated_gold_winners"][0]["years"], [2012, 2016])
        self.assertEqual(obs["summary"]["athlete_medal_counts"][0]["count"], 2)

    def test_films_and_office_succession_formatters(self):
        film_rows = [{
            "id": "F1", "doc_id": "F1", "name": "Amistad", "runtime": 155, "release_raw": "December 10, 1997",
            "country": "USA", "language": "English",
            "credits": [{"role": "director", "name": "Steven Spielberg", "state": "reported", "references": [{"doc_id": "F1"}]}],
            "money": [
                {"metric": "budget", "amount_min": 36000000, "amount_max": 36000000, "currency": "USD", "currency_mark": "$", "qualifier": "", "state": "reported"},
                {"metric": "gross", "amount_min": 58000000, "amount_max": 58000000, "currency": "USD", "currency_mark": "$", "qualifier": "", "state": "reported"},
            ],
            "references": [{"doc_id": "F1"}],
        }]
        f_obs = format_tool_observation("films", ToolResult(film_rows, Coverage({}, "film", 1, 1, 1, "fixture")))
        self.assertEqual(f_obs["rows"][0]["first_release_year"], 1997)
        self.assertEqual(f_obs["rows"][0]["gross_to_budget_ratio"]["exact_ratio"], "29/18")

        office_rows = [{
            "slot": 1, "doc_id": "O1", "holder": {"id": "H1", "name": "Alice"},
            "office_id": "gov", "office_name": "Governor", "start_raw": "2000-01-01", "end_raw": "2001-01-01",
            "start_date": "2000-01-01", "end_date": "2001-01-01", "start_precision": "day", "end_precision": "day",
            "predecessor_state": "parsed", "predecessors": [], "predecessor_raw": "",
            "successor_state": "parsed", "successors": [], "successor_raw": "",
            "references": [{"doc_id": "O1"}],
        }]
        o_obs = format_tool_observation("office_succession", ToolResult(office_rows, Coverage({}, "office_term", 1, 1, 1, "fixture")))
        self.assertEqual(o_obs["summary"]["service_durations"][0]["days"], 366)

    def test_document_passages_slicing_and_table_detection(self):
        rows = [
            {"passage_id": "p0", "doc_id": "D1", "title": "Doc", "document_kind": "event", "section": "intro", "text": "hello", "references": [{"doc_id": "D1"}]},
            {"passage_id": "p1", "doc_id": "D1", "title": "Doc", "document_kind": "event", "section": "heats", "text": "| A | B |\n| 1 | 2 |", "references": [{"doc_id": "D1"}]},
        ]
        res = ToolResult(rows, Coverage({}, "passage", 2, 2, 2, "fixture"))
        obs = format_tool_observation("document_passages", res, extra_filters={"offset": 1, "limit": 1})
        self.assertTrue(obs["has_tables"])
        self.assertEqual(obs["total_passages"], 2)
        self.assertEqual(obs["returned_range"], [1, 2])
        self.assertIsNone(obs["next_offset"])

    def test_compact_schemas_clean_prompt_and_gap_summarization(self):
        from round2.react_agent import SYSTEM_PROMPT

        self.assertLess(len(json.dumps(ALL_TOOLS, separators=(",", ":"))), 13500)
        self.assertNotIn("R1, R2", SYSTEM_PROMPT)
        self.assertNotIn("repechage", SYSTEM_PROMPT)

        small_gaps = tuple(Gap(f"e{i}", "nations", "missing", [{"doc_id": f"D{i}"}]) for i in range(2))
        small_obs = format_tool_observation("events", ToolResult([], Coverage({}, "event", 0, 0, 0, "fixture", small_gaps)))
        self.assertEqual(len(small_obs["coverage"]["gaps"]), 2)
        self.assertNotIn("gap_count", small_obs["coverage"])

        many_gaps = tuple(Gap(f"e{i}", "nations", "missing", [{"doc_id": f"D{i}"}]) for i in range(50))
        many_obs = format_tool_observation("events", ToolResult([], Coverage({}, "event", 0, 0, 0, "fixture", many_gaps)))
        self.assertEqual(many_obs["coverage"]["gap_count"], 50)
        self.assertEqual(many_obs["coverage"]["gap_counts"], {"nations:missing": 50})
        self.assertEqual(len(many_obs["coverage"]["gaps"]), 5)

    def test_phase1_catalog_pruned_schemas_and_completeness_signals(self):
        conn = MagicMock()
        conn.runInstalledQuery.return_value = [{
            "rows": [
                {"v_id": "2024-summer", "attributes": {"year": 2024, "season": "Summer"}},
                {"v_id": "2022-winter", "attributes": {"year": 2022, "season": "Winter"}},
            ],
            "sports": ["archery", "swimming", ""],
            "disciplines": ["swimming"],
        }]
        catalog = load_corpus_catalog(conn)
        self.assertEqual(catalog, CorpusCatalog((2024,), (2022,), ("archery", "swimming"), ("swimming",)))
        block = catalog.prompt_block()
        self.assertIn("Summer editions: 2024", block)
        self.assertIn("Winter editions: 2022", block)
        self.assertIn("Sports: archery, swimming", block)
        self.assertIn("Never retry structured searches for Games editions absent from this catalog.", block)

        # Pruned _TOOL_ALLOWED_KEYS
        self.assertIn("relative_edition", _TOOL_ALLOWED_KEYS["events"])
        self.assertIn("relative_edition", _TOOL_ALLOWED_KEYS["medal_results"])
        for tname in ("event_counts", "medal_counts", "series_trend", "event_extrema", "athlete_results"):
            self.assertNotIn("relative_edition", _TOOL_ALLOWED_KEYS[tname])
            with self.assertRaises(ValueError):
                canonical_tool_call(tname, {"relative_edition": "next", "year": 2024, "season": "Summer", **({"metric": "nations"} if tname in {"series_trend", "event_extrema"} else {}), **({"person_name": "X"} if tname == "athlete_results" else {})})
        self.assertNotIn("source_doc_id", _TOOL_ALLOWED_KEYS["medal_results"])

        # medal_results completeness & missing_editions
        rep_rows = [
            {
                "id": "a1", "year": 2012, "event_label": "Men's +100 kg", "series_id": "judo-100",
                "color": "gold", "noc_code": "FRA", "award_kind": "individual", "state": "reported",
                "claims": [{"recipients": [{"person_id": "p1", "name": "Teddy Riner"}]}],
                "references": [{"doc_id": "D1"}],
            },
            {
                "id": "a2", "year": 2016, "event_label": "Men's +100 kg", "series_id": "judo-100",
                "color": "gold", "noc_code": "FRA", "award_kind": "individual", "state": "reported",
                "claims": [{"recipients": [{"person_id": "p1", "name": "Teddy Riner"}]}],
                "references": [{"doc_id": "D2"}],
            },
        ]
        mr_complete = format_tool_observation(
            "medal_results",
            ToolResult(rep_rows, Coverage({}, "event", 4, 4, 2, "fixture", (Gap("1998", "year", "missing_edition"),), truncated=False)),
        )
        self.assertTrue(mr_complete["summary"]["repeated_gold_winners_complete"])
        self.assertEqual(mr_complete["summary"]["events_checked"], 4)
        self.assertEqual(mr_complete["summary"]["missing_editions"], [1998])
        self.assertIn("not in the loaded corpus", mr_complete["summary"]["missing_editions_note"])

        mr_trunc = format_tool_observation(
            "medal_results",
            ToolResult(rep_rows, Coverage({}, "event", 10, 4, 2, "fixture", truncated=True)),
        )
        self.assertNotIn("repeated_gold_winners_complete", mr_trunc["summary"])

        # athlete_results individual vs team counts
        ath_rows = [
            {
                "year": 2016, "season": "Summer", "sport": "swimming", "event_label": "100m",
                "event_format": "individual", "color": "gold",
                "recipients": [{"person_id": "p1", "name": "Alice", "noc_code": "USA"}],
                "references": [{"doc_id": "D1"}],
            },
            {
                "year": 2016, "season": "Summer", "sport": "swimming", "event_label": "4x100m",
                "event_format": "team", "color": "silver",
                "recipients": [{"person_id": "p1", "name": "Alice", "noc_code": "USA"}],
                "references": [{"doc_id": "D2"}],
            },
        ]
        ath_obs = format_tool_observation(
            "athlete_results",
            ToolResult(ath_rows, Coverage({}, "medal_award", 2, 2, 2, "fixture"), {"matched_events": 2, "people": [{"id": "p1", "name": "Alice", "counts": {"gold": 1, "silver": 1, "bronze": 0}}]}),
            extra_filters={"color": "gold"},
        )
        p_sum = ath_obs["summary"]["people"][0]
        self.assertEqual(p_sum["total_counts"], {"gold": 1, "silver": 0, "bronze": 0})
        self.assertEqual(p_sum["individual_counts"], {"gold": 1, "silver": 0, "bronze": 0})
        self.assertEqual(p_sum["team_counts"], {"gold": 0, "silver": 0, "bronze": 0})
        self.assertEqual(p_sum["total_rows"], 1)

        # event_extrema reported_events / unreported_infobox_events
        ext_obs = format_tool_observation(
            "event_extrema",
            ToolResult([], Coverage({}, "event", 5, 5, 0, "fixture"), {"extrema": {"established": False}, "reported": 3, "omitted": 2}),
        )
        self.assertEqual(ext_obs["summary"]["reported_events"], 3)
        self.assertEqual(ext_obs["summary"]["unreported_infobox_events"], 2)

    def test_query_excerpt_and_share_passage_budget(self):
        # Short text is untouched
        short_out, short_trunc = query_excerpt("short passage", ["passage"], 100)
        self.assertEqual((short_out, short_trunc), ("short passage", False))

        # Long text centers on distinctive query term past char 2000 (ignoring stop words)
        long_text = ("a " * 1250) + "target_composer Ilaiyaraaja scored this film" + (" b" * 400)
        excerpt, truncated = query_excerpt(long_text, ["who", "was", "Ilaiyaraaja"], 200)
        self.assertTrue(truncated)
        self.assertIn("Ilaiyaraaja", excerpt)
        self.assertTrue(excerpt.startswith("…"))
        self.assertTrue(excerpt.endswith("…"))

        # share_passage_budget retains all 8 passages when row 0 is 10,000 chars and rows 1..7 are 400 chars
        rows = [{"passage_id": "p0", "text": ("x" * 2600) + " needle " + ("y" * 7392)}]
        rows.extend({"passage_id": f"p{i}", "text": "short " + ("z" * 394)} for i in range(1, 8))
        shared = share_passage_budget(rows, ["needle"], total_budget=7_500, min_chars=350)
        self.assertEqual([r["passage_id"] for r, _, _ in shared], [f"p{i}" for i in range(8)])
        # Rows 1..7 are 400 chars <= share, so they remain untruncated
        self.assertTrue(all(not trunc for _, _, trunc in shared[1:]))
        # Row 0 receives the leftover ~4,700 chars and is centered on "needle"
        r0_row, r0_text, r0_trunc = shared[0]
        self.assertEqual(r0_row["passage_id"], "p0")
        self.assertTrue(r0_trunc)
        self.assertIn("needle", r0_text)
        self.assertGreater(len(r0_text), 4000)

    def test_hipporag_and_search_passages_formatting_and_enrichment_surfacing(self):
        _, h_extra = canonical_tool_call("hipporag_search", {"query": "Who composed Swades?"})
        self.assertEqual(h_extra["query_terms"], ["who", "composed", "swades"])
        _, s_extra = canonical_tool_call("search_passages", {"terms": "coastal fog air rifle"})
        self.assertEqual(s_extra["query_terms"], ["coastal", "fog", "air", "rifle"])

        hippo_rows = [
            {
                "passage_id": "p0", "doc_id": "D0", "title": "Long Doc", "document_kind": "film", "section": "body",
                "scores": {"rerank": 0.02, "rrf": 0.03}, "retrieval_sources": ["vector"],
                "text": ("w" * 2200) + " composed Swades " + ("v" * 2000),
                "references": [{"doc_id": "D0"}],
            },
            {
                "passage_id": "p1", "doc_id": "D1", "title": "Short Note", "document_kind": "source_record", "section": "body",
                "scores": {"rerank": 0.01, "rrf": 0.02}, "retrieval_sources": ["vector"],
                "text": "Short passage.",
                "references": [{"doc_id": "D1"}],
            },
        ]
        summary = {
            "vector_seeds": 2,
            "lexical_seeds": 0,
            "ppr_candidates": 2,
            "bridge_entities": [],
            "linked_film_credits": [{"doc_id": "D0", "title": "Swades", "credits_by_role": {"composer": ["A. R. Rahman"]}, "release_raw": "2004"}],
            "linked_claim_events": [{"event_id": "EV1", "label": "Event 1", "year": 2028, "sport": "shooting", "person_ids": [], "source_doc_ids": ["D1"], "doc_ids": ["EV_DOC"]}],
            "low_confidence_hits": True,
        }
        res = ToolResult(hippo_rows, Coverage({"query": "Who composed Swades?"}, "passage", 2, 2, 2, "fixture"), summary)
        obs = format_tool_observation("hipporag_search", res, extra_filters=h_extra)
        self.assertEqual(len(obs["rows"]), 2)
        self.assertIn("composed Swades", obs["rows"][0]["text"])
        self.assertEqual(obs["summary"]["linked_film_credits"][0]["doc_id"], "D0")
        self.assertEqual(obs["summary"]["linked_claim_events"][0]["event_id"], "EV1")
        self.assertTrue(obs["summary"]["low_confidence_hits"])
        self.assertEqual(extract_doc_ids("hipporag_search", res), {"D0", "D1", "EV_DOC"})

        sp_rows = [
            {"passage_id": "p0", "doc_id": "D0", "title": "Doc", "document_kind": "event", "section": "body",
             "text": ("a" * 3500) + " coastal fog " + ("b" * 4500), "references": [{"doc_id": "D0"}]},
        ]
        sp_res = ToolResult(sp_rows, Coverage({"terms": "coastal fog"}, "passage", 1, 1, 1, "fixture"))
        sp_obs = format_tool_observation("search_passages", sp_res, extra_filters=s_extra)
        self.assertTrue(sp_obs["rows"][0]["text_truncated"])
        self.assertIn("coastal fog", sp_obs["rows"][0]["text"])
        self.assertLessEqual(len(sp_obs["rows"][0]["text"]), 7002)


class ReActAgentTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.trace = TraceRecorder("unit-react", self.dir / "requests.jsonl", max_graph_calls=10)
        self.cfg = ModelSettings("deepseek-flash", "https://api.deepseek.com/v1/chat/completions", "k", 15, 10, 10, 0, 30, max_agent_turns=5)

    def _make_agent(self, turns: list[ChatTurnResult], *, structured=None, evidence=None, cfg=None):
        model = Model(cfg or self.cfg, self.trace)
        model.chat_turn = MagicMock(side_effect=turns)
        return ReActAgent(None, self.trace, model, structured=structured or MagicMock(), evidence=evidence or MagicMock()), model

    def test_rejects_ungrounded_submit_and_hallucinated_citation(self):
        film_res = ToolResult(
            [{"id": "Q1759650", "doc_id": "Q1759650", "name": "Swades", "runtime": 195, "release_raw": "2004",
              "country": "India", "language": "Hindi", "credits": [], "money": [], "references": [{"doc_id": "Q1759650"}]}],
            Coverage({}, "film", 1, 1, 1, "fixture"),
        )
        structured = MagicMock()
        structured.films.return_value = film_res
        turns = [
            _turn(_tool_call("s0", "submit_answer", {"status": "answered", "answer": 195, "explanation": "mem", "citations": ["Q1759650"], "requested_items": [{"item": "Runtime", "kind": "fact", "established": True, "doc_ids": ["Q1759650"]}]})),
            _turn(_tool_call("t1", "films", {"title": "Swades"})),
            _turn(_tool_call("s1", "submit_answer", {"status": "answered", "answer": 195, "explanation": "fake", "citations": ["FAKE-DOC"], "requested_items": [{"item": "Runtime", "kind": "fact", "established": True, "doc_ids": ["FAKE-DOC"]}]})),
            _turn(_tool_call("s2", "submit_answer", {"status": "answered", "answer": 195, "explanation": "From Q1759650.", "citations": ["Q1759650"], "requested_items": [{"item": "Runtime", "kind": "fact", "established": True, "doc_ids": ["Q1759650"]}]})),
        ]
        agent, model = self._make_agent(turns, structured=structured)
        ans = agent.answer("What runtime is Swades?")
        self.assertEqual(ans["status"], "answered")
        self.assertEqual(ans["answer"], 195)
        self.assertEqual(ans["citations"], ["Q1759650"])
        self.assertEqual(model.chat_turn.call_count, 4)

    def test_multihop_and_duplicate_tool_cache(self):
        term1 = {
            "slot": 1, "doc_id": "D-BLUNT", "holder": {"id": "P1", "name": "Matt Blunt"},
            "office_id": "gov-mo", "office_name": "Governor of Missouri",
            "start_raw": "2005", "end_raw": "2009", "start_date": None, "end_date": None,
            "start_precision": "year", "end_precision": "year",
            "predecessor_state": "parsed", "predecessors": [{"id": "P2", "name": "Bob Holden", "qualifier": None}], "predecessor_raw": "Bob Holden",
            "successor_state": "parsed", "successors": [], "successor_raw": "", "references": [{"doc_id": "D-BLUNT"}],
        }
        term2 = {
            **term1, "doc_id": "D-HOLDEN", "holder": {"id": "P2", "name": "Bob Holden"},
            "predecessors": [{"id": "P3", "name": "Roger B. Wilson", "qualifier": None}], "predecessor_raw": "Roger B. Wilson",
            "references": [{"doc_id": "D-HOLDEN"}],
        }
        structured = MagicMock()
        structured.office_succession.side_effect = [
            ToolResult([term1], Coverage({}, "office_term", 1, 1, 1, "fixture")),
            ToolResult([term2], Coverage({}, "office_term", 1, 1, 1, "fixture")),
        ]
        turns = [
            _turn(_tool_call("c1", "office_succession", {"holder_name": "Matt Blunt", "office": "Governor of Missouri"})),
            # Duplicate call should hit cache and not invoke structured.office_succession again
            _turn(
                _tool_call("c1_dup", "office_succession", {"holder_name": "Matt Blunt", "office": "Governor of Missouri"}),
                _tool_call("c2", "office_succession", {"holder_name": "Bob Holden", "office": "Governor of Missouri"}),
            ),
            _turn(_tool_call("s1", "submit_answer", {
                "status": "answered", "answer": ["Bob Holden", "Roger B. Wilson"],
                "explanation": "Two hops via office_succession.", "citations": ["D-BLUNT", "D-HOLDEN"],
                "requested_items": [
                    {"item": "Predecessor of Matt Blunt", "kind": "fact", "established": True, "doc_ids": ["D-BLUNT"]},
                    {"item": "Predecessor of Bob Holden", "kind": "fact", "established": True, "doc_ids": ["D-HOLDEN"]},
                ],
            })),
        ]
        agent, _ = self._make_agent(turns, structured=structured)
        ans = agent.answer("Who preceded Matt Blunt and who preceded him?")
        self.assertEqual(structured.office_succession.call_count, 2)
        self.assertEqual(ans["citations"], ["D-BLUNT", "D-HOLDEN"])

    def test_invalid_tool_args_self_corrects_but_graph_error_propagates(self):
        structured = MagicMock()
        structured.events.return_value = ToolResult([], Coverage({}, "event", 0, 0, 0, "empty"))
        evidence = MagicMock()
        evidence.search_passages.return_value = ToolResult([], Coverage({"terms": "missing"}, "passage", 0, 0, 0, "empty"))
        turns = [
            _turn(_tool_call("bad", "events", {"relative_edition": "next", "year": 2024})),
            _turn(_tool_call("good", "search_passages", {"terms": "missing"})),
            _turn(_tool_call("s1", "submit_answer", {
                "status": "not_in_corpus", "answer": "Not found.", "explanation": "No matching events.", "citations": [],
                "requested_items": [{"item": "Event", "kind": "fact", "established": False, "doc_ids": []}],
            })),
        ]
        agent, _ = self._make_agent(turns, structured=structured, evidence=evidence)
        ans = agent.answer("Some question?")
        self.assertEqual(ans["status"], "not_in_corpus")
        self.assertEqual(ans["answer"], "Not found.")

        structured.events.side_effect = GraphError("TG down")
        turns2 = [_turn(_tool_call("g1", "events", {"year": 2024}))]
        agent2, _ = self._make_agent(turns2, structured=structured)
        with self.assertRaises(GraphError):
            agent2.answer("Some question?")

    def test_max_agent_turns_forces_submit_answer(self):
        cfg = ModelSettings("m", "https://example.invalid/v1", "k", 10, 10, 10, 0, 10, max_agent_turns=2)
        structured = MagicMock()
        structured.events.return_value = ToolResult([], Coverage({}, "event", 0, 0, 0, "empty"))
        turns = [
            _turn(_tool_call("t1", "events", {"year": 2024})),
            _turn(_tool_call("s1", "submit_answer", {
                "status": "not_in_corpus", "answer": None, "explanation": "Empty.", "citations": [],
                "requested_items": [{"item": "Event", "kind": "fact", "established": False, "doc_ids": []}],
            })),
        ]
        agent, model = self._make_agent(turns, structured=structured, cfg=cfg)
        ans = agent.answer("Missing event?")
        self.assertEqual(ans["status"], "not_in_corpus")
        self.assertEqual(ans["answer"], "Empty.")
        # Second turn must force submit_answer tool_choice
        self.assertEqual(model.chat_turn.call_args_list[1].kwargs["tool_choice"], {"type": "function", "function": {"name": "submit_answer"}})

    def test_force_submit_retries_malformed_json(self):
        cfg = ModelSettings("m", "https://example.invalid/v1", "k", 10, 10, 10, 2, 10, max_agent_turns=2)
        structured = MagicMock()
        structured.events.return_value = ToolResult([], Coverage({}, "event", 0, 0, 0, "empty"))
        bad_json_call = ToolCall(id="s_bad", name="submit_answer", arguments_raw='{"status":"not_in_corpus" "answer":"bad"}')
        turns = [
            _turn(_tool_call("t1", "events", {"year": 2024})),
            _turn(bad_json_call),
            _turn(_tool_call("s_ok", "submit_answer", {
                "status": "not_in_corpus", "answer": "Empty.", "explanation": "Empty.", "citations": [],
                "requested_items": [{"item": "Event", "kind": "fact", "established": False, "doc_ids": []}],
            })),
        ]
        agent, model = self._make_agent(turns, structured=structured, cfg=cfg)
        ans = agent.answer("Missing event?")
        self.assertEqual(ans["status"], "not_in_corpus")
        self.assertEqual(model.chat_turn.call_count, 3)

    def test_run_questions_end_to_end_passes_public_eval_validate_run(self):
        q_file = self.dir / "questions.jsonl"
        a_file = self.dir / "answers.jsonl"
        q_file.write_text(json.dumps({"qid": "q1", "question": "What runtime is Swades?"}) + "\n", encoding="utf-8")

        corpus = {"Q1759650": "Swades film text"}

        def fake_post(url, timeout, allow_redirects, headers, json):
            msgs = json["messages"]
            resp = MagicMock(status_code=200)
            if len(msgs) == 2:
                resp.json.return_value = {
                    "usage": {"prompt_tokens": 50, "prompt_cache_hit_tokens": 20, "completion_tokens": 15},
                    "choices": [{"finish_reason": "tool_calls", "message": {
                        "role": "assistant", "content": "",
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "films", "arguments": '{"title":"Swades"}'}}],
                    }}],
                }
            else:
                resp.json.return_value = {
                    "usage": {"prompt_tokens": 80, "prompt_cache_hit_tokens": 60, "completion_tokens": 25},
                    "choices": [{"finish_reason": "tool_calls", "message": {
                        "role": "assistant", "content": "",
                        "tool_calls": [{"id": "s1", "type": "function", "function": {
                            "name": "submit_answer",
                            "arguments": '{"status":"answered","answer":195,"explanation":"Swades has runtime 195 minutes.","citations":["Q1759650"],"requested_items":[{"item":"Runtime of Swades","kind":"fact","established":true,"doc_ids":["Q1759650"]}]}',
                        }}],
                    }}],
                }
            return resp

        def fake_installed_query(query, params, timeout=30000):
            if query == "round2_catalog":
                return [{
                    "rows": [{"v_id": "2024-summer", "attributes": {"year": 2024, "season": "Summer"}}],
                    "sports": ["archery"],
                    "disciplines": [],
                }]
            return [{
                "matched": 1,
                "rows": [{"v_id": "Q1759650", "attributes": {"doc_id": "Q1759650", "name": "Swades", "runtime": 195, "runtime_state": "reported", "release_raw": "2004", "country": "India", "language": "Hindi"}}],
                "anchors": [], "anchor_credits": [], "anchor_people": [], "credits": [], "people": [], "unresolved": [], "money": [], "fields": [],
            }]

        conn = MagicMock()
        conn.runInstalledQuery.side_effect = fake_installed_query
        conn_cm = MagicMock()
        conn_cm.__enter__.return_value = conn
        conn_cm.__exit__.return_value = False

        with (
            patch("round2.runner.ModelSettings.load", return_value=self.cfg),
            patch("round2.runner.connect", return_value=conn_cm),
            patch("round2.runner.warmup_local_models") as warmup_mock,
            patch("requests.Session.post", side_effect=fake_post),
        ):
            meta = run_questions(MagicMock(graph="Round2V3"), q_file, a_file)
        warmup_mock.assert_called_once_with()

        inputs, rows, failure, manifest = validate_run(Path(meta["metadata"]), corpus)
        self.assertIsNone(failure)
        log_text = Path(manifest["request_log"]).read_text(encoding="utf-8")
        self.assertNotIn("round2_catalog", log_text)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["answer"], 195)
        self.assertEqual(rows[0]["input_tokens"], 130)
        self.assertEqual(rows[0]["output_tokens"], 40)
        self.assertEqual(manifest["agent"], "v3_react")
        self.assertEqual(manifest["cache_hit_tokens"], 80)
        self.assertEqual(manifest["cache_miss_tokens"], 50)
        self.assertAlmostEqual(manifest["cache_hit_rate_pct"], 61.54, places=2)
        self.assertGreater(manifest["estimated_cost_usd"], 0.0)

    def test_phase4_status_derivation_absence_check_grounding_and_typography(self):
        # 1. Deterministic status derivation & final_chance override
        film_res = ToolResult(
            [{"id": "Q1", "doc_id": "Q1", "name": "Film A", "runtime": 120, "release_raw": "2001",
              "country": "India", "language": "Hindi", "credits": [], "money": [], "references": [{"doc_id": "Q1"}]}],
            Coverage({}, "film", 1, 1, 1, "fixture"),
        )
        structured = MagicMock()
        structured.films.return_value = film_res
        cfg_2 = ModelSettings("m", "https://example.invalid/v1", "k", 10, 10, 10, 0, 10, max_agent_turns=2)
        agent_ov, _ = self._make_agent([
            _turn(_tool_call("f1", "films", {"title": "Film A"})),
            _turn(_tool_call("s1", "submit_answer", {
                "status": "answered",
                "answer": {"runtime": 120, "camera": None},
                "explanation": "Runtime 120; camera missing.",
                "citations": ["Q1"],
                "requested_items": [
                    {"item": "Runtime", "kind": "fact", "established": True, "doc_ids": ["Q1"]},
                    {"item": "Camera", "kind": "fact", "established": False, "doc_ids": []},
                ],
            })),
        ], structured=structured, cfg=cfg_2)
        ans_ov = agent_ov.answer("Runtime and camera?")
        self.assertEqual(ans_ov["status"], "partial")

        # 2. Mandatory absence check: blocks not_in_corpus after films alone, allows after hipporag_search
        evidence = MagicMock()
        evidence.hipporag_search.return_value = ToolResult([], Coverage({"query": "camera"}, "passage", 0, 0, 0, "empty"))
        agent_abs, model_abs = self._make_agent([
            _turn(_tool_call("f1", "films", {"title": "Film A"})),
            _turn(_tool_call("s_bad", "submit_answer", {
                "status": "not_in_corpus", "answer": "Not found.", "explanation": "Not in films.", "citations": [],
                "requested_items": [{"item": "Camera", "kind": "fact", "established": False, "doc_ids": []}],
            })),
            _turn(_tool_call("h1", "hipporag_search", {"query": "Film A camera"})),
            _turn(_tool_call("s_ok", "submit_answer", {
                "status": "not_in_corpus", "answer": "Not found.", "explanation": "Not in corpus.", "citations": [],
                "requested_items": [{"item": "Camera", "kind": "fact", "established": False, "doc_ids": []}],
            })),
        ], structured=structured, evidence=evidence)
        ans_abs = agent_abs.answer("What camera?")
        self.assertEqual(ans_abs["status"], "not_in_corpus")
        self.assertEqual(model_abs.chat_turn.call_count, 4)

        # 3. Authoritative unavailability verdict also satisfies absence check
        evidence_cl = MagicMock()
        evidence_cl.get_claim_ledger.return_value = ToolResult(
            [], Coverage({}, "claim", 0, 0, 0, "fixture"),
            {"verdicts": [{"topic_key": "x", "state": "unconfirmed_or_unavailable", "supporting_doc_ids": ["D_UA"]}], "events": [], "people": [], "documents": []},
        )
        agent_cl, _ = self._make_agent([
            _turn(_tool_call("c1", "get_claim_ledger", {"doc_ids": ["D_UA"]})),
            _turn(_tool_call("s1", "submit_answer", {
                "status": "not_in_corpus", "answer": "Unconfirmed.", "explanation": "Unavailable.", "citations": ["D_UA"],
                "requested_items": [{"item": "X", "kind": "fact", "established": False, "doc_ids": ["D_UA"]}],
            })),
        ], evidence=evidence_cl)
        self.assertEqual(agent_cl.answer("What was X?")["status"], "not_in_corpus")

        # 4. Zero-token grounding gate rejects invented number/name once, normalizes typography in _finalize
        film_res_2 = ToolResult(
            [{"id": "Q1", "doc_id": "Q1", "name": "Film A", "runtime": 120, "release_raw": "2001",
              "country": "India", "language": "Hindi",
              "credits": [{"role": "director", "name": "Sipho Asante-Mensah", "state": "reported", "references": [{"doc_id": "Q1"}]}],
              "money": [], "references": [{"doc_id": "Q1"}]}],
            Coverage({}, "film", 1, 1, 1, "fixture"),
        )
        structured.films.return_value = film_res_2
        agent_gr, model_gr = self._make_agent([
            _turn(_tool_call("f1", "films", {"title": "Film A"})),
            _turn(_tool_call("s_bad", "submit_answer", {
                "status": "answered", "answer": "John Doe directed it in 9.812 minutes.", "explanation": "Bad.", "citations": ["Q1"],
                "requested_items": [{"item": "Director", "kind": "fact", "established": True, "doc_ids": ["Q1"]}],
            })),
            _turn(_tool_call("s_ok", "submit_answer", {
                "status": "answered", "answer": "Sipho Asante\u2011Mensah directed\u00a0it.", "explanation": "From\u00a0Q1.", "citations": ["Q1"],
                "requested_items": [{"item": "Director", "kind": "fact", "established": True, "doc_ids": ["Q1"]}],
            })),
        ], structured=structured)
        ans_gr = agent_gr.answer("Who directed Film A?")
        self.assertEqual(model_gr.chat_turn.call_count, 3)
        self.assertEqual(ans_gr["answer"], "Sipho Asante-Mensah directed it.")
        self.assertEqual(ans_gr["explanation"], "From Q1.")
        gc_steps = [s for s in ans_gr["trace"] if s["tool"] == "grounding_check"]
        self.assertEqual([s["passed"] for s in gc_steps], [False])
