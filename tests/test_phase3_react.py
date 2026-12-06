"""Offline unit tests for Phase 3 V3 native tool-calling ReAct agent, tool schemas, and runner."""

from __future__ import annotations

import json
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from round2.answer_views import try_direct_projection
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
from round2.tool_results import Coverage, Gap, ToolResult, extrema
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
from round2.values import money_value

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
                        {"id": "c1", "type": "function", "function": {"name": "olympic_events", "arguments": '{"year":2024}'}},
                        {"id": "c2", "type": "function", "function": {"name": "films", "arguments": '{"title":"Swades"}'}},
                    ],
                },
            }],
        }
        model = Model(self.cfg, self.trace)
        with patch("requests.Session.post", return_value=resp) as post:
            res = model.chat_turn("agent_turn_1", [{"role": "user", "content": "hi"}], ALL_TOOLS, tool_choice="required")
        self.assertEqual(len(res.tool_calls), 2)
        self.assertEqual(res.tool_calls[0].name, "olympic_events")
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
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "olympic_events", "arguments": "{}"}}],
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
                    "tool_calls": [{"id": "w1", "type": "function", "function": {"name": "olympic_events", "arguments": "{}"}}],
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
    def test_all_9_tigergraph_tools_and_submit_registered(self):
        from round2.evidence_tools import EvidenceTools
        from round2.tools import StructuredTools

        expected_tg = {
            "olympic_events", "olympic_medals", "athlete_results", "films", "office_succession",
            "get_claim_ledger", "hipporag_search", "inspect_tables", "document_passages",
        }
        self.assertEqual(TIGERGRAPH_TOOL_NAMES, expected_tg)
        self.assertEqual(len(TIGERGRAPH_TOOL_NAMES), 9)
        for removed in ("events", "event_counts", "medal_results", "medal_counts", "series_trend", "event_extrema", "related_films", "search_passages", "passages_by_id", "claim_events"):
            self.assertNotIn(removed, TIGERGRAPH_TOOL_NAMES)
        for m in ("events", "event_counts", "medal_results", "medal_counts", "series_trend", "event_extrema", "related_films"):
            self.assertTrue(callable(getattr(StructuredTools, m)))
        for m in ("search_passages", "claim_events", "passages_by_id"):
            self.assertTrue(callable(getattr(EvidenceTools, m)))
        with self.assertRaises(ValueError):
            canonical_tool_call("claim_events", {"doc_ids": ["D1"]})
        with self.assertRaises(ValueError):
            canonical_tool_call("search_passages", {"terms": "x"})
        names = [t["function"]["name"] for t in ALL_TOOLS]
        self.assertEqual(len(names), 11)
        self.assertEqual(len(set(names)), 11)
        self.assertIn(SUBMIT_ANSWER_TOOL, ALL_TOOLS)

    def test_canonical_tool_call_validation(self):
        tg_args, extra = canonical_tool_call("olympic_medals", {"sport": "judo", "years": [2012, 2016], "noc": "jpn", "min_count": 2})
        self.assertEqual(tg_args["mode"], "results")
        self.assertEqual(tg_args["scope"].years, (2012, 2016))
        self.assertEqual(extra, {"mode": "results", "noc": "JPN", "min_count": 2})

        with self.assertRaises(ValueError):
            canonical_tool_call("olympic_events", {"bogus_arg": 1})
        with self.assertRaises(ValueError):
            canonical_tool_call("olympic_events", {"relative_edition": "next", "year": 2024})
        with self.assertRaises(ValueError):
            canonical_tool_call("olympic_events", {"mode": "counts", "relative_edition": "next", "year": 2024, "season": "Summer"})
        with self.assertRaises(ValueError):
            canonical_tool_call("olympic_events", {"mode": "extrema"})
        with self.assertRaises(ValueError):
            canonical_tool_call("athlete_results", {"year": 2024})
        with self.assertRaises(ValueError):
            canonical_tool_call("films", {"related": True, "person_name": "X"})
        # anchor_role without related=true changes nothing and is ignored; placeholders mean "not given".
        tg, _ = canonical_tool_call("films", {"related": False, "anchor_role": "director", "title": "Swades"})
        self.assertNotIn("anchor_role", tg)
        _, extra = canonical_tool_call("films", {"title": "Swades", "gross_over_multiple": 0, "person_name": ""})
        self.assertNotIn("gross_over", extra)
        with self.assertRaises(ValueError):
            canonical_tool_call("office_succession", {"holder_name": "Matt Blunt", "hops": 3})
        with self.assertRaises(ValueError):
            canonical_tool_call("hipporag_search", {"query": "test", "match": "any"})

    def test_olympic_medals_observation_rollups(self):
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
        obs = format_tool_observation("olympic_medals", res, extra_filters={"mode": "results"})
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

        # Budget grew for evidence refs, declared outputs (+ `asks` on the five fast-path tools) and the
        # time policy tool, and (v4 Phase 3) the optional `qualifies` index on submit_answer items.
        # v4 Phase 3 added repeated outputs, the athlete-career, requested_items, qualifier and "why" rules.
        self.assertLessEqual(len(SYSTEM_PROMPT), 4650)
        # v4 Phase 5 (+137 chars): the `medallists` output, the `winning_mark` metric and a short meaning
        # for each results view in the olympic_medals outputs description.
        self.assertLess(len(json.dumps(ALL_TOOLS, separators=(",", ":"))), 8877)
        self.assertNotIn("R1, R2", SYSTEM_PROMPT)
        self.assertNotIn("repechage", SYSTEM_PROMPT)

        small_gaps = tuple(Gap(f"e{i}", "nations", "missing", [{"doc_id": f"D{i}"}]) for i in range(2))
        small_obs = format_tool_observation("olympic_events", ToolResult([], Coverage({}, "event", 0, 0, 0, "fixture", small_gaps)), extra_filters={"mode": "list"})
        self.assertEqual(len(small_obs["coverage"]["gaps"]), 2)
        self.assertNotIn("gap_count", small_obs["coverage"])

        many_gaps = tuple(Gap(f"e{i}", "nations", "missing", [{"doc_id": f"D{i}"}]) for i in range(50))
        many_obs = format_tool_observation("olympic_events", ToolResult([], Coverage({}, "event", 0, 0, 0, "fixture", many_gaps)), extra_filters={"mode": "list"})
        self.assertEqual(many_obs["coverage"]["gap_count"], 50)
        self.assertEqual(many_obs["coverage"]["gap_counts"], {"nations:missing": 50})
        self.assertEqual(len(many_obs["coverage"]["gaps"]), 5)

    def test_direct_views_are_optional_and_do_not_change_fetch_arguments(self):
        structured_tools = {"olympic_events", "olympic_medals", "athlete_results", "films", "office_succession"}
        view_tools = {}
        for tool in ALL_TOOLS:
            definition = tool["function"]
            params = definition["parameters"]
            if "outputs" in params["properties"]:
                self.assertNotIn("outputs", params.get("required", []))
                view_tools[definition["name"]] = params["properties"]["outputs"]["items"]["enum"]
        self.assertEqual(set(view_tools), structured_tools)
        self.assertEqual({view for views in view_tools.values() for view in views}, {
            "list", "count", "maximum", "minimum", "ranking", "nations", "competitors", "teams", "venue", "date",
            "winning_mark", "series", "winners", "repeat_winners", "medallists", "athlete_counts", "athlete_career",
            "film_filter", "film_ratio_max", "service_duration", "predecessors", "successors", "holders",
        })
        raw_args = {"mode": "counts", "sport": "rowing"}
        normal, _ = canonical_tool_call("olympic_medals", raw_args)
        opted_in, extra = canonical_tool_call("olympic_medals", {**raw_args, "direct_view": "maximum"})
        self.assertEqual(opted_in, normal)
        self.assertEqual(extra["direct_view"], "maximum")
        with self.assertRaisesRegex(ValueError, "outputs"):
            canonical_tool_call("olympic_medals", {**raw_args, "direct_view": "film_ratio_max"})
        declared, declared_extra = canonical_tool_call("olympic_medals", {**raw_args, "outputs": ["maximum", "minimum"]})
        self.assertEqual(declared, normal)
        self.assertEqual(declared_extra["outputs"], ["maximum", "minimum"])

    def test_direct_extrema_cite_only_winning_groups_and_keep_ties(self):
        rows = [
            {"noc_code": noc, "count": count, "references": [{"doc_id": doc}]}
            for noc, count, doc in (("GBR", 4, "D1"), ("JPN", 4, "D2"), ("FRA", 2, "D3"), ("ITA", 1, "D4"))
        ]
        result = ToolResult(rows, Coverage({}, "event", 6, 6, len(rows), "fixture"),
                            {"extrema": extrema(rows, key="noc_code", value="count", established=True)})
        maximum = try_direct_projection("medal_counts", result, filters={"direct_view": "maximum"})
        self.assertEqual(maximum.value, {"items": ["GBR", "JPN"], "value": 4})
        self.assertEqual(maximum.citations, ("D1", "D2"))
        minimum = try_direct_projection("medal_counts", result, filters={"direct_view": "minimum"})
        self.assertEqual(minimum.value, {"items": ["ITA"], "value": 1})
        self.assertEqual(minimum.citations, ("D4",))
        disputed = replace(result, summary={**result.summary, "event_claims_clear": False})
        self.assertIsNone(try_direct_projection("medal_counts", disputed, filters={"direct_view": "maximum"}))

    def test_direct_winners_require_noc_and_named_recipients(self):
        winner = {"person_id": "p1", "name": "Dana Gray", "references": [{"doc_id": "D1"}]}
        row = {
            "id": "award", "year": 2012, "color": "silver", "series_id": "series", "event_label": "Rowing",
            "noc_code": "GBR", "claims": [{"recipients": [winner]}], "references": [{"doc_id": "D1"}],
        }
        coverage = Coverage({"color": "silver"}, "event", 1, 1, 1, "fixture")
        result = ToolResult([row], coverage)
        chosen = try_direct_projection("medal_results", result, filters={"direct_view": "winners"})
        self.assertEqual(chosen.value, [
            {"event": "Rowing", "year": 2012, "medal": "silver", "recipients": ["Dana Gray"], "noc": "GBR"},
        ])
        self.assertEqual(chosen.citations, ("D1",))
        for incomplete in (
            {**row, "noc_code": None},
            {**row, "claims": [{"recipients": []}]},
            {**row, "state": "conflicting"},
        ):
            with self.subTest(incomplete=incomplete):
                self.assertIsNone(try_direct_projection(
                    "medal_results", ToolResult([incomplete], coverage), filters={"direct_view": "winners"},
                ))

    def test_direct_film_ratio_uses_exact_ties_and_rejects_unknown_candidates(self):
        def film(title, budget, gross):
            return {
                "name": title, "release_raw": "2000", "runtime": None, "language": "", "country": "", "credits": [],
                "money": [{"metric": kind, **money_value(value), "references": [{"doc_id": title}]}
                          for kind, value in (("budget", budget), ("gross", gross))],
                "references": [{"doc_id": title}],
            }

        rows = [film("First", "$3", "$10"), film("Tie", "$6", "$20"), film("Close", "$3", "$9.99999")]
        coverage = Coverage({}, "film", 3, 3, 3, "fixture")
        filters = {"direct_view": "film_ratio_max"}
        choice = try_direct_projection("films", ToolResult(rows, coverage), filters=filters)
        self.assertEqual([(r["title"], r["exact_ratio"]) for r in choice.value], [("First", "10/3"), ("Tie", "10/3")])
        self.assertEqual(choice.citations, ("First", "Tie"))
        unresolved = [*rows[:2], film("Unknown", "unreported", "$99")]
        self.assertIsNone(try_direct_projection("films", ToolResult(unresolved, coverage), filters=filters))
        # Typed film_filter rejects unfiltered calls; film_list is not a valid direct_view
        with self.assertRaisesRegex(ValueError, "outputs"):
            canonical_tool_call("films", {"title": "X", "direct_view": "film_list"})
        self.assertIsNone(try_direct_projection(
            "films", ToolResult(rows, coverage), filters={"direct_view": "film_filter"},
        ))
        under_choice = try_direct_projection(
            "films",
            ToolResult([film("Flop", "$10", "$5"), film("Hit", "$10", "$50")], Coverage({}, "film", 2, 2, 2, "fixture")),
            filters={"direct_view": "film_filter", "gross_under": 1},
        )
        self.assertIsNotNone(under_choice)
        self.assertEqual(under_choice.value, "Flop")
        self.assertEqual(under_choice.citations, ("Flop", "Hit"))
        # repeat_winners defaults color to gold in canonical_tool_call
        rw_args, rw_extra = canonical_tool_call("olympic_medals", {"sport": "taekwondo", "direct_view": "repeat_winners"})
        self.assertEqual(rw_args["color"], "gold")
        self.assertEqual(rw_extra["direct_view"], "repeat_winners")

    def test_direct_office_succession_1hop_2hop_and_fallthrough(self):
        def term(holder_id, holder_name, doc_id, hop, pred_state, preds, succ_state="parsed", succs=(), start="1989-11-09"):
            return {
                "id": f"t_{holder_id}_{hop}",
                "hop": hop,
                "doc_id": doc_id,
                "holder": {"id": holder_id, "name": holder_name},
                "office_id": "off_pres",
                "office_name": "President of Turkey",
                "start_date": start,
                "end_date": "1993-04-17",
                "start_raw": start,
                "end_raw": "1993-04-17",
                "start_precision": "day",
                "end_precision": "day",
                "predecessor_state": pred_state,
                "predecessors": preds,
                "predecessor_raw": ", ".join(p["name"] for p in preds),
                "successor_state": succ_state,
                "successors": succs,
                "successor_raw": ", ".join(s["name"] for s in succs),
                "references": [{"doc_id": doc_id}],
            }

        h1 = term("P1", "Turgut Ozal", "D1", 1, "parsed", [{"id": "P2", "name": "Kenan Evren"}],
                  succ_state="parsed", succs=[{"id": "P0", "name": "Suleyman Demirel"}])
        h2 = term("P2", "Kenan Evren", "D2", 2, "parsed", [{"id": "P3", "name": "Fahri Koruturk"}],
                  start="1980-09-12")

        # 1-hop hit (predecessors & successors)
        cov1 = Coverage({"hops": 1}, "office_term", 1, 1, 1, "fixture")
        c_pred1 = try_direct_projection("office_succession", ToolResult([h1], cov1), filters={"direct_view": "predecessors"})
        self.assertIsNotNone(c_pred1)
        self.assertEqual(c_pred1.value[0]["predecessor"], ["Kenan Evren"])
        self.assertEqual(c_pred1.citations, ("D1",))

        c_succ1 = try_direct_projection("office_succession", ToolResult([h1], cov1), filters={"direct_view": "successors"})
        self.assertIsNotNone(c_succ1)
        self.assertEqual(c_succ1.value[0]["successor"], ["Suleyman Demirel"])

        # 2-hop hit
        cov2 = Coverage({"hops": 2}, "office_term", 2, 2, 2, "fixture")
        c_pred2 = try_direct_projection("office_succession", ToolResult([h2, h1], cov2), filters={"direct_view": "predecessors"})
        self.assertIsNotNone(c_pred2)
        self.assertEqual([v["hop"] for v in c_pred2.value], [1, 2])
        self.assertEqual(c_pred2.citations, ("D1", "D2"))

        # Fallthrough when hop-2 row is missing
        self.assertIsNone(try_direct_projection(
            "office_succession", ToolResult([h1], cov2), filters={"direct_view": "predecessors"},
        ))

        # Fallthrough when predecessor is unparsed
        unparsed = term("P1", "Turgut Ozal", "D1", 1, "unparsed", [])
        self.assertIsNone(try_direct_projection(
            "office_succession", ToolResult([unparsed], cov1), filters={"direct_view": "predecessors"},
        ))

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
        self.assertIn("relative_edition", _TOOL_ALLOWED_KEYS["olympic_events"])
        self.assertIn("relative_edition", _TOOL_ALLOWED_KEYS["olympic_medals"])
        self.assertNotIn("relative_edition", _TOOL_ALLOWED_KEYS["athlete_results"])
        with self.assertRaises(ValueError):
            canonical_tool_call("athlete_results", {"relative_edition": "next", "year": 2024, "season": "Summer", "person_name": "X"})
        self.assertNotIn("source_doc_id", _TOOL_ALLOWED_KEYS["olympic_medals"])

        # olympic_medals completeness & missing_editions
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
            "olympic_medals",
            ToolResult(rep_rows, Coverage({}, "event", 4, 4, 2, "fixture", (Gap("1998", "year", "missing_edition"),), truncated=False)),
            extra_filters={"mode": "results"},
        )
        self.assertTrue(mr_complete["summary"]["repeated_gold_winners_complete"])
        self.assertEqual(mr_complete["summary"]["events_checked"], 4)
        self.assertEqual(mr_complete["summary"]["missing_editions"], [1998])
        self.assertIn("not in the loaded corpus", mr_complete["summary"]["missing_editions_note"])

        mr_trunc = format_tool_observation(
            "olympic_medals",
            ToolResult(rep_rows, Coverage({}, "event", 10, 4, 2, "fixture", truncated=True)),
            extra_filters={"mode": "results"},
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

        # olympic_events mode='extrema' reported_events / unreported_infobox_events
        ext_obs = format_tool_observation(
            "olympic_events",
            ToolResult([], Coverage({}, "event", 5, 5, 0, "fixture"), {"extrema": {"established": False}, "reported": 3, "omitted": 2}),
            extra_filters={"mode": "extrema"},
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

    def test_hipporag_and_lexical_only_formatting_and_enrichment_surfacing(self):
        _, h_extra = canonical_tool_call("hipporag_search", {"query": "Who composed Swades?"})
        self.assertEqual(h_extra, {"lexical_only": False, "query_terms": ["who", "composed", "swades"]})
        _, s_extra = canonical_tool_call("hipporag_search", {"query": "coastal fog air rifle", "lexical_only": True, "match": "any"})
        self.assertEqual(s_extra, {"lexical_only": True, "query_terms": ["coastal", "fog", "air", "rifle"]})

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
        sp_obs = format_tool_observation("hipporag_search", sp_res, extra_filters=s_extra)
        self.assertEqual(sp_obs["mode"], "lexical_only")
        self.assertTrue(sp_obs["rows"][0]["text_truncated"])
        self.assertIn("coastal fog", sp_obs["rows"][0]["text"])
        self.assertLessEqual(len(sp_obs["rows"][0]["text"]), 7002)

    def test_consolidated_dispatch_cache_separation_and_compact_ledger(self):
        from round2.tool_schemas import dispatch_tool

        structured = MagicMock()
        evidence = MagicMock()
        empty_res = ToolResult([], Coverage({}, "event", 0, 0, 0, "ok"))
        structured.events.return_value = empty_res
        structured.event_counts.return_value = empty_res
        structured.event_extrema.return_value = empty_res
        structured.series_trend.return_value = empty_res
        structured.medal_results.return_value = empty_res
        structured.medal_counts.return_value = empty_res
        structured.films.return_value = empty_res
        structured.related_films.return_value = empty_res
        structured.office_succession.return_value = empty_res
        evidence.hipporag_search.return_value = empty_res
        evidence.search_passages.return_value = empty_res

        dispatch_tool("olympic_events", {"year": 2024}, structured, evidence)
        dispatch_tool("olympic_events", {"mode": "counts", "year": 2024}, structured, evidence)
        dispatch_tool("olympic_events", {"mode": "extrema", "metric": "nations"}, structured, evidence)
        dispatch_tool("olympic_events", {"mode": "trend", "metric": "competitors"}, structured, evidence)
        dispatch_tool("olympic_medals", {"year": 2024}, structured, evidence)
        dispatch_tool("olympic_medals", {"mode": "counts", "year": 2024}, structured, evidence)
        dispatch_tool("films", {"title": "Swades"}, structured, evidence)
        dispatch_tool("films", {"title": "Swades", "related": True, "anchor_role": "director"}, structured, evidence)
        dispatch_tool("office_succession", {"holder_name": "Matt Blunt", "hops": 2}, structured, evidence)
        dispatch_tool("hipporag_search", {"query": "fog"}, structured, evidence)
        dispatch_tool("hipporag_search", {"query": "fog", "lexical_only": True, "match": "any"}, structured, evidence)

        structured.events.assert_called_once()
        structured.event_counts.assert_called_once()
        structured.event_extrema.assert_called_once()
        structured.series_trend.assert_called_once()
        structured.medal_results.assert_called_once()
        structured.medal_counts.assert_called_once()
        structured.films.assert_called_once()
        structured.related_films.assert_called_once()
        structured.office_succession.assert_called_once()
        self.assertEqual(structured.office_succession.call_args.kwargs["hops"], 2)
        evidence.hipporag_search.assert_called_once()
        evidence.search_passages.assert_called_once()

        # Compact claim ledger formatting
        long_quote = "Q" * 300
        claims = [
            {
                "claim_id": "c_draft", "doc_id": "D_DRAFT", "published_epoch": 1,
                "topic_key": "winner", "population_scope": "official",
                "value_text": "Bob", "exact_quote": "Bob", "disposition": "superseded",
                "tier": 2, "links": [], "references": [{"doc_id": "D_DRAFT"}],
            },
            {
                "claim_id": "c_jury", "doc_id": "D_JURY", "published_epoch": 2,
                "topic_key": "winner", "population_scope": "official",
                "value_text": "Alice", "exact_quote": long_quote, "disposition": "authoritative",
                "tier": 5,
                "links": [
                    {"relation": "supersedes", "related_id": "c_draft", "doc_id": "D_DRAFT"},
                    {"relation": "corroborates", "related_id": "c_other", "doc_id": "D_OTHER"},
                ],
                "references": [{"doc_id": "D_JURY"}],
            },
        ]
        cl_res = ToolResult(
            claims,
            Coverage({}, "claim", 2, 2, 2, "ok"),
            {
                "resolution_notes": ["Supersession: D_JURY supersedes D_DRAFT."],
                "mode": "current",
                "at": None,
                "verdicts": [{"topic_key": "winner", "state": "resolved", "value_text": "Alice", "supporting_claim_ids": ["c_jury"], "supporting_doc_ids": ["D_JURY"]}],
                "events": [], "people": [], "documents": [],
            },
        )
        cl_obs = format_tool_observation("get_claim_ledger", cl_res)
        self.assertNotIn("claim_id", cl_obs["rows"][0])
        self.assertNotIn("exact_quote", cl_obs["rows"][0])  # identical to value_text
        self.assertEqual(cl_obs["rows"][1]["exact_quote"], long_quote)
        self.assertEqual(cl_obs["rows"][1]["links"], [{"relation": "corroborates", "doc_id": "D_OTHER"}])
        self.assertNotIn("supporting_claim_ids", cl_obs["summary"]["verdicts"][0])

        # hipporag_search omits source_record text covered by linked_claim_ledger
        h_rows = [
            {
                "passage_id": "p_sr", "doc_id": "D_JURY", "title": "Jury", "document_kind": "source_record", "section": "body",
                "scores": {"rrf": 0.03}, "retrieval_sources": ["vector"], "text": "Full jury text.", "references": [{"doc_id": "D_JURY"}],
            },
            {
                "passage_id": "p_other", "doc_id": "D_EV", "title": "Event", "document_kind": "event", "section": "body",
                "scores": {"rrf": 0.02}, "retrieval_sources": ["vector"], "text": "Event body.", "references": [{"doc_id": "D_EV"}],
            },
        ]
        h_res = ToolResult(
            h_rows,
            Coverage({"query": "winner"}, "passage", 2, 2, 2, "ok"),
            {"vector_seeds": 1, "lexical_seeds": 1, "ppr_candidates": 2, "bridge_entities": [], "linked_claim_ledger": {"rows": claims, "summary": cl_res.summary}},
        )
        h_obs = format_tool_observation("hipporag_search", h_res)
        self.assertTrue(h_obs["rows"][0]["covered_by_claim_ledger"])
        self.assertNotIn("text", h_obs["rows"][0])
        self.assertEqual(h_obs["rows"][1]["text"], "Event body.")
        self.assertIn("linked_claim_ledger", h_obs["summary"])
        self.assertIn("D_DRAFT", extract_doc_ids("hipporag_search", h_res))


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
            _turn(_tool_call("s0", "submit_answer", {"status": "answered", "answer": 195, "explanation": "mem", "requested_items": [{"item": "Runtime", "kind": "fact", "established": True, "value": 195, "support": ["o1.1"]}]})),
            _turn(_tool_call("t1", "films", {"title": "Swades"})),
            _turn(_tool_call("s1", "submit_answer", {"status": "answered", "answer": 195, "explanation": "fake", "requested_items": [{"item": "Runtime", "kind": "fact", "established": True, "value": 195, "support": ["FAKE-DOC"]}]})),
            _turn(_tool_call("s2", "submit_answer", {"status": "answered", "answer": 195, "explanation": "From Q1759650.", "requested_items": [{"item": "Runtime", "kind": "fact", "established": True, "value": 195, "support": ["o1.1"]}]})),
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
                "explanation": "Two hops via office_succession.",
                "requested_items": [
                    {"item": "Predecessor of Matt Blunt", "kind": "fact", "established": True, "value": "Bob Holden", "support": ["o1.1"]},
                    {"item": "Predecessor of Bob Holden", "kind": "fact", "established": True, "value": "Roger B. Wilson", "support": ["o2.1"]},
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
            _turn(_tool_call("bad", "olympic_events", {"relative_edition": "next", "year": 2024})),
            _turn(_tool_call("good", "hipporag_search", {"query": "missing", "lexical_only": True})),
            _turn(_tool_call("s1", "submit_answer", {
                "status": "not_in_corpus", "answer": "Not found.", "explanation": "No matching events.", "citations": [],
                "requested_items": [{"item": "Event", "kind": "fact", "established": False, "doc_ids": []}],
            })),
        ]
        agent, _ = self._make_agent(turns, structured=structured, evidence=evidence)
        ans = agent.answer("Some question?")
        self.assertEqual(ans["status"], "not_in_corpus")
        # The answer is rendered from the validated items, not the model's free text.
        self.assertEqual(ans["answer"], "The corpus does not establish what is asked: Event.")

        structured.events.side_effect = GraphError("TG down")
        turns2 = [_turn(_tool_call("g1", "olympic_events", {"year": 2024}))]
        agent2, _ = self._make_agent(turns2, structured=structured)
        with self.assertRaises(GraphError):
            agent2.answer("Some question?")

    def test_max_agent_turns_forces_submit_answer(self):
        cfg = ModelSettings("m", "https://example.invalid/v1", "k", 10, 10, 10, 0, 10, max_agent_turns=2)
        structured = MagicMock()
        structured.events.return_value = ToolResult([], Coverage({}, "event", 0, 0, 0, "empty"))
        turns = [
            _turn(_tool_call("t1", "olympic_events", {"year": 2024})),
            _turn(_tool_call("s1", "submit_answer", {
                "status": "not_in_corpus", "answer": None, "explanation": "Empty.", "citations": [],
                "requested_items": [{"item": "Event", "kind": "fact", "established": False, "doc_ids": []}],
            })),
        ]
        agent, model = self._make_agent(turns, structured=structured, cfg=cfg)
        ans = agent.answer("Missing event?")
        self.assertEqual(ans["status"], "not_in_corpus")
        self.assertEqual(ans["answer"], "The corpus does not establish what is asked: Event.")
        # Second turn must force submit_answer tool_choice
        self.assertEqual(model.chat_turn.call_args_list[1].kwargs["tool_choice"], {"type": "function", "function": {"name": "submit_answer"}})

    def test_force_submit_retries_malformed_json(self):
        cfg = ModelSettings("m", "https://example.invalid/v1", "k", 10, 10, 10, 2, 10, max_agent_turns=2)
        structured = MagicMock()
        structured.events.return_value = ToolResult([], Coverage({}, "event", 0, 0, 0, "empty"))
        bad_json_call = ToolCall(id="s_bad", name="submit_answer", arguments_raw='{"status":"not_in_corpus" "answer":"bad"}')
        turns = [
            _turn(_tool_call("t1", "olympic_events", {"year": 2024})),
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

    def test_direct_projection_fails_closed_and_reuses_turn_one_observation(self):
        row = {
            "id": "event", "series_id": "series", "year": 2024, "season": "Summer", "sport": "rowing",
            "gender": "women", "event_format": "team", "event_name": "double sculls", "discipline": "",
            "records": [{"source_label": "Women's double sculls", "venue": "", "date_raw": "", "winning_value": "",
                         "nations": None, "teams": None, "competitors": None}],
            "claim_count": 0, "references": [{"doc_id": "D1"}],
        }
        coverage = Coverage({}, "event", 1, 1, 1, "fixture")
        complete = ToolResult([row], coverage)
        researched = _tool_call("retrieve", "olympic_events", {"sport": "rowing", "direct_view": "list"})
        final_turn = _turn(_tool_call("submit", "submit_answer", {
            "status": "not_in_corpus", "answer": "No complete answer.", "explanation": "Fixture fallthrough.",
            "citations": [],
            "requested_items": [{"item": "Matching events", "kind": "fact", "established": False, "doc_ids": []}],
        }))
        cases = {
            "missing_edition": replace(complete, coverage=replace(
                coverage, gaps=(Gap("2020", "year", "missing_edition"),),
            )),
            "ambiguous_person": replace(complete, coverage=replace(
                coverage, gaps=(Gap("alice", "person", "ambiguous_person"),),
            )),
            "ambiguous_anchor": replace(complete, coverage=replace(
                coverage, gaps=(Gap("anchor", "film", "ambiguous_anchor"),),
            )),
            "unreported": replace(complete, coverage=replace(
                coverage, gaps=(Gap("event", "nations", "unreported"),),
            )),
            "truncated": replace(complete, coverage=replace(coverage, truncated=True)),
            "claim_count": replace(complete, rows=[{**row, "claim_count": 1}]),
            "empty": replace(complete, rows=[]),
            "missing_label": replace(complete, rows=[{**row, "records": [{**row["records"][0], "source_label": ""}]}]),
            "multi_tool": complete,
        }
        for case, result in cases.items():
            with self.subTest(case=case):
                trace = TraceRecorder(case, self.dir / f"{case}.jsonl", max_graph_calls=10)
                structured = MagicMock()
                structured.events.side_effect = lambda **_: trace.graph_call(
                    "round2_events", {}, lambda: result, row_count=lambda r: len(r.rows),
                )
                extra = (replace(researched, id="other"),) if case == "multi_tool" else ()
                turns = iter([_turn(researched, *extra), final_turn])
                model = Model(replace(self.cfg, max_agent_turns=2), trace)
                observations = []

                def fake_turn(label, messages, tools, *, tool_choice):
                    model.calls += 1
                    with trace.llm_call(label) as usage:
                        usage.report(100, 20)
                    observations.extend(json.loads(m["content"]) for m in messages if m["role"] == "tool")
                    return next(turns)

                model.chat_turn = fake_turn
                answer = ReActAgent(None, trace, model, structured=structured).answer("List the rowing events.")
                self.assertEqual(model.calls, 2)
                self.assertEqual(trace.graph_calls, 1)
                self.assertEqual(len(observations), 1 + len(extra))
                self.assertEqual([r["label"] for r in observations[0]["rows"]],
                                 [r["records"][0]["source_label"] for r in result.rows])
                steps = [step["passed"] for step in answer["trace"] if step["tool"] == "direct_projection"]
                self.assertEqual(steps, [] if extra else [False])
                if extra:
                    self.assertTrue(observations[1]["cached"])

    def test_run_questions_end_to_end_passes_public_eval_validate_run(self):
        q_file = self.dir / "questions.jsonl"
        a_file = self.dir / "answers.jsonl"
        questions = [
            {"qid": "q1", "question": "What runtime is Swades?"},
            {"qid": "q2", "question": "List the films titled Swades."},
        ]
        q_file.write_text("".join(json.dumps(q) + "\n" for q in questions), encoding="utf-8")

        corpus = {"Q1759650": "Swades film text"}
        review_inputs = []

        def fake_post(url, timeout, allow_redirects, headers, **request):
            msgs = request["json"]["messages"]
            resp = MagicMock(status_code=200)
            tool_names = [t["function"]["name"] for t in request["json"].get("tools", [])]
            if tool_names == ["review_projection"]:
                # The independent coverage review sees the original question and the computed result.
                review_inputs.append(json.loads(msgs[1]["content"]))
                resp.json.return_value = {
                    "usage": {"prompt_tokens": 30, "prompt_cache_hit_tokens": 20, "completion_tokens": 10},
                    "choices": [{"finish_reason": "tool_calls", "message": {
                        "role": "assistant", "content": "",
                        "tool_calls": [{"id": "r1", "type": "function", "function": {
                            "name": "review_projection", "arguments": json.dumps({"requirements": [
                                {"request": "films titled Swades released from 2000 with years",
                                 "attribute": "", "output": "film_filter", "field": ""}]}),
                        }}],
                    }}],
                }
            elif len(msgs) == 2:
                arguments = {"title": "Swades"}
                if msgs[1]["content"] == questions[1]["question"]:
                    arguments["released_from"] = 2000
                    arguments["direct_view"] = "film_filter"
                    arguments["asks"] = ["films titled Swades released from 2000, with years"]
                resp.json.return_value = {
                    "usage": {"prompt_tokens": 50, "prompt_cache_hit_tokens": 20, "completion_tokens": 15},
                    "choices": [{"finish_reason": "tool_calls", "message": {
                        "role": "assistant", "content": "",
                        "tool_calls": [{"id": "c1", "type": "function", "function": {
                            "name": "films", "arguments": json.dumps(arguments),
                        }}],
                    }}],
                }
            else:
                resp.json.return_value = {
                    "usage": {"prompt_tokens": 80, "prompt_cache_hit_tokens": 60, "completion_tokens": 25},
                    "choices": [{"finish_reason": "tool_calls", "message": {
                        "role": "assistant", "content": "",
                        "tool_calls": [{"id": "s1", "type": "function", "function": {
                            "name": "submit_answer",
                            "arguments": '{"status":"answered","answer":195,"explanation":"Swades has runtime 195 minutes.","requested_items":[{"item":"Runtime of Swades","kind":"fact","established":true,"value":195,"support":["o1.1"]}]}',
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
        self.assertEqual(inputs, questions)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["answer"], 195)
        self.assertEqual(rows[0]["input_tokens"], 130)
        self.assertEqual(rows[0]["output_tokens"], 40)
        self.assertEqual(manifest["agent"], "v4_react_composer")
        direct = rows[1]
        self.assertEqual((direct["status"], direct["answer"], direct["citations"]),
                         ("answered", [{"title": "Swades", "year": 2004}], ["Q1759650"]))
        # The review call is counted in the question's usage and trace.
        self.assertEqual((direct["input_tokens"], direct["output_tokens"]), (80, 25))
        review, = review_inputs
        self.assertEqual(review["question"], questions[1]["question"])
        # A list output reaches the review as its meaning, entry count and first two entries.
        self.assertEqual(review["candidates"][0]["first_entries"], [{"title": "Swades", "year": 2004}])
        self.assertEqual(review["candidates"][0]["entries"], 1)
        self.assertTrue(review["candidates"][0]["meaning"])
        self.assertNotIn("asks", review)
        self.assertEqual([s["tool"] for s in direct["trace"] if "input_tokens" in s],
                         ["agent_turn_1", "review_projection"])
        self.assertEqual(sum(step["tigergraph"] for step in direct["trace"]), 1)
        projection, = [step for step in direct["trace"] if step["tool"] == "direct_projection"]
        self.assertTrue(projection["passed"])
        fact, = [step for step in direct["trace"] if step["tool"] == "verified_fact"]
        self.assertEqual((fact["request"], fact["citations"]),
                         ("Films matching the requested release window with release years", ["Q1759650"]))
        self.assertEqual(fact["support"], ["o1.1"])
        coverage_check, = [step for step in direct["trace"] if step["tool"] == "coverage_check"]
        self.assertTrue(coverage_check["complete"])
        self.assertEqual(manifest["model_calls"], 4)
        self.assertEqual(manifest["cache_hit_tokens"], 120)
        self.assertEqual(manifest["cache_miss_tokens"], 90)
        self.assertAlmostEqual(manifest["cache_hit_rate_pct"], 57.14, places=2)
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
                "requested_items": [
                    {"item": "Runtime", "kind": "fact", "established": True, "value": 120, "support": ["o1.1"]},
                    # Unsupported on the final turn: dropped, so the status is the more conservative one.
                    {"item": "Camera", "kind": "fact", "established": True, "value": "Arriflex", "support": ["o1.1"]},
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
                "status": "not_in_corpus", "answer": "Not found.", "explanation": "Not in films.",
                "requested_items": [{"item": "Camera", "kind": "fact", "established": False, "value": None, "support": []}],
            })),
            _turn(_tool_call("h1", "hipporag_search", {"query": "Film A camera"})),
            _turn(_tool_call("s_ok", "submit_answer", {
                "status": "not_in_corpus", "answer": "Not found.", "explanation": "Not in corpus.",
                "requested_items": [{"item": "Camera", "kind": "fact", "established": False, "value": None, "support": []}],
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
                "status": "not_in_corpus", "answer": "Unconfirmed.", "explanation": "Unavailable.",
                "requested_items": [{"item": "X", "kind": "fact", "established": False, "value": None, "support": ["o1.s"]}],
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
                "status": "answered", "answer": "John Doe directed it in 9.812 minutes.", "explanation": "Bad.",
                "requested_items": [{"item": "Director", "kind": "fact", "established": True, "value": "John Doe", "support": ["o1.1"]}],
            })),
            _turn(_tool_call("s_ok", "submit_answer", {
                "status": "answered", "answer": "Sipho Asante\u2011Mensah directed\u00a0it.", "explanation": "From\u00a0Q1.",
                "requested_items": [{"item": "Director", "kind": "fact", "established": True, "value": "Sipho Asante-Mensah", "support": ["o1.1"]}],
            })),
        ], structured=structured)
        ans_gr = agent_gr.answer("Who directed Film A?")
        self.assertEqual(model_gr.chat_turn.call_count, 3)
        # The single validated value is the answer; the model's free text cannot add to it.
        self.assertEqual(ans_gr["answer"], "Sipho Asante-Mensah")
        self.assertEqual(ans_gr["explanation"], "From Q1. Director: stated by Q1.")
        # The fixture trace is shared across the sub-cases above; the last two belong to case 4.
        gc_steps = [s for s in ans_gr["trace"] if s["tool"] == "validate_answer"]
        self.assertEqual([s["passed"] for s in gc_steps][-2:], [False, True])

    def test_hipporag_linked_claim_ledger_propagates_to_agent_ledger(self):
        evidence = MagicMock()
        evidence.hipporag_search.return_value = ToolResult(
            [],
            Coverage({"query": "split time"}, "passage", 0, 0, 0, "ok"),
            {
                "vector_seeds": 0, "lexical_seeds": 0, "ppr_candidates": 0, "bridge_entities": [],
                "linked_claim_ledger": {
                    "rows": [],
                    "summary": {
                        "resolution_notes": ["Unconfirmed/unavailable for 'split' (docs: [D_UA])."],
                        "mode": "current",
                        "verdicts": [{"topic_key": "split", "state": "unconfirmed_or_unavailable", "supporting_doc_ids": ["D_UA"]}],
                        "events": [], "people": [], "documents": [],
                    },
                },
            },
        )
        agent, model = self._make_agent([
            _turn(_tool_call("h1", "hipporag_search", {"query": "split time"})),
            _turn(_tool_call("s1", "submit_answer", {
                "status": "not_in_corpus", "answer": "Unconfirmed.", "explanation": "Unavailable.",
                "requested_items": [{"item": "Split", "kind": "fact", "established": False, "value": None, "support": ["o1.s"]}],
            })),
        ], evidence=evidence)
        ans = agent.answer("What was the split time?")
        self.assertEqual(model.chat_turn.call_count, 2)
        self.assertEqual(ans["status"], "not_in_corpus")
        self.assertEqual(ans["citations"], ["D_UA"])
        cov_step = next(s for s in ans["trace"] if s["tool"] == "inspect_coverage")
        self.assertEqual(cov_step["resolution_notes"], ["Unconfirmed/unavailable for 'split' (docs: [D_UA])."])

    def test_catalog_note_added_for_missing_edition_only(self):
        catalog = CorpusCatalog(summer_years=(2024, 2028), winter_years=(2022,), sports=("wrestling",), disciplines=())
        structured = MagicMock()
        structured.events.return_value = ToolResult([], Coverage({}, "event", 0, 0, 0, "empty"))
        trace = TraceRecorder("q-cat", self.dir / "q_cat.jsonl", max_graph_calls=10)
        model = Model(self.cfg, trace)
        agent = ReActAgent(None, trace, model, structured=structured, catalog=catalog)

        from round2.react_agent import EvidenceLedger
        ledger = EvidenceLedger()
        obs_missing, _, _ = agent._execute_tool_call(
            "olympic_events", '{"mode":"list","year":2020,"season":"Summer","sport":"wrestling"}', ledger,
        )
        self.assertIn("catalog_note", obs_missing)
        self.assertIn("[2020]", obs_missing["catalog_note"])

        obs_present, _, _ = agent._execute_tool_call(
            "olympic_events", '{"mode":"list","year":2024,"season":"Summer","sport":"wrestling"}', ledger,
        )
        self.assertNotIn("catalog_note", obs_present)

    def test_cutoff_citation_guard_blocks_post_cutoff_docs_and_dedups_passages(self):
        # 1. Cutoff-citation guard blocks post-cutoff doc_id in valid_at/known_by
        evidence = MagicMock()
        evidence.get_claim_ledger.return_value = ToolResult(
            [{"doc_id": "D_PRE", "claim_id": "c1", "value_text": "Denmark", "disposition": "authoritative",
              "tier": 4, "published_epoch": 100, "references": [{"doc_id": "D_PRE"}]}],
            Coverage({}, "claim", 1, 1, 1, "ok"),
            {
                "mode": "valid_at", "at": "2029-01-25T00:00:00+00:00",
                "resolution_notes": ["Resolved"], "verdicts": [],
                "events": [], "people": [], "documents": [{"id": "D_PRE", "title": "Pre", "kind": "source_record"}],
                "excluded_by_cutoff_doc_ids": ["D_POST"],
            },
        )
        agent, model = self._make_agent([
            _turn(_tool_call("c1", "get_claim_ledger", {"doc_ids": ["D_PRE"], "mode": "valid_at", "at": "2029-01-25T00:00:00+00:00"})),
            _turn(_tool_call("s_bad", "submit_answer", {
                "status": "answered", "answer": "Denmark.", "explanation": "From D_PRE.",
                "requested_items": [{"item": "Nationality", "kind": "fact", "established": True, "value": "Denmark", "support": ["o1.1", "D_POST"]}],
            })),
            _turn(_tool_call("s_ok", "submit_answer", {
                "status": "answered", "answer": "Denmark.", "explanation": "From D_PRE.",
                "requested_items": [{"item": "Nationality", "kind": "fact", "established": True, "value": "Denmark", "support": ["o1.1"]}],
            })),
        ], evidence=evidence)
        # Seed D_POST in seen_doc_ids as if an earlier hipporag_search saw it
        ans = agent.answer("What was nationality on 2029-01-25?")
        self.assertEqual(ans["citations"], ["D_PRE"])
        self.assertEqual(model.chat_turn.call_count, 3)

        # 2. Cross-turn passage deduplication omits duplicate text on second call
        p_row = {
            "passage_id": "P1", "doc_id": "D1", "title": "Doc 1", "document_kind": "event",
            "section": "body", "text": "Long passage text here.", "scores": {"rerank": 0.9},
            "retrieval_sources": ["vector"], "references": [{"doc_id": "D1"}],
        }
        p_res = ToolResult([p_row], Coverage({"query": "q"}, "passage", 1, 1, 1, "ok"),
                           {"vector_seeds": 1, "lexical_seeds": 0, "ppr_candidates": 1, "bridge_entities": []})
        obs1 = format_tool_observation("hipporag_search", p_res, already_shown_passage_ids=set())
        self.assertIn("text", obs1["rows"][0])
        obs2 = format_tool_observation("hipporag_search", p_res, already_shown_passage_ids={"P1"})
        self.assertNotIn("text", obs2["rows"][0])
        self.assertTrue(obs2["rows"][0]["already_shown"])

        # 3. Truncated hipporag_search passages are NOT added to shown_passage_ids, so document_passages returns full text
        long_body = ("A" * 600) + " caused by the Soviet boycott " + ("B" * 600)
        trunc_row = {
            "passage_id": "P_TRUNC", "doc_id": "D_TRUNC", "title": "1988 Foil", "document_kind": "event",
            "section": "body", "text": long_body, "scores": {"rerank": 0.95},
            "retrieval_sources": ["vector"], "references": [{"doc_id": "D_TRUNC"}],
        }
        other_rows = [
            {
                "passage_id": f"P_O{i}", "doc_id": f"D_O{i}", "title": f"Doc {i}", "document_kind": "event",
                "section": "body", "text": "X" * 1500, "scores": {"rerank": 0.5},
                "retrieval_sources": ["vector"], "references": [{"doc_id": f"D_O{i}"}],
            }
            for i in range(6)
        ]
        ev_trunc = MagicMock()
        ev_trunc.hipporag_search.return_value = ToolResult(
            [trunc_row, *other_rows],
            Coverage({"query": "Romankov"}, "passage", 7, 7, 7, "ok"),
            {"vector_seeds": 7, "lexical_seeds": 0, "ppr_candidates": 7, "bridge_entities": []},
        )
        ev_trunc.document_passages.return_value = ToolResult(
            [trunc_row],
            Coverage({"doc_id": "D_TRUNC"}, "passage", 1, 1, 1, "ok"),
            {"doc_id": "D_TRUNC"},
        )
        from round2.react_agent import EvidenceLedger
        agent_t, _ = self._make_agent([], evidence=ev_trunc)
        ledger = EvidenceLedger()
        obs_h, _, _ = agent_t._execute_tool_call("hipporag_search", '{"query":"Romankov"}', ledger)
        self.assertTrue(obs_h["rows"][0].get("text_truncated"))
        self.assertNotIn("P_TRUNC", ledger.shown_passage_ids)
        obs_d, _, _ = agent_t._execute_tool_call("document_passages", '{"doc_id":"D_TRUNC"}', ledger)
        self.assertIn("caused by the Soviet boycott", obs_d["rows"][0].get("text", ""))
        self.assertIn("P_TRUNC", ledger.shown_passage_ids)

        # 4. direct_view="film_filter" with release window returns titles+years and cites only matching films
        film_rows = [
            {"id": "F1", "doc_id": "D_F1", "name": "Splash", "release_raw": "1984-03-09", "runtime": 111,
             "country": "US", "language": "en", "credits": [{"person_id": "P_RH", "role": "director", "name": "Ron Howard", "state": "reported", "references": [{"doc_id": "D_F1"}]}],
             "money": [], "references": [{"doc_id": "D_F1"}]},
            {"id": "F2", "doc_id": "D_F2", "name": "Apollo 13", "release_raw": "1995-06-30", "runtime": 140,
             "country": "US", "language": "en", "credits": [{"person_id": "P_RH", "role": "director", "name": "Ron Howard", "state": "reported", "references": [{"doc_id": "D_F2"}]}],
             "money": [], "references": [{"doc_id": "D_F2"}]},
        ]
        f_cov = Coverage({"name_key": "ron howard", "role": "director"}, "film", 2, 2, 2, "ok")
        choice = try_direct_projection("films", ToolResult(film_rows, f_cov), filters={"direct_view": "film_filter", "released_to": 1994})
        self.assertIsNotNone(choice)
        self.assertEqual(choice.value, [{"title": "Splash", "year": 1984}])
        self.assertEqual(choice.citations, ("D_F1",))

        # 5. films(title=...) 0-row miss auto-attaches lexical indirect_film_mentions fallback
        st_empty = MagicMock()
        st_empty.films.return_value = ToolResult([], Coverage({"title": "Cocoon"}, "film", 0, 0, 0, "none"), {})
        ev_lex = MagicMock()
        ev_lex.search_passages.return_value = ToolResult(
            [{
                "passage_id": "P_COC", "doc_id": "Q487090", "title": "Daniel P. Hanley", "document_kind": "person",
                "section": "body", "text": "Films directed by Ron Howard: Cocoon (1985).",
                "scores": {}, "retrieval_sources": ["lexical"], "references": [{"doc_id": "Q487090"}],
            }],
            Coverage({"query": "Cocoon"}, "passage", 1, 1, 1, "ok"),
            {"lexical_seeds": 1},
        )
        agent_f, _ = self._make_agent([], structured=st_empty, evidence=ev_lex)
        ledger_f = EvidenceLedger()
        obs_f, _, _ = agent_f._execute_tool_call("films", '{"title":"Cocoon"}', ledger_f)
        self.assertIn("indirect_film_mentions", obs_f)
        self.assertIn("Q487090", ledger_f.registry.docs())
        self.assertTrue(ledger_f.has_evidence)


class AgentLoopTuningTests(unittest.TestCase):
    """v3.7.1: claimed status, answer-JSON repair, identical resubmission, time-policy grounding, fast path."""

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.trace = TraceRecorder("unit-tuning", self.dir / "requests.jsonl", max_graph_calls=10)
        self.cfg = ModelSettings("m", "https://example.invalid/v1", "k", 15, 10, 10, 0, 30, max_agent_turns=5)
        self.film = ToolResult(
            [{"id": "Q1", "doc_id": "Q1", "name": "Film A", "runtime": 120, "release_raw": "2001",
              "country": "India", "language": "Hindi", "credits": [], "money": [], "references": [{"doc_id": "Q1"}]}],
            Coverage({}, "film", 1, 1, 1, "fixture"),
        )

    def _agent(self, turns, *, structured=None, evidence=None, cfg=None):
        model = Model(cfg or self.cfg, self.trace)
        model.chat_turn = MagicMock(side_effect=turns)
        if structured is None:
            structured = MagicMock()
            structured.films.return_value = self.film
        return ReActAgent(None, self.trace, model, structured=structured, evidence=evidence or MagicMock()), model

    @staticmethod
    def _steps(ans, tool):
        return [s for s in ans["trace"] if s["tool"] == tool]

    def test_claimed_not_in_corpus_stands_beside_an_established_premise(self):
        evidence = MagicMock()
        evidence.hipporag_search.return_value = ToolResult(
            [{"passage_id": "P1", "doc_id": "D1", "title": "Entry list", "document_kind": "event", "section": "body",
              "text": "2 registered athletes did not start; the list does not name them.",
              "references": [{"doc_id": "D1"}]}],
            Coverage({"query": "q"}, "passage", 1, 1, 1, "ok"),
            {"vector_seeds": 1, "lexical_seeds": 0, "ppr_candidates": 1, "bridge_entities": []},
        )
        agent, model = self._agent([
            _turn(_tool_call("h1", "hipporag_search", {"query": "registered did not start"})),
            _turn(_tool_call("s1", "submit_answer", {
                "status": "not_in_corpus", "answer": "The corpus does not name them.", "explanation": "Unnamed.",
                "requested_items": [
                    {"item": "Names of the two non-starters", "kind": "fact", "established": False, "value": None,
                     "support": ["o1.1"]},
                    {"item": "Number of non-starters", "kind": "fact", "established": True, "value": "2",
                     "support": ["o1.1"]},
                ],
            })),
        ], evidence=evidence)
        ans = agent.answer("Which two athletes registered but did not start?")
        self.assertEqual((ans["status"], model.chat_turn.call_count), ("not_in_corpus", 2))
        self.assertEqual(ans["citations"], ["D1"])
        step, = self._steps(ans, "validate_answer")
        # v4 Phase 3: the count restates the question's own "two", so it is demoted to context and the
        # derived status follows the only real asked item (unestablished).
        self.assertEqual((step["claimed_status"], step["derived_status"], step["status"]),
                         ("not_in_corpus", "not_in_corpus", "not_in_corpus"))
        self.assertEqual(step["demoted_premise"], ["Number of non-starters"])
        self.assertFalse(self._steps(ans, "submit_rejected"))

    def test_claimed_answer_without_established_asked_item_takes_derived_status(self):
        evidence = MagicMock()
        evidence.hipporag_search.return_value = ToolResult([], Coverage({"query": "q"}, "passage", 0, 0, 0, "empty"))
        agent, _ = self._agent([
            _turn(_tool_call("f1", "films", {"title": "Film A"})),
            _turn(_tool_call("h1", "hipporag_search", {"query": "Film A camera"})),
            _turn(_tool_call("s1", "submit_answer", {
                "status": "partial", "answer": "Unknown.", "explanation": "No camera.",
                "requested_items": [{"item": "Camera", "kind": "fact", "established": False, "value": None,
                                     "support": []}],
            })),
        ], evidence=evidence)
        ans = agent.answer("What camera shot Film A?")
        self.assertEqual(ans["status"], "not_in_corpus")

    def test_dropped_items_make_the_status_conservative(self):
        cfg = replace(self.cfg, max_agent_turns=2)
        agent, _ = self._agent([
            _turn(_tool_call("f1", "films", {"title": "Film A"})),
            _turn(_tool_call("s1", "submit_answer", {
                "status": "not_in_corpus", "answer": "Runtime 120.", "explanation": "Runtime only.",
                "requested_items": [
                    {"item": "Runtime", "kind": "fact", "established": True, "value": 120, "support": ["o1.1"]},
                    {"item": "Camera", "kind": "fact", "established": True, "value": "Arriflex", "support": ["o1.1"]},
                ],
            })),
        ], cfg=cfg)
        ans = agent.answer("Runtime and camera of Film A?")
        # derived 'partial' (one established item survived): never contradict a surviving fact with 'not_in_corpus'.
        self.assertEqual(ans["status"], "partial")
        step, = self._steps(ans, "validate_answer")
        self.assertTrue(step["final"] and step["rebuilt"])

    def test_unparsable_answer_value_is_blanked_and_rebuilt_from_items(self):
        items = json.dumps([{"item": "Runtime", "kind": "fact", "established": True, "value": 120,
                             "support": ["o1.1"]}])
        raw = ('{"status": "answered", "answer": 120 minutes (per the film record), "explanation": "From Q1.", '
               f'"requested_items": {items}}}')
        agent, model = self._agent([
            _turn(_tool_call("f1", "films", {"title": "Film A"})),
            _turn(ToolCall(id="s1", name="submit_answer", arguments_raw=raw)),
        ])
        ans = agent.answer("What is the runtime of Film A?")
        self.assertEqual((ans["status"], ans["answer"], ans["citations"]), ("answered", 120, ["Q1"]))
        self.assertEqual(model.chat_turn.call_count, 2)
        step, = self._steps(ans, "validate_answer")
        self.assertTrue(step["answer_unparsed"])
        self.assertEqual(step["answer_unparsed_span"], "120 minutes (per the film record)")

    def test_unrepairable_submit_json_logs_the_raw_arguments(self):
        raw = '{"status": "answered", "answer": 120 minutes'
        ok = {"status": "answered", "answer": "120", "explanation": "From Q1.",
              "requested_items": [{"item": "Runtime", "kind": "fact", "established": True, "value": 120,
                                   "support": ["o1.1"]}]}
        agent, _ = self._agent([
            _turn(_tool_call("f1", "films", {"title": "Film A"})),
            _turn(ToolCall(id="s1", name="submit_answer", arguments_raw=raw)),
            _turn(_tool_call("s2", "submit_answer", ok)),
        ])
        ans = agent.answer("What is the runtime of Film A?")
        self.assertEqual(ans["status"], "answered")
        rejected, = self._steps(ans, "submit_rejected")
        self.assertTrue(rejected["reason"].startswith("Invalid JSON for submit_answer"))
        self.assertEqual(rejected["arguments_head"], raw)

    def test_identical_resubmission_is_the_final_chance(self):
        bad = _tool_call("s1", "submit_answer", {
            "status": "answered", "answer": "John Doe directed it.", "explanation": "Bad.",
            "requested_items": [
                {"item": "Runtime", "kind": "fact", "established": True, "value": 120, "support": ["o1.1"]},
                {"item": "Director", "kind": "fact", "established": True, "value": "John Doe", "support": ["o1.1"]},
            ],
        })
        agent, model = self._agent([_turn(_tool_call("f1", "films", {"title": "Film A"})), _turn(bad), _turn(bad)])
        ans = agent.answer("Runtime and director of Film A?")
        self.assertEqual(model.chat_turn.call_count, 3)
        self.assertEqual(ans["status"], "partial")
        self.assertEqual([s["final"] for s in self._steps(ans, "validate_answer")], [False, True])

    def test_time_policy_needs_its_year_in_the_question_or_the_evidence(self):
        evidence = MagicMock()
        evidence.time_policy = None
        evidence.hipporag_search.return_value = ToolResult(
            [{"passage_id": "P1", "doc_id": "D1", "title": "Blog", "document_kind": "event", "section": "body",
              "text": "Posted July 25, 2028: the jury result stands.", "references": [{"doc_id": "D1"}]}],
            Coverage({"query": "q"}, "passage", 1, 1, 1, "ok"),
            {"vector_seeds": 1, "lexical_seeds": 0, "ppr_candidates": 1, "bridge_entities": []},
        )
        evidence.get_claim_ledger.return_value = ToolResult(
            [], Coverage({}, "claim", 0, 0, 0, "fixture"),
            {"mode": "known_by", "at": "2024-07-24T23:59:59+00:00", "verdicts": [], "events": [], "people": [],
             "documents": []},
        )
        agent, _ = self._agent([], evidence=evidence)
        question = "A blog published on July 24 lists her third. Does that supersede the jury's result?"

        ledger = agent._new_ledger(question)
        refused = agent._set_policy('{"mode":"known_by","at":"2024-07-24T23:59:59+00:00"}', ledger, [])
        self.assertIn("names no instant in 2024", refused["error"])
        self.assertIsNone(ledger.policy)
        # A dated ledger call with an ungrounded instant is refused before it runs, sets no policy,
        # and leaves nothing that could ground a later policy.
        obs, _, _ = agent._execute_tool_call(
            "get_claim_ledger", json.dumps({"doc_ids": ["D1"], "mode": "known_by", "at": "2024-07-24T23:59:59+00:00"}),
            ledger)
        self.assertIsNone(ledger.policy)
        self.assertIn("2024", obs["error"])
        evidence.get_claim_ledger.assert_not_called()
        self.assertIn("error", agent._set_policy('{"mode":"known_by","at":"2024-07-24T23:59:59+00:00"}', ledger, []))
        # Once the evidence shows a 2028 date, a 2028 instant is grounded.
        agent._execute_tool_call("hipporag_search", json.dumps({"query": "blog jury"}), ledger)
        installed = agent._set_policy('{"mode":"known_by","at":"2028-07-25T06:59:59+00:00"}', ledger, [])
        self.assertNotIn("error", installed)
        self.assertEqual(ledger.policy.at[:4], "2028")
        errors = [s for s in self.trace.steps if s["tool"] == "tool_error" and s.get("error") == "UngroundedInstant"]
        self.assertEqual([bool(s.get("implicit")) for s in errors], [False, True, False])

        dated = agent._new_ledger("As of July 2, 2028, what was the venue?")
        self.assertNotIn("error", agent._set_policy('{"mode":"known_by","at":"2028-07-02T00:00:00+00:00"}', dated, []))
        self.assertIsNotNone(dated.policy)

    def test_fast_path_runs_after_a_failed_first_call(self):
        film_rows = [
            {"id": "F1", "doc_id": "D_F1", "name": "Splash", "release_raw": "1984-03-09", "runtime": 111,
             "country": "US", "language": "en",
             "credits": [{"person_id": "P_RH", "role": "director", "name": "Ron Howard", "state": "reported",
                          "references": [{"doc_id": "D_F1"}]}],
             "money": [], "references": [{"doc_id": "D_F1"}]},
            {"id": "F2", "doc_id": "D_F2", "name": "Apollo 13", "release_raw": "1995-06-30", "runtime": 140,
             "country": "US", "language": "en",
             "credits": [{"person_id": "P_RH", "role": "director", "name": "Ron Howard", "state": "reported",
                          "references": [{"doc_id": "D_F2"}]}],
             "money": [], "references": [{"doc_id": "D_F2"}]},
        ]
        result = ToolResult(film_rows, Coverage({"name_key": "ron howard", "role": "director"}, "film", 2, 2, 2, "ok"))
        structured = MagicMock()
        structured.films.side_effect = lambda **_: self.trace.graph_call(
            "round2_films", {}, lambda: result, row_count=lambda r: len(r.rows))
        good = {"person_name": "Ron Howard", "role": "director", "released_to": 1994,
                "outputs": ["film_filter"], "asks": ["Ron Howard films released by 1994, with years"]}
        agent, model = self._agent([
            _turn(_tool_call("bad", "films", {**good, "bogus_argument": 1})),
            _turn(_tool_call("good", "films", good)),
        ], structured=structured)
        model.ask = MagicMock(return_value={"requirements": [
            {"request": "films directed by Ron Howard released by 1994", "attribute": "", "output": "film_filter", "field": ""}]})
        ans = agent.answer("Which films directed by Ron Howard were released by 1994?")
        self.assertEqual(model.chat_turn.call_count, 2)
        self.assertEqual(model.ask.call_count, 1)
        self.assertEqual((ans["status"], ans["answer"]), ("answered", [{"title": "Splash", "year": 1984}]))
        error, = self._steps(ans, "tool_error")
        self.assertIn("bogus_argument", error["message"])
        self.assertEqual(self._steps(ans, "verify_answer")[0]["turns"], 2)
