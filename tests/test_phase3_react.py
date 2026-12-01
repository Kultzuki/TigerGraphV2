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
from round2.model import AgentError, ChatTurnResult, Model, ModelSettings, ToolCall
from round2.react_agent import ReActAgent
from round2.runner import run_questions
from round2.tool_results import Coverage, Gap, ToolResult
from round2.tool_schemas import (
    ALL_TOOLS,
    SUBMIT_ANSWER_TOOL,
    TIGERGRAPH_TOOL_NAMES,
    canonical_tool_call,
    format_tool_observation,
)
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
        with patch("round2.model.requests.post", side_effect=[ds_resp, oai_resp]):
            model.chat_turn("t1", [{"role": "user", "content": "q"}], ALL_TOOLS)
            model.chat_turn("t2", [{"role": "user", "content": "q"}], ALL_TOOLS)
        self.assertEqual(self.trace.steps[0]["cache_hit_tokens"], 800)
        self.assertEqual(self.trace.steps[1]["cache_hit_tokens"], 300)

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
        with patch("round2.model.requests.post", return_value=resp) as post:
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
        with patch("round2.model.requests.post", side_effect=[rate, ok]), patch("round2.model.sleep") as slp:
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
        with patch("round2.model.requests.post", return_value=bad_think):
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
        with patch("round2.model.requests.post", return_value=ok):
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
        with patch("round2.model.requests.post", side_effect=[wrong, right]):
            res = model.chat_turn(
                "agent_turn_final",
                [{"role": "user", "content": "q"}],
                ALL_TOOLS,
                tool_choice={"type": "function", "function": {"name": "submit_answer"}},
            )
        self.assertEqual(res.tool_calls[0].name, "submit_answer")
        self.assertEqual(self.trace.steps[0]["error"], "InvalidDecision")
        self.assertEqual(sum(s["input_tokens"] for s in self.trace.steps), 22)


class ToolSchemasAndFormattersTests(unittest.TestCase):
    def test_all_17_tigergraph_tools_and_submit_registered(self):
        self.assertEqual(len(TIGERGRAPH_TOOL_NAMES), 17)
        names = [t["function"]["name"] for t in ALL_TOOLS]
        self.assertEqual(len(names), 18)
        self.assertEqual(len(set(names)), 18)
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
            _turn(_tool_call("s0", "submit_answer", {"status": "answered", "answer": 195, "explanation": "mem", "citations": ["Q1759650"]})),
            _turn(_tool_call("t1", "films", {"title": "Swades"})),
            _turn(_tool_call("s1", "submit_answer", {"status": "answered", "answer": 195, "explanation": "fake", "citations": ["FAKE-DOC"]})),
            _turn(_tool_call("s2", "submit_answer", {"status": "answered", "answer": 195, "explanation": "From Q1759650.", "citations": ["Q1759650"]})),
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
            })),
        ]
        agent, _ = self._make_agent(turns, structured=structured)
        ans = agent.answer("Who preceded Matt Blunt and who preceded him?")
        self.assertEqual(structured.office_succession.call_count, 2)
        self.assertEqual(ans["citations"], ["D-BLUNT", "D-HOLDEN"])

    def test_invalid_tool_args_self_corrects_but_graph_error_propagates(self):
        structured = MagicMock()
        structured.events.return_value = ToolResult([], Coverage({}, "event", 0, 0, 0, "empty"))
        turns = [
            _turn(_tool_call("bad", "events", {"relative_edition": "next", "year": 2024})),
            _turn(_tool_call("good", "events", {"year": 2028})),
            _turn(_tool_call("s1", "submit_answer", {"status": "not_in_corpus", "answer": "Not found.", "explanation": "No matching events.", "citations": []})),
        ]
        agent, _ = self._make_agent(turns, structured=structured)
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
            _turn(_tool_call("s1", "submit_answer", {"status": "not_in_corpus", "answer": None, "explanation": "Empty.", "citations": []})),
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
            _turn(_tool_call("s_ok", "submit_answer", {"status": "not_in_corpus", "answer": "Empty.", "explanation": "Empty.", "citations": []})),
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
                            "arguments": '{"status":"answered","answer":195,"explanation":"Swades has runtime 195 minutes.","citations":["Q1759650"],"evidence_claims":[{"fact":"Runtime of Swades","supported":true,"doc_ids":["Q1759650"]}]}',
                        }}],
                    }}],
                }
            return resp

        def fake_installed_query(query, params, timeout=30000):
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
            patch("round2.model.requests.post", side_effect=fake_post),
        ):
            meta = run_questions(MagicMock(graph="Round2V3"), q_file, a_file)

        inputs, rows, failure, manifest = validate_run(Path(meta["metadata"]), corpus)
        self.assertIsNone(failure)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["answer"], 195)
        self.assertEqual(rows[0]["input_tokens"], 130)
        self.assertEqual(rows[0]["output_tokens"], 40)
        self.assertEqual(manifest["agent"], "v3_react")
        self.assertEqual(manifest["cache_hit_tokens"], 80)
        self.assertEqual(manifest["cache_miss_tokens"], 50)
        self.assertAlmostEqual(manifest["cache_hit_rate_pct"], 61.54, places=2)
        self.assertGreater(manifest["estimated_cost_usd"], 0.0)
