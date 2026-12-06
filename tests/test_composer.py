"""v4 Phase 3: the composer after turn 1, repeated fast-path outputs, and the prompts module.

Offline: a scripted model records every request, and fake structured tools return fixture rows.
"""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock

from round2 import prompts, react_agent
from round2.answer_views import try_direct_projection
from round2.composer import (
    COMPOSER_EVIDENCE_CHARS,
    cap_observations,
    compose_payload,
    compose_tool,
)
from round2.ledger import EvidenceLedger, _dumps
from round2.model import ChatTurnResult, ModelSettings, ToolCall
from round2.prompts import COMPOSER_PROMPT
from round2.react_agent import ReActAgent
from round2.tool_results import Coverage, ToolResult, extrema
from round2.tool_schemas import ALL_TOOLS, SUBMIT_ANSWER_TOOL, TIGERGRAPH_TOOLS
from round2.trace import TraceRecorder

FORCED = {"type": "function", "function": {"name": "submit_answer"}}
QUESTION = "What is the runtime of Film A?"


class ScriptedModel:
    """Replays (tool name, arguments) per chat turn and records each request."""

    def __init__(self, trace, settings, turns, *, reviews=()):
        self.trace = trace
        self.settings = settings
        self.turns = list(turns)
        self.reviews = list(reviews)
        self.calls = 0
        self.requests: list[dict] = []

    def chat_turn(self, step, messages, tools, *, tool_choice="auto", max_tokens=None):
        if self.calls >= self.settings.max_model_calls:
            raise AssertionError("model budget exceeded")
        self.calls += 1
        self.requests.append({"step": step, "messages": copy.deepcopy(messages), "tools": copy.deepcopy(tools),
                              "tool_choice": tool_choice, "max_tokens": max_tokens})
        with self.trace.llm_call(step) as usage:
            usage.report(100, 10)
        if not self.turns:
            raise AssertionError(f"{step}: no scripted turn left")
        name, args = self.turns.pop(0)
        call = ToolCall(f"c{self.calls}", name, json.dumps(args))
        raw = {"role": "assistant", "content": "", "tool_calls": [
            {"id": call.id, "type": "function", "function": {"name": name, "arguments": call.arguments_raw}}]}
        return ChatTurnResult("", (call,), "tool_calls", raw)

    def ask(self, name, instructions, data, schema, check=None, *, max_tokens=None):
        self.calls += 1
        with self.trace.llm_call(name) as usage:
            usage.report(7, 3)
        return self.reviews.pop(0)


def submit(items, *, status="answered", **extra):
    return ("submit_answer", {"status": status, "answer": "see items", "explanation": "From the film record.",
                              "requested_items": items, **extra})


def runtime(value=120, refs=("o1.1",)):
    return {"item": "Runtime", "kind": "fact", "established": True, "value": value, "support": list(refs)}


FILMS_CALL = ("films", {"title": "Film A"})
GOOD = submit([runtime()])
BAD = submit([runtime(999)])
FILMS_CALL_2 = ("films", {"film_id": "Q1"})
GOOD_COMPOSE = GOOD


class ComposerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.film = ToolResult(
            [{"id": "Q1", "doc_id": "Q1", "name": "Film A", "runtime": 120, "release_raw": "2001",
              "country": "India", "language": "Hindi", "credits": [], "money": [], "references": [{"doc_id": "Q1"}]}],
            Coverage({}, "film", 1, 1, 1, "fixture"),
        )

    def run_agent(self, turns, *, composer=True, max_model_calls=15, evidence=None, question=QUESTION):
        trace = TraceRecorder("composer", self.dir / "requests.jsonl", max_graph_calls=10)
        cfg = ModelSettings("m", "https://example.invalid/v1", "k", max_model_calls, 10, 10, 0, 30,
                            max_agent_turns=5, composer=composer)
        model = ScriptedModel(trace, cfg, turns)
        structured = MagicMock()
        structured.films.return_value = self.film
        agent = ReActAgent(None, trace, model, structured=structured, evidence=evidence or MagicMock())
        answer = agent.answer(question)
        self.assertEqual(model.turns, [], "every scripted turn is used")
        llm = [s for s in answer["trace"] if "input_tokens" in s]
        self.assertEqual(answer["input_tokens"], sum(s["input_tokens"] for s in llm))
        self.assertEqual(answer["output_tokens"], sum(s["output_tokens"] for s in llm))
        return answer, model

    @staticmethod
    def steps(answer, tool):
        return [s for s in answer["trace"] if s["tool"] == tool]

    def assert_compose_request(self, request):
        self.assertEqual(request["step"], "compose")
        self.assertEqual(request["tools"], [compose_tool()])
        self.assertEqual((request["tool_choice"], request["max_tokens"]), (FORCED, 1200))
        system, user = request["messages"][:2]
        self.assertEqual(system, {"role": "system", "content": COMPOSER_PROMPT})
        self.assertEqual(user["role"], "user")
        # No retrieval tool schema reaches the composer, in its tools or its messages.
        text = json.dumps(request["messages"])
        for tool in TIGERGRAPH_TOOLS:
            self.assertNotIn(tool["function"]["description"], text)
        self.assertNotIn('"parameters"', text)
        return json.loads(user["content"])

    def test_compose_tool_adds_needs_to_the_current_submit_schema(self):
        tool = compose_tool()
        props = tool["function"]["parameters"]["properties"]
        self.assertEqual(props["needs"]["items"]["required"], ["what", "why"])
        self.assertNotIn("needs", SUBMIT_ANSWER_TOOL["function"]["parameters"]["properties"])
        # The composer writes no free-text answer: code renders it from the validated items.
        self.assertNotIn("answer", props)
        self.assertNotIn("answer", tool["function"]["parameters"]["required"])
        del props["needs"]
        expected = SUBMIT_ANSWER_TOOL["function"]["parameters"]
        self.assertEqual(set(props), set(expected["properties"]) - {"answer"})
        self.assertEqual(tool["function"]["name"], SUBMIT_ANSWER_TOOL["function"]["name"])

    def test_accepted_composition_replaces_the_second_react_turn(self):
        answer, model = self.run_agent([FILMS_CALL, GOOD])
        self.assertEqual([r["step"] for r in model.requests], ["agent_turn_1", "compose"])
        payload = self.assert_compose_request(model.requests[1])
        self.assertEqual(len(model.requests[1]["messages"]), 2)
        self.assertEqual(payload["question"], QUESTION)
        self.assertNotIn("asks", payload)
        self.assertNotIn("time_policy", payload)
        self.assertEqual(payload["notes"], [])
        self.assertEqual(payload["observations"][0]["rows"][0]["ref"], "o1.1")
        self.assertEqual((answer["status"], answer["answer"], answer["citations"]), ("answered", 120, ["Q1"]))
        self.assertEqual(self.steps(answer, "verify_answer")[0]["turns"], 1)
        self.assertFalse(self.steps(answer, "escalate_react"))

    def test_payload_carries_the_tool_messages_and_turn_one_asks(self):
        call = ("films", {"title": "Film A", "outputs": ["film_filter"], "asks": ["runtime"]})
        answer, model = self.run_agent([call, GOOD])
        payload = self.assert_compose_request(model.requests[1])
        self.assertEqual(payload["asks"], ["runtime"])
        # The fast path declined (no graph call ran), so the rows went to the tool message.
        self.assertEqual(answer["status"], "answered")

    def test_rejected_then_accepted_keeps_the_prefix(self):
        answer, model = self.run_agent([FILMS_CALL, BAD, GOOD])
        self.assertEqual([r["step"] for r in model.requests], ["agent_turn_1", "compose", "compose"])
        first, retry = model.requests[1], model.requests[2]
        self.assert_compose_request(retry)
        self.assertEqual(retry["messages"][:2], first["messages"])
        self.assertEqual(retry["messages"][2]["role"], "assistant")
        self.assertEqual(retry["messages"][3]["role"], "tool")
        self.assertEqual(retry["messages"][3]["tool_call_id"], retry["messages"][2]["tool_calls"][0]["id"])
        self.assertTrue(retry["messages"][3]["content"].startswith("Validation failed; fix and resubmit:\n"))
        rejected, = self.steps(answer, "compose_rejected")
        self.assertIn("item 1", rejected["reason"])
        self.assertEqual((answer["status"], answer["answer"]), ("answered", 120))
        self.assertEqual([s["tool"] for s in answer["trace"] if "input_tokens" in s],
                         ["agent_turn_1", "compose", "compose"])

    def test_needs_falls_back_to_an_unchanged_react_turn_two(self):
        needs = [{"what": "the film's runtime source", "why": "not shown"}]
        answer, model = self.run_agent([FILMS_CALL, submit([runtime()], needs=needs), GOOD])
        self.assertEqual([r["step"] for r in model.requests], ["agent_turn_1", "compose", "agent_turn_2"])
        escalated, = self.steps(answer, "escalate_react")
        self.assertEqual(escalated["needs"], needs)
        self.assertEqual(answer["status"], "answered")
        # Turn 2 is the request today's loop sends: same messages and tools as with the composer off.
        _, plain = self.run_agent([FILMS_CALL, GOOD], composer=False)
        self.assertEqual(model.requests[2], plain.requests[1])
        self.assertEqual(model.requests[2]["tools"], ALL_TOOLS)
        # The composer saw the observation exactly as the turn-1 tool message carries it.
        payload = self.assert_compose_request(model.requests[1])
        tool_msg = model.requests[2]["messages"][-1]
        self.assertEqual(tool_msg["role"], "tool")
        self.assertEqual(payload["observations"], [json.loads(tool_msg["content"])])

    def test_a_repair_round_is_composed_again(self):
        import round2.react_agent as agent_module
        self.addCleanup(setattr, agent_module, "MAX_REPAIRS", agent_module.MAX_REPAIRS)
        agent_module.MAX_REPAIRS = 2
        needs = [{"what": "the film's runtime source", "why": "not shown"}]
        answer, model = self.run_agent([FILMS_CALL, submit([runtime()], needs=needs), FILMS_CALL_2, GOOD_COMPOSE])
        self.assertEqual([r["step"] for r in model.requests], ["agent_turn_1", "compose", "agent_turn_2", "compose"])
        self.assertEqual(answer["status"], "answered")

    def test_twice_rejected_falls_back(self):
        answer, model = self.run_agent([FILMS_CALL, BAD, BAD, GOOD])
        self.assertEqual([r["step"] for r in model.requests],
                         ["agent_turn_1", "compose", "compose", "agent_turn_2"])
        # The second composition is validated as final; with its asked item unsupported it does not
        # settle, and the loop continues with what was missing.
        self.assertEqual(len(self.steps(answer, "compose_rejected")), 1)
        self.assertTrue(self.steps(answer, "escalate_react")[0]["reason"].startswith("composer derived"))
        # The failed compositions do not use up the loop's validation retries.
        self.assertEqual([s["final"] for s in self.steps(answer, "validate_answer")], [False, True, False])
        self.assertEqual(model.requests[-1]["messages"][-1]["role"], "user")
        self.assertEqual(answer["status"], "answered")

    def test_not_in_corpus_from_the_composer_goes_back_to_the_loop(self):
        # A narrow not_in_corpus is not settled by the composer: the ReAct loop retrieves further.
        absent = submit([{"item": "Camera", "kind": "fact", "established": False, "value": None, "support": []}],
                        status="not_in_corpus")
        answer, model = self.run_agent([FILMS_CALL, absent, GOOD])
        self.assertEqual([r["step"] for r in model.requests], ["agent_turn_1", "compose", "agent_turn_2"])
        self.assertFalse(self.steps(answer, "absence_check"))
        self.assertEqual(self.steps(answer, "escalate_react")[0]["reason"],
                         "not_in_corpus needs a corpus-wide search")

    def test_composer_off_reproduces_the_react_flow(self):
        answer, model = self.run_agent([FILMS_CALL, GOOD], composer=False)
        self.assertEqual([r["step"] for r in model.requests], ["agent_turn_1", "agent_turn_2"])
        first, second = model.requests
        self.assertEqual(first["tools"], ALL_TOOLS)
        self.assertEqual(second["tools"], ALL_TOOLS)
        self.assertEqual(second["messages"][:2], first["messages"])
        self.assertEqual([m["role"] for m in second["messages"]], ["system", "user", "assistant", "tool"])
        self.assertFalse(self.steps(answer, "escalate_react"))
        self.assertEqual(self.steps(answer, "verify_answer")[0]["turns"], 2)
        # The same script with the composer on sends the same first request.
        _, composed = self.run_agent([FILMS_CALL, GOOD])
        self.assertEqual(composed.requests[0], first)

    def test_too_few_model_calls_skip_the_composer(self):
        _, model = self.run_agent([FILMS_CALL, GOOD], max_model_calls=4)
        self.assertEqual([r["step"] for r in model.requests], ["agent_turn_1", "agent_turn_2"])

    def test_evidence_cap_truncates_rows_and_keeps_refs(self):
        small = {"tool": "films", "rows": [{"ref": "o1.1", "name": "Film A"}]}
        big = {"tool": "hipporag_search", "summary_ref": "o2.s",
               "rows": [{"ref": f"o2.{i}", "text": "x" * 200} for i in range(1, 200)]}
        later = {"tool": "films", "rows": [{"ref": "o3.1"}]}
        shown = [("o1", small), ("o2", big), ("o3", later), ("", {"error": "bad args"})]
        capped = cap_observations(shown, 3000)
        self.assertLessEqual(len(_dumps(capped)), 3000)
        self.assertEqual(capped[0], small)
        self.assertTrue(capped[1]["rows_truncated"])
        kept = [r["ref"] for r in capped[1]["rows"]]
        self.assertTrue(kept)
        self.assertEqual(kept, [f"o2.{i}" for i in range(1, len(kept) + 1)])
        self.assertEqual(capped[1]["summary_ref"], "o2.s")
        self.assertEqual(capped[2:], [{"ref_prefix": "o3", "omitted": True}, {"omitted": True}])
        self.assertEqual(cap_observations(shown[:1], 3000), [small])
        # The payload applies the default cap. The first observation is never cut (it is whole even
        # alone over the cap); a later one that crosses the cap is.
        rows = [{"ref": f"o2.{i}", "text": "y" * 300} for i in range(1, 400)]
        huge = [("o1", small), ("o2", {"rows": rows})]
        payload = json.loads(compose_payload("q", [], EvidenceLedger(question="q"), huge))
        self.assertLessEqual(len(_dumps(payload["observations"])), COMPOSER_EVIDENCE_CHARS)
        self.assertTrue(payload["observations"][1]["rows_truncated"])
        first = json.loads(compose_payload("q", [], EvidenceLedger(question="q"), huge[1:]))
        self.assertEqual(first["observations"], [{"rows": rows}])


class RepeatedOutputTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        rows = [{"noc_code": noc, "count": count, "references": [{"doc_id": doc}]}
                for noc, count, doc in (("GBR", 4, "D1"), ("FRA", 2, "D3"), ("ITA", 1, "D4"))]
        self.result = ToolResult(rows, Coverage({}, "event", 3, 3, len(rows), "fixture"),
                                 {"extrema": extrema(rows, key="noc_code", value="count", established=True)})

    def run_fast_path(self, outputs, *, composer=True):
        trace = TraceRecorder("repeat", self.dir / "requests.jsonl", max_graph_calls=10)
        cfg = ModelSettings("m", "https://example.invalid/v1", "k", 15, 10, 10, 0, 30, max_agent_turns=5,
                            composer=composer)
        call = ("olympic_medals", {"mode": "counts", "sport": "rowing", "outputs": outputs,
                                   "asks": ["nation with the most medals", "how many medals it won"]})
        review = {"requirements": [{"request": "which nation won the most", "attribute": "", "output": "maximum", "field": ""},
                                   {"request": "how many it won", "attribute": "", "output": "maximum", "field": ""}]}
        model = ScriptedModel(trace, cfg, [call], reviews=[review])
        structured = MagicMock()
        structured.medal_counts.side_effect = lambda **_: trace.graph_call(
            "round2_medal_counts", {}, lambda: self.result, row_count=lambda r: len(r.rows))
        return ReActAgent(None, trace, model, structured=structured, evidence=MagicMock()).answer("q"), model

    def test_two_asks_answered_by_one_maximum(self):
        choice = try_direct_projection("medal_counts", self.result, filters={"direct_view": "maximum"})
        for outputs in (["maximum", "maximum"], ["maximum"]):
            with self.subTest(outputs=outputs):
                answer, model = self.run_fast_path(outputs)
                self.assertEqual([r["step"] for r in model.requests], ["agent_turn_1"])
                self.assertEqual(answer["status"], "answered")
                self.assertEqual(answer["answer"], getattr(choice, "rendered", choice.value))
                self.assertEqual(answer["citations"], ["D1"])
                step, = [s for s in answer["trace"] if s["tool"] == "direct_projection"]
                self.assertTrue(step["passed"])
                self.assertEqual(step["view"], "maximum")
                self.assertEqual(step["outputs"], ["maximum", "maximum"])
                self.assertIn("answers: nation with the most medals, how many medals it won",
                              answer["explanation"])
                self.assertEqual(answer["explanation"].count(choice.label[1:]), 1)

    def test_output_count_mismatch_still_declines(self):
        trace = TraceRecorder("repeat", self.dir / "r.jsonl", max_graph_calls=10)
        from round2.projection import direct_answer

        trace.graph_call("q", {}, lambda: [])
        obs: dict = {"tool": "olympic_medals", "rows": []}
        extra = {"outputs": ["maximum", "minimum"], "asks": ["a", "b", "c"], "projection_method": "medal_counts"}
        self.assertIsNone(direct_answer("olympic_medals", self.result, extra, obs, EvidenceLedger(question="q"),
                                        trace=trace, model=MagicMock()))
        self.assertIn("no output computes asked ['c']", obs["fast_path_note"])


class PromptModuleTests(unittest.TestCase):
    def test_prompts_are_re_exported(self):
        self.assertIs(react_agent.SYSTEM_PROMPT, prompts.SYSTEM_PROMPT)
        self.assertIs(react_agent.COMPOSER_PROMPT, prompts.COMPOSER_PROMPT)
        self.assertIn('["maximum","maximum"]', prompts.SYSTEM_PROMPT)
        self.assertIn("`needs`", prompts.COMPOSER_PROMPT)
        self.assertLess(len(prompts.COMPOSER_PROMPT) / 4, 1000)


if __name__ == "__main__":
    unittest.main()
