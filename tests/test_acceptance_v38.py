"""Acceptance cases for grounding, time policy, coverage review, recovery and aggregation.

Every case uses synthetic or corpus-shaped fixtures. A miniature wire-format TigerGraph replaces the
live graph, and a scripted model replaces the provider, so the agent's own validators decide.
"""

from __future__ import annotations

import json
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock

from round2.claim_resolution import resolve_ledger
from round2.corpus import stable_id
from round2.evidence_tools import EvidenceTools
from round2.model import AgentError, ChatTurnResult, ToolCall
from round2.react_agent import ReActAgent
from round2.tables import inspect_tables_from_passages
from round2.tool_results import Coverage, Gap, ToolResult
from round2.tool_schemas import format_tool_observation
from round2.tools import CorpusCatalog, EventScope
from round2.trace import TraceRecorder


def vertex(vid, **attrs):
    return {"v_id": vid, "attributes": attrs}


def passage_vertex(doc, text):
    return vertex(stable_id(doc, 0, len(text)), doc_id=doc, start_offset=0, end_offset=len(text), text=text,
                  section="body")


def ts(value: str) -> int:
    return int(datetime.fromisoformat(value).timestamp())


class FixtureGraph:
    """A miniature wire-format TigerGraph: document passages, paged events and a claim ledger."""

    def __init__(self, texts=None, events=None, claims=None):
        self.texts = texts or {}
        self.events = events or []
        self.claims = claims or []
        self.calls = []

    def runInstalledQuery(self, query, params, timeout=None):
        self.calls.append((query, params))
        if query == "round2_document_passages":
            doc = params["source_doc"][0]
            text = self.texts[doc]
            return [{"rows": [passage_vertex(doc, text)],
                     "documents": [vertex(doc, title=doc, kind="source_record", character_count=len(text))]}]
        if query == "round2_events":
            start = params["page_offset"]
            page = self.events[start:start + params["page_size"]]
            events, series, records = [], [], []
            for number, (label, nations, venue) in enumerate(page, start):
                eid, sid, doc = f"event-{number}", f"series-{number}", f"doc-{number}"
                events.append(vertex(eid, games_id="2024-summer", series_id=sid, claim_count=0))
                series.append(vertex(sid, event_name=label.lower(), sport="rowing", discipline="", gender="mixed",
                                     event_format="team"))
                records.append(vertex(doc, doc_id=doc, event_id=eid, source_label=label, venue=venue,
                                      date_raw="July 8", winning_value="", nations=nations,
                                      nations_state="missing" if nations is None else "reported",
                                      teams=None, teams_state="missing", competitors=None,
                                      competitors_state="missing", competitors_secondary=-1,
                                      competitors_unit="competitors", teams_unit="team"))
            return [{"rows": events, "series": series, "records": records, "matched": len(self.events),
                     "fields": []}]
        if query == "tg_claim_ledger":
            cutoff = params["known_cutoff"]
            rows = [c for c in self.claims if cutoff < 0 or c["published_epoch"] <= cutoff]
            claims, passages, docs = [], [], []
            for c in rows:
                text = self.texts[c["doc_id"]]
                passage = passage_vertex(c["doc_id"], text)
                if all(p["v_id"] != passage["v_id"] for p in passages):
                    passages.append(passage)
                    docs.append(vertex(c["doc_id"], title=c["doc_id"], kind="source_record"))
                claims.append(vertex(c["claim_id"], **{k: v for k, v in c.items() if k not in ("claim_id", "links")},
                                     passage_id=passage["v_id"], exact_quote=text, start_offset=0,
                                     end_offset=len(text)))
            return [{"rows": claims, "passages": passages, "documents": docs,
                     "builds": [vertex("corpus", verified=True)], "links": [], "events": [], "series": [],
                     "event_records": [], "people": [], "person_links": [], "event_links": []}]
        raise AssertionError(f"Unexpected fixture request {query}")


class ScriptedModel:
    """Replays planned tool calls; `reviews` answers the independent coverage review in order."""

    def __init__(self, trace, turns, *, max_turns=7, max_model_calls=20, reviews=()):
        self.trace = trace
        self.turns = list(turns)
        self.reviews = list(reviews)
        self.calls = 0
        self.asked = []
        self.settings = SimpleNamespace(max_tool_calls=20, max_graph_calls=trace.max_graph_calls,
                                        max_agent_turns=max_turns, max_model_calls=max_model_calls, retries=0)

    def chat_turn(self, stage, messages, tools, *, tool_choice):
        self.calls += 1
        with self.trace.llm_call(stage) as usage:
            usage.report(10, 5)
        if not self.turns:
            raise AssertionError("The agent asked for a model turn beyond the script.")
        name, args = self.turns.pop(0)
        call = ToolCall(str(self.calls), name, json.dumps(args))
        raw = {"role": "assistant", "content": None, "tool_calls": [
            {"id": call.id, "type": "function", "function": {"name": name, "arguments": call.arguments_raw}}]}
        return ChatTurnResult("", (call,), "tool_calls", raw)

    def ask(self, name, instructions, data, schema, check=None):
        self.calls += 1
        self.asked.append((name, data))
        with self.trace.llm_call(name) as usage:
            usage.report(7, 3)
        if not self.reviews:
            raise AgentError("no scripted review")
        return self.reviews.pop(0)


def call(name, **arguments):
    return name, arguments


def submit(items, *, status="answered", answer="see items", explanation="From the retrieved records."):
    return call("submit_answer", status=status, answer=answer, explanation=explanation, requested_items=items)


def fact(label, value, refs, *, kind="fact", established=True, **extra):
    return {"item": label, "kind": kind, "established": established, "value": value, "support": list(refs), **extra}


def claim(cid, doc, value, published, *, cls="official_decision", start=-1, end=-1, topic="laps", scope="final",
          **other):
    return dict(claim_id=cid, doc_id=doc, value_text=value, source_class=cls,
                modality="binding" if cls == "official_decision" else "provisional", published_epoch=published,
                valid_from_epoch=start, valid_until_epoch=end, topic_key=topic, population_scope=scope, links=[],
                **other)


class Harness(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def agent(self, graph, turns=(), *, max_turns=7, graph_limit=40, catalog=None, reviews=(), max_model_calls=20):
        trace = TraceRecorder("acceptance", self.dir / "requests.jsonl", max_graph_calls=graph_limit)
        model = ScriptedModel(trace, turns, max_turns=max_turns, reviews=reviews, max_model_calls=max_model_calls)
        evidence = EvidenceTools(graph, trace, index_path=self.dir / "absent.sqlite3")
        evidence.verify_index = lambda: None
        return ReActAgent(graph, trace, model, evidence=evidence, catalog=catalog)

    @staticmethod
    def steps(answer, tool):
        return [s for s in answer["trace"] if s["tool"] == tool]

    @staticmethod
    def text(answer) -> str:
        return json.dumps([answer["answer"], answer["explanation"]], ensure_ascii=False)


JURY = "The jury says Mira Vale ran 17 laps and Tala Reed ran 29."
LAPS_Q = "How many laps did Mira Vale and Tala Reed each run?"


class GroundEveryFactTests(Harness):
    fetch = call("document_passages", doc_id="JURY")
    swap = submit([fact("Mira Vale's laps", "29", ["o1.1"]), fact("Tala Reed's laps", "17", ["o1.1"])])
    swap_sentence = submit([fact("Laps", "Mira Vale ran 29 laps and Tala Reed ran 17", ["o1.1"])])
    correct = submit([fact("Mira Vale's laps", "17", ["o1.1"]), fact("Tala Reed's laps", "29", ["o1.1"])])

    def graph(self):
        return FixtureGraph({"JURY": JURY})

    def assert_no_swap(self, answer):
        rendered = json.dumps(answer["answer"])
        self.assertNotIn("29", rendered.split("Tala")[0], "Mira must not be credited with Tala's 29")
        self.assertNotRegex(rendered, r"Tala Reed's laps: 17")

    def test_swap_is_rejected_on_an_ordinary_submission(self):
        for swap in (self.swap, self.swap_sentence):
            with self.subTest(swap=swap[1]["requested_items"][0]["value"]):
                ans = self.agent(self.graph(), [self.fetch, swap, self.correct]).answer(LAPS_Q)
                rejected, = self.steps(ans, "submit_rejected")
                self.assertIn("another subject", rejected["reason"])
                self.assertEqual(ans["status"], "answered")
                self.assertEqual(ans["answer"], "- Mira Vale's laps: 17\n- Tala Reed's laps: 29")
                self.assertEqual(ans["citations"], ["JURY"])

    def test_swap_is_dropped_on_a_repeated_submission(self):
        ans = self.agent(self.graph(), [self.fetch, self.swap, self.swap]).answer(LAPS_Q)
        self.assertEqual([s["final"] for s in self.steps(ans, "validate_answer")], [False, True])
        self.assertEqual(ans["status"], "not_in_corpus")
        self.assert_no_swap(ans)
        self.assertEqual(ans["citations"], [])

    def test_swap_is_dropped_on_a_forced_submission(self):
        ans = self.agent(self.graph(), [self.fetch, self.swap], max_turns=2).answer(LAPS_Q)
        step, = self.steps(ans, "validate_answer")
        self.assertTrue(step["final"])
        self.assertEqual(ans["status"], "not_in_corpus")
        self.assert_no_swap(ans)
        facts = self.steps(ans, "verified_fact")
        self.assertFalse(any(f["supported"] for f in facts))

    def test_invented_fine_and_number_free_disqualification_are_rejected(self):
        fine = submit([fact("Mira Vale's result", "Mira Vale ran 17 laps and was fined 500 credits", ["o1.1"])])
        disqualified = submit([fact("Mira Vale's result", "Mira Vale was disqualified", ["o1.1"])])
        verdict = submit([fact("Was Mira Vale disqualified?", "Yes", ["o1.1"], kind="verdict")])
        for case, bad, reason in (("fine", fine, "500"), ("disqualified", disqualified, "disqualified"),
                                  ("bare verdict", verdict, "disqualified")):
            with self.subTest(case=case):
                ans = self.agent(self.graph(), [self.fetch, bad, bad]).answer("What happened to Mira Vale?")
                rejected, = self.steps(ans, "submit_rejected")
                self.assertIn(reason, rejected["reason"])
                self.assertEqual(ans["status"], "not_in_corpus")
                self.assertNotIn("Yes", json.dumps(ans["answer"]))
                self.assertNotIn(f": {bad[1]['requested_items'][0]['value']}", json.dumps(ans["answer"]))

    def test_explanation_keeps_only_cited_statements(self):
        payload = submit([fact("Mira Vale's laps", "17", ["o1.1"])],
                         explanation="The jury says Mira Vale ran 17 laps. The jury also fined her 997 credits. "
                                     "She was disqualified afterwards.")
        ans = self.agent(self.graph(), [self.fetch, payload]).answer("How many laps did Mira Vale run?")
        self.assertEqual((ans["status"], ans["answer"], ans["citations"]), ("answered", "17", ["JURY"]))
        self.assertIn("The jury says Mira Vale ran 17 laps.", ans["explanation"])
        self.assertNotIn("997", ans["explanation"])
        self.assertNotIn("disqualified", ans["explanation"])
        step, = self.steps(ans, "validate_answer")
        self.assertEqual(len(step["explanation_dropped"]), 2)

    def test_question_numbers_and_ids_do_not_establish_a_value(self):
        # The question states 42 and the row's id contains it; neither is a source for the value.
        graph = FixtureGraph({"Q42": "Mira Vale ran 17 laps."})
        bad = submit([fact("Mira Vale's laps", "42", ["o1.1"])])
        ans = self.agent(graph, [call("document_passages", doc_id="Q42"), bad, bad]).answer(
            "Did Mira Vale run 42 laps?")
        self.assertEqual(ans["status"], "not_in_corpus")
        self.assertIn("42", self.steps(ans, "submit_rejected")[0]["reason"])

    def test_unasked_detail_is_omitted_and_the_certificate_alone_supports_the_nation(self):
        # dev-050 shape: the result document states gold/59.20; the entry certificate states the nation.
        graph = FixtureGraph({"RESULT": "Maja Nyborg (DEN) won gold in the omnium with 59.20 points.",
                              "CERT": "The entry certificate states Maja Nyborg was entered for Denmark (DEN)."})
        payload = submit([
            fact("NOC Maja Nyborg competed for", "Denmark (DEN)", ["o2.1"]),
            fact("Her omnium result", "gold, DEN, 59.20", ["o1.1"], kind="context"),
        ], explanation="She won gold with 59.20 points. The entry certificate states Maja Nyborg was entered for "
                       "Denmark (DEN).")
        ans = self.agent(graph, [call("document_passages", doc_id="RESULT"), call("document_passages", doc_id="CERT"),
                                 payload]).answer("Which NOC did Maja Nyborg compete for?")
        self.assertEqual((ans["status"], ans["answer"]), ("answered", "Denmark (DEN)"))
        nation, = [f for f in self.steps(ans, "verified_fact") if f.get("kind") == "fact"]
        self.assertEqual(nation["citations"], ["CERT"])
        # The unasked gold/59.20 detail is either omitted or cited to the result document that states it.
        if "59.20" in self.text(ans):
            self.assertEqual(ans["citations"], ["CERT", "RESULT"])
        else:
            self.assertEqual(ans["citations"], ["CERT"])
        self.assertEqual({d for f in self.steps(ans, "verified_fact") for d in f["citations"]}, set(ans["citations"]))

    def test_partial_answer_states_what_is_missing_and_keeps_lists(self):
        graph = FixtureGraph({"LIST": "Finalists: Ana Ruiz, Bo Chen, Cy Diaz. The winner's time is not recorded."})
        payload = submit([
            fact("Finalists", ["Ana Ruiz", "Bo Chen", "Cy Diaz"], ["o1.1"]),
            fact("Winning time", None, ["o1.1"], established=False),
        ], status="partial")
        ans = self.agent(graph, [call("document_passages", doc_id="LIST"), payload]).answer(
            "Who were the finalists and what was the winning time?")
        self.assertEqual(ans["status"], "partial")
        self.assertIn('- Finalists: ["Ana Ruiz","Bo Chen","Cy Diaz"]', ans["answer"])
        self.assertIn("- Winning time: not established", ans["answer"])
        self.assertIn("Winning time: not established", ans["explanation"])
        self.assertEqual(ans["citations"], ["LIST"])

    def test_disputed_sources_keep_the_reason_in_the_answer_and_explanation(self):
        graph = FixtureGraph({
            "DRAFT": "Provisional draft: the omnium venue is Velodrome A.",
            "DECISION": "Official decision: the omnium venue is Velodrome B, superseding the provisional draft.",
        })
        payload = submit([
            fact("Actual venue", "Velodrome B", ["o2.1"]),
            fact("Why the sources differ", "the official decision superseding the provisional draft", ["o2.1"],
                 kind="verdict"),
        ], explanation="The official decision names Velodrome B, superseding the provisional draft.")
        ans = self.agent(graph, [call("document_passages", doc_id="DRAFT"), call("document_passages", doc_id="DECISION"),
                                 payload]).answer("Where was the omnium held, and why do sources differ?")
        self.assertEqual(ans["status"], "answered")
        self.assertIn("superseding the provisional draft", ans["answer"])
        self.assertIn("The official decision names Velodrome B, superseding the provisional draft.", ans["explanation"])
        self.assertEqual(ans["citations"], ["DECISION"])


class TimePolicyTests(Harness):
    early, late = ts("2029-01-10T10:00+00:00"), ts("2029-01-20T10:00+00:00")
    texts = {"OLD": "Published 10 January 2029: the current total is 17.",
             "LATE": "Published 20 January 2029: the new total is 29."}

    def fixture(self):
        claims = [claim("old", "OLD", "17", self.early, start=self.early),
                  claim("late", "LATE", "29", self.late, start=self.early)]
        catalog = CorpusCatalog(claim_times=(("OLD", self.early, self.early, -1), ("LATE", self.late, self.early, -1)))
        return FixtureGraph(dict(self.texts), claims=claims), catalog

    def test_cutoff_hides_a_later_notice_the_agent_read_first(self):
        graph, catalog = self.fixture()
        late_answer = submit([fact("Total", "29", ["o1.1"])])
        turns = [call("document_passages", doc_id="LATE"),
                 call("set_time_policy", mode="known_by", at="2029-01-15T12:00:00+00:00"),
                 late_answer, late_answer]
        ans = self.agent(graph, turns, catalog=catalog).answer("What total was known by January 15, 2029?")
        withheld = self.steps(ans, "set_time_policy")[0]["withheld_docs"]
        self.assertEqual(withheld, ["LATE"])
        self.assertEqual(ans["status"], "not_in_corpus")
        self.assertNotIn("LATE", ans["citations"])
        self.assertNotIn("29", json.dumps(ans["answer"]))

    def test_a_dated_ledger_call_sets_the_policy_and_filters_earlier_reads(self):
        graph, catalog = self.fixture()
        agent = self.agent(graph, catalog=catalog)
        ledger = agent._new_ledger("What total was known by January 15, 2029?")
        messages = []
        shown, _, record = agent._execute_tool_call("document_passages", json.dumps({"doc_id": "LATE"}), ledger)
        messages.append({"role": "tool", "content": json.dumps(shown)})
        record.message_index = 0
        obs, _, _ = agent._execute_tool_call("get_claim_ledger", json.dumps(
            {"doc_ids": ["OLD", "LATE"], "mode": "known_by", "at": "2029-01-15T12:00:00+00:00"}), ledger,
            messages=messages)
        self.assertEqual(ledger.policy.describe(), "known_by 2029-01-15T12:00:00+00:00")
        self.assertNotIn("new total", messages[0]["content"])
        self.assertEqual([r["doc_id"] for r in obs["rows"]], ["OLD"])
        accepted, error = agent._validate_submission(ledger.question, json.dumps(
            submit([fact("Total", "29", ["o1.1"])])[1]), ledger, final_chance=False)
        self.assertIsNone(accepted)

    def test_an_announced_change_is_known_while_the_old_value_stays_in_force(self):
        before, notice, effective = ts("2028-07-01T00:00+00:00"), ts("2029-01-20T10:00+00:00"), ts("2029-02-01T00:00+00:00")
        rows = [claim("den", "ENTRY", "Denmark (DEN)", before, start=before, end=effective,
                      topic="sporting_nationality", scope="Maja Nyborg"),
                claim("nor", "NOTICE", "Norway (NOR)", notice, start=effective, topic="sporting_nationality",
                      scope="Maja Nyborg")]
        for mode in ("known_by", "valid_at"):
            with self.subTest(mode=mode):
                annotated, verdicts = resolve_ledger([dict(r) for r in rows], mode, "2029-01-25T12:00:00+01:00")
                states = {(v["state"], v["value_text"]) for v in verdicts}
                self.assertIn(("resolved", "Denmark (DEN)"), states)
                self.assertIn(("announced_future", "Norway (NOR)"), states)
                scheduled, = [v for v in verdicts if v["state"] == "announced_future"]
                self.assertEqual(scheduled["effective_from"][:10], "2029-02-01")
                self.assertEqual(scheduled["supporting_doc_ids"], ["NOTICE"])
        # Before the notice was published nothing about the change is known.
        _, verdicts = resolve_ledger([dict(r) for r in rows], "known_by", "2029-01-15T12:00:00+01:00")
        self.assertEqual([(v["state"], v["value_text"]) for v in verdicts], [("resolved", "Denmark (DEN)")])

    def test_a_retrospective_correction_supports_valid_at_but_not_known_by(self):
        correction = [claim("late", "LATE", "29", self.late, start=self.early)]
        _, known = resolve_ledger([dict(c) for c in correction], "known_by", "2029-01-15T12:00:00+00:00")
        _, valid = resolve_ledger([dict(c) for c in correction], "valid_at", "2029-01-15T12:00:00+00:00")
        self.assertEqual(known, [])
        self.assertEqual([(v["state"], v["value_text"]) for v in valid], [("resolved", "29")])

    def test_an_unrelated_row_cannot_authorize_an_invented_year(self):
        graph = FixtureGraph({"HALL": "The hall seats 2029 people.", **self.texts})
        agent = self.agent(graph)
        ledger = agent._new_ledger("What total was known by January 15?")
        agent._execute_tool_call("document_passages", json.dumps({"doc_id": "HALL"}), ledger)
        refused = agent._set_policy('{"mode":"known_by","at":"2029-01-15T12:00:00+00:00"}', ledger, [])
        self.assertIn("2029", refused["error"])
        self.assertIsNone(ledger.policy)
        refused_call, _, _ = agent._execute_tool_call("get_claim_ledger", json.dumps(
            {"doc_ids": ["OLD"], "mode": "known_by", "at": "2029-01-15T12:00:00+00:00"}), ledger)
        self.assertIn("error", refused_call)
        self.assertFalse([q for q, _ in graph.calls if q == "tg_claim_ledger"])
        # A source that states a full 2029 date grounds the instant.
        agent._execute_tool_call("document_passages", json.dumps({"doc_id": "OLD"}), ledger)
        installed = agent._set_policy('{"mode":"known_by","at":"2029-01-15T12:00:00+00:00"}', ledger, [])
        self.assertNotIn("error", installed)


ROWING_Q = "How many rowing events were held and where was each held?"
EVENTS = [("Coastal relay", 12, "River Hall"), ("River sprint", 15, "Lake Dock")]


class CoverageReviewTests(Harness):
    def test_a_count_only_plan_cannot_answer_a_count_and_venue_question(self):
        graph = FixtureGraph(events=EVENTS)
        plan = call("olympic_events", mode="list", sport="rowing", outputs=["count"], asks=["number of rowing events"])
        answer = submit([
            fact("Number of rowing events", "2", ["o1.1", "o1.2"], computation={"op": "count"}),
            fact("Venue of each", [{"event": "Coastal relay", "venue": "River Hall"},
                                   {"event": "River sprint", "venue": "Lake Dock"}], ["o1.1", "o1.2"]),
        ])
        review = {"requirements": [{"request": "number of rowing events", "attribute": "", "output": "count", "field": ""},
                                   {"request": "venue where each event was held", "attribute": "", "output": "", "field": ""}]}
        agent = self.agent(graph, [plan, answer], reviews=[review])
        ans = agent.answer(ROWING_Q)
        projection, = self.steps(ans, "direct_projection")
        self.assertFalse(projection["passed"])
        self.assertEqual(projection["review"]["missing"], ["venue where each event was held"])
        self.assertNotEqual(ans["answer"], 2)
        self.assertIn("River Hall", json.dumps(ans["answer"]))
        # The review saw the original question and the computed result, not the planner's asks.
        (name, data), = agent.model.asked
        self.assertEqual((name, data["question"]), ("review_projection", ROWING_Q))
        self.assertEqual(data["candidates"][0]["value"], 2)
        self.assertNotIn("asks", data)
        # Fallback reuses the fetched rows: one wire request, every model call in usage.
        self.assertEqual([q for q, _ in graph.calls], ["round2_events"])
        llm = [s for s in ans["trace"] if "input_tokens" in s]
        self.assertEqual([s["tool"] for s in llm], ["agent_turn_1", "review_projection", "agent_turn_2"])
        self.assertEqual(ans["input_tokens"], sum(s["input_tokens"] for s in llm))
        self.assertEqual(agent.model.calls, 3)

    def test_a_count_only_question_keeps_the_deterministic_answer(self):
        graph = FixtureGraph(events=EVENTS)
        plan = call("olympic_events", mode="list", sport="rowing", outputs=["count"], asks=["number of rowing events"])
        review = {"requirements": [{"request": "number of rowing events", "attribute": "", "output": "count", "field": ""}]}
        agent = self.agent(graph, [plan], reviews=[review])
        ans = agent.answer("How many rowing events were held?")
        self.assertEqual((ans["status"], ans["answer"], ans["citations"]), ("answered", 2, ["doc-0", "doc-1"]))
        self.assertEqual([s["tool"] for s in ans["trace"] if "input_tokens" in s], ["agent_turn_1", "review_projection"])

    def test_review_failure_and_low_budget_fall_back_without_a_second_query(self):
        answer = submit([fact("Number of rowing events", "2", ["o1.1", "o1.2"], computation={"op": "count"})])
        plan = call("olympic_events", mode="list", sport="rowing", outputs=["count"], asks=["number of rowing events"])
        for case, kwargs, asked in (("unavailable", {}, 1), ("budget", {"max_model_calls": 2}, 0)):
            with self.subTest(case=case):
                graph = FixtureGraph(events=EVENTS)
                agent = self.agent(graph, [plan, answer], **kwargs)
                ans = agent.answer("How many rowing events were held?")
                self.assertFalse(self.steps(ans, "direct_projection")[0]["passed"])
                self.assertEqual(len(agent.model.asked), asked)
                self.assertEqual([q for q, _ in graph.calls], ["round2_events"])
                self.assertEqual((ans["status"], ans["answer"]), ("answered", "2"))


class RecoveryAndAggregationTests(Harness):
    def test_an_empty_scoped_search_is_broadened_once_before_absence(self):
        film = {"passage_id": "P1", "doc_id": "Q639481", "title": "Ed Wood (film)", "document_kind": "film",
                "section": "body", "text": "Ed Wood is a 1994 film directed by Tim Burton.",
                "references": [{"doc_id": "Q639481"}]}
        evidence = MagicMock()
        evidence.time_policy = None

        def search(**kwargs):
            rows = [] if kwargs.get("document_kind") else [film]
            return ToolResult(rows, Coverage({"terms": kwargs["terms"]}, "passage", len(rows), len(rows), len(rows), "ok"))

        evidence.search_passages.side_effect = search
        trace = TraceRecorder("broaden", self.dir / "requests.jsonl", max_graph_calls=10)
        found = submit([fact("Director of Ed Wood", "Tim Burton", ["o1.1"])])
        model = ScriptedModel(trace, [call("hipporag_search", query="Ed Wood", lexical_only=True,
                                           document_kind="event"), found])
        ans = ReActAgent(None, trace, model, structured=MagicMock(), evidence=evidence).answer(
            "Who directed the film Ed Wood?")
        self.assertEqual((ans["status"], ans["answer"], ans["citations"]), ("answered", "Tim Burton", ["Q639481"]))
        self.assertEqual([c.kwargs.get("document_kind") for c in evidence.search_passages.call_args_list], ["event", ""])
        self.assertEqual(len(self.steps(ans, "broaden_search")), 1)

    def test_homonymous_people_keep_separate_careers(self):
        p1, p2 = stable_id("athlete", "wrestling", "john smith"), stable_id("athlete", "rowing", "john smith")

        def award(aid, who, year, sport, doc, noc):
            label = "Men's freestyle 62 kg" if sport == "wrestling" else "Men's lightweight coxless four"
            return dict(id=aid, year=year, season="Summer", sport=sport, event_label=label,
                        event_format="individual" if sport == "wrestling" else "team", color="gold",
                        series_id="s" + sport, recipients=[{"person_id": who, "name": "John Smith", "noc_code": noc}],
                        references=[{"doc_id": doc}])

        rows = [award("a", p1, 1988, "wrestling", "Q8037905", "USA"), award("b", p1, 1992, "wrestling", "Q3498614", "USA"),
                award("c", p2, 2012, "rowing", "Q536380", "RSA")]
        pooled = ToolResult(rows, Coverage({}, "award", 3, 3, 3, "fixture", (Gap("john smith", "person", "ambiguous_person"),)),
                            {"people": [{"id": p1, "name": "John Smith"}, {"id": p2, "name": "John Smith"}],
                             "candidate_count": 2, "matched_events": 3})
        agent = self.agent(FixtureGraph())
        agent.structured.athlete_results = lambda **_: agent.trace.graph_call(
            "round2_athlete_results", {}, lambda: pooled, lambda r: len(r.rows))
        ledger = agent._new_ledger("Which gold-medal years are documented for the American wrestler John Smith?")
        obs, _, _ = agent._execute_tool_call("athlete_results", json.dumps({"person_name": "John Smith"}), ledger)
        self.assertEqual(sorted(p["id"] for p in obs["summary"]["people"]), sorted([p1, p2]))
        mixed = submit([fact("Gold years", "1988, 1992, 2012", ["o1.1", "o1.2", "o1.3"])])[1]
        accepted, error = agent._validate_submission(ledger.question, json.dumps(mixed), ledger, final_chance=False)
        self.assertIsNone(accepted)
        self.assertIn("different people with the same name", error)
        own = submit([fact("Gold years", "1988, 1992", ["o1.1", "o1.2"])])[1]
        accepted, error = agent._validate_submission(ledger.question, json.dumps(own), ledger, final_chance=False)
        self.assertIsNone(error)
        self.assertEqual(accepted["citations"], ["Q3498614", "Q8037905"])

    def test_two_champions_in_one_combined_lookup_resolve_separately(self):
        rifle = claim("r", "SYN-RIFLE", "Iker Cifuentes (ARG)", 100, cls="official_record", topic="medalists",
                      scope="gold", event_ids=["E_RIFLE"])
        sabre = claim("s", "SYN-SABRE", "Yuchen Jing (CHN)", 100, cls="official_decision", topic="medalists",
                      scope="gold", event_ids=["E_SABRE"])
        _, verdicts = resolve_ledger([rifle, sabre])
        self.assertEqual(sorted((v["value_text"], tuple(v["supporting_doc_ids"])) for v in verdicts),
                         [("Iker Cifuentes (ARG)", ("SYN-RIFLE",)), ("Yuchen Jing (CHN)", ("SYN-SABRE",))])

    def test_exact_rank_filter_and_tied_rows_are_recoverable(self):
        lines = ["Results", "Rank | Name | Score", "--- | --- | ---"]
        lines += [f"{i + 1} | Entrant {i:03} | {37 if i >= 72 else 12}" for i in range(112)]
        raw = "\n".join(lines)
        passage = dict(doc_id="T", passage_id="p", start_offset=0, end_offset=len(raw), section="body", text=raw)
        ranked = inspect_tables_from_passages("T", "Synthetic", [passage], mode="rows", column_filters={"Rank": "1"})
        self.assertEqual([r["fields"]["Rank"] for r in ranked.rows], ["1"])
        summary = inspect_tables_from_passages("T", "Synthetic", [passage], mode="rows", numeric_column="Score",
                                               limit=500).summary["numeric_summary"]
        self.assertEqual((summary["max"], summary["max_count"]), (37.0, 40))
        self.assertTrue(summary["max_rows_truncated"])
        follow = summary["max_rows_continuation"]
        tied = inspect_tables_from_passages("T", "Synthetic", [passage], mode=follow["mode"],
                                            column_filters=follow["column_filters"], limit=follow["limit"])
        self.assertEqual(len(tied.rows), 40)
        self.assertFalse(tied.coverage.truncated)
        # Rows the observation cuts get a continuation offset that resumes at the first unseen row.
        page = inspect_tables_from_passages("T", "Synthetic", [passage], mode="rows", limit=100)
        obs = format_tool_observation("inspect_tables", page)
        self.assertEqual((len(obs["rows"]), obs["continuation"]["offset"]), (50, 50))
        rest = inspect_tables_from_passages("T", "Synthetic", [passage], mode="rows", offset=50, limit=50)
        self.assertEqual(rest.rows[0]["fields"]["Rank"], "51")

    def test_a_missing_value_cannot_prove_the_global_extremum(self):
        from round2.answer_views import try_direct_projection
        graph = FixtureGraph(events=[("Coastal relay", 12, "River Hall"), ("River sprint", None, "Lake Dock")])
        agent = self.agent(graph)
        result = agent.structured.event_extrema(EventScope(sport="rowing"), metric="nations")
        # The bound holds over the reporting events and says so; it is never a whole-population answer.
        obs = format_tool_observation("olympic_events", result, extra_filters={"mode": "extrema"})
        self.assertEqual(obs["summary"]["extrema_population"], "reported rows only")
        self.assertEqual((obs["summary"]["reported"], obs["summary"]["omitted"]), (1, 1))
        self.assertIsNone(try_direct_projection("event_extrema", result, filters={"direct_view": "maximum"}))
        truncated = agent.structured.event_extrema(EventScope(sport="rowing"), metric="nations")
        self.assertTrue(truncated.coverage.gaps)

    def test_a_budget_cut_scan_keeps_its_rows_as_truncated(self):
        graph = FixtureGraph(events=[(f"Event {i}", 12, "Hall") for i in range(65)])
        agent = self.agent(graph, graph_limit=1)
        result = agent.structured.events(EventScope(sport="rowing"))
        self.assertTrue(result.rows)
        self.assertTrue(result.coverage.truncated)
        self.assertEqual(result.coverage.next_offset, len(result.rows))
        self.assertEqual(len(graph.calls), 1)

    def test_equivalent_arguments_send_one_request_per_question_and_fresh_ones_per_run(self):
        graph = FixtureGraph(events=EVENTS)
        agent = self.agent(graph)
        ledger = agent._new_ledger("q")
        for args in ({"year": 2024, "sport": "ROWING"}, {"year_from": 2024, "year_to": 2024, "sport": "rowing"}):
            agent._execute_tool_call("olympic_events", json.dumps(args), ledger)
        self.assertEqual(len(graph.calls), 1)
        self.assertEqual(len(self.steps({"trace": agent.trace.steps}, "graph_cache_hit")), 1)
        again = self.agent(graph)
        again._execute_tool_call("olympic_events", json.dumps({"year": 2024, "sport": "rowing"}), again._new_ledger("q"))
        self.assertEqual(len(graph.calls), 2)
        self.assertEqual(graph.calls[0], graph.calls[1])


if __name__ == "__main__":
    unittest.main()


class UsageAccountingTests(unittest.TestCase):
    def test_thinking_counted_only_in_total_tokens_is_billed_as_output(self):
        from round2.model import _record_usage
        from round2.trace import Usage
        usage = Usage()
        _record_usage({"prompt_tokens": 94, "completion_tokens": 16, "total_tokens": 171}, usage)
        self.assertEqual((usage.counts, usage.reasoning_tokens), ((94, 77), 61))
        usage = Usage()
        _record_usage({"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65,
                       "completion_tokens_details": {"reasoning_tokens": 5}}, usage)
        self.assertEqual((usage.counts, usage.reasoning_tokens), ((50, 15), 5))


class UnavailableValueTests(Harness):
    text = "Two slots are listed only as reserve R1 and reserve R2, with no athlete names published."

    def fixture(self):
        names = {**claim("names", "SNAP", "", 100, cls="official_record", topic="athlete_names", scope="reserve_slots"),
                 "modality": "unavailable"}
        slots = claim("slots", "SNAP", "2 (R1, R2)", 100, cls="official_record", topic="reserve_slots",
                      scope="reserve_slots")
        return FixtureGraph({"SNAP": self.text}, claims=[names, slots])

    def test_a_value_its_own_claim_marks_unavailable_cannot_be_established(self):
        ledger = call("get_claim_ledger", doc_ids=["SNAP"])
        invented = submit([fact("Names printed for R1 and R2", "None, the slots are listed only as reserve R1 and reserve R2",
                                ["o1.1", "o1.2"])])
        honest = submit([fact("Names printed for R1 and R2", None, ["o1.1"], established=False)],
                        status="not_in_corpus")
        for case, turns in (("corrected", [ledger, invented, honest]), ("repeated", [ledger, invented, invented])):
            with self.subTest(case=case):
                ans = self.agent(self.fixture(), turns).answer("What names are printed for reserve slots R1 and R2?")
                # A value that only states an absence ("None, ...") is taken as not established at once.
                self.assertFalse(self.steps(ans, "submit_rejected"))
                self.assertEqual(ans["status"], "not_in_corpus")
                self.assertEqual(ans["citations"], ["SNAP"])
                self.assertIn("not established", json.dumps(ans["answer"]) + ans["explanation"])


def _check(rows, item, question="q"):
    from round2.evidence_refs import EvidenceRegistry, check_item
    registry = EvidenceRegistry()
    obs = {"tool": "t", "rows": rows}
    n = registry.assign(obs)
    registry.register(n, obs)
    item = {"item": "x", "kind": "fact", "established": True, **item}
    item.setdefault("support", [f"o{n}.{i + 1}" for i in range(len(rows))])
    return check_item(0, item, registry, question)


class ReviewRegressionTests(unittest.TestCase):
    """Correct values that an over-strict validator must not reject (independent review findings)."""

    def passage(self, text, doc="D"):
        return {"doc_id": doc, "passage_id": "p", "text": text}

    def test_coordinated_subjects_share_their_number(self):
        for text, value in (("Kishane Thompson and Noah Lyles both recorded 9.79 seconds.", "Kishane Thompson: 9.79 seconds"),
                            ("Saskia Clark and Hannah Mills won with 44 points.", "Hannah Mills and Saskia Clark: 44 points"),
                            ("The gold went to Rudolf Dombi and Roland Kökény in 3:26.462.", "Rudolf Dombi: 3:26.462")):
            with self.subTest(value=value):
                self.assertTrue(_check([self.passage(text)], {"value": value}).ok)
        swapped = _check([self.passage(JURY)], {"value": "Mira Vale ran 29 laps"})
        self.assertFalse(swapped.ok)

    def test_question_years_and_structured_records_bind_their_subjects(self):
        check = _check([self.passage("Hannah Mills and Saskia Clark (Great Britain) won gold in 2016.")],
                       {"value": "Hannah Mills and Saskia Clark (Great Britain) won gold in 2016"},
                       "Who won the women's 470 at the 2016 Summer Olympics?")
        self.assertTrue(check.ok, check.reasons)
        row = {"doc_id": "E", "year": 2012, "competitors": 24, "nations": 12, "color": "silver",
               "recipients": [{"name": "Fernando Pimenta"}, {"name": "Emanuel Silva"}], "noc_code": "POR"}
        self.assertTrue(_check([row], {"value": "Fernando Pimenta and Emanuel Silva (POR): silver in 2012"}).ok)
        rows = [{"doc_id": "A", "athlete": "Tala Reed", "laps": 29}, {"doc_id": "B", "athlete": "Mira Vale", "laps": 17}]
        self.assertFalse(_check(rows, {"value": "Mira Vale: 29 laps"}).ok)
        self.assertTrue(_check(rows, {"value": "Mira Vale: 17 laps"}).ok)

    def test_inflections_units_and_magnitudes_are_grounded(self):
        from round2.grounding import check_word_grounding
        for value, source in (("won two gold medals", "gold medal"), ("the finals", "final"), ("hosted", "host"),
                              ("approved", "approval"), ("$18 million", "budget: $18,000,000"),
                              ("1,000 metres", "1,000 m"), ("31.2 kilometres", "31.2 km"), ("held at X", "venue X")):
            with self.subTest(value=value):
                self.assertEqual(check_word_grounding(value, [source]), [])
        self.assertEqual(check_word_grounding("was fined", ["final result"]), ["fined"])

    def test_a_verdict_can_rest_on_an_absence_record_and_a_denial_needs_no_predicate(self):
        absence = {"doc_id": "LOG", "topic_key": "pause", "population_scope": "final", "value_text": "",
                   "modality": "absence_of_record", "exact_quote": "The official log has no entry for a pause."}
        verdict = _check([absence], {"kind": "verdict", "value": "No log entry exists; that does not prove no pause occurred"})
        self.assertTrue(verdict.ok, verdict.reasons)
        denial = _check([self.passage("The final was held at Long Beach Arena.")],
                        {"item": "Was the final staged at the Rose Bowl?", "kind": "verdict", "value": "No"})
        self.assertTrue(denial.ok, denial.reasons)

    def test_small_enumerators_in_labels_are_allowed(self):
        check = _check([self.passage("Mira Vale ran 17 laps.")], {"item": "Item 1: Mira Vale's laps", "value": "17"})
        self.assertTrue(check.ok, check.reasons)
        bad = _check([self.passage("Mira Vale ran 17 laps.")], {"item": "Mira Vale's 997 laps", "value": "17"})
        self.assertFalse(bad.ok)

    def test_clock_time_ties_continue_with_the_printed_cell(self):
        lines = ["Results", "Rank | Name | Time", "--- | --- | ---"]
        lines += [f"{i + 1} | E{i:03} | {'3:15.263' if i < 40 else '3:20.000'}" for i in range(60)]
        raw = "\n".join(lines)
        passage = dict(doc_id="T", passage_id="p", start_offset=0, end_offset=len(raw), section="body", text=raw)
        summary = inspect_tables_from_passages("T", "S", [passage], mode="rows", numeric_column="Time",
                                               limit=500).summary["numeric_summary"]
        follow = summary["min_rows_continuation"]
        tied = inspect_tables_from_passages("T", "S", [passage], mode="rows", column_filters=follow["column_filters"],
                                            limit=follow["limit"])
        self.assertEqual(len(tied.rows), 40)
