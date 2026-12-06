import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch
from pyTigerGraph.common.exception import TigerGraphException

import test_baselines as fixtures
from test_composer import ScriptedModel, submit
from test_phase5_fixes import PODIUM, medal_result
from round2.answer_views import try_direct_projection
from round2.baselines import BASELINE_VARIANTS, BaselinePipeline, build_payload
from round2.composer import _focused_request
from round2.corpus import stable_id
from round2.evidence_tools import CLAIM_LEDGER_QUERY, EvidenceTools
from round2.evidence_refs import check_item
from round2.hipporag_build import HIPPO_PPR_QUERY
from round2.ledger import EvidenceLedger, ShownObservation
from round2.model import Model, ModelSettings
from round2.projection import batch_projection, direct_answer
from round2.tool_schemas import TIGERGRAPH_TOOLS, TIME_POLICY_TOOL
from round2.trace import TraceRecorder
from round2.tool_results import Gap, ToolResult, Coverage
from round2.tools import CorpusCatalog, EventScope, StructuredTools
from round2.v5.agent import PlanComposeAgent, RETRIEVAL_TOOLS
from round2.v5.drafts import DraftBook
from round2.v5.expand import _claim_ledger_targets, expand, passage_targets
from round2.validator import validate_submission


def fact(label, value, ref=None):
    return {"item": label, "kind": "fact", "established": ref is not None,
            "value": value, "support": [ref] if ref else []}


def search_result():
    text = "Ana Reed ran 11.24 seconds. Bea Cole ran 12.36 seconds."
    rows = [{"passage_id": "p", "doc_id": "D", "title": "Race", "document_kind": "event",
             "section": "body", "text": text, "scores": {}}]
    return ToolResult(rows, Coverage({}, "passage", 1, 1, 1, "fixture"))


class BaselineEvidenceTests(unittest.TestCase):
    def test_rag_retrieved_but_not_shown(self):
        rig = fixtures.BaselineTests()
        rig.setUp()
        self.addCleanup(rig.doCleanups)
        docs = [*fixtures.DOCS[:-1], ("DOC_B", "x" * 12500, "event", "body", "Beta.", 0.6)]
        with patch.object(fixtures, "DOCS", docs):
            row, _, posts, _, log = rig._run("rag", {"status": "answered", "answer": "Alpha.",
                "explanation": "From the article.", "citations": ["DOC_A", "DOC_B"]})
        self.assertNotIn("DOC_B", [r["doc_id"] for r in json.loads(posts[0]["messages"][1]["content"])["passages"]])
        self.assertEqual(row["citations"], ["DOC_A"])
        self.assertEqual([s for s in row["trace"] if s["tigergraph"]],
                         [{k: v for k, v in json.loads(l).items() if k != "qid"} for l in log.read_text().splitlines()])

    def test_graphrag_packs_conflict_with_long_passages(self):
        obs = {"rows": [{"doc_id": "ARTICLE", "text": "The race was close. " * 200}],
               "summary": {"linked_claim_ledger": {"rows": [
                   {"topic_key": "time", "doc_id": "OFF", "disposition": "authoritative", "exact_quote": "Final time 12."},
                   {"topic_key": "time", "doc_id": "PRE", "disposition": "lower_tier", "exact_quote": "Provisional time 13."}]}}}
        data = build_payload("What time was recorded?", obs, graph_context=True, cap=850)
        self.assertTrue(data["passages"])
        self.assertEqual(data.get("graph_context", {}).get("linked_claim_ledger", {}).get("rows"),
                         obs["summary"]["linked_claim_ledger"]["rows"])

    def test_rag_keeps_long_answer_bearing_sentence_exceeding_share(self):
        long_sentence = (
            "The official championship final record was set by Elena Cruz in 47.82 seconds "
            + "after review of all timing cameras " * 8
            + "at the stadium."
        )
        obs = {"rows": [
            {"doc_id": "D1", "title": "Final", "text": long_sentence},
            *[{"doc_id": f"D{i}", "title": f"Other {i}", "text": f"Short filler note {i}."} for i in range(2, 10)],
        ]}
        # Per-passage share for D1 is smaller than len(long_sentence), yet available room easily fits it.
        data = build_payload("What time did Elena Cruz set?", obs, graph_context=False, cap=1400)
        by_doc = {p["doc_id"]: p["text"] for p in data["passages"]}
        self.assertIn("D1", by_doc)
        self.assertIn("47.82 seconds", by_doc["D1"])

    def test_rag_hybrid_variant_is_text_only(self):
        params = BASELINE_VARIANTS["rag_hybrid"]
        self.assertEqual((params["num_iters"], params["rerank"], params["enrich"]), (0, False, False))
        self.assertGreater(params["lex_top_k"], 0)
        rig = fixtures.BaselineTests()
        rig.setUp()
        self.addCleanup(rig.doCleanups)
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "hybrid.requests.jsonl"
            log.touch()
            trace = TraceRecorder("q-hybrid", log, max_graph_calls=10)
            conn = MagicMock()
            conn.runInstalledQuery.side_effect = fixtures._fake_query
            evidence = EvidenceTools(conn, trace, index_path=Path(tmp) / "missing.sqlite3",
                                     embedder=rig.embedder, reranker=rig.reranker)
            spy = MagicMock(wraps=evidence.hipporag_search)
            evidence.hipporag_search = spy
            with patch("requests.Session.post", return_value=fixtures._reply({
                "status": "answered", "answer": "Alpha.", "explanation": "DOC_A.", "citations": ["DOC_A"]})):
                model = Model(rig.cfg, trace)
                row = BaselinePipeline(conn, trace, model, pipeline="rag", variant="rag_hybrid",
                                       evidence=evidence).answer("What is alpha?")
        _, kwargs = spy.call_args
        self.assertEqual((kwargs["limit"], kwargs["lex_top_k"], kwargs["num_iters"], kwargs["rerank"], kwargs["enrich"]),
                         (12, 12, 0, False, False))
        self.assertEqual(row["citations"], ["DOC_A"])

    def test_graphrag_oversized_claim_group_preserves_establishing_and_rival(self):
        group = [
            {"event_ids": ["E1"], "topic_key": "time", "population_scope": "final", "doc_id": "OFF",
             "disposition": "authoritative", "value_text": "9.81s", "exact_quote": "Official jury time 9.81s."},
            {"event_ids": ["E1"], "topic_key": "time", "population_scope": "final", "doc_id": "PRE",
             "disposition": "provisional", "value_text": "9.84s", "exact_quote": "Provisional scoreboard 9.84s."},
            *[{"event_ids": ["E1"], "topic_key": "time", "population_scope": "final", "doc_id": f"DUP{i}",
               "disposition": "reported_only", "value_text": f"9.84s copy {i}",
               "exact_quote": ("Repeated blog recap " * 12) + str(i)} for i in range(10)],
        ]
        verdicts = [{
            "event_ids": ["E1"], "topic_key": "time", "population_scope": "final",
            "state": "established", "winning_value": "9.81s", "supporting_doc_ids": ["OFF"],
        }]
        obs = {"rows": [{"doc_id": "ART", "text": "The race was fast. " * 100}],
               "summary": {"linked_claim_ledger": {"rows": group, "summary": {"verdicts": verdicts}}}}
        data = build_payload("What was the final time?", obs, graph_context=True, cap=1600)
        ledger = data["graph_context"]["linked_claim_ledger"]
        kept_docs = {r["doc_id"] for r in ledger["rows"]}
        self.assertIn("OFF", kept_docs)
        self.assertIn("PRE", kept_docs)
        self.assertEqual(len(ledger["summary"]["verdicts"]), 1)
        self.assertEqual(ledger["summary"]["verdicts"][0]["supporting_doc_ids"], ["OFF"])

    def test_graphrag_end_to_end_conflict_and_multi_event_enrichment(self):
        # >2 linked events from retrieved source_records must still attach linked_claim_ledger
        # and survive end-to-end through GraphRAG packing, generation, and citation validation.
        rig = fixtures.BaselineTests()
        rig.setUp()
        self.addCleanup(rig.doCleanups)
        sha = fixtures.SHA
        marker = [{"v_id": "corpus", "attributes": {"id": "corpus", "corpus_sha256": sha, "verified": True}}]
        long_article = "Background commentary on the stadium crowd. " * 250

        def fake_query(name, params, timeout=30000):
            if name == HIPPO_PPR_QUERY:
                p_art_id = stable_id("DOC_ART", 0, len(long_article))
                pre_text = "Provisional time 9.84 seconds."
                p_pre_id = stable_id("DOC_PRE", 0, len(pre_text))
                rows = [
                    {"v_id": p_art_id, "attributes": {"id": p_art_id, "doc_id": "DOC_ART", "start_offset": 0,
                        "end_offset": len(long_article), "section": "body", "text": long_article,
                        "@ppr": 0.9, "@vec_sim": 0.9, "@seed": 0.9, "@is_lex_seed": False}},
                    {"v_id": p_pre_id, "attributes": {"id": p_pre_id, "doc_id": "DOC_PRE", "start_offset": 0,
                        "end_offset": len(pre_text), "section": "body", "text": pre_text,
                        "@ppr": 0.8, "@vec_sim": 0.8, "@seed": 0.8, "@is_lex_seed": True}},
                ]
                docs = [
                    {"v_id": "DOC_ART", "attributes": {"id": "DOC_ART", "title": "Event Recap", "kind": "event"}},
                    {"v_id": "DOC_PRE", "attributes": {"id": "DOC_PRE", "title": "Scoreboard", "kind": "source_record"}},
                ]
                return [{"rows": rows, "documents": docs, "bridge_entities": [], "builds": marker, "hippo_builds": marker}]
            if name == "round2_claim_events":
                # 3 linked events (expanded via GraphRAG's bounded claim-ledger policy).
                return [{
                    "rows": [
                        {"v_id": f"E{i}", "attributes": {"id": f"E{i}", "games_id": "2028-summer", "series_id": "S1"}}
                        for i in (1, 2, 3)
                    ],
                    "series": [{"v_id": "S1", "attributes": {"id": "S1", "sport": "Athletics", "season": "summer"}}],
                    "records": [
                        {"v_id": f"R{i}", "attributes": {"event_id": f"E{i}", "doc_id": f"EV_DOC{i}",
                            "source_label": f"Event {i}", "competitors_state": "reported",
                            "competitors_secondary": -1, "nations_state": "missing", "teams_state": "missing"}}
                        for i in (1, 2, 3)
                    ],
                    "people": [], "person_links": [],
                    "event_links": [
                        {"claim_id": f"C{i}", "subject_id": f"E{i}", "doc_id": "DOC_PRE"} for i in (1, 2, 3)
                    ],
                }]
            if name == CLAIM_LEDGER_QUERY:
                off_quote = "Official jury bulletin confirms 9.81 seconds."
                pre_quote = "Provisional scoreboard showed 9.84 seconds."
                p_off = stable_id("DOC_OFF", 0, len(off_quote))
                p_pre = stable_id("DOC_PRE", 0, len(pre_quote))
                return [{
                    "builds": marker,
                    "passages": [
                        {"v_id": p_off, "attributes": {"id": p_off, "doc_id": "DOC_OFF", "start_offset": 0,
                            "end_offset": len(off_quote), "section": "body", "text": off_quote}},
                        {"v_id": p_pre, "attributes": {"id": p_pre, "doc_id": "DOC_PRE", "start_offset": 0,
                            "end_offset": len(pre_quote), "section": "body", "text": pre_quote}},
                    ],
                    "rows": [
                        {"v_id": "C_OFF", "attributes": {
                            "id": "C_OFF", "doc_id": "DOC_OFF", "passage_id": p_off, "topic_key": "winning_time",
                            "population_scope": "final", "value_text": "9.81 seconds",
                            "exact_quote": off_quote, "entity_names_json": "[]",
                            "source_tier": 1, "source_kind": "jury_decision", "status_tag": "official",
                            "published_at": "2028-08-05T18:00:00Z", "observed_at": "2028-08-05T17:00:00Z",
                            "effective_at": "2028-08-05T18:00:00Z", "start_offset": 0, "end_offset": len(off_quote),
                        }},
                        {"v_id": "C_PRE", "attributes": {
                            "id": "C_PRE", "doc_id": "DOC_PRE", "passage_id": p_pre, "topic_key": "winning_time",
                            "population_scope": "final", "value_text": "9.84 seconds",
                            "exact_quote": pre_quote, "entity_names_json": "[]",
                            "source_tier": 3, "source_kind": "scoreboard", "status_tag": "provisional",
                            "published_at": "2028-08-05T17:05:00Z", "observed_at": "2028-08-05T17:00:00Z",
                            "effective_at": "2028-08-05T17:00:00Z", "start_offset": 0, "end_offset": len(pre_quote),
                        }},
                    ],
                    "links": [],
                    "event_links": [
                        {"claim_id": "C_OFF", "subject_id": "E1"},
                        {"claim_id": "C_PRE", "subject_id": "E1"},
                    ],
                    "person_links": [],
                    "events": [{"v_id": "E1", "attributes": {"id": "E1", "games_id": "2028-summer", "series_id": "S1"}}],
                    "series": [{"v_id": "S1", "attributes": {"id": "S1", "sport": "Athletics", "season": "summer"}}],
                    "event_records": [{"v_id": "R1", "attributes": {"event_id": "E1", "doc_id": "DOC_ART",
                        "source_label": "Event 1", "competitors_state": "reported",
                        "competitors_secondary": -1, "nations_state": "missing", "teams_state": "missing"}}],
                    "people": [],
                    "documents": [
                        {"v_id": "DOC_OFF", "attributes": {"id": "DOC_OFF", "title": "Jury Decision", "kind": "source_record"}},
                        {"v_id": "DOC_PRE", "attributes": {"id": "DOC_PRE", "title": "Scoreboard", "kind": "source_record"}},
                    ],
                }]
            raise AssertionError(f"unexpected query {name}")

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "graphrag.requests.jsonl"
            log.touch()
            trace = TraceRecorder("q-conflict", log, max_graph_calls=10)
            conn = MagicMock()
            conn.runInstalledQuery.side_effect = fake_query
            evidence = EvidenceTools(conn, trace, index_path=Path(tmp) / "missing.sqlite3",
                                     embedder=rig.embedder, reranker=rig.reranker)
            posts = []
            reply = {
                "status": "answered",
                "missing": "",
                "facts": [
                    {"statement": "Official jury bulletin confirms 9.81 seconds.", "citations": ["DOC_OFF"]},
                    {"statement": "Provisional scoreboard showed 9.84 seconds.", "citations": ["DOC_PRE"]},
                ],
            }
            def fake_post(url, timeout, allow_redirects, headers, **request):
                posts.append(request["json"])
                return fixtures._reply(reply)
            with patch("requests.Session.post", side_effect=fake_post):
                model = Model(rig.cfg, trace)
                row = BaselinePipeline(conn, trace, model, pipeline="graphrag",
                                       evidence=evidence).answer("What was the winning time?")
        sent = json.loads(posts[0]["messages"][1]["content"])
        ledger_docs = {r["doc_id"] for r in sent["graph_context"]["linked_claim_ledger"]["rows"]}
        self.assertEqual(ledger_docs, {"DOC_OFF", "DOC_PRE"})
        self.assertEqual(row["status"], "answered")
        self.assertEqual(set(row["citations"]), {"DOC_OFF", "DOC_PRE"})
        self.assertIn("9.81 seconds", row["answer"])
        self.assertIn("9.84 seconds", row["answer"])


class AgentEvidenceTests(unittest.TestCase):
    def run_script(self, plan, question):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("unit", Path(tmp) / "requests.jsonl", max_graph_calls=30)
            cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 30, 0, 30, followup_rounds=1)
            model = ScriptedModel(trace, cfg, plan)
            evidence = MagicMock()
            def search(query, **kwargs):
                trace.graph_call("fixture_search", {"query": query}, lambda: [1])
                return search_result()
            evidence.hipporag_search.side_effect = search
            agent = PlanComposeAgent(None, trace, model, structured=MagicMock(), evidence=evidence)
            answer = agent.answer(question)
            logs = [json.loads(l) for l in trace.request_log.read_text().splitlines()]
            self.assertEqual([{"qid": "unit", **s} for s in answer["trace"] if s["tigergraph"]], logs)
            return answer, model

    def test_empty_plan_recovers_and_composer_sees_ref(self):
        answer, model = self.run_script([("unknown", {}), ("unknown", {}),
            submit([fact("Time", "11.24 seconds", "o1.1")])], "What time did Ana Reed run?")
        self.assertEqual(answer["status"], "answered")
        payload = json.loads(model.requests[-1]["messages"][1]["content"])
        self.assertIn("o1.1", json.dumps(payload["observations"]))

    def test_complementary_drafts_keep_both_times(self):
        asks = ["Ana Reed time", "Bea Cole time"]
        answer, _ = self.run_script([
            ("hipporag_search", {"query": "race times"}),
            submit([fact(asks[0], "11.24 seconds", "o1.1"), fact(asks[1], None)], status="partial"),
            ("hipporag_search", {"query": "Bea Cole time"}),
            submit([fact(asks[1], "12.36 seconds", "o1.1")])], "What times did Ana Reed and Bea Cole run?")
        self.assertEqual(answer["status"], "answered")
        self.assertIn("11.24", str(answer["answer"]))
        self.assertIn("12.36", str(answer["answer"]))

    def test_refinement_keeps_explicit_unresolved_verdict_beside_verified_fact(self):
        requests = ["Ana Reed time", "Whether the relay was cancelled"]
        verdict = {"item": requests[1], "kind": "verdict", "established": True,
                   "value": "No (unconfirmed or unavailable)", "support": ["o1.1"]}
        answer, _ = self.run_script([
            ("hipporag_search", {"query": "race times and relay status", "asks": requests}),
            submit([fact(requests[0], "11.24 seconds", "o1.1"), verdict]),
            ("hipporag_search", {"query": "relay status"}),
            submit([fact(requests[0], "11.24 seconds", "o1.1")]),
        ], "What time did Ana Reed run and was the relay cancelled?")
        self.assertEqual(answer["status"], "partial")
        self.assertIn("Whether the relay was cancelled: not established", answer["answer"])
        self.assertIn("11.24 seconds", answer["answer"])

    def test_unresolved_findings_do_not_establish_an_asked_fact(self):
        uncertainty = ("The maintenance register contains no incident entry, reported alarm durations of 6 and 8 "
                       "minutes could not be verified, and the safety review could neither confirm nor rule out a leak.")
        records = {"rows": [
            {"doc_id": "WITNESS", "text": "A technician reported hearing an alarm. Technicians estimated alarm "
                                          "durations of 6 and 8 minutes."},
            {"doc_id": "REVIEW", "text": f"{uncertainty} The building reopened on Monday."},
        ]}
        ledger = EvidenceLedger("What did the technician report and what was established about a leak?")
        ledger.registry.register(ledger.registry.assign(records), records)
        ledger.tool_calls_executed = 1
        reported = fact("Technician's account", "A technician reported hearing an alarm.", "o1.1")
        cases = (
            (fact("Confirmed finding", uncertainty, "o1.2"), "partial"),
            ({**fact("Reported alarm durations", uncertainty, "o1.2"), "support": ["o1.1", "o1.2"]}, "answered"),
            (fact("Reopening and caveat", "The building reopened on Monday, although the safety review could "
                  "neither confirm nor rule out a leak.", "o1.2"), "answered"),
            ({**fact("Whether a leak was proved", "No", "o1.2"), "kind": "verdict"}, "answered"),
        )
        for item, status in cases:
            with self.subTest(item=item["item"]):
                payload = {"status": "answered", "explanation": uncertainty, "requested_items": [reported, item]}
                checked, error = validate_submission(ledger.question, json.dumps(payload), ledger,
                                                    final_chance=False, trace=MagicMock())
                self.assertIsNone(error)
                self.assertEqual(checked["status"], status)
                self.assertEqual(set(checked["citations"]), {"REVIEW", "WITNESS"})

    def test_inline_document_id_does_not_drop_a_grounded_qualifier(self):
        ledger = EvidenceLedger("Was the old site retained, and which site was selected?")
        obs = {"rows": [
            {"doc_id": "RULING-301", "text": "The site changed to Aurora Arena."},
            {"doc_id": "ARTICLE-102", "text": "The event was held at Aurora Arena."},
        ]}
        ledger.registry.register(ledger.registry.assign(obs), obs)
        ledger.tool_calls_executed = 1
        verdict = {**fact("Whether the site was retained", "No", "o1.1"), "kind": "verdict"}
        site = {**fact("Selected site", "Aurora Arena (source: RULING-301) [ARTICLE-102]", "o1.1"),
                "kind": "context", "qualifies": 0, "support": ["o1.1", "o1.2"]}
        payload = {"status": "answered", "explanation": "The event was held at Aurora Arena.",
                   "requested_items": [verdict, site]}
        checked, error = validate_submission(ledger.question, json.dumps(payload), ledger,
                                            final_chance=False, trace=MagicMock())
        self.assertIsNone(error)
        self.assertIn("Aurora Arena", checked["answer"])
        self.assertEqual(set(checked["citations"]), {"RULING-301", "ARTICLE-102"})

    def test_edition_extremum_retains_every_tied_year(self):
        ledger = EvidenceLedger("Which editions had the most competitors?")
        obs = {"rows": [{"year": year, "metric": "competitors", "value": number,
                         "unit": "person", "doc_id": f"D{year}"}
                        for year, number in ((1988, 14), (1992, 24), (1996, 24))]}
        n = ledger.registry.assign(obs)
        ledger.registry.register(n, obs)
        result = check_item(0, {
            "kind": "fact", "item": "Editions with the most competitors", "established": True,
            "value": 24, "support": [f"o{n}.{i}" for i in (1, 2, 3)],
            "computation": {"op": "max", "field": "value", "return_field": "year"},
        }, ledger.registry, ledger.question)
        self.assertTrue(result.ok, result.reasons)
        self.assertEqual(result.item["value"], {"years": [1992, 1996], "value": 24})

    def test_event_evidence_reads_linked_docs_and_searches_on_empty_scope(self):
        trace = MagicMock()
        executor = MagicMock()
        executor.execute.return_value = ({}, None, None)
        ledger = EvidenceLedger("Why was the final moved?")
        source = {"id": "E", "doc_ids": ["D"], "claim_count": 2}
        ledger.observations.append(ShownObservation(1, "olympic_events", {
            "read_event_evidence": True, "rows": [source], "coverage": {"matched": 1},
        }, None))
        expand(ledger, executor, trace)
        self.assertEqual([c.args[0] for c in executor.execute.call_args_list],
                         ["get_claim_ledger", "document_passages"])
        self.assertEqual(json.loads(executor.execute.call_args_list[1].args[1])["doc_id"], "D")
        executor.reset_mock()
        ledger.observations[0].raw["rows"] = []
        expand(ledger, executor, trace)
        self.assertEqual([c.args[0] for c in executor.execute.call_args_list], ["hipporag_search"])

    def test_absent_document_is_a_logged_zero_row_lookup_and_recoverable_input_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("missing-doc", Path(tmp) / "requests.jsonl")
            conn = MagicMock()
            conn.runInstalledQuery.side_effect = TigerGraphException(
                "Failed to convert user vertex id for parameter source_doc", None)
            with self.assertRaisesRegex(ValueError, "absent from the loaded graph"):
                EvidenceTools(conn, trace).document_passages("D-absent")
            step, annotation = trace.steps
            self.assertTrue(step["tigergraph"])
            self.assertEqual(step["rows"], 0)
            self.assertNotIn("error", step)
            self.assertEqual(annotation["tool"], "graph_vertex_missing")
            conn.runInstalledQuery.side_effect = TigerGraphException("Network failure", None)
            with self.assertRaises(TigerGraphException):
                EvidenceTools(conn, trace).document_passages("D-network")

    def test_empty_event_lookup_retries_only_the_filter_that_duplicates_its_sport(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("redundant-sport", Path(tmp) / "requests.jsonl")
            empty = {"rows": [], "matched": 0}
            found = {"rows": [{"id": "E", "year": 1996, "claim_count": 0}], "matched": 1}
            with patch("round2.tools.pages", side_effect=[iter([empty]), iter([found])]) as query, \
                    patch("round2.tools._event_rows", side_effect=lambda payload: payload["rows"]):
                result = StructuredTools(MagicMock(), trace).events(
                    EventScope(year=1996, sport="cycling", discipline="track", event_class="cycling"))
            first, retry = [call.args[3] for call in query.call_args_list]
            self.assertEqual(first["event_class"], "cycling")
            self.assertEqual(retry["event_class"], "")
            self.assertEqual(retry["discipline"], "track")
            self.assertEqual(retry["year_from"], 1996)
            self.assertEqual(result.rows[0]["id"], "E")

    def test_already_shown_document_passages_does_not_drop_search_text(self):
        ledger = EvidenceLedger("Why did the newsletter report 42 competitors?")
        search_obs = {
            "rows": [{
                "ref": "o1.1", "passage_id": "p_news", "doc_id": "NEWS_DOC", "title": "Newsletter",
                "text": "The newsletter reported 42 competitors from the entry list.",
            }],
        }
        doc_obs = {
            "doc_id": "NEWS_DOC",
            "rows": [{"ref": "o2.1", "passage_id": "p_news", "section": "body", "already_shown": True}],
        }
        ledger.observations.append(ShownObservation(1, "hipporag_search", search_obs, None))
        ledger.observations.append(ShownObservation(2, "document_passages", doc_obs, None))
        book = DraftBook()
        req = _focused_request(ledger.question, ledger, book, [])
        self.assertIn("42 competitors from the entry list", req[1]["content"])

    def test_duplicate_passage_keeps_excerpt_when_expansion_is_over_budget(self):
        ledger = EvidenceLedger("Why do the counts differ?")
        book = DraftBook()
        book.identify(ledger.question)
        text = "The report counted entries and the certificate counted starters."
        search_row = {"ref": "o1.1", "doc_id": "D", "passage_id": "P", "text": text}
        expanded_row = {"ref": "o2.1", "passage_id": "P", "text": text}
        ledger.observations.extend([
            ShownObservation(1, "hipporag_search", {"rows": [search_row]}, None),
            ShownObservation(2, "document_passages", {"doc_id": "D", "rows": [expanded_row]}, None),
        ])
        first = _focused_request(ledger.question, ledger, book, [])[1]["content"]
        self.assertEqual(first.count(text), 1)
        self.assertIn("o2.1", first)
        ledger.observations.append(
            ShownObservation(3, "get_claim_ledger", {"rows": [{"text": "background " * 1650}]}, None))
        followup = _focused_request(ledger.question, ledger, book, [])[1]["content"]
        self.assertEqual(followup.count(text), 1)
        self.assertIn("o1.1", followup)

    def test_established_verdict_cannot_yield_not_in_corpus_status(self):
        answer, _ = self.run_script([
            ("hipporag_search", {"query": "race result"}),
            submit([
                {"item": "Did Ana Reed finish in 12.36 seconds", "kind": "verdict", "established": True,
                 "value": "No", "support": ["o1.1"]},
            ], status="not_in_corpus", explanation="Ana Reed ran 11.24 seconds."),
            ("hipporag_search", {"query": "race result"}),
            submit([
                {"item": "Did Ana Reed finish in 12.36 seconds", "kind": "verdict", "established": True,
                 "value": "No", "support": ["o1.1"]},
            ], status="not_in_corpus", explanation="Ana Reed ran 11.24 seconds."),
        ], "Did Ana Reed finish in 12.36 seconds?")
        self.assertEqual(answer["status"], "partial")
        self.assertEqual(answer["citations"], ["D"])

    def test_deterministic_partial_fast_path_for_missing_editions(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("unit-partial-fast", Path(tmp) / "requests.jsonl", max_graph_calls=10)
            trace.graph_call("q1", {}, lambda: [1, 2])
            res = ToolResult(
                rows=[
                    {"id": "A1", "series_id": "S1", "year": 2010, "event_label": "Men's downhill",
                     "color": "gold", "noc_code": "SUI", "state": "reported",
                     "recipients": [{"person_id": "P1", "name": "Didier Défago", "doc_id": "Q832282"}],
                     "references": [{"doc_id": "Q832282"}]},
                    {"id": "A2", "series_id": "S1", "year": 2014, "event_label": "Men's downhill",
                     "color": "gold", "noc_code": "AUT", "state": "reported",
                     "recipients": [{"person_id": "P2", "name": "Matthias Mayer", "doc_id": "Q15054997"}],
                     "references": [{"doc_id": "Q15054997"}]},
                ],
                coverage=Coverage(
                    {"years": [2010, 2014, 2018], "sport": "Alpine skiing"}, "medal", 2, 2, 2,
                    "2018 edition absent", gaps=[Gap("event", "2018", "missing_edition")],
                ),
                summary={},
            )
            ledger = EvidenceLedger("Who won men's downhill in 2010, 2014, and 2018?")
            extra = {"projection_method": "medal_results", "asks": ["Men's downhill winners"], "outputs": ["winners"]}
            obs = {"rows": list(res.rows)}
            model = MagicMock()
            ans = direct_answer("olympic_medals", res, extra, obs, ledger, trace=trace, model=model, skip_review=True)
            self.assertIsNotNone(ans)
            self.assertEqual(ans["status"], "partial")
            self.assertEqual(ans["answer"]["not_in_corpus"], ["2018 edition not in corpus"])
            self.assertEqual(set(ans["citations"]), {"Q832282", "Q15054997"})
            model.ask.assert_not_called()
            self.assertIsNone(direct_answer(
                "olympic_medals", res, extra, {"rows": list(res.rows)}, ledger, trace=trace, model=model,
                skip_review=True, catalog=CorpusCatalog(winter_years=(2010, 2014, 2018)),
            ))
            bounded = replace(res, coverage=replace(
                res.coverage, scope={"year_from": 2010, "year_to": 2018, "season": "Winter"}, gaps=(),
            ))
            ranged_obs = {"rows": list(res.rows)}
            self.assertIsNone(direct_answer("olympic_medals", bounded, extra, ranged_obs, ledger,
                                            trace=trace, model=model, skip_review=True))
            self.assertIn("explicit `years`", ranged_obs["fast_path_note"])
            # Truncated result must still decline.
            res_trunc = ToolResult(
                rows=res.rows,
                coverage=Coverage(res.coverage.scope, "medal", 3, 2, 2, "truncated", truncated=True,
                                  gaps=res.coverage.gaps),
                summary={},
            )
            self.assertIsNone(direct_answer("olympic_medals", res_trunc, extra, obs, ledger,
                                            trace=trace, model=model, skip_review=True))

    def test_retrieval_tools_keep_full_descriptions(self):
        self.assertEqual(RETRIEVAL_TOOLS, [*TIGERGRAPH_TOOLS, TIME_POLICY_TOOL])

    def test_repeat_winners_with_minimum_returns_names_and_counts_distinct_editions(self):
        gold = next(row for row in PODIUM if row["color"] == "gold")
        later = {**gold, "id": "later", "year": gold["year"] + 4}
        same_edition = {**later, "id": "same-edition"}
        result = medal_result([gold, later, same_edition])
        filters = {"direct_view": "repeat_winners", "min_count": 2}
        choice = try_direct_projection("medal_results", result, filters=filters)
        self.assertEqual(choice.value[0]["athlete"], gold["claims"][0]["recipients"][0]["name"])
        self.assertEqual(choice.value[0]["years"], [gold["year"], later["year"]])
        self.assertIsNone(try_direct_projection("medal_results", result, filters={**filters, "min_count": 3}))

    def test_expand_auto_follows_unique_claim_event_and_composer_prioritizes_ledger(self):
        ledger = EvidenceLedger("What was the official winning time?")
        ev_obs = {"rows": [{"id": "EV_LA28_1", "claim_count": 3, "doc_id": "EV_DOC"}]}
        ledger.observations.append(ShownObservation(1, "olympic_events", ev_obs, None))
        self.assertEqual(_claim_ledger_targets(ledger), ["EV_LA28_1"])

        # Priority packing preserves get_claim_ledger even alongside huge background passages.
        bg_obs = {"rows": [{"ref": "o2.1", "doc_id": "BG", "text": "Long crowd story. " * 2500}]}
        cl_obs = {"rows": [{"ref": "o3.1", "doc_id": "JURY", "value_text": "9.81s",
                            "exact_quote": "Official jury decision: 9.81s."}]}
        ledger.observations.append(ShownObservation(2, "hipporag_search", bg_obs, None))
        ledger.observations.append(ShownObservation(3, "get_claim_ledger", cl_obs, None))
        req = _focused_request(ledger.question, ledger, DraftBook(), [])
        self.assertIn("Official jury decision: 9.81s.", req[1]["content"])

    def test_explanation_cannot_swap_athlete_times(self):
        answer, _ = self.run_script([("hipporag_search", {"query": "race times"}),
            submit([fact("Time", "11.24 seconds", "o1.1")], explanation="Ana Reed ran 12.36 seconds.")],
            "What time did Ana Reed run?")
        self.assertNotIn("12.36", answer["explanation"])

    def test_followup_time_policy_change_invalidates_hidden_fact(self):
        # Turn 1 sees DOC_OFF (published 18:00Z, 9.81s) and DOC_PRE (published 17:05Z, 9.84s).
        # Follow-up sets known_by 17:10Z, hiding DOC_OFF; the earlier 9.81s fact must be invalidated.
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("unit-policy", Path(tmp) / "requests.jsonl", max_graph_calls=30)
            cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 30, 0, 30, followup_rounds=1)
            plan = [
                ("hipporag_search", {"query": "winning time", "asks": ["Winning time", "Runner-up"]}),
                submit([fact("Winning time", "9.81 seconds", "o1.1"), fact("Runner-up", None)], status="partial"),
                ("set_time_policy", {"mode": "known_by", "at": "2028-08-05T17:10:00Z"}),
                submit([
                    {"request_id": "r1", "item": "Winning time", "kind": "fact", "established": True,
                     "value": "9.84 seconds", "support": ["o1.2"]},
                    {"request_id": "r2", "item": "Runner-up", "kind": "fact", "established": False,
                     "value": None, "support": []},
                ], status="partial", explanation="Scoreboard showed 9.84 seconds."),
            ]
            model = ScriptedModel(trace, cfg, plan)
            evidence = MagicMock()
            def search(query, **kwargs):
                trace.graph_call("fixture_search", {"query": query}, lambda: [1, 2])
                rows = [
                    {"passage_id": "p1", "doc_id": "DOC_OFF", "title": "Jury Decision",
                     "document_kind": "source_record", "section": "body",
                     "text": "Official winning time was 9.81 seconds.", "scores": {},
                     "published_at": "2028-08-05T18:00:00Z"},
                    {"passage_id": "p2", "doc_id": "DOC_PRE", "title": "Scoreboard",
                     "document_kind": "source_record", "section": "body",
                     "text": "Provisional winning time was 9.84 seconds.", "scores": {},
                     "published_at": "2028-08-05T17:05:00Z"},
                ]
                return ToolResult(rows, Coverage({}, "passage", 2, 2, 2, "fixture"))
            evidence.hipporag_search.side_effect = search
            agent = PlanComposeAgent(None, trace, model, structured=MagicMock(), evidence=evidence)
            answer = agent.answer("What was the winning time and runner-up as known by 17:10?")
        self.assertEqual(answer["status"], "partial")
        self.assertIn("9.84", str(answer["answer"]))
        self.assertNotIn("9.81", str(answer["answer"]))
        self.assertEqual(answer["citations"], ["DOC_PRE"])

    def test_final_revalidation_preserves_source_caveat_and_explanation(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("unit-caveat", Path(tmp) / "requests.jsonl", max_graph_calls=30)
            cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 30, 0, 30, followup_rounds=1)
            plan = [
                ("hipporag_search", {"query": "race time", "asks": ["Ana Reed time", "Wind speed"]}),
                submit([
                    {"request_id": "r1", "item": "Ana Reed time", "kind": "fact", "established": True,
                     "value": "11.24 seconds", "support": ["o1.1"]},
                    {"request_id": "r2", "item": "Wind speed", "kind": "fact", "established": False,
                     "value": None, "support": []},
                    {"item": "Caveat", "kind": "context", "qualifies": 0, "established": True,
                     "value": "Provisional timing; unconfirmed", "support": ["o1.1"]},
                ], status="partial", explanation="Ana Reed ran 11.24 seconds under provisional timing."),
                ("hipporag_search", {"query": "wind speed"}),
                submit([
                    {"request_id": "r2", "item": "Wind speed", "kind": "fact", "established": False,
                     "value": None, "support": []},
                ], status="partial", explanation="Ana Reed ran 11.24 seconds under provisional timing."),
            ]
            model = ScriptedModel(trace, cfg, plan)
            evidence = MagicMock()
            def search(query, **kwargs):
                trace.graph_call("fixture_search", {"query": query}, lambda: [1])
                rows = [{"passage_id": "p", "doc_id": "D", "title": "Race", "document_kind": "event",
                         "section": "body", "text": "Ana Reed ran 11.24 seconds (provisional timing, unconfirmed).",
                         "scores": {}}]
                return ToolResult(rows, Coverage({}, "passage", 1, 1, 1, "fixture"))
            evidence.hipporag_search.side_effect = search
            agent = PlanComposeAgent(None, trace, model, structured=MagicMock(), evidence=evidence)
            answer = agent.answer("What were Ana Reed's time and the wind speed?")
        self.assertEqual(answer["status"], "partial")
        self.assertIn("11.24 seconds", str(answer["answer"]))
        self.assertIn("Provisional timing; unconfirmed", str(answer["answer"]))
        self.assertIn("provisional timing", answer["explanation"].casefold())

    def test_batch_projection_ties_mixed_units_and_missing_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("unit-batch", Path(tmp) / "requests.jsonl", max_graph_calls=30)
            trace.graph_call("q1", {}, lambda: [1, 2])
            cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 30, 0, 30)

            # 1. Ties: medal_counts with 2 tied leaders + events count, approved by joint review.
            medal_res = ToolResult(
                rows=[
                    {"noc_code": "JPN", "count": 8, "references": [{"doc_id": "D1"}]},
                    {"noc_code": "USA", "count": 8, "references": [{"doc_id": "D2"}]},
                    {"noc_code": "FRA", "count": 3, "references": [{"doc_id": "D3"}]},
                ],
                coverage=Coverage({"sport": "Wrestling", "year": 2024}, "medal_count", 3, 3, 3, "complete"),
                summary={"extrema": {
                    "established": True,
                    "maximum": {"items": ["JPN", "USA"], "value": 8,
                                "references": [{"doc_id": "D1"}, {"doc_id": "D2"}, {"doc_id": "D3"}]},
                    "minimum": {"items": ["FRA"], "value": 3, "references": [{"doc_id": "D3"}]},
                }},
            )
            ev_res = ToolResult(
                rows=[
                    {"group": "Swimming", "count": 35, "references": [{"doc_id": "D4"}]},
                ],
                coverage=Coverage({"sport": "Swimming", "year": 2024}, "event_count", 1, 1, 1, "complete"),
                summary={"extrema": {
                    "established": True,
                    "maximum": {"items": ["Swimming"], "value": 35, "references": [{"doc_id": "D4"}]},
                    "minimum": {"items": ["Swimming"], "value": 35, "references": [{"doc_id": "D4"}]},
                }},
            )
            ledger = EvidenceLedger("Which nations tied for most wrestling golds and how many swimming events?")
            def register_obs(tool_name, res, extra):
                obs = {"rows": list(res.rows)}
                n = ledger.registry.assign(obs)
                ledger.registry.register(n, obs)
                rec = ShownObservation(n, tool_name, obs, None, projection=(res, extra))
                ledger.observations.append(rec)
                return rec
            r1 = register_obs("olympic_medals", medal_res, {
                "projection_method": "medal_counts", "asks": ["Most wrestling golds"], "outputs": ["maximum"]})
            r2 = register_obs("olympic_events", ev_res, {
                "projection_method": "event_counts", "asks": ["Swimming event count"], "outputs": ["count"]})
            review_model = MagicMock()
            review_model.settings = cfg
            review_model.calls = 1
            review_model.ask.return_value = {"requirements": [
                {"request": "Most wrestling golds", "attribute": "", "output": "o1.maximum", "field": ""},
                {"request": "Swimming event count", "attribute": "", "output": "o2.count", "field": ""},
            ]}
            batch = batch_projection([r1, r2], ledger, trace, review_model)
            self.assertIsNotNone(batch)
            self.assertEqual(batch["status"], "answered")
            self.assertIn("JPN", str(batch["answer"]))
            self.assertIn("USA", str(batch["answer"]))

            # 2. Missing field: review names an attribute field not present in entries -> declined.
            review_model.ask.return_value = {"requirements": [
                {"request": "Most wrestling golds with margin", "attribute": "margin", "output": "o1.maximum", "field": "margin"},
                {"request": "Swimming event count", "attribute": "", "output": "o2.count", "field": ""},
            ]}
            self.assertIsNone(batch_projection([r1, r2], ledger, trace, review_model))

            # 3. Mixed units in event_extrema -> declined without projecting an invalid extremum.
            mixed_res = ToolResult(
                rows=[
                    {"id": "E1", "event_label": "100m", "year": 2024, "metric": "mark",
                     "state": "reported", "value": 9.8, "unit": "seconds", "references": [{"doc_id": "D5"}]},
                    {"id": "E2", "event_label": "Long jump", "year": 2024, "metric": "mark",
                     "state": "reported", "value": 8.4, "unit": "meters", "references": [{"doc_id": "D6"}]},
                ],
                coverage=Coverage({"sport": "Athletics"}, "event", 2, 2, 2, "complete"),
                summary={"extrema": {"established": True, "maximum": {"items": ["E1"], "value": 9.8,
                                     "references": [{"doc_id": "D5"}, {"doc_id": "D6"}]}, "minimum": None}},
            )
            r3 = register_obs("olympic_events", mixed_res, {
                "projection_method": "event_extrema", "asks": ["Best mark"], "outputs": ["maximum"]})
            self.assertIsNone(batch_projection([r3, r2], ledger, trace, review_model))

    def test_cached_structured_rows_keep_distinct_outputs_for_batch_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("cache-batch", Path(tmp) / "requests.jsonl", max_graph_calls=30)
            cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 30, 0, 30)
            model = ScriptedModel(trace, cfg, [], reviews=[{"requirements": [
                {"request": "Most golds", "attribute": "", "output": "o1.maximum", "field": ""},
                {"request": "Fewest golds", "attribute": "", "output": "o2.minimum", "field": ""},
            ]}])
            rows = [{"noc_code": noc, "count": count, "references": [{"doc_id": noc}]}
                    for noc, count in (("JPN", 8), ("FRA", 3))]
            result = ToolResult(rows, Coverage({}, "medal_count", 2, 2, 2, "complete"), summary={"extrema": {
                "established": True,
                "maximum": {"items": ["JPN"], "value": 8, "references": [{"doc_id": "JPN"}]},
                "minimum": {"items": ["FRA"], "value": 3, "references": [{"doc_id": "FRA"}]},
            }})
            structured = MagicMock()

            def medal_counts(**kwargs):
                trace.graph_call("medals", {}, lambda: rows)
                return result

            structured.medal_counts.side_effect = medal_counts
            agent = PlanComposeAgent(None, trace, model, structured=structured, evidence=MagicMock())
            ledger = agent._new_ledger("Which nations had the most and fewest golds?")
            records = []
            for label, view in (("Most golds", "maximum"), ("Fewest golds", "minimum")):
                args = {"mode": "counts", "asks": [label], "outputs": [view]}
                _, _, record = agent.executor.execute("olympic_medals", json.dumps(args), ledger)
                records.append(record)
            batch = batch_projection(records, ledger, trace, model)
            self.assertIsNotNone(batch)
            self.assertEqual(set(batch["answer"]), {"Most golds", "Fewest golds"})
            self.assertEqual((trace.graph_calls, model.calls), (1, 1))

    def test_retry_prompt_compacts_evidence_and_deduplicates_expanded_docs(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("unit-compact", Path(tmp) / "requests.jsonl", max_graph_calls=30)
            cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 30, 0, 30, followup_rounds=1)
            plan = [
                ("hipporag_search", {"query": "race times", "asks": ["Ana Reed time", "Bea Cole time"]}),
                submit([fact("Ana Reed time", "11.24 seconds", "o1.1"), fact("Bea Cole time", None)], status="partial"),
                ("hipporag_search", {"query": "Bea Cole time"}),
                submit([{"request_id": "r2", "item": "Bea Cole time", "kind": "fact", "established": True,
                         "value": "12.36 seconds", "support": ["o2.1"]}]),
            ]
            model = ScriptedModel(trace, cfg, plan)
            evidence = MagicMock()
            calls = {"n": 0}
            def search(query, **kwargs):
                calls["n"] += 1
                trace.graph_call("fixture_search", {"query": query}, lambda: [1, 2])
                if calls["n"] == 1:
                    rows = [
                        {"passage_id": "p1", "doc_id": "D1", "title": "Race A", "document_kind": "event",
                         "section": "body", "text": "Ana Reed ran 11.24 seconds. " + ("Filler text. " * 40),
                         "scores": {"rerank": 0.9}},
                        {"passage_id": "p2", "doc_id": "D2", "title": "Unrelated", "document_kind": "event",
                         "section": "body", "text": "Stadium weather was sunny. " * 60,
                         "scores": {"rerank": 0.3}},
                    ]
                    return ToolResult(rows, Coverage({}, "passage", 2, 2, 2, "fixture"))
                rows = [
                    {"passage_id": "p3", "doc_id": "D3", "title": "Race B", "document_kind": "event",
                     "section": "body", "text": "Bea Cole ran 12.36 seconds.", "scores": {"rerank": 0.95}},
                ]
                return ToolResult(rows, Coverage({}, "passage", 1, 1, 1, "fixture"))
            evidence.hipporag_search.side_effect = search
            agent = PlanComposeAgent(None, trace, model, structured=MagicMock(), evidence=evidence)
            answer = agent.answer("What times did Ana Reed and Bea Cole run?")
        self.assertEqual(answer["status"], "answered")
        compose_reqs = [r for r in model.requests if r["step"] == "compose"]
        self.assertEqual(len(compose_reqs), 2)
        first_user = compose_reqs[0]["messages"][1]["content"]
        retry_user = compose_reqs[1]["messages"][1]["content"]
        # Retry prompt carries verified facts and unresolved requests, and drops unrelated old rows.
        self.assertLess(len(retry_user), len(first_user))
        retry_payload = json.loads(retry_user)
        self.assertIn("r1", retry_payload["verified"])
        self.assertIn("r2", retry_payload["unresolved_requests"])
        self.assertNotIn("Stadium weather was sunny", retry_user)

    def test_expand_fetches_unretrieved_linked_event_article(self):
        ledger = EvidenceLedger("What was confirmed about the event?")
        obs = {
            "rows": [{"doc_id": "SRC1", "document_kind": "source_record", "score": 0.9, "text_truncated": False}],
            "summary": {"linked_claim_events": [{"event_id": "E1", "doc_ids": ["EVENT_ART_1"]}]},
        }
        ledger.observations.append(ShownObservation(1, "hipporag_search", obs, None))
        self.assertEqual(passage_targets(ledger), ["EVENT_ART_1"])
        # Once already read via document_passages, it is not fetched again.
        ledger.observations.append(ShownObservation(2, "document_passages", {"doc_id": "EVENT_ART_1", "rows": []}, None))
        self.assertEqual(passage_targets(ledger), [])

    def test_draft_corroborates_from_a_single_document_typed_event_record(self):
        ledger = EvidenceLedger("Where was the final held?")
        obs = {"summary": {"linked_claim_ledger": {
            "rows": [{"topic_key": "venue", "doc_id": "RULING", "event_ids": ["E1"],
                      "value_text": "Aurora Arena", "disposition": "authoritative"}],
            "summary": {"events": [{"id": "E1", "venue": "Aurora Arena", "doc_ids": ["ARTICLE"]},
                                   {"id": "E1", "venue": "Aurora Arena", "doc_ids": ["DUP_A", "DUP_B"]},
                                   {"id": "E2", "venue": "Aurora Arena", "doc_ids": ["UNRELATED"]}]},
        }}}
        n = ledger.registry.assign(obs)
        ledger.registry.register(n, obs)
        ledger.observations.append(ShownObservation(n, "hipporag_search", obs, None))
        book = DraftBook(shown_refs=set(ledger.registry.items))
        item = fact("Venue", "Aurora Arena", "o1.c1")
        self.assertEqual(book.assemble([item], ledger)[0]["support"], ["o1.c1", "o1.x1"])

    def test_same_patch_items_sharing_request_id_are_all_preserved(self):
        # Multiple distinct facts emitted in one submit_answer under the same request_id (e.g. "r1")
        # must all be preserved instead of overwriting each other.
        answer, _ = self.run_script([
            ("hipporag_search", {"query": "race times", "asks": ["All athlete times"]}),
            submit([
                {"request_id": "r1", "item": "Ana Reed time", "kind": "fact", "established": True,
                 "value": "11.24 seconds", "support": ["o1.1"]},
                {"request_id": "r1", "item": "Bea Cole time", "kind": "fact", "established": True,
                 "value": "12.36 seconds", "support": ["o1.1"]},
            ]),
        ], "What times did Ana Reed and Bea Cole run?")
        self.assertEqual(answer["status"], "answered")
        self.assertIn("11.24", str(answer["answer"]))
        self.assertIn("12.36", str(answer["answer"]))
