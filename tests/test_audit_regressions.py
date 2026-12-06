import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from round2.answer_views import Choice, award_views, film_views, structured_choices
from round2.claim_resolution import resolve_ledger
from round2.corpus import Document
from round2.dataset import Dataset, lead_participation
from round2.evidence_tools import EvidenceTools
from round2.events import table_podium
from round2.config import ConfigurationError
from round2.model import Model, ModelSettings, _provider_extra_params, obj, text
from round2.passages import build_index, search_index
from round2.tool_results import Coverage, Gap, ToolResult
from round2.tool_schemas import canonical_tool_call, dispatch_tool, format_tool_observation
from round2.tools import EventScope, StructuredTools
from round2.trace import TraceRecorder
from round2.values import money_value, names_in_value, normalized


def result(rows, **summary):
    return ToolResult(rows, Coverage({}, "record", len(rows), len(rows), len(rows), "fixture"), summary)


class AuditRegressions(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.trace = TraceRecorder("test", Path(temp.name) / "requests.jsonl")
        self.cfg = ModelSettings("deepseek", "https://example.invalid", "unused", 10, 10, 10, 0, 35)

    def test_keys_sport_aliases_and_edition_batch(self):
        self.assertEqual(normalized("Épée Bjørndalen Łódź Đỗ Ægir Œ ß"), "epee bjorndalen lodz do aegir oe ss")
        scope = EventScope(sport="artistic gymnastics", years=[2016, 1992, 2016]).params()
        self.assertEqual((scope["sport"], scope["discipline"], scope["years"]), ("gymnastics", "artistic", [1992, 2016]))
        self.assertEqual(EventScope(sport="long-track speed skating").params()["sport"], "speed skating")
        self.assertEqual(EventScope(discipline="track cycling").params()["discipline"], "track")
        tg_args, extra = canonical_tool_call("olympic_medals", {"years": [1994, 1992]})
        self.assertEqual(tg_args["scope"].params()["years"], [1992, 1994])
        self.assertEqual(extra, {"mode": "results"})

    def test_money_qualifiers_and_exact_tied_ratios(self):
        note = money_value("$482.3millionThis is the cumulative gross.")
        self.assertEqual((note["amount_min"], note["qualifier"]), (482300000, "This is the cumulative gross."))
        self.assertEqual(money_value("$600,000–$1 million")["amount_min"], 600000)
        self.assertEqual(money_value("A$1.8 million (US$1.3 million)")["currency"], "AUD")
        self.assertEqual(money_value("approx. £2.1–3 millionAs reported by the studio.")["qualifier"],
                         "approx. As reported by the studio.")
        def film(title, budget, gross):
            return {"name": title, "release_raw": "1999", "money": [
                {"metric": key, **money_value(v)} for key, v in (("budget", budget), ("gross", gross))]}
        rows = [film("A", "$3", "$10"), film("B", "$6", "$20"), film("C", "over $1", "$50")]
        ratios = next(r for r in film_views(result(rows), {}) if r[0] == "gross_budget_ratio_max")
        self.assertEqual([(r["title"], r["ratio"], r["exact_ratio"]) for r in ratios[2]],
                         [("A", 3.3333, "10/3"), ("B", 3.3333, "10/3")])
        self.assertFalse(ratios[-1])

    def test_exact_film_extrema_can_dominate_a_range(self):
        def film(title, budget, gross):
            return {"name": title, "release_raw": "1999", "money": [
                {"metric": key, **money_value(v)} for key, v in (("budget", budget), ("gross", gross))]}

        ranged = film("Ranged", "$4–$5", "$9–$10")
        rows = [film("High", "$3", "$10"), film("High tie", "$6", "$20"), ranged, film("Low", "$4", "$3")]
        views = {view: (values, complete) for view, _, values, _, complete in film_views(result(rows), {})}
        for endpoint, titles, decimal, exact in (("max", ["High", "High tie"], 3.3333, "10/3"),
                                                 ("min", ["Low"], 0.75, "3/4")):
            values, complete = views["gross_budget_ratio_" + endpoint]
            self.assertTrue(complete)
            self.assertEqual([r["title"] for r in values], titles)
            self.assertTrue(all((r["ratio"], r["exact_ratio"]) == (decimal, exact) for r in values))

        rows = [ranged, film("Could tie", "$2", "$5")]
        maximum = next(r for r in film_views(result(rows), {}) if r[0] == "gross_budget_ratio_max")
        self.assertFalse(maximum[-1])
        self.assertEqual([r["title"] for r in maximum[2]], ["Ranged", "Could tie"])
        self.assertEqual((maximum[2][0]["ratio"], maximum[2][0]["exact_ratio"]),
                         ([1.8, 2.5], ["9/5", "5/2"]))

    def test_count_distinct_awards_across_duplicate_reports(self):
        recipient = {"person_id": "p", "name": "A Person"}
        row = {"id": "a", "event_label": "Skating", "color": "silver", "year": 2024,
               "recipients": [recipient, recipient]}
        choices = list(award_views("medal_results", result([row, {**row, "id": "b"}]), {"min_count": 2}))
        self.assertEqual(next(c[2] for c in choices if c[0] == "athlete_counts"), [{"athlete": "A Person", "count": 2}])

    def test_both_relations_and_non_consecutive_service(self):
        refs = [{"doc_id": "biography"}]
        term = {"holder": {"id": "p", "name": "A Holder"}, "office_id": "o", "office_name": "Governor",
                "start_raw": "2000", "end_raw": "2001", "start_date": "2000-01-01", "end_date": "2001-01-01",
                "start_precision": "day", "end_precision": "day", "references": refs}
        for key in ("predecessor", "successor"):
            term.update({key + "_state": "parsed", key + "s": [{"id": "neighbor", "name": "B Jones"}],
                         key + "_raw": "B Jones"})
        second = {**term, "start_date": "2004-01-01", "end_date": "2004-02-01"}
        overlapping = {**term, "start_date": "2000-02-01", "end_date": "2000-03-01"}
        choices = structured_choices("office_succession", result([second, overlapping, term]))
        duration = next(c.value for c in choices if c.view == "duration")
        self.assertEqual((duration["days"], duration["years_approx"]), (397, 1.0869))
        self.assertEqual(duration["terms"], [
            {"from": "2000-01-01", "until": "2001-01-01", "days": 366, "years_approx": 1.0021},
            {"from": "2000-02-01", "until": "2000-03-01", "days": 29, "years_approx": 0.0794},
            {"from": "2004-01-01", "until": "2004-02-01", "days": 31, "years_approx": 0.0849},
        ])
        both = next(c.value for c in choices if c.view == "predecessor_and_successor")
        self.assertEqual(both[0]["both_preceded_and_succeeded"], ["B Jones"])
        name = "John R. McKernan III (2004)"
        person, = names_in_value(name, lambda _: False, office=True, multiple=True).names
        self.assertEqual(name[person.start:person.end], "John R. McKernan III")

    def test_athlete_format_binding_for_direct_and_redirected_careers(self):
        # An omitted event_format defaults to individual events (career lookups); team is passed through.
        tg_args, extra = canonical_tool_call("athlete_results", {"person_name": "Dana Gray"})
        self.assertEqual(tg_args["scope"].event_format, "individual")
        self.assertEqual(extra["event_format_default"], "individual")
        for event_format in ("individual", "team"):
            with self.subTest(event_format=event_format):
                conn = Mock()
                conn.runInstalledQuery.return_value = [{
                    "rows": [], "events": [], "series": [], "records": [], "appearances": [],
                    "gaps": [], "candidates": [], "matched_events": 0, "matched": 0,
                }]
                structured = StructuredTools(conn, self.trace)
                args = {"person_name": "Dana Gray"}
                if event_format:
                    args["event_format"] = event_format
                dispatch_tool("athlete_results", args, structured, Mock())
                call = conn.runInstalledQuery.call_args
                self.assertEqual(call.args, ("round2_athlete_results",))
                self.assertEqual(call.kwargs["params"]["event_format"], event_format)

    def test_medal_table_uses_summary_ahead_of_qualifying_results(self):
        body = ("Medalists\n\nResults table\n! | Gold: | ! | Silver: | ! | Bronze:\n"
                "A Jones | B Smith | C Young\n1 | B Smith | AUS\n2 | A Jones | GER\n3 | C Young | GBR")
        doc = Document("example", "Final", body, "", "", "", False, (), 0)
        podium = table_podium(doc)
        self.assertEqual([(s.recipient.value, s.noc.value) for s in podium],
                         [("A Jones", "GER"), ("B Smith", "AUS"), ("C Young", "GBR")])
        for slot in podium:
            for field in (slot.recipient, slot.noc):
                self.assertEqual(body[field.start:field.end], field.value)
        self.assertFalse(table_podium(replace(doc, text="Qualifying round\n1 | B Smith | AUS")))

    def test_lead_participation_requires_one_supported_population(self):
        lead = "The race featured 1,240 athletes representing 39 countries."
        match, athletes, unit, nations = lead_participation(lead)
        self.assertEqual((athletes, unit, nations), (1240, "competitors", 39))
        self.assertEqual(lead[match.start():match.end()], "1,240 athletes representing 39 countries")
        self.assertIsNone(lead_participation("Up to 9 athletes from 4 NOCs could qualify."))
        self.assertIsNone(lead_participation("8 riders from 4 nations raced. 9 riders from 4 nations started."))

    def test_report_conflicts_with_authority_and_cites_its_underlying_record(self):
        official = {
            "claim_id": "j", "doc_id": "jury", "topic_key": "starter_count", "population_scope": "",
            "source_class": "official_decision", "source_name": "Jury", "value_text": "11",
            "modality": "certified", "published_epoch": 200, "valid_from_epoch": -1, "valid_until_epoch": -1,
            "links": [],
        }
        disputed = {
            "claim_id": "b", "doc_id": "blog", "topic_key": "starter_count", "population_scope": "",
            "source_class": "secondary_media", "source_name": "Blog", "value_text": "17",
            "modality": "reported", "published_epoch": 250, "valid_from_epoch": -1, "valid_until_epoch": -1,
            "links": [{"related_id": "g", "doc_id": "gate", "relation": "repeats"}],
        }
        resolved, verdicts = resolve_ledger([official, disputed], mode="current")
        self.assertEqual(verdicts[0]["state"], "resolved")
        self.assertEqual(verdicts[0]["value_text"], "11")
        self.assertEqual(verdicts[0]["supporting_doc_ids"], ["jury"])
        by_id = {c["claim_id"]: c for c in resolved}
        self.assertEqual(by_id["b"]["disposition"], "lower_tier")

    def test_empty_search_skips_network_and_checks_build_once_at_answer_boundary(self):
        conn = Mock()
        tools = EvidenceTools(conn, self.trace)
        with patch("round2.evidence_tools.search_index", return_value=("hash", [], 0)):
            self.assertFalse(tools.search_passages("absent").rows)
        conn.runInstalledQuery.assert_not_called()
        conn.runInstalledQuery.return_value = [{"rows": [{"v_id": "corpus", "attributes": {
            "corpus_sha256": "hash", "verified": True}}]}]
        tools.verify_index()
        self.assertEqual(self.trace.graph_calls, 1)

    def test_source_record_search_folds_latin_keys_and_scopes_results(self):
        index = self.trace.request_log.with_suffix(".db")
        graph = Dataset()
        graph.vertex("Document", "1", title="Bjørndalen", kind="source_record")
        graph.vertex("Document", "2", title="Bjørndalen", kind="event")
        graph.vertex("Passage", "a", doc_id="1", text="Les résultats")
        graph.vertex("Passage", "b", doc_id="2", text="Les résultats")
        build_index(index, graph, "a" * 64)
        _, candidates, matched = search_index(index, "Bjorndalen resultats", document_kind="source_record")
        self.assertEqual((matched, [c.doc_id for c in candidates]), (1, ["1"]))

    def test_structured_missing_editions_keep_supported_winners_partial(self):
        awards = [{
            "id": "a1", "year": 1992, "event_label": "Final", "series_id": "s1",
            "color": "gold", "noc_code": "USA", "award_kind": "individual", "state": "reported",
            "claims": [{"recipients": [{"person_id": "p1", "name": "Ada Jones"}]}],
            "references": [{"doc_id": "doc"}],
        }]
        results = ToolResult(
            awards,
            Coverage({}, "event", 1, 1, 1, "fixture", (Gap("1994", "year", "missing_edition"),)),
        )
        obs = format_tool_observation("olympic_medals", results, extra_filters={"mode": "results"})
        self.assertEqual(len(obs["rows"]), 1)
        self.assertEqual(obs["coverage"]["gaps"][0]["reason"], "missing_edition")
        self.assertEqual(obs["coverage"]["gaps"][0]["item_id"], "1994")

    def test_reported_history_is_partial_when_official_value_is_unknown(self):
        recorded = {
            "claim_id": "official", "doc_id": "audit", "source_name": "Organizer",
            "source_class": "official_record", "modality": "unavailable", "topic_key": "pause_duration_minutes",
            "population_scope": "", "value_text": "", "published_epoch": 200,
            "valid_from_epoch": -1, "valid_until_epoch": -1, "links": [],
        }
        witness = {
            **recorded, "claim_id": "report", "doc_id": "witness", "source_name": "Witness",
            "source_class": "informal_or_witness", "modality": "estimated", "value_text": "12",
        }
        resolved, verdicts = resolve_ledger([recorded, witness], mode="current")
        self.assertEqual(verdicts[0]["state"], "unconfirmed_or_unavailable")
        self.assertIsNone(verdicts[0]["value_text"])
        by_id = {c["claim_id"]: c for c in resolved}
        self.assertEqual(by_id["official"]["disposition"], "unconfirmed_or_unavailable")
        self.assertEqual(by_id["report"]["disposition"], "non_establishing")

    def test_deepseek_request_disables_thinking_and_records_reasoning_tokens(self):
        model = Model(replace(self.cfg, seed=42), self.trace)
        response = Mock(status_code=200)
        response.json.return_value = {
            "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                {"function": {"name": "probe", "arguments": '{"key":"ok"}'}}]}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1,
                      "completion_tokens_details": {"reasoning_tokens": 0}},
        }
        with patch("requests.Session.post", return_value=response) as post:
            self.assertEqual(model.ask("probe", "Choose", {}, obj(key=text("ok"))), {"key": "ok"})
        payload = post.call_args.kwargs["json"]
        self.assertEqual((payload["chat_template_kwargs"], payload["seed"]), ({"thinking": False}, 42))
        self.assertEqual(self.trace.steps[0]["reasoning_tokens"], 0)

    def test_thinking_param_setting_selects_the_request_field(self):
        router = replace(self.cfg, model="deepseek/deepseek-v4.1-flash-1017-free",
                         url="https://api.tokenrouter.com/v1/chat/completions")
        # auto keeps the host/model rule: a DeepSeek model on another host gets chat_template_kwargs.
        self.assertEqual(_provider_extra_params(router), {"chat_template_kwargs": {"thinking": False}})
        self.assertEqual(_provider_extra_params(replace(router, thinking_param="thinking")),
                         {"thinking": {"type": "disabled"}})
        self.assertEqual(_provider_extra_params(replace(router, thinking_param="thinking", thinking=True)),
                         {"thinking": {"type": "enabled"}})
        self.assertEqual(_provider_extra_params(replace(router, thinking_param="none")), {})
        official = replace(self.cfg, url="https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(_provider_extra_params(official), {"thinking": {"type": "disabled"}})
        with patch.dict(os.environ, {"ROUND2_MODEL_URL": router.url, "ROUND2_MODEL": router.model,
                                     "ROUND2_THINKING_PARAM": "thinking"}):
            self.assertEqual(ModelSettings.load().thinking_param, "thinking")
        with patch.dict(os.environ, {"ROUND2_MODEL_URL": router.url, "ROUND2_MODEL": router.model,
                                     "ROUND2_THINKING_PARAM": "bogus"}):
            with self.assertRaises(ConfigurationError):
                ModelSettings.load()
