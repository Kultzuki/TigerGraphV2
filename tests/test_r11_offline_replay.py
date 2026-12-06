"""Offline replay & regression tests for Meridian R11 structured plan canonicalization,
EventSeries entity-ID resolution, sibling structured-call merging, and fast-path gating.

Uses scripted model outputs and fixture graph responses only (zero live network or LLM calls).
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from round2.evidence_refs import TimePolicy
from round2.executor import ToolExecutor, canonicalize_with_catalog, resolve_claim_event_from_scope
from round2.ledger import EvidenceLedger
from round2.model import ModelSettings, ToolCall
from round2.projection import direct_answer
from round2.tool_results import Coverage, Gap, ToolResult
from round2.tool_schemas import canonical_tool_call
from round2.tools import CorpusCatalog, load_corpus_catalog
from round2.trace import TraceRecorder
from round2.v5.agent import PlanComposeAgent, coalesce_turn_calls
from test_composer import ScriptedModel, submit


def _fixture_catalog() -> CorpusCatalog:
    return CorpusCatalog(
        summer_years=(1992, 2004, 2008, 2012, 2016, 2024, 2028),
        winter_years=(1992, 2010, 2014, 2018, 2022, 2026),
        sports=("athletics", "cycling", "judo", "shooting", "snowboarding", "swimming", "taekwondo"),
        disciplines=("athletics", "cycling", "mountain bike", "rifle", "swimming", "track"),
        event_series=(
            ("ser-mtb-xc-w", "Summer", "cycling", "mountain bike", "women", "cross-country", "individual"),
            ("ser-hammer-m", "Summer", "athletics", "athletics", "men", "hammer throw", "individual"),
            ("ser-decathlon-m", "Summer", "athletics", "athletics", "men", "decathlon", "individual"),
            ("ser-tkd-80-m", "Summer", "taekwondo", "taekwondo", "men", "80 kg", "individual"),
            ("ser-judo-100-m", "Summer", "judo", "judo", "men", "+100 kg", "individual"),
            ("ser-rifle-10m-w", "Summer", "shooting", "rifle", "women", "10 m air rifle", "individual"),
            ("ser-pistol-10m-w", "Summer", "shooting", "pistol", "women", "10 m air pistol", "individual"),
            ("ser-omnium-w", "Summer", "cycling", "track", "women", "omnium", "individual"),
            ("ser-100m-m", "Summer", "athletics", "athletics", "men", "100 m", "individual"),
            ("ser-snow-hp-w", "Winter", "snowboarding", "snowboarding", "women", "halfpipe", "individual"),
            # Deliberately ambiguous event_name across two distinct series (men vs women)
            ("ser-swim-100-m", "Summer", "swimming", "swimming", "men", "100 m freestyle", "individual"),
            ("ser-swim-100-w", "Summer", "swimming", "swimming", "women", "100 m freestyle", "individual"),
        ),
        claim_events=(
            ("ev-2028-100m-m", "ser-100m-m", 2028, "Summer", "athletics", "athletics", "men", "100 m", ("SYN-EV-100M",)),
            ("ev-2028-omnium-w", "ser-omnium-w", 2028, "Summer", "cycling", "track", "women", "omnium", ("SYN-EV-OMNIUM",)),
            ("ev-2028-pistol-w", "ser-pistol-10m-w", 2028, "Summer", "shooting", "pistol", "women", "10 m air pistol", ("SYN-EV-PISTOL",)),
        ),
        claim_topics=("venue", "bronze_medallist", "entry_count", "participant_count"),
    )


class _OneShotPlanModel(ScriptedModel):
    """Emits a scripted list of ToolCalls on turn 1, then delegates any follow-up to ScriptedModel."""

    def __init__(self, trace, cfg, plan_calls: list[tuple[str, dict]], followups=()):
        super().__init__(trace, cfg, list(followups))
        self._plan_calls = plan_calls
        self._turn = 0

    def chat_turn(self, name, messages, tools, **kwargs):
        self._turn += 1
        if self._turn == 1:
            self.calls += 1
            tcs = [ToolCall(f"tc_{i}", n, json.dumps(a)) for i, (n, a) in enumerate(self._plan_calls)]
            raw = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments_raw}}
                    for tc in tcs
                ],
            }
            return SimpleNamespace(
                content=None, tool_calls=tcs, raw_message=raw,
                input_tokens=100, output_tokens=20, ms=5,
            )
        return super().chat_turn(name, messages, tools, **kwargs)


class OfflineReplayCanonicalizationTests(unittest.TestCase):
    def setUp(self):
        self.catalog = _fixture_catalog()

    def test_load_corpus_catalog_reads_event_series_vertices_when_available(self):
        conn = MagicMock()
        conn.runInstalledQuery.return_value = [{
            "rows": [{"v_id": "2024-summer", "attributes": {"year": 2024, "season": "Summer"}}],
            "sports": ["athletics"],
            "disciplines": ["athletics"],
            "claim_times": [],
        }]
        conn.getVertices.return_value = [{
            "v_id": "ser-decathlon-m",
            "attributes": {
                "id": "ser-decathlon-m",
                "season": "Summer",
                "sport": "Athletics",
                "discipline": "Athletics",
                "gender": "Men",
                "event_name": "Decathlon",
                "event_format": "Individual",
            },
        }]
        cat = load_corpus_catalog(conn)
        self.assertEqual(
            cat.event_series,
            (("ser-decathlon-m", "Summer", "athletics", "athletics", "men", "decathlon", "individual"),),
        )

    def test_equivalent_event_plans_resolve_to_same_series_id_and_tg_params(self):
        pairs = [
            # Variant 1: discipline vs season on unique EventSeries
            (
                "olympic_events",
                {"mode": "trend", "metric": "nations", "season": "Summer", "sport": "cycling", "gender": "women", "event_name": "cross-country"},
                {"mode": "trend", "metric": "nations", "discipline": "mountain bike", "sport": "cycling", "gender": "women", "event_name": "cross-country"},
            ),
            # Variant 2: omitted sport vs explicit sport on unique EventSeries
            (
                "olympic_events",
                {"mode": "trend", "metric": "nations", "gender": "men", "event_name": "hammer throw"},
                {"mode": "trend", "metric": "nations", "sport": "athletics", "gender": "men", "event_name": "Hammer Throw"},
            ),
            # Variant 3: Wikipedia Olympic title boilerplate in event_name
            (
                "olympic_events",
                {"mode": "trend", "metric": "nations", "sport": "taekwondo", "season": "Summer", "gender": "men", "event_name": "80 kg"},
                {"mode": "trend", "metric": "nations", "sport": "taekwondo", "season": "Summer", "gender": "men", "event_name": "at the Summer Olympics – Men's 80 kg"},
            ),
            # Variant 4: redundant discipline == sport vs discipline only vs sport only
            (
                "olympic_events",
                {"mode": "extrema", "metric": "nations", "year": 2024, "season": "Summer", "discipline": "swimming"},
                {"mode": "extrema", "metric": "nations", "year": 2024, "season": "Summer", "sport": "swimming", "discipline": "swimming"},
            ),
            # Variant 5: sport-wide cycling with redundant discipline='cycling'
            (
                "olympic_events",
                {"mode": "extrema", "metric": "nations", "year": 2024, "season": "Summer", "sport": "cycling"},
                {"mode": "extrema", "metric": "nations", "year": 2024, "season": "Summer", "sport": "cycling", "discipline": "cycling"},
            ),
            # Variant 6: sport-only unambiguous season inference
            (
                "olympic_medals",
                {"mode": "results", "sport": "judo", "color": "gold"},
                {"mode": "results", "sport": "judo", "season": "Summer", "color": "gold"},
            ),
            # Variant 7: unambiguous year -> season on athlete_results
            (
                "athlete_results",
                {"person_name": "Alex Rivera", "year": 2028, "season": "Summer", "color": "gold"},
                {"person_name": "Alex Rivera", "year": 2028, "color": "gold"},
            ),
            # Variant 8: films anchor_role -> role when related=False
            (
                "films",
                {"person_name": "Pat Director", "anchor_role": "director", "gross_under_multiple": 2},
                {"person_name": "Pat Director", "role": "director", "anchor_role": "director", "gross_under_multiple": 2},
            ),
        ]
        for tool, a, b in pairs:
            ca = canonicalize_with_catalog(tool, a, self.catalog)
            cb = canonicalize_with_catalog(tool, b, self.catalog)
            tga, _ = canonical_tool_call(tool, ca)
            tgb, _ = canonical_tool_call(tool, cb)
            self.assertEqual(tga, tgb, f"Mismatch for {tool}: {a} vs {b}")

    def test_distinct_scopes_and_ambiguous_series_remain_distinct(self):
        # Shared Summer/Winter year 1992 must NOT infer a single season.
        y92 = canonicalize_with_catalog("athlete_results", {"person_name": "Alex", "year": 1992}, self.catalog)
        self.assertNotIn("season", y92)

        # Ambiguous event_name matching both men and women must NOT bind a series_id.
        amb = canonicalize_with_catalog(
            "olympic_events",
            {"mode": "list", "sport": "swimming", "event_name": "100 m freestyle", "year": 2024},
            self.catalog,
        )
        self.assertNotIn("series_id", amb)

        # Distinct genders resolve to distinct series_ids.
        men = canonicalize_with_catalog(
            "olympic_events",
            {"mode": "list", "sport": "swimming", "gender": "men", "event_name": "100 m freestyle", "year": 2024},
            self.catalog,
        )
        women = canonicalize_with_catalog(
            "olympic_events",
            {"mode": "list", "sport": "swimming", "gender": "women", "event_name": "100 m freestyle", "year": 2024},
            self.catalog,
        )
        self.assertEqual(men["series_id"], "ser-swim-100-m")
        self.assertEqual(women["series_id"], "ser-swim-100-w")
        self.assertNotEqual(men, women)

        # Distinct editions must NOT merge.
        tcs_diff_filters = [
            ToolCall("c1", "olympic_medals", json.dumps({"year": 2012, "sport": "judo", "color": "gold", "outputs": ["winners"]})),
            ToolCall("c2", "olympic_medals", json.dumps({"year": 2016, "sport": "judo", "color": "silver", "outputs": ["winners"]})),
        ]
        eff, absorbed = coalesce_turn_calls(tcs_diff_filters, self.catalog)
        self.assertEqual(len(eff), 2)
        self.assertEqual(absorbed, {})

    def test_sibling_year_calls_merge_identically_to_single_years_call(self):
        split_calls = [
            ToolCall("c1", "olympic_medals", json.dumps({
                "mode": "results", "sport": "judo", "gender": "men", "event_name": "+100 kg",
                "color": "gold", "year": 2004, "outputs": ["winners"], "asks": ["2004 winner"],
            })),
            ToolCall("c2", "olympic_medals", json.dumps({
                "mode": "results", "sport": "judo", "gender": "men", "event_name": "+100 kg",
                "color": "gold", "year": 2012, "outputs": ["winners"], "asks": ["2012 winner"],
            })),
            ToolCall("c3", "olympic_medals", json.dumps({
                "mode": "results", "sport": "judo", "gender": "men", "event_name": "+100 kg",
                "color": "gold", "year": 2016, "outputs": ["winners"], "asks": ["2016 winner"],
            })),
        ]
        single_call = [
            ToolCall("s1", "olympic_medals", json.dumps({
                "mode": "results", "sport": "judo", "gender": "men", "event_name": "+100 kg",
                "color": "gold", "years": [2004, 2012, 2016], "outputs": ["winners"],
                "asks": ["2004 winner", "2012 winner", "2016 winner"],
            })),
        ]
        eff_split, absorbed = coalesce_turn_calls(split_calls, self.catalog)
        eff_single, _ = coalesce_turn_calls(single_call, self.catalog)
        self.assertEqual(len(eff_split), 1)
        self.assertEqual(len(absorbed), 2)
        tg_split, _ = canonical_tool_call(eff_split[0][1], json.loads(eff_split[0][2]))
        tg_single, _ = canonical_tool_call(eff_single[0][1], json.loads(eff_single[0][2]))
        self.assertEqual(tg_split, tg_single)

    def test_merged_complementary_repeat_winners_bypasses_composition_with_identical_tg_trace(self):
        def run_plan(plan_calls):
            with tempfile.TemporaryDirectory() as tmp:
                trace = TraceRecorder("rep", Path(tmp) / "req.jsonl", max_graph_calls=20)
                cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 20, 0, 20, followup_rounds=0)
                model = _OneShotPlanModel(trace, cfg, plan_calls)
                structured = MagicMock()

                def fake_medal_results(scope, color="", **kwargs):
                    trace.graph_call("round2_events", scope.params(), lambda: [1, 2])
                    trace.graph_call("round2_medal_results", {"color": color, "event_format": scope.event_format}, lambda: [1, 2])
                    rows = [
                        {
                            "id": "aw1", "event_id": "e1", "series_id": "ser-snow-hp-w", "year": 2018, "season": "Winter",
                            "sport": "snowboarding", "event_name": "halfpipe", "event_label": "Women's halfpipe",
                            "gender": "women", "event_format": "individual", "color": "gold", "noc_code": "USA",
                            "claims": [{"recipients": [{"person_id": "p1", "name": "Chloe Sample", "noc_code": "USA", "references": [{"doc_id": "DOC-2018"}]}]}],
                            "recipients": [{"person_id": "p1", "name": "Chloe Sample", "noc_code": "USA", "references": [{"doc_id": "DOC-2018"}]}],
                            "references": [{"doc_id": "DOC-2018"}],
                        },
                        {
                            "id": "aw2", "event_id": "e2", "series_id": "ser-snow-hp-w", "year": 2022, "season": "Winter",
                            "sport": "snowboarding", "event_name": "halfpipe", "event_label": "Women's halfpipe",
                            "gender": "women", "event_format": "individual", "color": "gold", "noc_code": "USA",
                            "claims": [{"recipients": [{"person_id": "p1", "name": "Chloe Sample", "noc_code": "USA", "references": [{"doc_id": "DOC-2022"}]}]}],
                            "recipients": [{"person_id": "p1", "name": "Chloe Sample", "noc_code": "USA", "references": [{"doc_id": "DOC-2022"}]}],
                            "references": [{"doc_id": "DOC-2022"}],
                        },
                    ]
                    return ToolResult(
                        rows,
                        Coverage(scope.params(), "award", 2, 2, 2, "fixture", ()),
                        {"vacancies": [], "event_claims_clear": True},
                    )

                structured.medal_results.side_effect = fake_medal_results
                evidence = MagicMock()
                agent = PlanComposeAgent(None, trace, model, structured=structured, evidence=evidence, catalog=self.catalog)
                ans = agent.answer("Which snowboarders won the same Winter Olympic event twice?")
                tg_seq = [(s["query"], s["params"]) for s in ans["trace"] if s.get("tigergraph")]
                return ans, tg_seq, model.calls

        split_plan = [
            ("olympic_medals", {"mode": "results", "sport": "snowboarding", "season": "Winter", "color": "gold", "event_format": "individual", "outputs": ["repeat_winners"]}),
            ("olympic_medals", {"mode": "results", "sport": "snowboarding", "season": "Winter", "color": "gold", "event_format": "team", "outputs": ["repeat_winners"]}),
        ]
        unified_plan = [
            ("olympic_medals", {"mode": "results", "sport": "snowboarding", "season": "Winter", "color": "gold", "outputs": ["repeat_winners"], "asks": ["repeat winners"]}),
        ]
        ans1, seq1, calls1 = run_plan(split_plan)
        ans2, seq2, calls2 = run_plan(unified_plan)
        self.assertEqual(seq1, seq2)
        self.assertEqual(calls1, 1)
        self.assertEqual(calls2, 1)
        self.assertEqual(ans1["status"], "answered")
        self.assertEqual(ans1["citations"], ["DOC-2018", "DOC-2022"])
        self.assertEqual(ans1["citations"], ans2["citations"])

    def test_merged_athlete_results_fast_path_vs_unresolved_roster_recovery(self):
        def run_athlete(with_unresolved_roster: bool):
            with tempfile.TemporaryDirectory() as tmp:
                trace = TraceRecorder("ath", Path(tmp) / "req.jsonl", max_graph_calls=20)
                cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 20, 0, 20, followup_rounds=0)
                plan_calls = [
                    ("athlete_results", {"person_name": "Jordan Sample", "outputs": ["athlete_career"], "asks": ["Jordan Sample individual Olympic medals"]}),
                    ("athlete_results", {"person_name": "Jordan Sample", "event_format": "team", "outputs": ["athlete_career"], "asks": ["Jordan Sample team Olympic medals"]}),
                ]
                fallback_submit = submit([{
                    "item": "Jordan Sample Olympic medals",
                    "kind": "fact",
                    "established": True,
                    "value": "2024 Women's vault (gold)",
                    "support": ["o1.1"],
                }])
                model = _OneShotPlanModel(trace, cfg, plan_calls, followups=[fallback_submit])
                structured = MagicMock()

                def fake_athlete(person, scope, **kwargs):
                    trace.graph_call("round2_athlete_results", {"name": person.name, "event_format": scope.event_format}, lambda: [1, 2])
                    rows = [
                        {
                            "id": "a1", "series_id": "s-v", "year": 2024, "season": "Summer", "sport": "gymnastics",
                            "event_name": "vault", "event_label": "Women's vault", "gender": "women",
                            "event_format": "individual", "color": "gold", "noc_code": "USA",
                            "recipients": [{"person_id": "p1", "name": "Jordan Sample", "noc_code": "USA"}],
                            "references": [{"doc_id": "D-VAULT"}],
                        },
                        {
                            "id": "a2", "series_id": "s-aa", "year": 2024, "season": "Summer", "sport": "gymnastics",
                            "event_name": "individual all-around", "event_label": "Women's artistic individual all-around",
                            "gender": "women", "event_format": "individual", "color": "gold", "noc_code": "USA",
                            "recipients": [{"person_id": "p1", "name": "Jordan Sample", "noc_code": "USA"}],
                            "references": [{"doc_id": "D-AA"}],
                        },
                        {
                            "id": "a3", "series_id": "s-team", "year": 2024, "season": "Summer", "sport": "gymnastics",
                            "event_name": "team all-around", "event_label": "Women's artistic team all-around",
                            "gender": "women", "event_format": "team", "color": "gold", "noc_code": "USA",
                            "recipients": [{"person_id": "p1", "name": "Jordan Sample", "noc_code": "USA"}],
                            "references": [{"doc_id": "D-TEAM"}],
                        },
                    ]
                    gaps = (Gap("c3", "recipients", "unresolved_roster", []),) if with_unresolved_roster else ()
                    return ToolResult(
                        rows,
                        Coverage(scope.params(), "award", 3, 3, 3, "fixture", gaps),
                        {"event_claims_clear": True, "people": [{"id": "p1", "name": "Jordan Sample"}]},
                    )

                structured.athlete_results.side_effect = fake_athlete
                evidence = MagicMock()
                agent = PlanComposeAgent(None, trace, model, structured=structured, evidence=evidence, catalog=self.catalog)
                ans = agent.answer("What Olympic medals did Jordan Sample win?")
                tg_seq = [(s["query"], s["params"]) for s in ans["trace"] if s.get("tigergraph")]
                return ans, tg_seq, model.calls

        # Fully covered: merges into 1 TG query, skips composition (1 LLM call),
        # AND preserves per-format ('individual' vs 'team') identity on each entry.
        ans_ok, seq_ok, calls_ok = run_athlete(with_unresolved_roster=False)
        self.assertEqual(len(seq_ok), 1)
        self.assertEqual(seq_ok[0][1]["event_format"], "")
        self.assertEqual(calls_ok, 1)
        self.assertEqual(ans_ok["status"], "answered")
        self.assertEqual(ans_ok["citations"], ["D-AA", "D-TEAM", "D-VAULT"])
        formats_seen = {entry.get("format") for entry in ans_ok["answer"]["awards"] if isinstance(entry, dict)}
        self.assertEqual(formats_seen, {"individual", "team"})

        # Incomplete roster: STILL declines fast path and goes to composer (2 LLM calls).
        ans_gap, seq_gap, calls_gap = run_athlete(with_unresolved_roster=True)
        self.assertEqual(len(seq_gap), 1)
        self.assertEqual(calls_gap, 2)
        self.assertTrue(any(
            s.get("tool") == "direct_projection" and s.get("passed") is False and s.get("blocker_code") == "unresolved_roster"
            for s in ans_gap["trace"]
        ))

    def test_time_policy_hidden_citation_still_declines_fast_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("tp", Path(tmp) / "req.jsonl")
            trace.graph_call("round2_events", {}, lambda: [1])
            cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 20, 0, 20)
            model = ScriptedModel(trace, cfg, [])
            ledger = EvidenceLedger(question="What venue hosted the event as of 2028-07-01T00:00:00Z?")
            ledger.clock.learn("DOC-LATE", 2_000_000_000, 2_000_000_000, -1)
            ledger.policy = TimePolicy.parse("known_by", "2028-07-01T00:00:00Z")
            res = ToolResult(
                [{
                    "id": "e1", "series_id": "s1", "year": 2028, "season": "Summer", "sport": "cycling",
                    "event_name": "omnium", "event_label": "Women's omnium", "gender": "women",
                    "records": [{
                        "doc_id": "DOC-LATE", "source_label": "Women's omnium", "venue": "Velodrome",
                        "date_raw": "20 July 2028", "winning_value": "", "nations": 20, "teams": None,
                        "competitors": 20, "competitors_unit": "competitors",
                        "references": [{"doc_id": "DOC-LATE"}],
                    }],
                    "references": [{"doc_id": "DOC-LATE"}],
                }],
                Coverage({"year": 2028}, "event", 1, 1, 1, "fixture"),
                {"event_claims_clear": True},
            )
            ans = direct_answer(
                "olympic_events", res,
                {"projection_method": "events", "asks": ["venue"], "outputs": ["venue"]},
                {"tool": "olympic_events", "rows": res.rows},
                ledger, trace=trace, model=model, skip_review=True, catalog=self.catalog,
            )
            self.assertIsNone(ans)
            self.assertTrue(any(
                s.get("tool") == "direct_projection" and s.get("blocker_code") == "hidden_by_time_policy"
                for s in trace.steps
            ))

    def test_merged_per_edition_calls_preserve_separate_edition_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TraceRecorder("ed", Path(tmp) / "req.jsonl", max_graph_calls=20)
            cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 20, 0, 20, followup_rounds=0)
            plan_calls = [
                ("olympic_medals", {
                    "mode": "results", "sport": "judo", "gender": "men", "event_name": "+100 kg",
                    "color": "gold", "year": 2012, "outputs": ["winners"], "asks": ["2012 winner"],
                }),
                ("olympic_medals", {
                    "mode": "results", "sport": "judo", "gender": "men", "event_name": "+100 kg",
                    "color": "gold", "year": 2016, "outputs": ["winners"], "asks": ["2016 winner"],
                }),
            ]
            model = _OneShotPlanModel(trace, cfg, plan_calls)
            structured = MagicMock()

            def fake_medals(scope, color="", **kwargs):
                trace.graph_call("round2_events", scope.params(), lambda: [1, 2])
                rows = [
                    {
                        "id": "aw-2012", "event_id": "e12", "series_id": "ser-judo-100-m", "year": 2012, "season": "Summer",
                        "sport": "judo", "event_name": "+100 kg", "event_label": "Men's +100 kg",
                        "gender": "men", "event_format": "individual", "color": "gold", "noc_code": "FRA",
                        "claims": [{"recipients": [{"person_id": "p1", "name": "Winner 2012", "noc_code": "FRA"}]}],
                        "recipients": [{"person_id": "p1", "name": "Winner 2012", "noc_code": "FRA"}],
                        "references": [{"doc_id": "DOC-2012"}],
                    },
                    {
                        "id": "aw-2016", "event_id": "e16", "series_id": "ser-judo-100-m", "year": 2016, "season": "Summer",
                        "sport": "judo", "event_name": "+100 kg", "event_label": "Men's +100 kg",
                        "gender": "men", "event_format": "individual", "color": "gold", "noc_code": "FRA",
                        "claims": [{"recipients": [{"person_id": "p2", "name": "Winner 2016", "noc_code": "FRA"}]}],
                        "recipients": [{"person_id": "p2", "name": "Winner 2016", "noc_code": "FRA"}],
                        "references": [{"doc_id": "DOC-2016"}],
                    },
                ]
                return ToolResult(
                    rows,
                    Coverage(scope.params(), "award", 2, 2, 2, "fixture", ()),
                    {"vacancies": [], "event_claims_clear": True},
                )

            structured.medal_results.side_effect = fake_medals
            agent = PlanComposeAgent(None, trace, model, structured=structured, evidence=MagicMock(), catalog=self.catalog)
            ans = agent.answer("Who won the men's +100 kg judo in 2012 and 2016?")
            self.assertEqual(model.calls, 1)
            self.assertEqual(ans["status"], "answered")
            self.assertEqual(ans["citations"], ["DOC-2012", "DOC-2016"])
            by_year = {row["year"]: row["recipients"][0] for row in ans["answer"]}
            self.assertEqual(by_year, {2012: "Winner 2012", 2016: "Winner 2016"})

    def test_paraphrased_dispute_plans_converge_to_same_tg_queries_and_preserve_deciding_source(self):
        def run_dispute(plan_calls):
            with tempfile.TemporaryDirectory() as tmp:
                trace = TraceRecorder("disp", Path(tmp) / "req.jsonl", max_graph_calls=20)
                cfg = ModelSettings("m", "https://example.invalid", "k", 16, 16, 20, 0, 20, followup_rounds=0)
                final_submit = submit([{
                    "item": "Confirmed venue",
                    "kind": "verdict",
                    "established": True,
                    "value": "VELO Sport Center",
                    "support": ["o1.1"],
                }])
                model = _OneShotPlanModel(trace, cfg, plan_calls, followups=[final_submit])
                evidence = MagicMock()
                evidence.time_policy = None

                def fake_ledger(event_ids=(), person_ids=(), doc_ids=(), topic="", mode="current", at=None, expand_cluster=True):
                    trace.graph_call("tg_claim_ledger", {
                        "event_ids": list(event_ids), "topic_filter": topic, "mode": mode, "at": at, "expand_cluster": expand_cluster,
                    }, lambda: [1])
                    rows = [{
                        "claim_id": "c1", "doc_id": "SYN-SRC-DECIDING", "topic_key": "venue",
                        "exact_quote": "Final venue is VELO Sport Center.", "source_passage": "Final venue is VELO Sport Center.",
                        "authority_rank": 1, "published_epoch": 1848000000, "references": [{"doc_id": "SYN-SRC-DECIDING"}],
                    }]
                    return ToolResult(
                        rows,
                        Coverage({"event_ids": list(event_ids), "topic": topic, "mode": mode, "at": at}, "claim", 1, 1, 1, "fixture"),
                        {
                            "events": [{
                                "id": event_ids[0], "year": 2028, "sport": "cycling",
                                "records": [{"doc_id": "SYN-EV-OMNIUM", "source_label": "Women's omnium"}],
                                "references": [{"doc_id": "SYN-EV-OMNIUM"}],
                            }],
                            "verdicts": [{"topic_key": "venue", "state": "resolved", "deciding_doc_id": "SYN-SRC-DECIDING", "value": "VELO Sport Center"}],
                        },
                    )

                def fake_passages(doc_id, offset=0, limit=12):
                    trace.graph_call("round2_document_passages", {"source_doc": [doc_id]}, lambda: [1])
                    return ToolResult(
                        [{"passage_id": "p1", "doc_id": doc_id, "title": "Omnium", "document_kind": "event",
                          "section": "Body", "text": "The event was held at VELO Sport Center.",
                          "references": [{"doc_id": doc_id}]}],
                        Coverage({"doc_id": doc_id}, "passage", 1, 1, 1, "fixture"),
                        {"doc_id": doc_id, "title": "Omnium"},
                    )

                evidence.get_claim_ledger.side_effect = fake_ledger
                evidence.document_passages.side_effect = fake_passages
                agent = PlanComposeAgent(None, trace, model, structured=MagicMock(), evidence=evidence, catalog=self.catalog)
                ans = agent.answer("What venue hosted the 2028 women's omnium?")
                tg_seq = [(s["query"], s["params"]) for s in ans["trace"] if s.get("tigergraph")]
                return ans, tg_seq

        plan_a = [("olympic_events", {
            "mode": "list", "year": 2028, "sport": "cycling", "gender": "women",
            "event_name": "Omnium", "read_event_evidence": True, "asks": ["Confirmed venue"],
        })]
        plan_b = [
            ("olympic_events", {
                "mode": "list", "year": 2028, "discipline": "track", "sport": "cycling",
                "gender": "women", "event_name": "Women's Omnium", "asks": ["Confirmed venue"],
            }),
            ("get_claim_ledger", {"event_ids": ["ev-2028-omnium-w"], "asks": ["Confirmed venue"]}),
        ]
        ans_a, seq_a = run_dispute(plan_a)
        ans_b, seq_b = run_dispute(plan_b)
        self.assertEqual(seq_a, seq_b)
        self.assertEqual([q for q, _ in seq_a], ["tg_claim_ledger", "round2_document_passages"])
        self.assertEqual(seq_a[0][1]["event_ids"], ["ev-2028-omnium-w"])
        self.assertEqual(ans_a["citations"], ["SYN-SRC-DECIDING"])
        self.assertEqual(ans_a["citations"], ans_b["citations"])

    def test_distinct_dispute_events_topics_cutoffs_and_broad_search_fallback(self):
        # Distinct typed scopes resolve to distinct event_ids.
        ev_100 = resolve_claim_event_from_scope({"year": 2028, "series_id": "ser-100m-m"}, self.catalog)
        ev_omn = resolve_claim_event_from_scope({"year": 2028, "series_id": "ser-omnium-w"}, self.catalog)
        self.assertIsNotNone(ev_100)
        self.assertIsNotNone(ev_omn)
        self.assertNotEqual(ev_100[0], ev_omn[0])

        # Non-claim editions/series stay on normal retrieval (return None).
        self.assertIsNone(resolve_claim_event_from_scope({"year": 2024, "series_id": "ser-100m-m"}, self.catalog))
        self.assertIsNone(resolve_claim_event_from_scope({"year": 2028, "series_id": "ser-decathlon-m"}, self.catalog))

        # Free-text hipporag_search queries are NEVER rewritten; broad search remains intact.
        tcs = [ToolCall("s1", "hipporag_search", json.dumps({"query": "2028 women's omnium venue change"}))]
        eff, absorbed = coalesce_turn_calls(tcs, self.catalog)
        self.assertEqual(len(eff), 1)
        self.assertEqual(eff[0][1], "hipporag_search")
        self.assertEqual(absorbed, {})

        # Validated distinct topics stay distinct; unvalidated free-text topic is dropped upfront.
        c_venue = canonicalize_with_catalog("get_claim_ledger", {"event_ids": ["ev-2028-omnium-w"], "topic": "Venue"}, self.catalog)
        c_entry = canonicalize_with_catalog("get_claim_ledger", {"event_ids": ["ev-2028-omnium-w"], "topic": "entry_count"}, self.catalog)
        c_invalid = canonicalize_with_catalog("get_claim_ledger", {"event_ids": ["ev-2028-omnium-w"], "topic": "random free text"}, self.catalog)
        self.assertEqual(c_venue["topic"], "venue")
        self.assertEqual(c_entry["topic"], "entry_count")
        self.assertNotEqual(c_venue, c_entry)
        self.assertNotIn("topic", c_invalid)

        # Distinct time cutoffs remain distinct in canonical_tool_call.
        tg_early, _ = canonical_tool_call("get_claim_ledger", {"event_ids": ["ev-2028-omnium-w"], "mode": "known_by", "at": "2028-07-26T12:00:00Z"})
        tg_late, _ = canonical_tool_call("get_claim_ledger", {"event_ids": ["ev-2028-omnium-w"], "mode": "known_by", "at": "2028-07-28T12:00:00Z"})
        self.assertNotEqual(tg_early["at"], tg_late["at"])


if __name__ == "__main__":
    unittest.main()
