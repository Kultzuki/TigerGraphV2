import json
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from round2.claim_resolution import build_resolution_notes, resolve_ledger
from round2.corpus import stable_id
from round2.evidence_tools import EvidenceTools
from round2.model import ChatTurnResult, Model, ModelSettings, ToolCall
from round2.react_agent import ReActAgent
from round2.tool_results import Coverage, ToolResult
from round2.tool_schemas import format_tool_observation
from round2.trace import TraceRecorder


def claim(
    doc: str,
    topic_key: str,
    value_text: str | None,
    *,
    source_class: str,
    modality: str = "recorded",
    population_scope: str = "",
    published_epoch: int = 100,
    published_at: str = "",
    observed_at: str = "",
    effective_from: str = "",
    effective_until: str = "",
    valid_from_epoch: int = -1,
    valid_until_epoch: int = -1,
    quote: str | None = None,
    links: tuple = (),
) -> dict:
    quote = quote or f"{doc} records {topic_key}."
    return {
        "claim_id": f"{doc}:{topic_key}",
        "doc_id": doc,
        "topic_key": topic_key,
        "population_scope": population_scope,
        "source_class": source_class,
        "source_name": doc,
        "value_text": value_text or "",
        "modality": modality,
        "exact_quote": quote,
        "published_epoch": published_epoch,
        "published_at": published_at,
        "observed_at": observed_at,
        "effective_from": effective_from,
        "effective_until": effective_until,
        "valid_from_epoch": valid_from_epoch,
        "valid_until_epoch": valid_until_epoch,
        "links": list(links),
        "references": [{"doc_id": doc, "text": quote}],
    }


def _turn(*calls: ToolCall) -> ChatTurnResult:
    return ChatTurnResult(
        content="",
        tool_calls=calls,
        finish_reason="tool_calls",
        raw_message={
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments_raw}}
                for c in calls
            ],
        },
    )


def _tc(tc_id: str, name: str, args: dict) -> ToolCall:
    return ToolCall(id=tc_id, name=name, arguments_raw=json.dumps(args))


class ClaimRegressions(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.trace = TraceRecorder("fixture", Path(temp.name) / "requests.jsonl")
        self.cfg = ModelSettings("test", "https://example.invalid/v1", "unused", 10, 10, 10, 0, 35)

    def test_anonymous_entries_leave_names_unavailable(self):
        rows = [
            claim("register", "entry_count", "26", source_class="official_record"),
            claim("register", "reserve_entry_ids", "R1, R2", source_class="official_record"),
            claim(
                "register",
                "reserve_names",
                None,
                source_class="official_record",
                modality="unavailable",
                quote="The two entries are anonymous reserve slots.",
            ),
            claim("jury", "nonstarter_count", "2", source_class="official_decision", modality="certified"),
            claim("jury", "starter_count", "24", source_class="official_decision", modality="certified"),
            claim("newsletter", "starter_count", "26", source_class="secondary_media"),
        ]
        resolved, verdicts = resolve_ledger(rows, mode="current")
        by_topic = {v["topic_key"]: v for v in verdicts}
        self.assertEqual(by_topic["reserve_names"]["state"], "unconfirmed_or_unavailable")
        self.assertIsNone(by_topic["reserve_names"]["value_text"])
        self.assertEqual(by_topic["reserve_names"]["supporting_doc_ids"], ["register"])

        by_id = {c["claim_id"]: c for c in resolved}
        self.assertEqual(by_id["newsletter:starter_count"]["disposition"], "lower_tier")
        self.assertEqual(by_id["jury:starter_count"]["disposition"], "authoritative")

        evidence = MagicMock()
        evidence.get_claim_ledger.return_value = ToolResult(
            resolved,
            Coverage({}, "claim", len(resolved), len(resolved), len(resolved), "fixture"),
            {"mode": "current", "at": None, "verdicts": verdicts, "events": [], "people": [], "documents": []},
        )
        model = Model(self.cfg, self.trace)
        model.chat_turn = MagicMock(side_effect=[
            _turn(_tc("c1", "get_claim_ledger", {"event_ids": ["E1"]})),
            _turn(_tc("s1", "submit_answer", {
                "status": "not_in_corpus",
                "answer": "Reserve names are anonymous and unavailable.",
                "explanation": "The registration record states the two reserve entries are anonymous slots.",
                "citations": ["jury", "register"],
                "requested_items": [{"item": "Entrants who scratched", "kind": "fact", "established": False, "doc_ids": ["register"]}],
            })),
        ])
        ans = ReActAgent(None, self.trace, model, structured=MagicMock(), evidence=evidence).answer(
            "Name the entrants who scratched before the spring meet."
        )
        self.assertEqual(ans["status"], "not_in_corpus")
        self.assertEqual(ans["citations"], ["jury", "register"])

    def test_relationship_cannot_be_inferred_from_distinct_athletes_or_ids(self):
        rows = [
            claim("delegation", "distinct_athletes", "true", source_class="official_record"),
            claim("register", "athlete_registration_id", "ATH-17", source_class="official_record"),
            claim("register", "family_relationship", None, source_class="official_record", modality="unavailable"),
            claim("delegation", "family_relationship", None, source_class="official_record", modality="unavailable"),
        ]
        _, verdicts = resolve_ledger(rows, mode="current")
        by_topic = {v["topic_key"]: v for v in verdicts}
        rel = by_topic["family_relationship"]
        self.assertEqual(rel["state"], "unconfirmed_or_unavailable")
        self.assertIsNone(rel["value_text"])
        self.assertEqual(rel["supporting_doc_ids"], ["delegation", "register"])

    def test_partial_claim_resolution_rejects_answered_when_evidence_claim_unsupported(self):
        rows = [
            claim("register", "entry_count", "26", source_class="official_record"),
            claim("register", "reserve_names", None, source_class="official_record", modality="unavailable"),
        ]
        resolved, verdicts = resolve_ledger(rows, mode="current")
        evidence = MagicMock()
        evidence.get_claim_ledger.return_value = ToolResult(
            resolved,
            Coverage({}, "claim", 2, 2, 2, "fixture"),
            {"mode": "current", "at": None, "verdicts": verdicts, "events": [], "people": [], "documents": []},
        )
        model = Model(self.cfg, self.trace)
        model.chat_turn = MagicMock(side_effect=[
            _turn(_tc("c1", "get_claim_ledger", {"doc_ids": ["register"]})),
            _turn(_tc("s1", "submit_answer", {
                "status": "answered",
                "answer": "26 entered.",
                "explanation": "Entry count is 26, reserve names unavailable.",
                "citations": ["register"],
                "requested_items": [
                    {"item": "Entry count", "kind": "fact", "established": True, "doc_ids": ["register"]},
                    {"item": "Reserve names", "kind": "fact", "established": False, "doc_ids": ["register"]},
                ],
            })),
            _turn(_tc("s2", "submit_answer", {
                "status": "partial",
                "answer": {"entry_count": 26, "reserve_names": None},
                "explanation": "26 entered; reserve names are unavailable.",
                "citations": ["register"],
                "requested_items": [
                    {"item": "Entry count", "kind": "fact", "established": True, "doc_ids": ["register"]},
                    {"item": "Reserve names", "kind": "fact", "established": False, "doc_ids": ["register"]},
                ],
            })),
        ])
        ans = ReActAgent(None, self.trace, model, structured=MagicMock(), evidence=evidence).answer(
            "How many entered, and who held the reserves?"
        )
        self.assertEqual(ans["status"], "partial")
        self.assertEqual(ans["citations"], ["register"])
        self.assertEqual(model.chat_turn.call_count, 3)

    def test_revision_with_supersedes_and_later_blog_repeats(self):
        draft = claim(
            "draft",
            "venue",
            "East Hall",
            source_class="official_draft",
            modality="provisional",
            published_epoch=100,
            quote="The initial schedule assigned the final to East Hall.",
        )
        final = claim(
            "decision",
            "venue",
            "North Field",
            source_class="official_decision",
            modality="certified",
            published_epoch=200,
            quote="The organizers reassigned the final to North Field.",
            links=[{"related_id": draft["claim_id"], "doc_id": "draft", "relation": "supersedes"}],
        )
        late_blog = claim(
            "blog",
            "venue",
            "East Hall",
            source_class="secondary_media",
            modality="reported",
            published_epoch=300,
            quote="The blog still lists East Hall.",
            links=[{"related_id": draft["claim_id"], "doc_id": "draft", "relation": "repeats"}],
        )
        resolved, verdicts = resolve_ledger([draft, final, late_blog], mode="current")
        by_id = {c["claim_id"]: c for c in resolved}
        self.assertEqual(by_id[final["claim_id"]]["disposition"], "authoritative")
        self.assertEqual(by_id[draft["claim_id"]]["disposition"], "superseded")
        self.assertEqual(by_id[late_blog["claim_id"]]["disposition"], "stale_repetition")
        self.assertEqual(verdicts[0]["value_text"], "North Field")
        self.assertEqual(verdicts[0]["supporting_doc_ids"], ["decision"])

    def test_distinct_population_scopes_resolve_independently(self):
        rows = [
            claim(
                "register",
                "competitor_count",
                "18",
                source_class="official_record",
                population_scope="registered_entries",
                quote="There were 18 entry slots.",
            ),
            claim(
                "jury",
                "competitor_count",
                "16",
                source_class="official_decision",
                modality="certified",
                population_scope="confirmed_starters",
                quote="Only 16 entrants started.",
            ),
            claim(
                "newsletter",
                "competitor_count",
                "18",
                source_class="secondary_media",
                population_scope="confirmed_starters",
                quote="Eighteen athletes competed at the meet.",
            ),
        ]
        resolved, verdicts = resolve_ledger(rows, mode="current")
        by_scope = {v["population_scope"]: v for v in verdicts}
        self.assertEqual(by_scope["registered_entries"]["value_text"], "18")
        self.assertEqual(by_scope["confirmed_starters"]["value_text"], "16")
        by_id = {c["claim_id"]: c for c in resolved}
        self.assertEqual(by_id["newsletter:competitor_count"]["disposition"], "lower_tier")

    def test_absence_of_record_audit_and_witness_report_remain_unconfirmed(self):
        audit = claim(
            "audit",
            "pause_exists",
            None,
            source_class="official_record",
            modality="unavailable",
            quote="The review could neither confirm nor rule out an interruption.",
        )
        witness = claim(
            "observer",
            "pause_exists",
            "true",
            source_class="informal_or_witness",
            modality="reported",
            quote="A participant reported a pause near the end of the meet.",
        )
        resolved, verdicts = resolve_ledger([audit, witness], mode="current")
        self.assertEqual(verdicts[0]["state"], "unconfirmed_or_unavailable")
        self.assertIsNone(verdicts[0]["value_text"])
        by_id = {c["claim_id"]: c for c in resolved}
        self.assertEqual(by_id["audit:pause_exists"]["disposition"], "unconfirmed_or_unavailable")
        self.assertEqual(by_id["observer:pause_exists"]["disposition"], "non_establishing")

    def test_separate_temporal_scopes_valid_at_vs_current(self):
        at = "2027-06-01T12:00:00+00:00"
        at_epoch = int(datetime.fromisoformat(at).timestamp())
        rows = [
            claim(
                "certificate",
                "sporting_nationality",
                "GBR",
                source_class="official_decision",
                modality="certified",
                published_epoch=at_epoch - 1000,
                valid_from_epoch=at_epoch - 1000,
                valid_until_epoch=at_epoch + 50,
            ),
            claim(
                "transfer",
                "sporting_nationality",
                "IRL",
                source_class="official_decision",
                modality="certified",
                published_epoch=at_epoch + 100,
                valid_from_epoch=at_epoch + 100,
                valid_until_epoch=-1,
            ),
        ]
        _, verdicts_cutoff = resolve_ledger(rows, mode="valid_at", at=at)
        _, verdicts_current = resolve_ledger(rows, mode="current")
        self.assertEqual(verdicts_cutoff[0]["value_text"], "GBR")
        self.assertEqual(verdicts_current[0]["value_text"], "IRL")

    def test_preliminary_report_must_have_applied_at_valid_time_cutoff(self):
        report = claim(
            "display",
            "podium_3",
            "First report",
            source_class="provisional_display",
            modality="provisional",
            published_epoch=120,
            valid_from_epoch=120,
            valid_until_epoch=-1,
        )
        before = datetime.fromtimestamp(119, tz=UTC).isoformat()
        at_start = datetime.fromtimestamp(120, tz=UTC).isoformat()

        rows_before, verdicts_before = resolve_ledger([report], mode="valid_at", at=before)
        self.assertEqual(rows_before[0]["disposition"], "outside_valid_time")
        self.assertEqual(verdicts_before[0]["state"], "no_applicable_claims")

        rows_at, verdicts_at = resolve_ledger([report], mode="valid_at", at=at_start)
        self.assertEqual(len(rows_at), 1)
        self.assertEqual(verdicts_at[0]["state"], "provisional")
        self.assertEqual(verdicts_at[0]["value_text"], "First report")
        self.assertEqual(verdicts_at[0]["supporting_doc_ids"], ["display"])

    def test_claim_ledger_observation_preserves_exact_quote_and_timestamps(self):
        quote = "The\tprimary list\n  omits names."
        row = claim(
            "register",
            "reserve_names",
            None,
            source_class="official_record",
            modality="unavailable",
            published_at="2028-07-20T10:00:00+00:00",
            observed_at="2028-07-20T09:55:00+00:00",
            effective_from="2028-07-20T10:00:00+00:00",
            quote=quote,
        )
        resolved, verdicts = resolve_ledger([row], mode="current")
        res = ToolResult(
            resolved,
            Coverage({}, "claim", 1, 1, 1, "fixture"),
            {"mode": "current", "at": None, "verdicts": verdicts, "events": [], "people": [], "documents": []},
        )
        obs = format_tool_observation("get_claim_ledger", res)
        c = obs["rows"][0]
        self.assertEqual(c["exact_quote"], quote)
        self.assertEqual(c["published_at"], "2028-07-20T10:00:00+00:00")
        self.assertEqual(c["observed_at"], "2028-07-20T09:55:00+00:00")
        self.assertEqual(c["effective_from"], "2028-07-20T10:00:00+00:00")
        self.assertEqual(c["disposition"], "unconfirmed_or_unavailable")

    def test_resolution_notes_utc_equivalence_across_date_boundary(self):
        rows = [
            claim(
                "sched",
                "scheduled_start",
                "2028-07-23 18:30 PDT",
                source_class="official_schedule",
                published_epoch=100,
                published_at="2028-07-20T00:00:00+00:00",
                quote="Match starts 2028-07-23 18:30 PDT.",
            ),
            claim(
                "feed",
                "scheduled_start",
                "2028-07-24 01:30 UTC",
                source_class="official_record",
                published_epoch=110,
                published_at="2028-07-21T00:00:00+00:00",
                quote="International feed: 24 July 2028, 01:30 UTC.",
            ),
            claim(
                "same_tz_1",
                "other_time",
                "2028-07-25 10:00 PDT",
                source_class="official_schedule",
                published_epoch=120,
            ),
            claim(
                "same_tz_2",
                "other_time",
                "2028-07-25 10:00 PDT",
                source_class="official_record",
                published_epoch=130,
            ),
        ]
        resolved, verdicts = resolve_ledger(rows, mode="current")
        notes = build_resolution_notes(resolved, verdicts, mode="current")
        utc_notes = [n for n in notes if n.startswith("Same UTC instant")]
        self.assertEqual(len(utc_notes), 1)
        self.assertIn("2028-07-24T01:30Z", utc_notes[0])
        self.assertIn("feed (2028-07-24 01:30 UTC)", utc_notes[0])
        self.assertIn("sched (2028-07-23 18:30 PDT)", utc_notes[0])
        self.assertFalse(any("2028-07-25T17:00Z" in n for n in utc_notes))
        self.assertFalse(any("T00:00Z" in n for n in utc_notes))

        # Also verify prose English date/time extraction
        prose_rows = [
            claim(
                "p_local",
                "start",
                "",
                source_class="official_schedule",
                quote="Evening match: 15 July 2028, 18:30 PDT.",
            ),
            claim(
                "p_utc",
                "start",
                "",
                source_class="official_record",
                quote="Evening match: 16 July 2028, 01:30 UTC.",
            ),
        ]
        p_res, p_ver = resolve_ledger(prose_rows, mode="current")
        p_notes = build_resolution_notes(p_res, p_ver)
        self.assertTrue(any("2028-07-16T01:30Z" in n for n in p_notes))

    def test_resolution_notes_authority_supersession_and_stale_repetition(self):
        draft = claim(
            "draft",
            "venue",
            "East Hall",
            source_class="official_draft",
            modality="provisional",
            published_epoch=100,
            published_at="2028-07-01T10:00:00+00:00",
        )
        final = claim(
            "decision",
            "venue",
            "North Field",
            source_class="official_decision",
            modality="certified",
            published_epoch=200,
            published_at="2028-07-02T12:00:00+00:00",
            links=[{"related_id": draft["claim_id"], "doc_id": "draft", "relation": "supersedes"}],
        )
        late_blog = claim(
            "blog",
            "venue",
            "East Hall",
            source_class="secondary_media",
            modality="reported",
            published_epoch=300,
            published_at="2028-07-05T08:00:00+00:00",
            links=[{"related_id": draft["claim_id"], "doc_id": "draft", "relation": "repeats"}],
        )
        resolved, verdicts = resolve_ledger([draft, final, late_blog], mode="current")
        notes = build_resolution_notes(resolved, verdicts)
        self.assertTrue(
            notes[0].startswith("Authority order: decision (official_decision, tier 5) > draft (official_draft, tier 2) > blog (secondary_media, tier 1)")
        )
        self.assertTrue(any(
            n == "Supersession: decision (tier 5, published 2028-07-02T12:00:00+00:00) supersedes draft (tier 2, published 2028-07-01T10:00:00+00:00) on 'venue'."
            for n in notes
        ))
        self.assertTrue(any(
            n == "Stale repetition: blog (published 2028-07-05T08:00:00+00:00) repeats provisional/superseded data from draft (published 2028-07-01T10:00:00+00:00); publication recency does not confer authority."
            for n in notes
        ))

    def test_resolution_notes_population_scopes_and_unavailability(self):
        rows = [
            claim("register", "entry_count", "42", source_class="official_record", population_scope="registered_entries"),
            claim("jury", "participant_count", "40", source_class="official_decision", modality="certified", population_scope="actual_starters"),
            claim("register", "reserve_names", None, source_class="official_record", modality="unavailable", population_scope="reserve_slots"),
            claim("witness", "pause_exists", "true", source_class="informal_or_witness", modality="reported"),
        ]
        resolved, verdicts = resolve_ledger(rows, mode="current")
        notes = build_resolution_notes(resolved, verdicts)
        self.assertTrue(any(
            "Distinct population scopes present: actual_starters, registered_entries" in n
            for n in notes
        ))
        self.assertTrue(any(
            "Unconfirmed/unavailable for 'reserve_names' (docs: [register])" in n
            for n in notes
        ))
        self.assertTrue(any(
            "Unconfirmed/unavailable for 'pause_exists' (docs: [witness])" in n
            for n in notes
        ))

        # Non-numeric claims with distinct scopes should not trigger population scope separation
        non_num = [
            claim("d1", "finishing_place", "Alice", source_class="official_record", population_scope="1st_place"),
            claim("d2", "finishing_place", "Bob", source_class="official_record", population_scope="2nd_place"),
        ]
        r2, v2 = resolve_ledger(non_num, mode="current")
        n2 = build_resolution_notes(r2, v2)
        self.assertFalse(any(n.startswith("Distinct population scopes present:") for n in n2))

    def test_resolution_notes_strict_cutoff_isolation(self):
        at = "2028-07-23T21:10:00-07:00"
        at_epoch = int(datetime.fromisoformat(at).timestamp())
        draft = claim(
            "SYN-EARLY",
            "podium",
            "Provisional A",
            source_class="provisional_display",
            modality="provisional",
            published_epoch=at_epoch - 60,
            published_at="2028-07-23T21:09:00-07:00",
            valid_from_epoch=at_epoch - 60,
        )
        jury = claim(
            "SYN-LATE",
            "podium",
            "Official B",
            source_class="official_decision",
            modality="certified",
            published_epoch=at_epoch + 3600,
            published_at="2028-07-23T22:10:00-07:00",
            valid_from_epoch=at_epoch + 3600,
            links=[{"related_id": draft["claim_id"], "doc_id": "SYN-EARLY", "relation": "supersedes"}],
        )
        # known_by excludes SYN-LATE completely
        res_known, ver_known = resolve_ledger([draft, jury], mode="known_by", at=at)
        notes_known = build_resolution_notes(res_known, ver_known, mode="known_by", at=at)
        joined_known = "\n".join(notes_known)
        self.assertIn("SYN-EARLY", joined_known)
        self.assertNotIn("SYN-LATE", joined_known)
        self.assertNotIn("Supersession:", joined_known)

        # valid_at marks SYN-LATE outside_valid_time, so it must not appear in Authority order or Supersession
        res_valid, ver_valid = resolve_ledger([draft, jury], mode="valid_at", at=at)
        notes_valid = build_resolution_notes(res_valid, ver_valid, mode="valid_at", at=at)
        joined_valid = "\n".join(notes_valid)
        self.assertIn("SYN-EARLY", joined_valid)
        self.assertNotIn("SYN-LATE", joined_valid)
        self.assertNotIn("Supersession:", joined_valid)

    def test_get_claim_ledger_observation_surfaces_resolution_notes_and_event_records(self):
        doc_id = "D1"
        p_text = "Official ruling: final venue is Carson Velodrome."
        pid = stable_id(doc_id, 0, len(p_text))
        cid = "claim-1"
        payload = {
            "builds": [{"v_id": "corpus", "attributes": {"id": "corpus", "verified": True}}],
            "passages": [{"v_id": pid, "attributes": {
                "id": pid, "doc_id": doc_id, "start_offset": 0, "end_offset": len(p_text),
                "section": "body", "text": p_text,
            }}],
            "documents": [{"v_id": doc_id, "attributes": {"id": doc_id, "title": "Ruling", "kind": "source_record"}}],
            "events": [{"v_id": "E1", "attributes": {
                "id": "E1", "games_id": "2028-Summer", "series_id": "S1",
            }}],
            "series": [{"v_id": "S1", "attributes": {
                "id": "S1", "sport": "Cycling", "discipline": "Track", "gender": "women",
                "event_format": "individual", "event_name": "Omnium",
            }}],
            "event_records": [{"v_id": "ER1", "attributes": {
                "id": "ER1", "event_id": "E1", "doc_id": "EVDOC1",
                "source_label": "Women's omnium", "venue": "Carson Velodrome",
                "date_raw": "30 July 2028", "competitors": 24, "competitors_state": "reported",
                "competitors_unit": "athlete", "competitors_secondary": -1,
                "competitors_secondary_unit": "", "nations": 18, "nations_state": "reported",
                "teams": None, "teams_state": "missing", "winning_value": "132 pts",
            }}],
            "people": [],
            "event_links": [{"claim_id": cid, "subject_id": "E1", "doc_id": doc_id}],
            "person_links": [],
            "links": [],
            "rows": [{
                "v_id": cid,
                "attributes": {
                    "id": cid, "doc_id": doc_id, "passage_id": pid,
                    "topic_key": "venue", "claim_summary": "Final venue is Carson Velodrome",
                    "population_scope": "", "value_text": "Carson Velodrome",
                    "entity_names_json": "[]", "source_name": "Games Operations",
                    "source_class": "official_decision", "modality": "certified",
                    "published_at": "2028-07-01T16:00:00+00:00", "published_epoch": 1846080000,
                    "observed_at": "", "effective_from": "2028-07-01T16:00:00+00:00",
                    "effective_until": "", "valid_from_epoch": 1846080000,
                    "valid_until_epoch": -1, "start_offset": 17, "end_offset": len(p_text),
                    "exact_quote": "final venue is Carson Velodrome.",
                },
            }],
        }
        tools = EvidenceTools(None, self.trace)
        with patch("round2.evidence_tools.installed_result", return_value=payload):
            res = tools.get_claim_ledger(doc_ids=[doc_id])
        self.assertIn("resolution_notes", res.summary)
        self.assertTrue(res.summary["resolution_notes"][0].startswith("Authority order: D1"))
        obs = format_tool_observation("get_claim_ledger", res)
        self.assertEqual(list(obs["summary"].keys())[0], "resolution_notes")
        self.assertEqual(obs["summary"]["resolution_notes"], res.summary["resolution_notes"])
        ev = obs["summary"]["events"][0]
        self.assertEqual(ev["venue"], "Carson Velodrome")
        self.assertEqual(ev["date_raw"], "30 July 2028")
        self.assertEqual(ev["competitors"], 24)
        self.assertEqual(ev["nations"], 18)
        self.assertEqual(ev["winning_value"], "132 pts")
