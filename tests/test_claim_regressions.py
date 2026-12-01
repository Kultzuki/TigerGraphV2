import json
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock

from round2.claim_resolution import resolve_ledger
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
                "evidence_claims": [
                    {"fact": "Entry count", "supported": True, "doc_ids": ["register"]},
                    {"fact": "Reserve names", "supported": False, "doc_ids": ["register"]},
                ],
            })),
            _turn(_tc("s2", "submit_answer", {
                "status": "partial",
                "answer": {"entry_count": 26, "reserve_names": None},
                "explanation": "26 entered; reserve names are unavailable.",
                "citations": ["register"],
                "evidence_claims": [
                    {"fact": "Entry count", "supported": True, "doc_ids": ["register"]},
                    {"fact": "Reserve names", "supported": False, "doc_ids": ["register"]},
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
