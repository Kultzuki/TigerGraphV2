import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from round2.claim_build import build_claim_layer, canonical
from round2.claim_extractor import (
    EXTRACTION_SCHEMA_VERSION,
    PROMPT_SHA256,
    locate_exact_quote,
    validate_and_normalize_extraction,
)
from round2.claim_linker import build_claim_clusters, validate_links
from round2.claim_resolution import cutoff, resolve_ledger, source_tier
from round2.corpus import Document, stable_id
from round2.dataset import CorpusModel, Dataset
from round2.evidence_tools import EvidenceTools
from round2.model import InvalidDecision
from round2.passages import build_index, search_index
from round2.source_records import (
    EntityCatalog,
    EntityMention,
    ExtractedClaim,
    parse_source_header,
    parse_source_record,
    parse_timestamp,
)
from round2.trace import TraceRecorder


def make_claim(
    cid: str,
    topic: str,
    source_class: str,
    value_text: str | None,
    *,
    doc_id: str | None = None,
    modality: str = "recorded",
    population_scope: str = "",
    published: int = 100,
    start: int = -1,
    end: int = -1,
    observed_at: str = "",
    effective_from: str = "",
    links: tuple = (),
) -> dict:
    return {
        "claim_id": cid,
        "doc_id": doc_id or f"DOC-{cid}",
        "topic_key": topic,
        "population_scope": population_scope,
        "source_class": source_class,
        "value_text": value_text or "",
        "modality": modality,
        "published_epoch": published,
        "valid_from_epoch": start,
        "valid_until_epoch": end,
        "observed_at": observed_at,
        "effective_from": effective_from,
        "links": list(links),
    }


class FakeExtractor:
    def __init__(self, payloads: dict[str, dict]) -> None:
        self.payloads = payloads
        self.calls: list[str] = []

    def model_info(self) -> dict:
        return {"model": "fake-extractor", "prompt_sha256": "p" * 64, "schema_version": EXTRACTION_SCHEMA_VERSION}

    def cache_key(self, record, graph_schema_sha256: str) -> str:
        return hashlib.sha256(
            canonical((record.doc.id, record.doc.title, record.doc.text, graph_schema_sha256, self.model_info())).encode()
        ).hexdigest()

    def extract(self, record) -> dict:
        self.calls.append(record.doc.id)
        return self.payloads[record.doc.id]


class FakeLinker:
    def __init__(self, edges_by_anchor: dict[str, list[dict]] | None = None) -> None:
        self.edges_by_anchor = edges_by_anchor or {}

    def model_info(self) -> dict:
        return {"model": "fake-linker", "prompt_sha256": "l" * 64, "schema_version": 1}

    def link_all(self, clusters, claims_by_id, cache_dir, *, max_workers=4):
        accepted = []
        for anchor, cids in clusters:
            ordered = sorted((claims_by_id[c] for c in cids), key=lambda c: (c["published_epoch"], c["doc_id"], c["id"]))
            ref_map = {f"C{i}": c for i, c in enumerate(ordered, 1)}
            raw = self.edges_by_anchor.get(anchor)
            if raw is None:
                # Auto-match by doc_id pairs if specified
                raw = self.edges_by_anchor.get("*", [])
            acc, _ = validate_links(ref_map, raw)
            accepted.extend(acc)
        return accepted, [], 0, len(clusters)


class EvidenceTests(unittest.TestCase):
    def test_generic_provenance_header_and_arbitrary_timezones(self):
        m1, tz1 = parse_timestamp("2028-07-18 09:00 PDT (UTC−07:00)")
        self.assertEqual(m1.iso, "2028-07-18T16:00:00+00:00")
        self.assertEqual(str(tz1), "UTC-07:00")

        m2, tz2 = parse_timestamp("2029-05-12 14:30 IST (UTC+05:30)")
        self.assertEqual(m2.iso, "2029-05-12T09:00:00+00:00")
        self.assertEqual(str(tz2), "UTC+05:30")

        m3, _ = parse_timestamp("2029-05-12 14:30 (UTC+03:45)")
        self.assertEqual(m3.iso, "2029-05-12T10:45:00+00:00")

        m4, _ = parse_timestamp("2029-05-12T09:00:00Z")
        self.assertEqual(m4.epoch, m2.epoch)

        with self.assertRaises(ValueError):
            parse_timestamp("2028-07-18 09:00 PDT (UTC+01:00)")

        header_text = (
            "[Synthetic notice]\n\n"
            "Source: Harbor Authority\n"
            "Published: 2029-05-12 14:30 IST (UTC+05:30)\n\n"
            "Span 3 is closed for inspection.\n"
        )
        parsed = parse_source_header(header_text)
        self.assertIsNotNone(parsed)
        source_name, pub, _, body_start = parsed
        self.assertEqual(source_name, "Harbor Authority")
        self.assertEqual(pub.iso, "2029-05-12T09:00:00+00:00")
        self.assertEqual(header_text[body_start:], "Span 3 is closed for inspection.\n")

    def test_universal_5_rule_resolver_and_stale_repetition(self):
        displayed = make_claim(
            "display", "finishing_place", "provisional_display", "3rd: Player A",
            modality="provisional", published=100, start=90,
        )
        decision = make_claim(
            "decision", "finishing_place", "official_decision", "3rd: Player B",
            modality="certified", published=200, start=200,
            links=({"relation": "supersedes", "related_id": "display", "doc_id": "DOC-display"},),
        )
        late_blog = make_claim(
            "late", "finishing_place", "informal_or_witness", "3rd: Player A",
            modality="reported", published=300, start=90,
            links=({"relation": "repeats", "related_id": "display", "doc_id": "DOC-display"},),
        )
        rows, verdicts = resolve_ledger([displayed, decision, late_blog], "current", None)
        by_id = {r["claim_id"]: r for r in rows}
        self.assertEqual(by_id["display"]["disposition"], "superseded")
        self.assertEqual(by_id["decision"]["disposition"], "authoritative")
        self.assertEqual(by_id["late"]["disposition"], "stale_repetition")
        self.assertEqual(verdicts[0]["state"], "resolved")
        self.assertEqual(verdicts[0]["value_text"], "3rd: Player B")

        # Known before the official decision: provisional display is active
        rows_early, verdicts_early = resolve_ledger(
            [displayed, decision, late_blog], "known_by", "2028-07-23T00:02:50+00:00"
        )
        # Note: published=170 is 1970-01-01T00:02:50+00:00
        rows_early, verdicts_early = resolve_ledger(
            [displayed, decision, late_blog], "known_by", "1970-01-01T00:02:50+00:00"
        )
        self.assertEqual(verdicts_early[0]["state"], "provisional")
        self.assertEqual(verdicts_early[0]["value_text"], "3rd: Player A")

    def test_epistemic_honesty_unavailable_and_conflicts(self):
        missing = make_claim(
            "audit", "split_time", "official_decision", None,
            modality="unavailable", published=200,
        )
        projection = make_claim(
            "model", "split_time", "model_or_speculation", "23:43.10",
            modality="estimated", published=300,
        )
        rows, verdicts = resolve_ledger([missing, projection], "current", None)
        self.assertEqual(verdicts[0]["state"], "unconfirmed_or_unavailable")
        self.assertIsNone(verdicts[0]["value_text"])
        by_id = {r["claim_id"]: r for r in rows}
        self.assertEqual(by_id["audit"]["disposition"], "unconfirmed_or_unavailable")
        self.assertEqual(by_id["model"]["disposition"], "non_establishing")

        # Equal-tier disagreement across two DIFFERENT docs yields conflicting
        c1 = make_claim("r1", "starter_count", "official_record", "40", doc_id="DOC-1", modality="recorded", published=100)
        c2 = make_claim("r2", "starter_count", "official_record", "41", doc_id="DOC-2", modality="recorded", published=200)
        _, v_conf = resolve_ledger([c1, c2], "current", None)
        self.assertEqual(v_conf[0]["state"], "conflicting")
        self.assertIsNone(v_conf[0]["value_text"])

        # Co-existing multi-valued facts from ONE certified doc (e.g. tied dual bronze) -> resolved
        b1 = make_claim("b1", "medalists", "official_record", "Mathis Delaunay (FRA)", doc_id="DOC-JURY",
                        population_scope="bronze", modality="certified", published=100)
        b2 = make_claim("b2", "medalists", "official_record", "Marek Wróblewski (CRO)", doc_id="DOC-JURY",
                        population_scope="bronze", modality="certified", published=100)
        b_rows, v_tied = resolve_ledger([b1, b2], "current", None)
        self.assertEqual(v_tied[0]["state"], "resolved")
        self.assertEqual(v_tied[0]["value_text"], "Mathis Delaunay (FRA); Marek Wróblewski (CRO)")
        self.assertTrue(all(r["disposition"] == "authoritative" for r in b_rows))

    def test_date_only_observation_and_cutoff_validation(self):
        start = 1_848_150_000
        published = start + 3600
        row = make_claim(
            "cert", "starter_count", "official_decision", "40",
            modality="certified", published=published, start=start, observed_at="2028-07-27", effective_from="",
        )
        _, v1 = resolve_ledger([row], "valid_at", "2028-07-25T15:00:01+00:00")
        self.assertEqual(v1[0]["state"], "no_applicable_claims")
        _, v2 = resolve_ledger([row], "valid_at", "2028-07-25T16:00:00+00:00")
        self.assertEqual(v2[0]["value_text"], "40")

        self.assertEqual(cutoff("known_by", "2028-07-23T21:09:00-07:00")[0], "2028-07-24T04:09:00+00:00")
        with self.assertRaises(ValueError):
            cutoff("known_by", "2028-07-23T21:09:00")
        with self.assertRaises(ValueError):
            cutoff("known_by", "1970-01-01T00:00:00+01:00")

    def test_exact_quote_span_verifier_and_passage_boundary(self):
        doc = Document(
            "SYN-TEST-1",
            "Test Record",
            "Source: City Desk\nPublished: 2029-05-12 14:30 IST (UTC+05:30)\n\n"
            + ("A" * 1950)
            + "\n\n"
            + "Paragraph two states the bridge is closed.\n",
            "",
            "",
            "",
            True,
            (),
            0,
        )
        record = parse_source_record(doc)
        passages = doc.passages()
        self.assertGreaterEqual(len(passages), 2)

        start, end, quote, pid = locate_exact_quote(record, "Paragraph  two states the bridge is closed.", passages)
        self.assertEqual(quote, "Paragraph two states the bridge is closed.")
        self.assertEqual(doc.text[start:end], quote)
        self.assertEqual(pid, passages[-1].id)

        with self.assertRaises(InvalidDecision):
            locate_exact_quote(record, "Nonexistent text.", passages)

    def test_entity_catalog_linking_and_out_of_graph_unseen_docs(self):
        # Build a minimal Olympic corpus + an out-of-graph unseen document
        ev_doc = Document(
            "SYN-LA28-083",
            "Table tennis at the 2028 Summer Olympics – Men's singles",
            "[Infobox Olympic event]\n  event: Men's singles\n  venue: Westside Pavilion\n  date: 15 July 2028\n  gold: Lin Wei (CHN)\n\nBody text.",
            "",
            "",
            "",
            True,
            (),
            0,
        )
        # Re-read with proper infobox parsing
        from round2.corpus import parse_infoboxes

        boxes, bstart = parse_infoboxes(ev_doc.id, ev_doc.text)
        ev_doc = replace(ev_doc, boxes=boxes, body_start=bstart)

        unseen_doc = Document(
            "UNSEEN-BRIDGE-1",
            "Harbor Bridge closure",
            "Source: Port Authority\nPublished: 2029-05-12 14:30 IST (UTC+05:30)\n\n"
            "Span 3 is closed for maintenance under directive D-9.",
            "",
            "",
            "",
            False,
            (),
            0,
        )
        corpus = CorpusModel([ev_doc, unseen_doc]).graph
        catalog = EntityCatalog(corpus)

        # Unseen doc links to 0 Olympic events and does not crash
        rec_unseen = parse_source_record(unseen_doc)
        claim_unseen = ExtractedClaim(
            "maintenance_closure",
            "Span 3 closed",
            "",
            "closed",
            (EntityMention("Harbor Bridge", "location"), EntityMention("Elena Rostova", "person")),
            (),
            "binding",
            rec_unseen.body_start,
            len(unseen_doc.text),
            rec_unseen.body,
        )
        subjects = catalog.link_claim(rec_unseen, "civil engineering", claim_unseen, corpus)
        self.assertEqual(subjects, ())

        # Olympic doc links to Men's singles + attested new athlete
        sr_doc = Document(
            "SYN-SR-TT",
            "Westside Pavilion control desk",
            "Source: Control Desk\nPublished: 2028-07-15 20:10 PDT (UTC−07:00)\n\n"
            "Men's singles, table 1: Lin Wei started at 18:32 PDT.",
            "",
            "",
            "",
            True,
            (),
            0,
        )
        rec_tt = parse_source_record(sr_doc)
        claim_tt = ExtractedClaim(
            "actual_start",
            "Match started at 18:32 PDT",
            "table 1",
            "2028-07-16T01:32:00+00:00",
            (EntityMention("Lin Wei", "person"), EntityMention("Men's singles", "event")),
            (),
            "recorded",
            rec_tt.body_start,
            len(sr_doc.text),
            rec_tt.body,
        )
        tt_subjects = catalog.link_claim(rec_tt, "table tennis", claim_tt, corpus)
        self.assertTrue(any(k == "Event" for k, _ in tt_subjects))
        self.assertTrue(any(k == "Person" for k, _ in tt_subjects))

    def test_build_claim_layer_caching_and_unseen_non_olympic_corpus(self):
        d1 = Document(
            "BRIDGE-01",
            "Harbor Bridge draft schedule",
            "Source: Port Planning Office\nPublished: 2029-05-01 09:00 IST (UTC+05:30)\n\n"
            "Draft maintenance schedule: Span 3 closes on 14 May 2029.",
            "", "", "", False, (), 0,
        )
        d2 = Document(
            "BRIDGE-02",
            "Harbor Bridge binding directive",
            "Source: Port Chief Engineer (binding directive)\nPublished: 2029-05-10 11:00 IST (UTC+05:30)\n\n"
            "Binding directive: Harbor Bridge Span 3 closure is moved to 16 May 2029, superseding the draft schedule.",
            "", "", "", False, (), 0,
        )
        d3 = Document(
            "BRIDGE-03",
            "Local commuter blog",
            "Source: Commuter Watch Blog\nPublished: 2029-05-12 08:00 IST (UTC+05:30)\n\n"
            "Reminder from the draft schedule: Harbor Bridge Span 3 closes on 14 May 2029.",
            "", "", "", False, (), 0,
        )
        docs = [d1, d2, d3]
        corpus = CorpusModel(docs).graph
        payloads = {
            "BRIDGE-01": {
                "source_class": "official_draft",
                "document_domain": "civil engineering",
                "claims": [{
                    "topic_key": "maintenance_closure_date",
                    "claim_summary": "Draft closure date 2029-05-14",
                    "population_scope": "",
                    "value_text": "2029-05-14",
                    "entities": [{"name": "Harbor Bridge", "kind": "location"}],
                    "modality": "draft",
                    "observed_at": None,
                    "effective_from": "2029-05-01T09:00:00+05:30",
                    "effective_until": None,
                    "references_earlier_source": "",
                    "relation_to_prior": "",
                    "exact_quote": "Draft maintenance schedule: Span 3 closes on 14 May 2029.",
                }],
            },
            "BRIDGE-02": {
                "source_class": "official_decision",
                "document_domain": "civil engineering",
                "claims": [{
                    "topic_key": "maintenance_closure_date",
                    "claim_summary": "Binding closure date 2029-05-16",
                    "population_scope": "",
                    "value_text": "2029-05-16",
                    "entities": [{"name": "Harbor Bridge", "kind": "location"}],
                    "modality": "binding",
                    "observed_at": None,
                    "effective_from": "2029-05-10T11:00:00+05:30",
                    "effective_until": None,
                    "references_earlier_source": "draft schedule",
                    "relation_to_prior": "supersedes",
                    "exact_quote": "Binding directive: Harbor Bridge Span 3 closure is moved to 16 May 2029, superseding the draft schedule.",
                }],
            },
            "BRIDGE-03": {
                "source_class": "informal_or_witness",
                "document_domain": "civil engineering",
                "claims": [{
                    "topic_key": "maintenance_closure_date",
                    "claim_summary": "Repeats draft closure date 2029-05-14",
                    "population_scope": "",
                    "value_text": "2029-05-14",
                    "entities": [{"name": "Harbor Bridge", "kind": "location"}],
                    "modality": "reported",
                    "observed_at": None,
                    "effective_from": None,
                    "effective_until": None,
                    "references_earlier_source": "draft schedule",
                    "relation_to_prior": "repeats",
                    "exact_quote": "Reminder from the draft schedule: Harbor Bridge Span 3 closes on 14 May 2029.",
                }],
            },
        }
        extractor = FakeExtractor(payloads)
        linker = FakeLinker({"*": [
            {"source_ref": "C2", "relation": "supersedes", "target_ref": "C1", "rationale": "Binding directive"},
            {"source_ref": "C3", "relation": "repeats", "target_ref": "C1", "rationale": "Repeats draft"},
        ]})

        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            layer, audit = build_claim_layer(docs, corpus, cache, "schema-v1", extractor=extractor, linker=linker)
            self.assertEqual((audit["source_records"], audit["cache_hits"], audit["cache_misses"]), (3, 0, 3))
            self.assertEqual(audit["claims"], 3)
            self.assertEqual(len(extractor.calls), 3)
            c1 = next(iter(c for c in layer.vertices["EvidenceClaim"].values() if c["doc_id"] == "BRIDGE-01"))
            self.assertGreater(c1["valid_from_epoch"], 0)
            self.assertTrue(c1["effective_from"])

            # Hot cache hit on repeat build preserves temporal fields & exact fingerprint
            layer2, audit2 = build_claim_layer(docs, corpus, cache, "schema-v1", extractor=extractor, linker=linker)
            self.assertEqual((audit2["cache_hits"], audit2["cache_misses"]), (3, 0))
            self.assertEqual(layer.fingerprint(), layer2.fingerprint())
            self.assertEqual(len(extractor.calls), 3)

            # Schema change invalidates cache
            _, audit3 = build_claim_layer(docs, corpus, cache, "schema-v2", extractor=extractor, linker=linker)
            self.assertEqual((audit3["cache_hits"], audit3["cache_misses"]), (0, 3))

    def test_link_validation_guards(self):
        ref_map = {
            "C1": {"id": "c1", "doc_id": "D1", "published_epoch": 100, "valid_from_epoch": 100,
                   "source_class": "provisional_display", "modality": "provisional"},
            "C2": {"id": "c2", "doc_id": "D2", "published_epoch": 200, "valid_from_epoch": 200,
                   "source_class": "official_decision", "modality": "certified"},
            "C3": {"id": "c3", "doc_id": "D3", "published_epoch": 300, "valid_from_epoch": 100,
                   "source_class": "informal_or_witness", "modality": "reported"},
        }
        accepted, rejected = validate_links(ref_map, [
            {"source_ref": "C2", "relation": "supersedes", "target_ref": "C1", "rationale": "ok"},
            {"source_ref": "C3", "relation": "supersedes", "target_ref": "C2", "rationale": "low tier"},
            {"source_ref": "C1", "relation": "repeats", "target_ref": "C3", "rationale": "backwards time"},
            {"source_ref": "C1", "relation": "corroborates", "target_ref": "C1", "rationale": "self"},
        ])
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0]["source_id"], "c2")
        self.assertEqual(len(rejected), 3)

    def test_get_claim_ledger_tool_readback_and_resolution(self):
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
            "documents": [{"v_id": doc_id, "attributes": {"id": doc_id, "title": "Ruling"}}],
            "events": [],
            "series": [],
            "event_records": [],
            "people": [],
            "event_links": [],
            "person_links": [],
            "links": [],
            "rows": [{
                "v_id": cid,
                "attributes": {
                    "id": cid,
                    "doc_id": doc_id,
                    "passage_id": pid,
                    "topic_key": "venue",
                    "claim_summary": "Final venue is Carson Velodrome",
                    "population_scope": "",
                    "value_text": "Carson Velodrome",
                    "entity_names_json": "[]",
                    "source_name": "Games Operations",
                    "source_class": "official_decision",
                    "modality": "certified",
                    "published_at": "2028-07-01T16:00:00+00:00",
                    "published_epoch": 1846080000,
                    "observed_at": "",
                    "effective_from": "2028-07-01T16:00:00+00:00",
                    "effective_until": "",
                    "valid_from_epoch": 1846080000,
                    "valid_until_epoch": -1,
                    "start_offset": 17,
                    "end_offset": len(p_text),
                    "exact_quote": "final venue is Carson Velodrome.",
                },
            }],
        }
        with TemporaryDirectory() as tmp:
            trace = TraceRecorder("test", Path(tmp) / "req.jsonl")
            tools = EvidenceTools(None, trace)
            with patch("round2.evidence_tools.installed_result", return_value=payload):
                res = tools.get_claim_ledger(doc_ids=[doc_id])
            self.assertEqual(len(res.rows), 1)
            self.assertEqual(res.rows[0]["disposition"], "authoritative")
            self.assertEqual(res.summary["verdicts"][0]["value_text"], "Carson Velodrome")

    def test_passage_index_weights_titles_and_returns_stable_ids(self):
        graph = Dataset()
        graph.vertex("Document", "a", title="Coastal Fog")
        graph.vertex("Document", "b", title="Range Report")
        graph.vertex("Passage", "stable-a", doc_id="a", text="Opening delayed due to visibility.")
        graph.vertex("Passage", "stable-b", doc_id="b", text="Fog expected near the coastal range.")
        with TemporaryDirectory() as temp:
            index_path = Path(temp) / "test.sqlite3"
            sha = "a" * 64
            build_index(index_path, graph, sha)
            checksum, candidates, total = search_index(index_path, '"coastal" fog!', limit=1)
            self.assertEqual((checksum, total), (sha, 2))
            self.assertEqual([(row.passage_id, row.doc_id) for row in candidates], [("stable-a", "a")])
            _, rows, _ = search_index(index_path, "coastal fog", doc_ids=["b"])
            self.assertEqual([row.passage_id for row in rows], ["stable-b"])

    def test_diverse_reranking_changes_document_coverage_at_the_same_passage_budget(self):
        graph = Dataset()
        graph.vertex("Document", "a", title="Coastal Fog")
        graph.vertex("Document", "b", title="Range Report")
        graph.vertex("Passage", "a1", doc_id="a", text="Opening delayed.")
        graph.vertex("Passage", "a2", doc_id="a", text="Visibility was low.")
        graph.vertex("Passage", "b1", doc_id="b", text="Coastal fog observed.")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "test.sqlite3"
            build_index(path, graph, "b" * 64)
            _, base, _ = search_index(path, "coastal fog", limit=2)
            _, reranked, _ = search_index(path, "coastal fog", limit=2, rank="diverse")
        self.assertEqual([p.doc_id for p in base], ["a", "a"])
        self.assertEqual([p.doc_id for p in reranked], ["a", "b"])
