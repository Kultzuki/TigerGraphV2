import unittest
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from round2.claim_build import build_claim_layer
from round2.claim_resolution import cutoff, resolve_history
from round2.config import ROOT
from round2.corpus import read_corpus
from round2.dataset import CorpusModel, Dataset
from round2.passages import build_index, search_index

EVENT_SOURCES = {
    "001": (7, 20, 35), "002": (3, 7, 20, 27, 28, 35), "003": (8, 18, 19), "004": (11, 16, 31),
    "030": (32,), "031": (5, 6, 10, 30, 32, 37), "040": (1, 21, 33), "070": (9, 12, 22, 23),
    "075": (4, 24, 39), "077": (14, 17, 25), "083": (2, 13, 15, 26), "093": (29, 34, 36, 38),
}


def report(id, predicate, source, value, *, status="recorded", published=100, start=-1, end=-1, links=()):
    return {"claim_id": id, "predicate_key": predicate, "source_type": source, "value": value,
            "claim_status": status, "published_epoch": published, "valid_from_epoch": start,
            "valid_until_epoch": end, "links": links}


class EvidenceTests(unittest.TestCase):
    def test_late_stale_report_cannot_overwrite_a_revision(self):
        predicate = "finishing_place"
        displayed = report("display", predicate, "scoreboard", "First report", status="provisional", start=90)
        decision = report("decision", predicate, "photo_finish_jury", "Revision", status="certified",
                          published=200, start=200, links=({"relation": "supersedes", "related_id": "display"},))
        late = report("late", predicate, "spectator_blog", "First report", published=300, start=90,
                      links=({"relation": "based_on", "related_id": "display"},))
        rows, chosen = resolve_history([displayed, decision, late], "current", -1)
        self.assertEqual((chosen["state"], chosen["value"]), ("resolved", "Revision"))
        self.assertEqual([row["disposition"] for row in rows], ["superseded", "support", "stale"])
        _, earlier = resolve_history([displayed, decision, late], "known_by", 170)
        self.assertEqual((earlier["state"], earlier["value"]), ("provisional", "First report"))

        for value, official in [({"name": "A"}, {"name": "A", "noc": "DEN"}),
                                ([{"name": "A"}], [{"name": "A", "noc": "DEN"}])]:
            rows, _ = resolve_history([dict(displayed, value=value), dict(decision, value=official),
                                       dict(late, value=value)], "current", -1)
            self.assertEqual(rows[-1]["disposition"], "context_only")

    def test_cutoff_separates_publication_from_validity(self):
        history = [report("clock", "actual_start", "clock_log", "Actual start", published=200, start=100)]
        _, known = resolve_history(history, "known_by", 150)
        _, valid = resolve_history(history, "valid_at", 150)
        _, pre_event = resolve_history(history, "valid_at", 99)
        self.assertEqual(known["reason"], "no_claims")
        self.assertEqual(valid["value"], "Actual start")
        self.assertEqual(pre_event["reason"], "no_applicable_claims")
        self.assertEqual(resolve_history(history, "known_by", 200)[1]["value"], "Actual start")
        self.assertEqual(cutoff("known_by", "2028-07-23T21:09:00-07:00")[0], "2028-07-24T04:09:00+00:00")
        with self.assertRaises(ValueError):
            cutoff("known_by", "2028-07-23T21:09:00")
        with self.assertRaises(ValueError):
            cutoff("known_by", "1970-01-01T00:00:00+01:00")
        self.assertEqual(cutoff("known_by", "1969-12-31T23:00:00-01:00")[1], 0)

    def test_missing_official_value_keeps_the_split_unresolved(self):
        predicate = "split_time"
        rows = [report("missing", predicate, "timing_jury", None, status="unavailable"),
                report("projection", predicate, "analytics_model", "23:43.10", status="estimated", published=300)]
        evidence, chosen = resolve_history(rows, "current", -1)
        self.assertEqual(chosen, {"state": "unresolved", "reason": "value_unavailable", "value": None,
                                  "evidence_claim_ids": ["missing"]})
        self.assertEqual(evidence[1]["disposition"], "context_only")
        _, unsupported = resolve_history(rows[1:], "current", -1)
        self.assertEqual(unsupported["reason"], "no_authoritative_evidence")

    def test_date_only_observation_cannot_establish_an_earlier_instant_that_day(self):
        start = 1_848_150_000
        published = start + 3600
        history = [dict(report("certificate", "starter_count", "shooting_jury", 40,
                               published=published, start=start), observed_at="2028-07-27", effective_from="")]
        self.assertEqual(resolve_history(history, "valid_at", start + 1)[1]["reason"], "no_applicable_claims")
        self.assertEqual(resolve_history(history, "valid_at", published)[1]["value"], 40)

    def test_authority_applies_to_the_requested_fact_and_preserves_conflicts(self):
        entry = report("entry", "entry_count", "registration", 42)
        self.assertEqual(resolve_history([entry], "current", -1)[1]["value"], 42)
        starters = [dict(entry, predicate_key="starter_count"),
                    report("starter", "starter_count", "shooting_jury", 40)]
        self.assertEqual(resolve_history(starters, "current", -1)[1]["value"], 40)
        starters.append(report("second", "starter_count", "shooting_jury", 41, published=200))
        self.assertEqual(resolve_history(starters, "current", -1)[1]["reason"], "conflicting_authority")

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

    def test_full_source_record_extraction_and_cache_revalidation(self):
        path = ROOT / "hackathon-resources-round2/corpus.jsonl"
        if not path.exists():
            self.skipTest("Supplied Round 2 corpus is required for the complete source audit.")
        corpus, _ = read_corpus(path)
        documents = [doc for doc in corpus if doc.synthetic]
        graph = CorpusModel(documents).graph
        with TemporaryDirectory() as temp:
            cache = Path(temp)
            layer, audit = build_claim_layer(documents, graph, cache, "schema-v1")
            self.assertEqual((audit["source_records"], audit["cache_hits"], audit["cache_misses"]), (39, 0, 39))
            self.assertEqual(audit["unmatched_lineage"], [])
            self.assertEqual(audit["dataset_sha256"], layer.fingerprint())
            self.assertGreaterEqual(audit["claims"], 39)
            expected_events = defaultdict(set)
            for event_doc, sources in EVENT_SOURCES.items():
                event_id = graph.vertices["EventRecord"][f"SYN-LA28-{event_doc}"]["event_id"]
                for source in sources:
                    expected_events[f"SYN-LA28-S{source:03}"].add(event_id)
            people_sources = defaultdict(set)
            for name, source_numbers in {
                "Maja Nyborg": (6, 10, 32), "Timur Tursunov": (7, 20, 35), "Aigerim Tursunov": (7, 20, 35),
                "Caleb Tolliver": (8, 18, 19), "Tyler Dorrington": (9, 12, 22, 23),
                "Dragan Novaković": (9,), "Iker Cifuentes": (9,), "Zuzana Dvořáček": (4, 14, 17, 24),
                "Ondřej Bondarchuk": (11, 16, 31), "Haoran Jing": (11, 16, 31), "Sipho Asante-Mensah": (11, 31),
                "Aurélien Bouchardy": (11, 16, 31), "Mathis Delaunay": (1, 21, 33), "Marek Wróblewski": (21,),
                "Rohan Sidhu": (21, 33), "Yuchen Jing": (21, 33), "Tyler Tolliver": (38,),
            }.items():
                for number in source_numbers:
                    people_sources[f"SYN-LA28-S{number:03}"].add(name)
            for doc in (doc for doc in documents if not doc.boxes):
                source = audit["sources"][doc.id]
                rows = source["claims"]
                self.assertTrue(rows, doc.id)
                subjects = {tuple(pair) for row in rows for pair in row["subjects"]}
                self.assertEqual({id for kind, id in subjects if kind == "Event"}, expected_events[doc.id], doc.id)
                self.assertEqual({graph.vertices["Person"][id]["name"] for kind, id in subjects if kind == "Person"},
                                 people_sources.get(doc.id, set()), doc.id)
                publication = next(line.removeprefix("Published: ") for line in doc.text.splitlines()
                                   if line.startswith("Published: "))
                local, offset = publication.rsplit(" (UTC", 1)
                instant = datetime.fromisoformat(local.rsplit(" ", 1)[0] + offset[:-1].replace("−", "-"))
                self.assertEqual(source["published_at"], instant.astimezone(UTC).isoformat(), doc.id)
                for row in rows:
                    self.assertEqual(row["evidence_text"], doc.text[row["start_offset"]:row["end_offset"]])
            repeated, hot = build_claim_layer(documents, graph, cache, "schema-v1")
            self.assertEqual((hot["cache_hits"], repeated.fingerprint()), (39, layer.fingerprint()))
            _, changed = build_claim_layer(documents, graph, cache, "schema-v2")
            self.assertEqual(changed["cache_hits"], 0)
            with patch("round2.claim_build.model_settings", return_value={"model": "alternate-revision"}):
                _, changed = build_claim_layer(documents, graph, cache, "schema-v1")
            self.assertEqual(changed["cache_hits"], 0)
            source_id = next(iter(audit["sources"]))
            updated = [replace(doc, title=doc.title + " (archived)") if doc.id == source_id else doc for doc in documents]
            _, changed = build_claim_layer(updated, CorpusModel(updated).graph, cache, "schema-v1")
            self.assertEqual((changed["cache_hits"], changed["cache_misses"]), (38, 1))
