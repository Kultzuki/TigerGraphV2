import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from round2.config import ROOT
from round2.corpus import parse_infoboxes, read_corpus, stable_id
from round2.dataset import CorpusModel, Dataset
from round2.events import event_identity
from round2.graph import GraphError
from round2.ingest import live_counts, reserve_build, verify_relationships
from round2.trace import TraceRecorder
from round2.values import names_in_value

CORPUS = ROOT / "hackathon-resources-round2/corpus.jsonl"


class IngestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        documents, _ = read_corpus(CORPUS)
        cls.documents = {doc.id: doc for doc in documents}
        cls.graph = CorpusModel(documents).graph

    def targets(self, edge: str, source: str) -> set[str]:
        return {target for vertex, target in self.graph.edges[edge] if vertex == source}

    def test_complete_corpus_and_nested_infobox_offsets(self):
        documents = self.graph.vertices["Document"]
        self.assertEqual(len(documents), 3530)
        self.assertEqual(sum(d["kind"] == "source_record" for d in documents.values()), 39)
        doc = self.documents["Q1520721"]
        passages = sorted((self.graph.vertices["Passage"][id] for id in self.targets("DocumentHasPassage", doc.id)),
                          key=lambda p: p["start_offset"])
        self.assertEqual("".join(p["text"] for p in passages), doc.text)
        fields = [self.graph.vertices["InfoboxField"][id]
                  for p in doc.passages() for id in self.targets("PassageHasField", p.id)]
        producers = {(f["template"], f["raw_value"]) for f in fields if f["field_key"] == "producer"}
        self.assertEqual(producers, {("film", "Dhilin Mehta"), ("album", "Dhillin Mehta")})
        self.assertTrue(all(doc.text[f["start_offset"]:f["end_offset"]] == f["raw_value"] for f in fields))

    def test_title_alias_keeps_road_and_track_separate(self):
        records, events = (self.graph.vertices[name] for name in ("EventRecord", "Event"))
        old_road, current_road, track = (
            events[records[source]["event_id"]] for source in ("Q275887", "Q117156494", "Q17018014")
        )
        self.assertEqual(old_road["series_id"], current_road["series_id"])
        self.assertNotEqual(old_road["series_id"], track["series_id"])
        self.assertEqual(self.graph.vertices["EventSeries"][old_road["series_id"]]["discipline"], "road")

    def test_medal_award_has_one_team_and_source_spans_for_two_people(self):
        doc = self.documents["Q303623"]
        claim_id = stable_id(doc.id, "gold", 1)
        claim = self.graph.vertices["MedalClaim"][claim_id]
        self.assertEqual((claim["award_kind"], claim["noc_code"]), ("team", "HUN"))
        awards = [a for a, c in self.graph.edges["AwardHasClaim"] if c == claim_id]
        self.assertEqual(len(awards), 1)
        recipients = self.targets("ClaimHasRecipient", claim_id)
        self.assertEqual({self.graph.vertices["MedalRecipient"][r]["name"] for r in recipients},
                         {"Rudolf Dombi", "Roland Kökény"})
        for id in recipients:
            row = self.graph.vertices["MedalRecipient"][id]
            self.assertEqual(doc.text[row["start_offset"]:row["end_offset"]], row["name"])
            self.assertEqual(len(self.targets("RecipientInPassage", id)), 1)

    def test_second_bronze_and_missing_counts(self):
        bronzes = [v for v in self.graph.vertices["MedalClaim"].values()
                   if v["doc_id"] == "Q370708" and v["color"] == "bronze"]
        self.assertEqual({(v["slot"], v["noc_code"]) for v in bronzes}, {(1, "CAN"), (2, "COL")})
        record = self.graph.vertices["EventRecord"]["Q26263572"]
        self.assertEqual((record["competitors_state"], record["nations_state"]), ("missing", "missing"))
        self.assertEqual((record["competitors"], record["nations"]), (-1, -1))

    def test_fixed_crews_and_footnoted_relay_recipients(self):
        for doc_id, color, expected in (
            ("Q116820680", "gold", {"Lennart van Lierop", "Finn Florijn", "Tone Wieten", "Koen Metsemakers"}),
            ("Q117156498", "gold", {"Chiara Consonni", "Vittoria Guazzini"}),
            ("Q116496048", "bronze", {"Alexandra Burghardt", "Lisa Mayer", "Gina Lückenkemper",
                                      "Rebekka Haase", "Sophia Junk"}),
        ):
            claim_id = stable_id(doc_id, color, 1)
            claim = self.graph.vertices["MedalClaim"][claim_id]
            self.assertEqual((claim["award_kind"], claim["roster_state"]), ("team", "parsed"))
            members = [self.graph.vertices["MedalRecipient"][r] for r in self.targets("ClaimHasRecipient", claim_id)]
            self.assertEqual({r["name"] for r in members}, expected)
            for r in members:
                self.assertEqual(self.documents[doc_id].text[r["start_offset"]:r["end_offset"]], r["name"])

    def test_name_parser_accounts_for_unresolved_fragments(self):
        result = names_in_value("Alice Baker, ???", lambda _: False, group=True)
        self.assertEqual(result.state, "partial")
        self.assertEqual([p.value for p in result.unresolved], ["???"])
        result = names_in_value("Clifton Collins, Jr., Jane Smith", lambda _: False, multiple=True)
        self.assertEqual([p.value for p in result.names], ["Clifton Collins, Jr.", "Jane Smith"])
        result = names_in_value("David Pryor, Joe Purcell (acting), ???", lambda _: False, multiple=True, office=True)
        self.assertEqual(result.state, "partial")
        self.assertEqual([p.value for p in result.names], ["David Pryor", "Joe Purcell"])

    def test_series_aliases_gender_evidence_and_participation_units(self):
        def identity(key):
            return event_identity(self.documents[key])

        self.assertEqual(identity("Q3879579").series_id, identity("Q117156582").series_id)
        self.assertEqual((identity("Q10572462").gender, identity("Q117156660").gender), ("men", "mixed"))
        records = self.graph.vertices["EventRecord"]
        first, last = records["Q62020030"], records["Q116820678"]
        self.assertEqual((first["competitors"], first["competitors_unit"]), (40, "competitors"))
        self.assertEqual(self.documents["Q62020030"].text[first["unit_start"]:first["unit_end"]], first["unit_text"])
        self.assertEqual((last["competitors"], last["competitors_unit"]), (9, "unknown"))

    def test_office_heading_and_inherited_terms(self):
        terms = self.targets("PersonHasTerm", "Q783823")
        self.assertEqual({self.graph.vertices["OfficeTerm"][t]["slot"] for t in terms}, {0, 1, 3, 4, 5})
        for slot in (3, 4, 5):
            self.assertEqual(self.graph.vertices["OfficeTerm"][stable_id("Q783823", slot)]["office_basis"], "inherited")

    def test_currency_range_and_office_suffixes(self):
        budget = self.graph.vertices["FilmMoney"][stable_id("Q262778", "budget")]
        self.assertEqual((budget["currency"], budget["amount_min"], budget["amount_max"]),
                         ("INR", 100_000_000, 120_000_000))
        terms = self.targets("PersonHasTerm", "Q7747")
        self.assertEqual(len(terms), 6)
        offices = self.graph.vertices["Office"]
        for slot, title in ((1, "President of Russia"), (3, "Prime Minister of Russia")):
            id = stable_id("Q7747", slot)
            self.assertIn(id, terms)
            self.assertEqual(self.graph.vertices["OfficeTerm"][id]["office_basis"], "inherited")
            self.assertEqual({offices[o]["name"] for o, t in self.graph.edges["OfficeHasTerm"] if t == id}, {title})

    def test_duplicate_event_sources_keep_their_own_claims(self):
        doc = self.documents["Q303623"]
        text = doc.text.replace("competitors: 24", "competitors: 25", 1)
        boxes, body_start = parse_infoboxes("second-source", text)
        duplicate = replace(doc, id="second-source", text=text, boxes=boxes, body_start=body_start)
        graph = CorpusModel([doc, duplicate]).graph
        self.assertEqual(len(graph.vertices["Event"]), 1)
        self.assertEqual(len(graph.vertices["MedalAward"]), 3)
        gold = [claim for claim in graph.vertices["MedalClaim"].values() if claim["color"] == "gold"]
        self.assertEqual({c["doc_id"] for c in gold}, {doc.id, duplicate.id})
        self.assertEqual({r["competitors"] for r in graph.vertices["EventRecord"].values()}, {24, 25})

    def test_live_verification_checks_target_ids_and_refuses_a_different_build(self):
        conn = Mock(graphname="TestGraph")
        conn.getVertices.return_value = [{"v_id": "corpus", "attributes": {
            "corpus_sha256": "old", "dataset_sha256": "model", "verified": True,
        }}]
        with self.assertRaisesRegex(GraphError, "different corpus build"):
            reserve_build(conn, ["Document"], "new", "model")
        conn.upsertData.assert_not_called()

        graph = Dataset()
        graph.vertex("Document", "doc")
        graph.vertex("Passage", "correct")
        graph.edge("DocumentHasPassage", "doc", "correct")
        conn.runInstalledQuery.return_value = [{"rows": [
            {"edge_type": "DocumentHasPassage", "source_id": "doc", "target_id": "wrong"},
        ]}]
        with TemporaryDirectory() as directory:
            trace = TraceRecorder("build-test", Path(directory) / "requests.jsonl")
            with self.assertRaisesRegex(GraphError, "Missing 1, extra 1"):
                verify_relationships(conn, trace, graph, {"DocumentHasPassage": ("Document", "Passage")})

    def test_live_edge_counts_use_traversal(self):
        graph = Dataset()
        graph.vertex("Document", "doc")
        graph.vertex("Passage", "passage")
        graph.edge("DocumentHasPassage", "doc", "passage")
        vertex_types = {"Document", "Passage", "Round2Build"}
        edge_types = {"DocumentHasPassage"}
        conn = Mock()
        conn.getVertexCount.return_value = {kind: 1 for kind in vertex_types}
        conn.getEdgeCount.return_value = {"DocumentHasPassage": 0}
        conn.runInstalledQuery.return_value = [{"rows": [
            {"edge_type": "DocumentHasPassage", "edge_count": 1},
        ]}]
        with TemporaryDirectory() as directory:
            trace = TraceRecorder("build-test", Path(directory) / "requests.jsonl")
            vertices, edges = live_counts(conn, trace, (vertex_types, edge_types), graph, vertex_types, edge_types)
        self.assertEqual(vertices["Document"], 1)
        self.assertEqual(edges["DocumentHasPassage"], 1)
        conn.getEdgeCount.assert_not_called()
