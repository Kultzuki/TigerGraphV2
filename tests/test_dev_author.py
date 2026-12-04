"""Offline tests for evaluation/dev_author.py (synthetic mini-corpus, fake model client, no network)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "evaluation", ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import dev_author  # noqa: E402
from round2.model import validate  # noqa: E402


def event_doc(doc_id, sport, year, season, event, gold="Anna Berg", silver="Carl Dahl", bronze="Eva Falk",
              nations=10, extra="", tokens=300):
    text = (f"[Infobox Olympic event]\n  event: {event}\n  games: {year} {season}\n  nations: {nations}\n"
            f"  gold: {gold}\n  silver: {silver}\n  bronze: {bronze}\n"
            f"The {event} at the {year} Olympics was won by {gold}. {nations} nations took part.\n{extra}")
    return {"doc_id": doc_id, "title": f"{sport} at the {year} {season} Olympics – {event}", "text": text,
            "approx_tokens": tokens}


def film_doc(doc_id, title, director, starring, music, tokens=400):
    text = (f"[Infobox film]\n  name: {title}\n  director: {director}\n  starring: {starring}\n  music: {music}\n"
            f"  released: 1999\n{title} is a film directed by {director} with music by {music}.\n")
    return {"doc_id": doc_id, "title": title, "text": text, "approx_tokens": tokens}


def office_doc(doc_id, name, office, predecessor, successor, tokens=400):
    text = (f"[Infobox officeholder]\n  name: {name}\n  office: {office}\n  predecessor: {predecessor}\n"
            f"  successor: {successor}\n{name} served as {office}, after {predecessor}.\n")
    return {"doc_id": doc_id, "title": name, "text": text, "approx_tokens": tokens}


MINI_CORPUS = [
    event_doc("E1", "Rowing", 1996, "Summer", "Men's single sculls", nations=20),
    event_doc("E2", "Rowing", 2000, "Summer", "Men's single sculls", nations=22),
    event_doc("E3", "Rowing", 2008, "Summer", "Men's single sculls", nations=25),
    event_doc("E4", "Rowing", 2012, "Summer", "Men's single sculls", nations=27,
              extra="The race was delayed because of strong wind, which led to a new schedule.\n"
                    "Jan Kos was stripped of the bronze medal after a positive test for doping.\n"),
    event_doc("E5", "Rowing", 2000, "Summer", "Men's double sculls", gold="Anna BergLars Holm",
              silver="Mia NorOla Pik", bronze="Per RudSig Tal"),
    event_doc("E6", "Fencing", 1988, "Summer", "Women's foil", gold="Ida Ung", nations=15),
    event_doc("E7", "Fencing", 1992, "Summer", "Women's foil", gold="Ida Ung", nations=16),
    event_doc("E8", "Biathlon", 1994, "Winter", "Men's sprint", gold="Kai Lund", nations=28),
    event_doc("E9", "Biathlon", 1998, "Winter", "Men's sprint", gold="Kai Lund", nations=30),
    film_doc("F1", "Blue River", "Nora Quinn", "Tom AshLia Bay", "Sam Cole"),
    film_doc("F2", "Red Hill", "Nora Quinn", "Lia BayMax Dee", "Ivy Fox"),
    film_doc("F3", "Green Field", "Ola Moe", "Tom AshMax DeeLia Bay", "Ivy Fox"),
    office_doc("P1", "Alan Grey", "Mayor of Testville", "Bea Hart", "Cy Ide"),
    office_doc("P2", "Bea Hart", "Mayor of Testville", "Dan Joy", "Alan Grey"),
    {"doc_id": "SYN-LA28-001", "title": "Archery at the 2028 Summer Olympics – Men's individual",
     "text": "[Infobox Olympic event]\n  event: Men's individual\n  games: 2028 Summer\n  gold: Timo Tur\n"
             "[Synthetic document]\nTimo Tur won.\n", "approx_tokens": 120},
    {"doc_id": "SYN-LA28-S001", "title": "Fan post", "text": "[Synthetic document]\nSource: Fan\nTimo Tur is great.\n",
     "approx_tokens": 40},
    {"doc_id": "SYN-LA28-S002", "title": "Jury record", "text": "[Synthetic document]\nSource: Jury\nTimo Tur: gold.\n",
     "approx_tokens": 40},
]
MINI_SCENARIOS = ({"name": "mini", "events": ["SYN-LA28-001"], "records": ["SYN-LA28-S001", "SYN-LA28-S002"],
                   "kinds": ["unverified_claim"]},)


def write_corpus(directory: Path, rows=MINI_CORPUS) -> dict:
    path = directory / "corpus.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return dev_author.load_corpus(path)


class QuoteTests(unittest.TestCase):
    def test_normalisation_folds_case_whitespace_quotes_and_dashes(self):
        self.assertEqual(dev_author.normalize_text("  The  “Men’s”\n\tK–2 — Final "),
                         dev_author.normalize_text('the "men\'s" k-2 - final'))
        self.assertEqual(dev_author.normalize_text("1\u00a0000 metres"), "1 000 metres")

    def test_quote_in_text(self):
        doc = "Rudolf Dombi and Roland Kökény won the men’s K-2 1,000 metres – a first."
        self.assertTrue(dev_author.quote_in_text("rudolf dombi and roland kökény won the men's k–2", doc))
        self.assertTrue(dev_author.quote_in_text("1,000 metres - a first", doc))
        self.assertFalse(dev_author.quote_in_text("Rudolf Dombi won", doc))
        self.assertFalse(dev_author.quote_in_text("   ", doc))


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.docs = write_corpus(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def candidate(self, **overrides):
        row = {"bundle_id": "short_factual-01", "style": "short_factual", "trap_kind": None, "candidate_index": 0,
               "bundle_doc_ids": ["E1"], "bundle_meta": {},
               "question": "How many nations entered single sculls rowing in Atlanta?",
               "expected_status": "answered", "expected_facts": ["20 nations"], "gold_doc_ids": ["E1"],
               "evidence": [{"doc_id": "E1", "quote": "20 nations took part.", "fact_index": 0}], "note": ""}
        row.update(overrides)
        return row

    def reasons(self, row, references=()):
        return dev_author.check_candidate(row, self.docs, dev_author.OverlapIndex(references))

    def test_valid_candidate_passes(self):
        self.assertEqual(self.reasons(self.candidate()), [])

    def test_quote_and_fact_checks(self):
        row = self.candidate(evidence=[{"doc_id": "E1", "quote": "21 nations took part.", "fact_index": 0}])
        self.assertEqual(self.reasons(row), ["quote_not_found", "fact_without_quote"])
        row = self.candidate(expected_facts=["20 nations", "Anna Berg"])
        self.assertIn("fact_without_quote", self.reasons(row))
        row = self.candidate(evidence=[{"doc_id": "E1", "quote": "20 nations took part.", "fact_index": 3}])
        self.assertIn("bad_fact_index", self.reasons(row))
        row = self.candidate(evidence=[{"doc_id": "E1", "quote": "x" * 301, "fact_index": 0}])
        self.assertIn("quote_too_long", self.reasons(row))

    def test_doc_status_and_question_checks(self):
        self.assertIn("gold_not_in_bundle", self.reasons(self.candidate(gold_doc_ids=["E2"])))
        self.assertIn("unknown_gold_doc", self.reasons(self.candidate(gold_doc_ids=["NOPE"])))
        self.assertIn("evidence_not_in_bundle", self.reasons(self.candidate(
            evidence=[{"doc_id": "E2", "quote": "22 nations took part.", "fact_index": 0}])))
        self.assertIn("unknown_evidence_doc", self.reasons(self.candidate(
            evidence=[{"doc_id": "NOPE", "quote": "x", "fact_index": 0}])))
        self.assertIn("bad_status", self.reasons(self.candidate(expected_status="maybe")))
        self.assertIn("empty_question", self.reasons(self.candidate(question="  ")))
        self.assertIn("question_too_long", self.reasons(self.candidate(question="why " * 101)))
        self.assertIn("mentions_doc_id", self.reasons(self.candidate(question="What does SYN-LA28-S001 say?")))
        self.assertIn("status_mismatch", self.reasons(self.candidate(style="not_in_corpus_trap")))

    def test_not_in_corpus_needs_no_facts_but_needs_evidence(self):
        row = self.candidate(style="not_in_corpus_trap", trap_kind="entity_fact_absent",
                             expected_status="not_in_corpus", expected_facts=[],
                             evidence=[{"doc_id": "E1", "quote": "20 nations took part.", "fact_index": -1}])
        self.assertEqual(self.reasons(row), [])
        self.assertIn("no_evidence", self.reasons({**row, "evidence": []}))

    def test_edition_absent_trap_checks_title_search(self):
        meta = {"series_sport": "Rowing", "series_event": "Men's single sculls", "season": "Summer",
                "absent_year": 2004}
        row = self.candidate(style="not_in_corpus_trap", trap_kind="edition_absent", bundle_meta=meta,
                             bundle_doc_ids=["E2", "E3"], gold_doc_ids=[], expected_status="not_in_corpus",
                             expected_facts=[], question="Who won the single sculls rowing in 2004?",
                             evidence=[{"doc_id": "E2", "quote": "22 nations took part.", "fact_index": -1}])
        self.assertEqual(self.reasons(row), [])
        self.assertEqual(self.reasons({**row, "question": "Who won the single sculls rowing in 2008?"}),
                         ["edition_present"])
        self.assertEqual(self.reasons({**row, "question": "After 2000, who won single sculls rowing in 2004?"}), [])
        self.assertEqual(self.reasons({**row, "question": "Who won the single sculls rowing?"}),
                         ["edition_year_missing"])

    def test_indirect_evidence_must_come_from_the_other_doc(self):
        row = self.candidate(style="indirect_evidence", bundle_doc_ids=["E1", "E2"], gold_doc_ids=["E1"])
        self.assertEqual(self.reasons(row), ["evidence_only_in_primary"])

    def test_overlap_exact_and_six_word_span(self):
        reference = ["Which rowing event at the 2000 Summer Olympics had the most nations?"]
        exact = self.candidate(question="which rowing event at the 2000 summer olympics had the most nations?")
        self.assertEqual(self.reasons(exact, reference), ["overlap_exact"])
        span = self.candidate(question="Tell me: at the 2000 Summer Olympics had the most medals who?")
        self.assertEqual(self.reasons(span, reference), ["overlap_span"])
        # Punctuation and line breaks do not hide a shared span.
        span2 = self.candidate(question="Rowing event, at the 2000\nSummer Olympics: who rowed?")
        self.assertEqual(self.reasons(span2, reference), ["overlap_span"])
        five = self.candidate(question="Somewhere at the 2000 Summer Olympics, who rowed fastest?")
        self.assertEqual(self.reasons(five, reference), [])

    def test_near_duplicates_keep_the_first_ok_candidate(self):
        first = self.candidate(question="How many nations entered the single sculls in 1996?")
        second = self.candidate(candidate_index=1, question="How many nations entered the single sculls in 1996 ?")
        bad = self.candidate(candidate_index=2, question="How many nations entered the single sculls 1996",
                             gold_doc_ids=["NOPE"])
        rows = dev_author.verify_candidates([bad, first, second], self.docs, [])
        self.assertEqual([r["verify_status"] for r in rows], ["rejected", "ok", "rejected"])
        self.assertEqual(rows[2]["reasons"], ["near_duplicate"])
        report = dev_author.verify_report(rows, self.docs)
        self.assertIn("near_duplicate", report)
        self.assertIn("Rowing at the 1996 Summer Olympics", report)
        self.assertGreater(dev_author.jaccard("a b c d", "a b c d e"), 0.7)


class SelectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.docs = write_corpus(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def select(self, excluded=frozenset(), needs=None, seed=2028):
        return dev_author.select_bundles(self.docs, set(excluded), seed, needs or dev_author.NEEDS, MINI_SCENARIOS)

    def test_selection_is_deterministic(self):
        first, second = self.select(), self.select()
        self.assertEqual(json.dumps(first), json.dumps(second))
        self.assertTrue(first)
        for bundle in first:
            self.assertEqual(set(bundle) >= {"bundle_id", "style", "doc_ids", "brief", "trap_kind",
                                             "reused_doc_ids", "documents"}, True)
            self.assertEqual([d["doc_id"] for d in bundle["documents"]], bundle["doc_ids"])
            self.assertLessEqual(bundle["approx_tokens"], dev_author.BUNDLE_TOKEN_BUDGET)
        self.assertEqual(len({b["bundle_id"] for b in first}), len(first))

    def test_primary_document_exclusion(self):
        bundles = self.select(excluded={"E1"}, needs={"short_factual": 1})
        self.assertEqual(len(bundles), 2)  # ceil(1.4)
        self.assertNotIn("E1", [b["doc_ids"][0] for b in bundles])
        several = self.select(excluded={"E1", "E6"}, needs={"short_factual": 2, "why_article_text": 1,
                                                            "revised_results": 1})
        primaries = [b["doc_ids"][0] for b in several]
        self.assertFalse({"E1", "E6"} & set(primaries))
        self.assertEqual(len(primaries), len(set(primaries)), "a primary document is reused")
        # An excluded document is a primary only when no alternative is left (P2 first, then P1).
        offices = self.select(excluded={"P1"}, needs={"officeholders": 1})
        self.assertEqual([b["doc_ids"][0] for b in offices], ["P2", "P1"])
        self.assertEqual(offices[0]["doc_ids"], ["P2", "P1"])
        self.assertEqual(offices[0]["reused_doc_ids"], ["P1"])

    def test_style_specific_bundles(self):
        bundles = {b["bundle_id"]: b for b in self.select(needs={"la28_sources": 1})}
        bundles.update({b["bundle_id"]: b for b in self.select(needs={"not_in_corpus_trap": 3})})
        bundles.update({b["bundle_id"]: b for b in self.select(needs={"films": 1, "officeholders": 1,
                                                                      "athlete_career": 2})})
        styles = {b["style"] for b in bundles.values()}
        self.assertIn("la28_sources", styles)
        la28 = next(b for b in bundles.values() if b["style"] == "la28_sources")
        self.assertEqual(la28["doc_ids"], ["SYN-LA28-001", "SYN-LA28-S001", "SYN-LA28-S002"])
        gaps = [b for b in bundles.values() if b.get("trap_kind") == "edition_absent"]
        self.assertTrue(gaps)
        self.assertEqual(gaps[0]["meta"]["absent_year"], 2004)
        self.assertIn("2004", gaps[0]["brief"])
        films = [b for b in bundles.values() if b["style"] == "films" and b["meta"].get("shared_person")]
        self.assertTrue(films and len(films[0]["doc_ids"]) == 2)
        offices = [b for b in bundles.values() if b["style"] == "officeholders" and b["meta"].get("chain")]
        self.assertTrue(offices)
        careers = [b for b in bundles.values() if b["style"] == "athlete_career"]
        self.assertTrue(any(b["meta"]["athlete"] == "Anna Berg" and b["meta"]["team_medal"] for b in careers))

    def test_trim_keeps_lead_and_keyword_lines(self):
        lines = ["[Infobox olympic event]", "  gold: A B", "A long lead sentence about the event. " * 3,
                 *[f"Filler line number {i} with some words to pad it out." for i in range(200)],
                 "Late paragraph: he was stripped of the medal after doping."]
        doc = dev_author.Doc("X", "T", "\n".join(lines), 3000, {}, 0)
        view, trimmed = dev_author.doc_view(doc, 300, dev_author.REVISION)
        self.assertTrue(trimmed)
        self.assertIn("A long lead sentence", view)
        self.assertIn("stripped of the medal", view)
        self.assertIn("[…]", view)
        for segment in view.split("\n[…]\n"):
            self.assertIn(segment.strip("[…]\n"), doc.text)


class FakeClient:
    def __init__(self, fail_for=()):
        self.calls = []
        self.fail_for = set(fail_for)
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
        self.model_name = "gemini-4-neon"

    def ask(self, name, instructions, data, schema, check=None, *, max_tokens=None):
        self.calls.append({"name": name, "instructions": instructions, "data": data, "schema": schema,
                           "max_tokens": max_tokens})
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += 1000
        self.usage["completion_tokens"] += 500
        doc = data["documents"][0]
        if doc["doc_id"] in self.fail_for:
            raise RuntimeError("provider down")
        value = {"questions": [{"question": f"Question about {doc['title']}?", "expected_status": "answered",
                                "expected_facts": ["fact"], "gold_doc_ids": [doc["doc_id"]],
                                "evidence": [{"doc_id": doc["doc_id"], "quote": "x", "fact_index": 0}],
                                "note": ""}]}
        validate(schema, value)
        return check(value) if check else value


class AuthorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.docs = write_corpus(self.dir)
        self.bundles = dev_author.select_bundles(self.docs, set(), 2028, {"short_factual": 2, "la28_sources": 1},
                                                 MINI_SCENARIOS)

    def tearDown(self):
        self.tmp.cleanup()

    def test_messages_schema_and_max_tokens(self):
        client = FakeClient()
        rows = dev_author.author_bundle(client, self.bundles[0])
        call = client.calls[0]
        self.assertEqual(call["max_tokens"], 6000)
        self.assertEqual(call["schema"], dev_author.author_schema())
        question = call["schema"]["properties"]["questions"]["items"]
        self.assertEqual(set(question["required"]), {"question", "expected_status", "expected_facts",
                                                     "gold_doc_ids", "evidence", "note"})
        self.assertEqual(question["properties"]["expected_status"]["enum"], list(dev_author.STATUSES))
        self.assertEqual(set(question["properties"]["evidence"]["items"]["properties"]),
                         {"doc_id", "quote", "fact_index"})
        self.assertEqual(set(call["data"]), {"style", "task", "documents"})
        for doc in call["data"]["documents"]:
            self.assertEqual(set(doc), {"doc_id", "title", "text"})
        self.assertEqual(call["data"]["task"], self.bundles[0]["brief"])
        for phrase in ("Use only the supplied documents", "live demo", "complete", "character for character", "300 characters", "presuppose"):
            self.assertIn(phrase, call["instructions"])
        self.assertEqual(rows[0]["bundle_id"], self.bundles[0]["bundle_id"])
        self.assertEqual(rows[0]["bundle_doc_ids"], self.bundles[0]["doc_ids"])

    def test_author_settings_replace_only_the_effort(self):
        from unittest import mock
        from evaluation import judge_settings
        from round2.model import ModelSettings
        base = ModelSettings("gemini-4-neon", "https://example.invalid/v1", "k", 1, 1, 1, 0, 5,
                             reasoning_effort="low")
        with mock.patch.object(judge_settings, "judge_model_settings", return_value=base), \
                mock.patch.object(judge_settings, "_env", return_value={}):
            self.assertEqual(dev_author.author_settings(), base.__class__(**{**base.__dict__,
                                                                              "reasoning_effort": "medium"}))
        with mock.patch.object(judge_settings, "judge_model_settings", return_value=base), \
                mock.patch.object(judge_settings, "_env",
                                  return_value={dev_author.AUTHOR_EFFORT_ENV: "high"}):
            self.assertEqual(dev_author.author_settings().reasoning_effort, "high")
        with mock.patch.object(judge_settings, "judge_model_settings", return_value=base), \
                mock.patch.object(judge_settings, "_env", return_value={dev_author.AUTHOR_EFFORT_ENV: "max"}):
            with self.assertRaises(SystemExit):
                dev_author.author_settings()

    def test_check_rejects_wrong_question_count(self):
        with self.assertRaises(dev_author.InvalidDecision):
            dev_author.check_authored({"questions": []})
        with self.assertRaises(dev_author.InvalidDecision):
            dev_author.check_authored({"questions": [{"question": "a"}] * 3})

    def test_prompts_never_contain_public_question_text(self):
        public = ["Which diving event at the 2024 Summer Olympics had the most participating nations?"]
        path = dev_author.PUBLIC_QUESTIONS
        if path.is_file():
            public += [r["question"] for r in dev_author.read_jsonl(path)]
        index = dev_author.OverlapIndex(public)
        client = FakeClient()
        dev_author.run_author(self.bundles, self.dir / "c.jsonl", client)
        self.assertEqual(len(client.calls), len(self.bundles))
        texts = [dev_author.AUTHOR_INSTRUCTIONS, *dev_author.STYLE_BRIEFS.values(), *dev_author.TRAP_BRIEFS.values()]
        for call in client.calls:
            texts.append(call["instructions"])
            texts.append(json.dumps(call["data"], ensure_ascii=False))
        for blob in texts:
            for question in public:
                self.assertNotIn(" ".join(question.casefold().split()), " ".join(blob.casefold().split()))
            spans = dev_author.spans(dev_author.plain_words(blob))
            self.assertFalse(spans & index.spans, "a 6-word public question span reached the author prompt")

    def test_run_author_resume_failures_and_usage(self):
        out = self.dir / "candidates.jsonl"
        failing = self.bundles[0]["doc_ids"][0]
        summary = dev_author.run_author(self.bundles, out, FakeClient(fail_for={failing}),
                                        usage_path=self.dir / "usage.json", failures_path=self.dir / "fail.jsonl")
        self.assertEqual(summary["bundles_failed"], 1)
        self.assertEqual(len(dev_author.read_jsonl(out)), len(self.bundles) - 1)
        self.assertEqual(len(dev_author.read_jsonl(self.dir / "fail.jsonl")), 1)
        client = FakeClient()
        dev_author.run_author(self.bundles, out, client, resume=True, usage_path=self.dir / "usage.json")
        self.assertEqual(len(client.calls), 1)  # only the failed bundle is retried
        self.assertEqual({r["bundle_id"] for r in dev_author.read_jsonl(out)}, {b["bundle_id"] for b in self.bundles})
        usage = json.loads((self.dir / "usage.json").read_text())
        self.assertEqual(usage["totals"]["calls"], len(self.bundles) + 1)
        self.assertEqual(len(usage["runs"]), 2)
        self.assertGreater(usage["estimated_cost_usd"], 0)
        limited = FakeClient()
        dev_author.run_author(self.bundles, self.dir / "other.jsonl", limited, limit=1)
        self.assertEqual(len(limited.calls), 1)


def verified_rows(extra_per_style=2):
    rows = []
    for style, needed in dev_author.NEEDS.items():
        for i in range(needed + extra_per_style):
            rows.append({"bundle_id": f"{style}-{i // 2 + 1:02d}", "candidate_index": i % 2, "style": style,
                         "question": f"{style} question {i}?", "expected_status": "answered",
                         "expected_facts": [f"fact {i}"], "gold_doc_ids": ["E1"],
                         "evidence": [{"doc_id": "E1", "quote": "q", "fact_index": 0}], "note": "",
                         "verify_status": "ok", "reasons": []})
    rows.append({**rows[0], "bundle_id": "x-99", "verify_status": "rejected", "reasons": ["quote_not_found"]})
    return rows


EXISTING = [{"qid": f"dev-{i:03d}", "category": ["olympic_trend", "office_by_year", "la28_timezone"][i % 3],
             "question": f"old {i}", "expected_status": "answered", "expected_facts": [], "gold_doc_ids": []}
            for i in range(1, 13)]


class FinalizeTests(unittest.TestCase):
    def run_finalize(self, directory, rows=None, **kwargs):
        return dev_author.finalize(rows or verified_rows(), EXISTING, dict(dev_author.NEEDS), 2028, directory, **kwargs)

    def test_finalize_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self.run_finalize(Path(a), quick_size=20)
            self.run_finalize(Path(b), quick_size=20)
            for name in ("dev_v2.jsonl", "dev_v2_tune.jsonl", "dev_v2_holdout.jsonl", "dev_v2_quick.jsonl"):
                self.assertEqual((Path(a) / name).read_bytes(), (Path(b) / name).read_bytes(), name)

    def test_split_stratification_and_fields(self):
        with tempfile.TemporaryDirectory() as d:
            result = self.run_finalize(Path(d), quick_size=20)
            rows = dev_author.read_jsonl(Path(d) / "dev_v2.jsonl")
            holdout = dev_author.read_jsonl(Path(d) / "dev_v2_holdout.jsonl")
            tune = dev_author.read_jsonl(Path(d) / "dev_v2_tune.jsonl")
            quick = dev_author.read_jsonl(Path(d) / "dev_v2_quick.jsonl")
        new = [r for r in rows if r["qid"].startswith("dev2-")]
        self.assertEqual(len(new), sum(dev_author.NEEDS.values()))
        self.assertEqual([r["qid"] for r in new], [f"dev2-{i:03d}" for i in range(1, len(new) + 1)])
        self.assertEqual(rows[:len(EXISTING)], [{**r, "split": "tune", "source": "v3-dev"} for r in EXISTING])
        self.assertEqual(len(holdout), 40)
        self.assertEqual(len(tune), len(rows) - 40)
        self.assertTrue(all(r["split"] == "holdout" and r["source"] == "gemini-4-neon" for r in holdout))
        for style in dev_author.NEEDS:
            self.assertGreaterEqual(sum(r["category"] == style for r in holdout), 2, style)
        self.assertEqual(list(new[0]), list(dev_author.FINAL_KEYS))
        self.assertEqual(len(quick), 20)
        self.assertEqual({r["category"] for r in quick}, {r["category"] for r in tune})
        self.assertTrue({r["qid"] for r in quick} <= {r["qid"] for r in tune})
        self.assertEqual(result["shortages"], {})
        # Spread: one question per bundle before a second one from the same bundle.
        trend = [r for r in new if r["category"] == "trend_across_games"]
        self.assertEqual(len({r["bundle_id"] for r in trend}), 3)  # 4 chosen from 3 bundles

    def test_shortage_and_quick_growth(self):
        rows = [r for r in verified_rows(0) if not (r["style"] == "films" and r["candidate_index"] == 1)]
        with tempfile.TemporaryDirectory() as d:
            result = self.run_finalize(Path(d), rows=rows, quick_size=5)
            quick = dev_author.read_jsonl(Path(d) / "dev_v2_quick.jsonl")
            tune = dev_author.read_jsonl(Path(d) / "dev_v2_tune.jsonl")
        self.assertEqual(result["shortages"], {"films": 2})
        self.assertEqual(len(quick), len({r["category"] for r in tune}))
        self.assertTrue(result["warnings"])

    def test_allocate(self):
        alloc = dev_author.allocate({"a": 6, "b": 6, "c": 3, "d": 1}, 10, 2)
        self.assertEqual(sum(alloc.values()), 10)
        self.assertEqual(alloc["d"], 1)
        self.assertTrue(all(alloc[k] >= 2 for k in "abc"))
        self.assertEqual(dev_author.allocate({"a": 1, "b": 1}, 5, 2), {"a": 1, "b": 1})

    def test_parse_needs(self):
        self.assertEqual(dev_author.parse_needs(None), dev_author.NEEDS)
        self.assertEqual(set(dev_author.parse_needs("3").values()), {3})
        self.assertEqual(dev_author.parse_needs("films=5")["films"], 5)
        with self.assertRaises(SystemExit):
            dev_author.parse_needs("nope=1")


class ModelMaxTokensTests(unittest.TestCase):
    def test_build_client_threads_max_tokens_with_old_default(self):
        from unittest import mock
        from round2.model import BuildModelClient, ModelSettings, obj, text
        cfg = ModelSettings("m", "https://example.invalid/v1/chat/completions", "k", 1, 1, 1, 0, 5)
        payloads = []

        def post(url, **kwargs):
            payloads.append(kwargs["json"])
            response = mock.Mock(status_code=200, headers={})
            response.json.return_value = {"choices": [{"finish_reason": "stop", "message": {"tool_calls": [
                {"function": {"name": "f", "arguments": json.dumps({"k": "v"})}}]}}]}
            return response

        session = mock.Mock(post=post)
        client = BuildModelClient(cfg, session=session)
        client.ask("f", "i", {}, obj(k=text("v")))
        client.ask("f", "i", {}, obj(k=text("v")), max_tokens=6000)
        self.assertEqual([p["max_tokens"] for p in payloads], [4096, 6000])
        # A replacement _generate with the old four-argument signature still works without max_tokens.
        with mock.patch.object(BuildModelClient, "_generate", lambda self, n, i, p, s: {"k": "v"}):
            self.assertEqual(client.ask("f", "i", {}, obj(k=text("v"))), {"k": "v"})


if __name__ == "__main__":
    unittest.main()
