"""Phase 1 validation: real-LLM extraction/linking, unseen synthetic gate, and live Round2V3 ledger checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from round2.claim_build import build_claim_layer
from round2.claim_resolution import resolve_ledger
from round2.config import CLAIM_CACHE_DIR, ROOT, Settings
from round2.corpus import Document, read_corpus
from round2.dataset import CorpusModel
from round2.evidence_tools import EvidenceTools
from round2.graph import connect
from round2.trace import TraceRecorder

EXPECTED_EVENT_SOURCES = {
    "001": (7, 20, 35),
    "002": (3, 7, 20, 27, 28, 35),
    "003": (8, 18, 19),
    "004": (11, 16, 31),
    "030": (32,),
    "031": (5, 6, 10, 30, 32, 37),
    "040": (1, 21, 33),
    "070": (9, 12, 22, 23),
    "075": (4, 24, 39),
    "077": (14, 17, 25),
    "083": (2, 13, 15, 26),
    "093": (29, 34, 36, 38),
}


def run_offline() -> dict:
    corpus_path = ROOT / "hackathon-resources-round2/corpus.jsonl"
    documents, _ = read_corpus(corpus_path)
    corpus = CorpusModel(documents).graph
    schema_sha = hashlib.sha256((ROOT / "graph/evidence_schema.gsql").read_bytes()).hexdigest()
    cache = CLAIM_CACHE_DIR

    layer, audit = build_claim_layer(documents, corpus, cache, schema_sha, max_workers=4)

    # Verify 100% exact offset readback on all extracted claims
    docs_by_id = {d.id: d for d in documents}
    for cid, attrs in layer.vertices.get("EvidenceClaim", {}).items():
        doc = docs_by_id[attrs["doc_id"]]
        assert doc.text[attrs["start_offset"] : attrs["end_offset"]] == attrs["exact_quote"], f"Span mismatch {cid}"

    # Verify bi-temporal fields are populated on key temporal docs
    for doc_id in ("SYN-LA28-S002", "SYN-LA28-S011", "SYN-LA28-S031", "SYN-LA28-S032", "SYN-LA28-S034"):
        doc_claims = audit["sources"][doc_id]["claims"]
        assert any(c["valid_from_epoch"] > 0 for c in doc_claims), f"{doc_id} missing valid_from_epoch > 0"
    s032_claims = audit["sources"]["SYN-LA28-S032"]["claims"]
    assert any(c["valid_until_epoch"] > 0 for c in s032_claims), "SYN-LA28-S032 missing prior claim valid_until_epoch"
    assert any(c["valid_from_epoch"] > 0 for c in s032_claims), "SYN-LA28-S032 missing new claim valid_from_epoch"

    # Check event linking against known ground-truth source-to-event mapping
    expected_events: dict[str, set[str]] = defaultdict(set)
    for event_doc, sources in EXPECTED_EVENT_SOURCES.items():
        eid = corpus.vertices["EventRecord"][f"SYN-LA28-{event_doc}"]["event_id"]
        for num in sources:
            expected_events[f"SYN-LA28-S{num:03}"].add(eid)

    event_mismatches = {}
    for sdoc_id, sdata in audit["sources"].items():
        linked_events = sorted({sid for c in sdata["claims"] for kind, sid in c["subjects"] if kind == "Event"})
        exp = sorted(expected_events.get(sdoc_id, set()))
        if linked_events != exp:
            event_mismatches[sdoc_id] = {"expected": exp, "actual": linked_events}

    print(
        f"[Offline Corpus] sources={audit['source_records']} claims={audit['claims']} "
        f"cache_hits={audit['cache_hits']} cache_misses={audit['cache_misses']} "
        f"clusters={audit['link_clusters']} edges={audit['edge_counts']} "
        f"rejected_links={len(audit['rejected_links'])}"
    )
    print(f"[Offline Corpus] source_class_counts={audit['source_class_counts']}")
    print(f"[Offline Corpus] modality_counts={audit['modality_counts']}")
    print(f"[Offline Corpus] event_mismatches={len(event_mismatches)}: {event_mismatches}")

    # Brand-new unseen non-Olympic synthetic test with REAL LLM
    u1 = Document(
        "UNSEEN-HB-01",
        "Harbor Bridge maintenance draft v0.2",
        "Source: Port Planning Office\nPublished: 2029-05-01 09:00 IST (UTC+05:30)\n\n"
        "Draft allocation: Harbor Bridge Span 3 will close for maintenance on 14 May 2029.",
        "", "", "", False, (), 0,
    )
    u2 = Document(
        "UNSEEN-HB-02",
        "Harbor Bridge binding directive",
        "Source: Port Chief Engineer (binding directive)\nPublished: 2029-05-10 11:00 IST (UTC+05:30)\n\n"
        "Binding directive: Harbor Bridge Span 3 maintenance closure is moved from 14 May 2029 to 16 May 2029, superseding the draft allocation.",
        "", "", "", False, (), 0,
    )
    u3 = Document(
        "UNSEEN-HB-03",
        "Commuter Watch blog",
        "Source: Commuter Watch Blog\nPublished: 2029-05-12 08:00 IST (UTC+05:30)\n\n"
        "Heads up from the draft allocation: Harbor Bridge Span 3 closes on 14 May 2029.",
        "", "", "", False, (), 0,
    )
    u4 = Document(
        "UNSEEN-HB-04",
        "Harbor Bridge telemetry audit",
        "Source: Port Operations Audit\nPublished: 2029-05-17 15:00 IST (UTC+05:30)\n\n"
        "Sensor telemetry for Harbor Bridge Span 3 on 16 May could not be recovered; no vibration peak is available.",
        "", "", "", False, (), 0,
    )
    unseen_docs = [u1, u2, u3, u4]
    unseen_corpus = CorpusModel(unseen_docs).graph
    with TemporaryDirectory() as tmp:
        u_layer, u_audit = build_claim_layer(unseen_docs, unseen_corpus, Path(tmp), "unseen-schema", max_workers=4)

    u_docs_map = {d.id: d for d in unseen_docs}
    for cid, attrs in u_layer.vertices.get("EvidenceClaim", {}).items():
        assert u_docs_map[attrs["doc_id"]].text[attrs["start_offset"] : attrs["end_offset"]] == attrs["exact_quote"]

    outgoing: dict[str, list[dict]] = defaultdict(list)
    rel_map = {
        "ClaimSupersedes": "supersedes",
        "ClaimRepeats": "repeats",
        "ClaimContradicts": "contradicts",
        "ClaimCorroborates": "corroborates",
        "ClaimClarifies": "clarifies",
    }
    u_claims = u_layer.vertices.get("EvidenceClaim", {})
    for etype, rel in rel_map.items():
        for src, dst in u_layer.edges.get(etype, ()):
            outgoing[src].append({"relation": rel, "related_id": dst, "doc_id": u_claims[dst]["doc_id"]})

    ledger_rows = [{"claim_id": cid, **attrs, "links": outgoing[cid]} for cid, attrs in u_claims.items()]
    resolved_rows, verdicts = resolve_ledger(ledger_rows, mode="current")
    dispositions = {r["doc_id"]: r["disposition"] for r in resolved_rows}
    print(
        f"[Offline Unseen] claims={u_audit['claims']} edges={u_audit['edge_counts']} "
        f"dispositions={dispositions} verdicts={verdicts}"
    )

    assert len(event_mismatches) <= 2, f"Too many event linking mismatches: {event_mismatches}"
    assert u_audit["claims"] >= 4
    assert u_audit["edge_counts"].get("ClaimSupersedes", 0) >= 1
    assert u_audit["edge_counts"].get("ClaimRepeats", 0) >= 1
    assert "superseded" in {r["disposition"] for r in resolved_rows}
    assert "stale_repetition" in {r["disposition"] for r in resolved_rows}
    assert "authoritative" in {r["disposition"] for r in resolved_rows}
    assert "unconfirmed_or_unavailable" in {r["disposition"] for r in resolved_rows}
    return {"corpus_audit": {k: v for k, v in audit.items() if k != "sources"}, "event_mismatches": event_mismatches}


def _disps_by_doc(rows: list[dict]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        out[r["doc_id"]].add(r["disposition"])
    return dict(out)


def run_live() -> dict:
    settings = Settings.load()
    out_dir = ROOT / "outputs/phase1-validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    trace = TraceRecorder("phase1-live-validation", out_dir / "tigergraph.requests.jsonl")

    checks = [
        ("100m_known_before_pub", {"doc_ids": ["SYN-LA28-S011"], "mode": "known_by", "at": "2028-07-23T21:08:00-07:00"}),
        ("100m_known_provisional", {"doc_ids": ["SYN-LA28-S011"], "mode": "known_by", "at": "2028-07-23T21:09:00-07:00"}),
        ("100m_valid_before_jury", {"doc_ids": ["SYN-LA28-S031"], "mode": "valid_at", "at": "2028-07-23T21:30:00-07:00"}),
        ("100m_current", {"doc_ids": ["SYN-LA28-S031"], "mode": "current"}),
        ("omnium_venue_current", {"doc_ids": ["SYN-LA28-S030"], "mode": "current"}),
        ("nyborg_before_effective", {"doc_ids": ["SYN-LA28-S032"], "mode": "valid_at", "at": "2029-01-25T12:00:00+01:00"}),
        ("nyborg_after_effective", {"doc_ids": ["SYN-LA28-S032"], "mode": "valid_at", "at": "2029-02-01T00:00:00+01:00"}),
        ("triathlon_current", {"doc_ids": ["SYN-LA28-S034"], "mode": "current"}),
        ("10000m_split_current", {"doc_ids": ["SYN-LA28-S019"], "mode": "current"}),
        ("archery_pause_current", {"doc_ids": ["SYN-LA28-S028"], "mode": "current"}),
        ("table_tennis_current", {"doc_ids": ["SYN-LA28-S002"], "mode": "current"}),
        ("rifle_seal_current", {"doc_ids": ["SYN-LA28-S012"], "mode": "current"}),
        ("sabre_medals_current", {"doc_ids": ["SYN-LA28-S021"], "mode": "current"}),
        ("pistol_10m_current", {"doc_ids": ["SYN-LA28-S004"], "mode": "current"}),
    ]

    report: dict[str, dict] = {}
    results_by_name: dict[str, object] = {}
    with connect(settings) as conn:
        tools = EvidenceTools(conn, trace)
        for name, kwargs in checks:
            res = tools.get_claim_ledger(**kwargs)
            results_by_name[name] = res
            report[name] = {
                "matched_claims": len(res.rows),
                "events": [e["id"] for e in res.summary["events"]],
                "people": [p["name"] for p in res.summary["people"]],
                "docs": sorted({r["doc_id"] for r in res.rows}),
                "dispositions": {r["claim_id"]: (r["doc_id"], r["topic_key"], r["disposition"], r["value_text"]) for r in res.rows},
                "verdicts": res.summary["verdicts"],
            }
            print(f"[Live {name}] claims={len(res.rows)} docs={report[name]['docs']} verdicts={len(res.summary['verdicts'])}")

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved live validation report to {report_path}")

    # Assertive bi-temporal and epistemic checks on live Round2V3 results
    assert len(results_by_name["100m_known_before_pub"].rows) == 0

    d_100m_prov = _disps_by_doc(results_by_name["100m_known_provisional"].rows)
    assert "SYN-LA28-S031" not in d_100m_prov
    assert "provisional" in d_100m_prov["SYN-LA28-S011"]

    d_100m_valid_early = _disps_by_doc(results_by_name["100m_valid_before_jury"].rows)
    assert "provisional" in d_100m_valid_early["SYN-LA28-S011"]
    assert "outside_valid_time" in d_100m_valid_early["SYN-LA28-S031"]

    d_100m_cur = _disps_by_doc(results_by_name["100m_current"].rows)
    assert "authoritative" in d_100m_cur["SYN-LA28-S031"]
    assert "superseded" in d_100m_cur["SYN-LA28-S011"]
    assert "stale_repetition" in d_100m_cur["SYN-LA28-S016"]

    d_omnium = _disps_by_doc(results_by_name["omnium_venue_current"].rows)
    assert "authoritative" in d_omnium["SYN-LA28-S030"]
    assert "superseded" in d_omnium["SYN-LA28-S037"]
    assert "stale_repetition" in d_omnium["SYN-LA28-S005"]

    r_ny_before = [r for r in results_by_name["nyborg_before_effective"].rows if r["doc_id"] == "SYN-LA28-S032" and r["topic_key"] == "sporting_nationality"]
    assert any("Denmark" in r["value_text"] and r["disposition"] == "authoritative" for r in r_ny_before)
    assert any("Norway" in r["value_text"] and r["disposition"] == "outside_valid_time" for r in r_ny_before)

    r_ny_after = [r for r in results_by_name["nyborg_after_effective"].rows if r["doc_id"] == "SYN-LA28-S032" and r["topic_key"] == "sporting_nationality"]
    assert any("Norway" in r["value_text"] and r["disposition"] == "authoritative" for r in r_ny_after)
    assert any("Denmark" in r["value_text"] and r["disposition"] == "outside_valid_time" for r in r_ny_after)

    d_tri = _disps_by_doc(results_by_name["triathlon_current"].rows)
    assert "authoritative" in d_tri["SYN-LA28-S034"]
    assert "superseded" in d_tri["SYN-LA28-S029"]
    assert "stale_repetition" in d_tri["SYN-LA28-S036"]

    d_10k = _disps_by_doc(results_by_name["10000m_split_current"].rows)
    assert "unconfirmed_or_unavailable" in d_10k["SYN-LA28-S019"]
    assert "non_establishing" in d_10k["SYN-LA28-S018"]

    d_arch = _disps_by_doc(results_by_name["archery_pause_current"].rows)
    assert "unconfirmed_or_unavailable" in d_arch["SYN-LA28-S028"]
    assert "non_establishing" in d_arch["SYN-LA28-S003"]
    assert "non_establishing" in d_arch["SYN-LA28-S027"]

    d_sabre = _disps_by_doc(results_by_name["sabre_medals_current"].rows)
    assert "authoritative" in d_sabre["SYN-LA28-S021"]
    assert "conflicting" not in d_sabre["SYN-LA28-S021"]

    print("All live Round2V3 assertions PASSED!")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--offline", action="store_true")
    group.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.offline:
        run_offline()
    else:
        run_live()


if __name__ == "__main__":
    main()
