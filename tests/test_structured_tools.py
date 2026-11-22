import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from round2.graph import GraphError
from round2.structured import _answer
from round2.tool_results import Coverage, Gap, ToolResult, pages
from round2.tools import _measure, _podium_page
from round2.trace import TraceRecorder


def vertex(id, **attributes):
    return {"v_id": id, "attributes": attributes}


class StructuredToolTests(unittest.TestCase):
    def test_empty_result_with_evidence_gaps_keeps_its_unresolved_status(self):
        gap = Gap("event", "recipients", "unresolved_roster", [{"doc_id": "doc"}])
        result = ToolResult([], Coverage({}, "medal_award", 0, 0, 0, "searched roster", (gap,)))
        with TemporaryDirectory() as directory:
            answer = _answer(TraceRecorder("qid", Path(directory) / "log"), "athlete_results", result)
        self.assertEqual((answer["status"], answer["citations"]), ("partial", ["doc"]))
        self.assertIn("unresolved", answer["explanation"])

    def test_pagination_rejects_a_repeated_result_even_when_page_counts_agree(self):
        conn = Mock()
        conn.runInstalledQuery.side_effect = [
            [{"rows": [vertex("same")], "matched": 2}],
            [{"rows": [vertex("same")], "matched": 2}],
        ]
        with TemporaryDirectory() as directory:
            log = Path(directory) / "requests.jsonl"
            recorder = TraceRecorder("pages", log)
            with self.assertRaisesRegex(GraphError, "inconsistent pagination for offset 1"):
                list(pages(conn, recorder, "round2_events", {}, page_size=1))
            calls = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual([call["params"]["page_offset"] for call in calls], [0, 1])
        self.assertEqual([call["rows"] for call in calls], [1, 1])

    def test_duplicate_reports_keep_one_award_with_both_sources(self):
        first = vertex("claim-1", doc_id="first", color="gold", slot=1, state="reported",
                       award_id="same-award", noc_code="HUN")
        second = vertex("claim-2", doc_id="second", color="gold", slot=1, state="reported",
                        award_id="same-award", noc_code="HUN")
        payload = {"rows": [vertex("same-award", event_id="event", color="gold")],
                   "claims": [first, second], "recipients": [], "claim_fields": []}
        event = {"id": "event", "year": 2012, "season": "Summer", "sport": "canoeing",
                 "event_name": "k-2 1000 m", "gender": "men", "series_id": "series", "event_format": "pair",
                 "records": [{"doc_id": "first", "source_label": "Men's K-2 1000 metres"},
                             {"doc_id": "second", "source_label": "Men's K-2 1000 metres"}], "references": []}
        awards, gaps, _ = _podium_page(payload, [event], "gold")
        self.assertFalse(gaps)
        self.assertEqual(len(awards), 1)
        self.assertEqual(awards[0]["references"], [{"doc_id": "first"}, {"doc_id": "second"}])

        first["attributes"]["roster_state"] = "partial"
        second["attributes"]["roster_state"] = "parsed"
        _, list_gaps, _ = _podium_page(payload, [event], "gold", include_recipients=True)
        self.assertEqual([gap.reason for gap in list_gaps], ["partial_roster"])
        _, count_gaps, _ = _podium_page(payload, [event], "gold", include_recipients=False)
        self.assertFalse(count_gaps)

        second["attributes"].update(award_id="other-award", noc_code="GBR")
        payload["rows"].append(vertex("other-award", event_id="event", color="gold"))
        awards, gaps, _ = _podium_page(payload, [event], "gold")
        self.assertEqual([row["state"] for row in awards], ["conflicting", "conflicting"])
        self.assertEqual([gap.reason for gap in gaps], ["conflicting_medal_slot"])

    def test_measurement_uses_the_requested_unit_and_retains_its_source(self):
        ref = {"doc_id": "doc", "field_key": "competitors", "text": "20 (10 pairs)"}
        event = {"id": "event", "series_id": "series", "year": 2012, "season": "Summer",
                 "sport": "canoeing", "event_name": "k-2 1000 m", "gender": "men",
                 "records": [{"doc_id": "doc", "source_label": "Men's K-2 1000 metres",
                              "competitors_state": "reported", "competitors": 20,
                              "competitors_unit": "competitors", "competitors_secondary": 10,
                              "competitors_secondary_unit": "pair", "references": [ref]}]}
        row, gap = _measure(event, "competitors", "pair")
        self.assertEqual((row["value"], row["unit"], row["references"]), (10, "pair", [ref]))
        self.assertIsNone(gap)
        row, gap = _measure(event, "competitors", "boat")
        self.assertEqual((row["value"], gap.reason), (None, "unit_not_reported"))


if __name__ == "__main__":
    unittest.main()
