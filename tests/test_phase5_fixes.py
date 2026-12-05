"""v4 Phase 5: clock values as numbers in computations, the medallists view, the winning_mark metric,
and a stricter fast-path review. Offline: hand-built rows and a fake model, no graph or model calls.
"""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from round2.answer_views import DIRECT_VIEWS, try_direct_projection
from round2.evidence_refs import EvidenceRegistry, _as_number, check_item, time_matches
from round2.grounding import check_numeric_grounding
from round2.ledger import EvidenceLedger
from round2.projection import direct_answer
from round2.tool_results import Coverage, Gap, ToolResult
from round2.tool_schemas import ALL_TOOLS, canonical_tool_call
from round2.tools import EventScope, StructuredTools
from round2.trace import TraceRecorder
from round2.values import clock_seconds, format_clock, leading_clock, mark_measure, stated_durations


def registry(*rows):
    reg = EvidenceRegistry()
    obs = {"tool": "fixture", "rows": [dict(row) for row in rows]}
    n = reg.assign(obs)
    reg.register(n, obs)
    return reg


def fact(value, support, computation=None, kind="fact"):
    item = {"item": "asked", "kind": kind, "established": True, "value": value, "support": support}
    if computation:
        item["computation"] = computation
    return item


RACES = registry({"doc_id": "D1", "event": "Long course, first race", "winning_time": "1:45:01"},
                 {"doc_id": "D2", "event": "Long course, second race", "winning_time": "1:56:16"})
EDITIONS = registry(*({"doc_id": f"E{year}", "year": year, "winning_time": mark}
                      for year, mark in ((1988, "1:39.47"), (1994, "2:02.02"), (1998, "1:49.31"), (2010, "1:39.32"))))


class ClockParsingTests(unittest.TestCase):
    def test_clock_forms_parse_to_seconds(self):
        self.assertEqual(clock_seconds("1:45:01"), 6301)
        self.assertEqual(clock_seconds("1:45:01.25"), 6301.25)
        self.assertAlmostEqual(clock_seconds("1:39.47"), 99.47)
        self.assertEqual(clock_seconds("11:15"), 675)
        self.assertEqual(clock_seconds("0:11:15"), 675)
        self.assertEqual(clock_seconds("09:05"), 545)

    def test_non_clocks_are_not_parsed(self):
        for text in ("3:1", "1:5", "123:45", "1.39", "2010", "", None, 99):
            with self.subTest(text=text):
                self.assertIsNone(clock_seconds(text))
        self.assertIsNone(leading_clock("8.95 m (1:39 later)"))
        self.assertEqual(leading_clock("1:45:01 (GBR)"), (6301, "1:45:01"))

    def test_unit_forms_and_formatting(self):
        for text in ("11 minutes 15 seconds", "11 min 15 s", "675 seconds", "11 minutes and 15 seconds"):
            with self.subTest(text=text):
                self.assertIn(675, [seconds for seconds, _ in stated_durations(text)])
        self.assertEqual(stated_durations("1 hour, 2 minutes and 3.5 seconds")[0][0], 3723.5)
        self.assertEqual(stated_durations("8.95 m"), [])
        self.assertEqual((format_clock(675), format_clock(6301), format_clock(99.32)), ("11:15", "1:45:01", "1:39.32"))

    def test_time_matches_value_forms(self):
        for text in ("11:15", "0:11:15", "11 minutes 15 seconds", "11 min 15 s", "675 seconds", "a gap of 11:15"):
            with self.subTest(text=text):
                self.assertTrue(time_matches(675, text))
        for text in ("12:15", "15 minutes", "11 seconds", "the 2010 race"):
            with self.subTest(text=text):
                self.assertFalse(time_matches(675, text))


class ClockComputationTests(unittest.TestCase):
    def check(self, reg, value, support, computation):
        return check_item(0, fact(value, support, computation), reg, "How far apart were the two races?")

    def test_difference_over_clock_operands(self):
        c = self.check(RACES, "11:15", ["o1.1", "o1.2"], {"op": "difference", "operands": ["1:56:16", "1:45:01"]})
        self.assertTrue(c.ok, c.reasons)
        self.assertIn("11:15", c.computed)

    def test_difference_over_a_clock_field_with_unit_words(self):
        for value in ("11 minutes 15 seconds", "11 min 15 s", "675 seconds", "0:11:15", "11:15"):
            with self.subTest(value=value):
                c = self.check(RACES, value, ["o1.1", "o1.2"], {"op": "difference", "field": "winning_time"})
                self.assertTrue(c.ok, c.reasons)

    def test_wrong_difference_and_unstated_operand_are_rejected(self):
        c = self.check(RACES, "12:15", ["o1.1", "o1.2"], {"op": "difference", "field": "winning_time"})
        self.assertFalse(c.ok)
        self.assertIn("difference over the supporting rows is 11:15 (675 seconds)", c.reasons[0])
        c = self.check(RACES, "11:16", ["o1.1", "o1.2"], {"op": "difference", "operands": ["1:56:17", "1:45:01"]})
        self.assertEqual(c.reasons, ["operand '1:56:17' is not stated in the supporting rows"])
        c = self.check(RACES, "11:15", ["o1.1"], {"op": "difference", "operands": ["1:56:16", "1:45:01"]})
        self.assertIn("operand '1:56:16' is not stated in the supporting rows", c.reasons)

    def test_min_and_max_over_clock_operands_and_fields(self):
        refs = ["o1.1", "o1.2", "o1.3", "o1.4"]
        operands = ["1:39.47", "2:02.02", "1:49.31", "1:39.32"]
        c = self.check(EDITIONS, "2010 (1:39.32)", refs, {"op": "min", "operands": operands})
        self.assertTrue(c.ok, c.reasons)
        c = self.check(EDITIONS, "1994: 2:02.02", refs, {"op": "max", "field": "winning_time"})
        self.assertTrue(c.ok, c.reasons)
        c = self.check(EDITIONS, "1:39.47", refs, {"op": "min", "field": "winning_time"})
        self.assertEqual(c.reasons, ["min over the supporting rows is 1:39.32, not what `value` states"])

    def test_sum_and_mean_over_clocks(self):
        c = self.check(RACES, "3:41:17", ["o1.1", "o1.2"], {"op": "sum", "field": "winning_time"})
        self.assertTrue(c.ok, c.reasons)
        c = self.check(RACES, "1:50:38.5", ["o1.1", "o1.2"], {"op": "mean", "field": "winning_time"})
        self.assertTrue(c.ok, c.reasons)

    def test_unit_words_stay_rejected_outside_computed_times(self):
        c = check_item(0, fact("11 minutes", ["o1.1"]), registry({"doc_id": "D1", "gap": "11"}), "q")
        self.assertTrue(any("words" in r and "minutes" in r for r in c.reasons), c.reasons)


class UnchangedGroundingTests(unittest.TestCase):
    def test_times_of_day_and_ratios_ground_as_before(self):
        sources = ["Start: 22:15 PDT on 3 August; the ratio was 3:1."]
        self.assertEqual(check_numeric_grounding("22:15", "", sources, strict=True), [])
        self.assertEqual(check_numeric_grounding("10:15", "", sources, strict=True), [])
        self.assertEqual(check_numeric_grounding("3:1", "", sources, strict=True), [])
        self.assertEqual(check_numeric_grounding("22:16", "", sources, strict=True), ["22:16"])
        reg = registry({"doc_id": "D1", "start": "22:15 PDT"})
        self.assertTrue(check_item(0, fact("22:15 PDT", ["o1.1"]), reg, "q").ok)
        self.assertFalse(check_item(0, fact("22:45 PDT", ["o1.1"]), reg, "q").ok)

    def test_plain_number_computations_are_unchanged(self):
        self.assertEqual(_as_number("1:45:01"), 1.0)  # the plain-number reader still reads a number
        reg = registry({"doc_id": "D1", "nations": 12}, {"doc_id": "D2", "nations": 20})
        cases = [("8", {"op": "difference", "field": "nations"}, True),
                 ("8 nations", {"op": "difference", "operands": ["20", "12"]}, True),
                 ("32", {"op": "sum", "field": "nations"}, True),
                 ("16", {"op": "mean", "field": "nations"}, True),
                 ("20", {"op": "max", "field": "nations"}, True),
                 ("1.67", {"op": "ratio", "operands": ["20", "12"]}, True),
                 ("9", {"op": "difference", "field": "nations"}, False)]
        for value, computation, ok in cases:
            with self.subTest(value=value, computation=computation):
                c = check_item(0, fact(value, ["o1.1", "o1.2"], computation), reg, "q")
                self.assertEqual(c.ok, ok, c.reasons)
        c = check_item(0, fact("9", ["o1.1", "o1.2"], {"op": "difference", "field": "nations"}), reg, "q")
        self.assertEqual(c.reasons, ["difference over the supporting rows is 8, not what `value` states"])

    def test_ratio_over_clocks_stays_a_plain_number(self):
        c = check_item(0, fact("2", ["o1.1", "o1.2"], {"op": "ratio", "operands": ["2:00", "1:00"]}),
                       registry({"doc_id": "D1", "t": "2:00"}, {"doc_id": "D2", "t": "1:00"}), "q")
        # A ratio reads its operands as plain numbers, as before ("2:00" -> 2, "1:00" -> 1).
        self.assertTrue(c.ok, c.reasons)


def recipient(pid, name):
    return {"person_id": pid, "name": name, "references": [{"doc_id": "D1"}]}


def award(id, event, color, noc, *people, year=2016, state="reported"):
    return {"id": id, "event_id": event, "year": year, "color": color, "series_id": f"s-{event}",
            "event_label": f"Event {event}", "noc_code": noc, "state": state,
            "claims": [{"recipients": [recipient(*p) for p in people]}], "references": [{"doc_id": f"D{event}"}]}


PODIUM = [
    award("a1", "A", "gold", "AAA", ("p1", "Ann Able")),
    award("a2", "A", "silver", "BBB", ("p2", "Bea Bell")),
    award("a3", "A", "bronze", "CCC", ("p3", "Cy Cole")),
    award("a4", "A", "bronze", "DDD", ("p4", "Di Dorn")),
    award("b2", "B", "silver", "EEE", ("p6", "Ed Eck")),
    award("b1", "B", "gold", "AAA", ("p5", "Flo Fay")),
    award("b3", "B", "bronze", "GGG", ("p7", "Gil Gray")),
]


def medal_result(rows, scope=None, gaps=(), vacancies=()):
    return ToolResult(rows, Coverage(scope or {}, "event", 2, 2, len(rows), "fixture", tuple(gaps)),
                      {"vacancies": list(vacancies)})


class MedallistsViewTests(unittest.TestCase):
    def test_every_podium_place_in_medal_order(self):
        choice = try_direct_projection("medal_results", medal_result(PODIUM), filters={"direct_view": "medallists"})
        self.assertIsNotNone(choice)
        self.assertEqual([(m["event"], m["medal"]) for m in choice.value], [
            ("Event A", "gold"), ("Event A", "silver"), ("Event A", "bronze"), ("Event A", "bronze"),
            ("Event B", "gold"), ("Event B", "silver"), ("Event B", "bronze")])
        self.assertEqual(choice.value[0], {"year": 2016, "event": "Event A", "medal": "gold",
                                           "recipients": ["Ann Able"], "noc": "AAA"})
        self.assertEqual(choice.rendered, choice.value)  # a native list
        self.assertEqual(set(choice.citations), {"DA", "DB"})

    def test_color_filter(self):
        silver = [row for row in PODIUM if row["color"] == "silver"]
        for result, filters in ((medal_result(PODIUM, {"color": "silver"}), {}),
                                (medal_result(PODIUM), {"color": "silver"}),
                                (medal_result(silver, {"color": "silver"}), {})):
            with self.subTest(filters=filters):
                choice = try_direct_projection("medal_results", result,
                                               filters={"direct_view": "medallists", **filters})
                self.assertEqual([(m["event"], m["recipients"]) for m in choice.value],
                                 [("Event A", ["Bea Bell"]), ("Event B", ["Ed Eck"])])

    def test_an_incomplete_podium_is_not_projected(self):
        missing = Gap("B", "bronze", "missing_medal", [{"doc_id": "DB"}])
        unresolved = Gap("B", "bronze", "unresolved_medal_slot", [{"doc_id": "DB"}])
        conflicting = [*PODIUM[:-1], {**PODIUM[-1], "state": "conflicting"}]
        for result in (medal_result(PODIUM[:-1], gaps=[missing]), medal_result(PODIUM, gaps=[unresolved]),
                       medal_result(conflicting),
                       medal_result(PODIUM[:-1], vacancies=[{"event_id": "B", "color": "bronze", "slot": 1,
                                                             "references": [{"doc_id": "DB"}]}])):
            with self.subTest(gaps=result.coverage.gaps, vacancies=result.summary["vacancies"]):
                self.assertIsNone(try_direct_projection("medal_results", result,
                                                        filters={"direct_view": "medallists"}))
        # A vacant bronze does not block a silver-only podium.
        silver = medal_result(PODIUM, {"color": "silver"},
                              vacancies=[{"event_id": "B", "color": "bronze", "slot": 1, "references": []}])
        self.assertIsNotNone(try_direct_projection("medal_results", silver, filters={"direct_view": "medallists"}))

    def test_winners_stay_gold_only(self):
        choice = try_direct_projection("medal_results", medal_result(PODIUM), filters={"direct_view": "winners"})
        self.assertEqual({m["medal"] for m in choice.value}, {"gold"})

    def test_schema_offers_medallists_and_view_meanings(self):
        medals = next(t["function"] for t in ALL_TOOLS if t["function"]["name"] == "olympic_medals")
        outputs = medals["parameters"]["properties"]["outputs"]
        self.assertIn("medallists", outputs["items"]["enum"])
        for view in ("winners", "medallists", "repeat_winners", "athlete_counts"):
            self.assertIn(f"{view} (", outputs["description"])
        self.assertEqual(DIRECT_VIEWS["medal_results"]["medallists"], "medallists")
        _, extra = canonical_tool_call("olympic_medals", {"mode": "results", "outputs": ["medallists"],
                                                          "asks": ["all medallists"]})
        self.assertEqual(extra["outputs"], ["medallists"])


def event(year, mark, doc=None, series="s1", label="Men's downhill run"):
    doc = doc or f"W{year}"
    record = {"doc_id": doc, "source_label": label, "winning_value": mark,
              "references": [{"doc_id": doc}, {"doc_id": doc, "field_key": "win_value", "text": mark}]}
    return {"id": f"ev{year}{doc}", "series_id": series, "year": year, "season": "Winter", "sport": "alpine skiing",
            "event_name": "downhill", "gender": "men", "records": [record], "references": [{"doc_id": doc}]}


class WinningMarkTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tools = StructuredTools(Mock(), TraceRecorder("marks", Path(temp.name) / "log.jsonl"))

    def run_tool(self, method, events):
        coverage = Coverage({}, "event", len(events), len(events), len(events), "fixture")
        self.tools.events = lambda scope, page_size=None: ToolResult(events, coverage, {"event_claims_clear": True})
        return getattr(self.tools, method)(EventScope(event_name="downhill"), metric="winning_mark")

    def test_mark_parsing(self):
        self.assertEqual(mark_measure("1:43.14"), (103.14, "time"))
        self.assertEqual(mark_measure("1:43.14 (OR)"), (103.14, "time"))
        self.assertEqual(mark_measure("8.95 m"), (8.95, "m"))
        self.assertEqual(mark_measure("9.63 s"), (9.63, "time"))
        self.assertIsNone(mark_measure("—"))
        self.assertIsNone(mark_measure("tbd"))

    def test_trend_extrema_compare_times_and_keep_ties(self):
        events = [event(1998, "1:50.11"), event(2002, "1:39.13"), event(2006, "1:48.80"), event(2010, "1:39.13")]
        result = self.run_tool("series_trend", events)
        bounds = result.summary["series"][0]["extrema_by_unit"]["time"]
        self.assertTrue(bounds["established"])
        self.assertEqual(bounds["minimum"]["value"], "1:39.13")
        self.assertEqual(len(bounds["minimum"]["items"]), 2)
        self.assertEqual(bounds["maximum"]["value"], "1:50.11")
        minimum = try_direct_projection("series_trend", result, filters={"direct_view": "minimum"})
        self.assertEqual(minimum.rendered, "2002 and 2010: 1:39.13")
        maximum = try_direct_projection("series_trend", result, filters={"direct_view": "maximum"})
        self.assertEqual(maximum.rendered, "1998: 1:50.11")
        series = try_direct_projection("series_trend", result, filters={"direct_view": "series"})
        self.assertEqual(series.value["rows"][0], {"year": 1998, "winning_mark": "1:50.11"})
        self.assertEqual(series.rendered, series.value)

    def test_clock_beats_lexicographic_order(self):
        # "59.80" sorts after "1:01.00" as text but is the faster mark.
        result = self.run_tool("series_trend", [event(2002, "1:01.00 s"), event(2006, "59.80 s")])
        self.assertIn("time", result.summary["series"][0]["extrema_by_unit"])
        bounds = result.summary["series"][0]["extrema_by_unit"]["time"]
        self.assertEqual((bounds["minimum"]["value"], bounds["maximum"]["value"]), ("59.80 s", "1:01.00 s"))

    def test_missing_or_unparseable_marks_are_gaps(self):
        for bad in ("", "—", "did not finish"):
            with self.subTest(bad=bad):
                result = self.run_tool("series_trend", [event(1998, "1:50.11"), event(2002, bad), event(2006, "1:48.80")])
                self.assertFalse(result.summary["series"][0]["extrema_by_unit"]["time"]["established"])
                self.assertEqual([g.reason for g in result.coverage.gaps],
                                 ["unparsed" if bad == "did not finish" else "missing"])
                self.assertIsNone(try_direct_projection("series_trend", result, filters={"direct_view": "minimum"}))
        mixed = self.run_tool("series_trend", [event(1998, "1:50.11"), event(2002, "8.95 m")])
        self.assertIn("mixed_units", [g.reason for g in mixed.coverage.gaps])

    def test_event_extrema_over_marks(self):
        events = [event(2006, "1:43.14", doc="X1", label="Men's slalom"),
                  event(2006, "1:51.00", doc="X2", label="Men's giant slalom"),
                  event(2006, "1:43.14", doc="X3", label="Men's super-G")]
        result = self.run_tool("event_extrema", events)
        self.assertTrue(result.summary["extrema"]["established"])
        minimum = try_direct_projection("event_extrema", result, filters={"direct_view": "minimum"})
        self.assertEqual(minimum.rendered, "Men's slalom and Men's super-G: 1:43.14")
        maximum = try_direct_projection("event_extrema", result, filters={"direct_view": "maximum"})
        self.assertEqual(maximum.rendered, "Men's giant slalom: 1:51.00")
        gap = self.run_tool("event_extrema", [*events, event(2006, "", doc="X4", label="Men's downhill")])
        self.assertFalse(gap.summary["extrema"]["established"])
        self.assertIsNone(try_direct_projection("event_extrema", gap, filters={"direct_view": "minimum"}))

    def test_schema_accepts_winning_mark(self):
        events = next(t["function"] for t in ALL_TOOLS if t["function"]["name"] == "olympic_events")
        self.assertIn("winning_mark", events["parameters"]["properties"]["metric"]["enum"])
        tg_args, _ = canonical_tool_call("olympic_events", {"mode": "trend", "event_name": "downhill",
                                                            "metric": "winning_mark"})
        self.assertEqual(tg_args["metric"], "winning_mark")
        with self.assertRaises(ValueError):
            canonical_tool_call("olympic_events", {"mode": "trend", "event_name": "downhill", "metric": "speed"})


class FakeModel:
    """Captures the review request and maps every request to the given output."""

    def __init__(self, output):
        self.settings = SimpleNamespace(retries=0, max_model_calls=10)
        self.calls = 0
        self.output = output
        self.requests = []

    def ask(self, name, instructions, data, schema, check=None, **_):
        self.calls += 1
        self.requests.append((name, instructions, data))
        return {"requirements": [{"request": "the asked result", "attribute": "", "output": self.output, "field": ""}]}


class ReviewPayloadTests(unittest.TestCase):
    def test_review_sees_meanings_and_list_previews(self):
        with TemporaryDirectory() as temp:
            trace = TraceRecorder("review", Path(temp) / "log.jsonl")
            trace.graph_calls = 1
            model = FakeModel("")
            ledger = EvidenceLedger(question="Which athletes won one event at several Games?")
            extra = {"outputs": ["winners", "medallists"], "asks": ["gold medallists", "all medallists"],
                     "projection_method": "medal_results", "mode": "results"}
            answer = direct_answer("olympic_medals", medal_result(PODIUM), extra, {"tool": "olympic_medals"},
                                   ledger, trace=trace, model=model)
        name, instructions, data = model.requests[0]
        self.assertEqual(name, "review_projection")
        self.assertIn("broader list", instructions)
        self.assertIn("narrower", instructions)
        by_output = {c["output"]: c for c in data["candidates"]}
        self.assertEqual(by_output["winners"]["meaning"], "Documented medals of the selected scope")
        self.assertEqual(by_output["medallists"]["meaning"], "All podium medallists (gold, silver, bronze) per event")
        self.assertEqual(by_output["medallists"]["entries"], 7)
        self.assertEqual(by_output["winners"]["entries"], 2)
        self.assertEqual([(m["event"], m["medal"]) for m in by_output["medallists"]["first_entries"]],
                         [("Event A", "gold"), ("Event A", "silver")])
        self.assertNotIn("value", by_output["medallists"])
        # The fake review names no output for the request, so code declines the fast path.
        self.assertIsNone(answer)

    def test_scalar_outputs_are_sent_whole(self):
        from round2.projection import _review_candidate
        choice = SimpleNamespace(label="Number of matching events", value=3)
        self.assertEqual(_review_candidate("count", choice),
                         {"output": "count", "meaning": "Number of matching events", "value": 3})


if __name__ == "__main__":
    unittest.main()


class AttributeCheckTests(unittest.TestCase):
    def test_states_attribute(self):
        from round2.projection import _states_attribute
        medallists = [{"year": 2012, "event": "Men's 73 kg", "medal": "gold", "recipients": ["A"], "noc": "RUS"}]
        self.assertTrue(_states_attribute(medallists, "", ""))            # who won: the items themselves
        self.assertFalse(_states_attribute(medallists, "score", ""))      # a list cannot be a score
        self.assertFalse(_states_attribute(medallists, "score", "score"))  # no such field in the entries
        self.assertTrue(_states_attribute(medallists, "year", "year"))
        self.assertTrue(_states_attribute({"items": ["JPN"], "value": 8}, "count", "value"))
        self.assertTrue(_states_attribute(42, "count", ""))
