import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from round2.answer_views import display_value  # noqa: E402
from round2.tool_results import Coverage, ToolResult  # noqa: E402
from round2.validator import strip_locators  # noqa: E402


class StripLocatorTests(unittest.TestCase):
    def test_refs_ids_and_field_names_are_removed(self):
        text = ("The office_succession row (o1.2) for Angus King (person id 5639728f89acec1703a14197d117ed09) "
                "lists John Baldacci as successor, per o1.s.")
        self.assertEqual(strip_locators(text), "The office_succession row for Angus King lists John Baldacci as "
                                               "successor, per.")

    def test_plain_prose_is_unchanged(self):
        text = "Lyles won by five thousandths of a second; both were timed at 9.79."
        self.assertEqual(strip_locators(text), text)


class FilmFigureTests(unittest.TestCase):
    def result(self):
        money = [{"metric": "budget", "references": [{"text": "$18 million"}]},
                 {"metric": "gross", "references": [{"text": "$13.8 million"}]}]
        return ToolResult([{"name": "Ed Wood", "money": money}], Coverage({}, "film", 1, 1, 1, "fixture"))

    def test_money_filter_shows_the_compared_figures(self):
        shown = display_value("films", "film_filter", "Ed Wood", self.result(), {"gross_under_multiple": 1})
        self.assertEqual(shown, "Ed Wood (gross $13.8 million; budget $18 million)")

    def test_release_window_filter_is_unchanged(self):
        self.assertIsNone(display_value("films", "film_filter", "Ed Wood", self.result(), {"released_from": 1990}))


if __name__ == "__main__":
    unittest.main()
