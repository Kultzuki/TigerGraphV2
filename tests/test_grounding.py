"""Offline unit tests for zero-token numeric/name grounding and typography normalization."""

from __future__ import annotations

import unittest

from round2.grounding import check_name_grounding, check_numeric_grounding, normalize_typography


class GroundingUnitTests(unittest.TestCase):
    def test_normalize_typography_nested(self):
        raw = {
            "key\u20101": "Sipho Asante\u2011Mensah\u00a0won\u2009in\u202f10.02\u200b",
            "nested": ["a\u2012b", ("c\u00a0d", 42, None)],
        }
        cleaned = normalize_typography(raw)
        self.assertEqual(cleaned["key-1"], "Sipho Asante-Mensah won in 10.02")
        self.assertEqual(cleaned["nested"], ["a-b", ("c d", 42, None)])

    def test_numeric_grounding_catches_invented_and_allows_rounded_and_ordinals(self):
        obs = [
            '{"rows":[{"time":"9.784","ratio":14.3728,"amount_min":36000000,"published":"2028-07-24 01:30"}]}',
        ]
        # Invented time 9.812 and invented year 1999 are rejected
        bad = check_numeric_grounding(
            {"time": "9.812", "year": 1999},
            "What time did he run in 2024?",
            obs,
        )
        self.assertEqual(bad, ["1999", "9.812"])

        # Rounded ratio 14.37, scaled 36 million, question year 2024, list ordinals 1..6, and 1:30 are allowed
        ok = check_numeric_grounding(
            {
                "items": ["item 1", "item 2", "item 3", "item 4", "item 5", "item 6"],
                "ratio": 14.37,
                "budget_m": "36",
                "year": 2024,
                "time": "1:30",
            },
            "List the 6 items for 2024.",
            obs,
        )
        self.assertEqual(ok, [])

    def test_numeric_grounding_allows_non_year_integer_rounding_and_rejects_years(self):
        obs = ['{"rows":[{"years_approx":11.9975,"year_float":1998.8}]}']
        self.assertEqual(
            check_numeric_grounding({"years": "12", "years_int": 12}, "How many years?", obs),
            [],
        )
        self.assertEqual(
            check_numeric_grounding({"too_high": "13", "too_low": "10"}, "How many years?", obs),
            ["10", "13"],
        )
        self.assertEqual(
            check_numeric_grounding({"year_str": "1999", "year_int": 1999}, "What year?", obs),
            ["1999"],
        )

    def test_name_grounding_catches_invented_and_allows_corpus_and_sentence_starters(self):
        obs = ['{"rows":[{"name":"Noah Lyles","film":"Jurassic Park","holder":"Roger B. Wilson"}]}']

        bad = check_name_grounding(
            "John Doe beat Noah Lyles according to the report.",
            "Who won?",
            obs,
        )
        self.assertEqual(bad, ["John Doe"])

        ok = check_name_grounding(
            "The Official Result: Noah Lyles won, and Roger B. Wilson visited Jurassic Park.",
            "Did Noah Lyles win?",
            obs,
        )
        self.assertEqual(ok, [])

    def test_name_grounding_does_not_bridge_sentence_periods(self):
        obs = [
            '{"rows":[{"composer":"Danny Elfman","writer":"Caroline Thompson",'
            '"cinematographer":"Dariusz Wolski","holder":"Francis W. Sargent","city":"St. Louis"}]}'
        ]
        self.assertEqual(
            check_name_grounding(
                "Music by Danny Elfman. Screenplay by Caroline Thompson.",
                "Who wrote the screenplay?",
                obs,
            ),
            [],
        )
        self.assertEqual(
            check_name_grounding(
                "Cinematography by Dariusz Wolski. Its gross was $100M.",
                "Who was the cinematographer?",
                obs,
            ),
            [],
        )
        self.assertEqual(
            check_name_grounding(
                "Francis W. Sargent served in St. Louis.",
                "Where did he serve?",
                obs,
            ),
            [],
        )
        self.assertEqual(
            check_name_grounding(
                "Francis W. Unknown served in St. Nowhere.",
                "Where did he serve?",
                obs,
            ),
            ["Francis W. Unknown", "St. Nowhere"],
        )
        self.assertEqual(
            check_name_grounding(
                "19:00 PDT. Why did it change? So Croatia won silver.",
                "Why did it change?",
                ['{"rows":[{"country":"Croatia","time":"19:00 PDT"}]}'],
            ),
            [],
        )
        self.assertEqual(
            check_numeric_grounding(
                "The ratio was 2.97:1.",
                "What was the ratio?",
                ['{"rows":[{"ratio":2.973}]}'],
            ),
            [],
        )

    def test_numeric_grounding_iso_timestamp_hhmm_prefix_preserves_race_times(self):
        obs = ['{"rows":[{"published_at":"2028-07-16T14:10:00+00:00","closed":"2028-07-16T15:05:00+00:00","race":"1:23:45"}]}']
        self.assertEqual(
            check_numeric_grounding(
                "Opened at 14:10 UTC and closed at 15:05 UTC (2:10 and 3:05).",
                "When did it happen?",
                obs,
            ),
            [],
        )
        # Non-zero seconds in race times must not allow truncating seconds
        self.assertEqual(
            check_numeric_grounding(
                "He finished in 1:23.",
                "What was his time?",
                obs,
            ),
            ["1:23"],
        )

    def test_name_grounding_observation_conditioned_noc_and_la28_aliases(self):
        obs_with = ['{"rows":[{"doc_id":"SYN-LA28-034","gold":"Caleb Whitford","goldNOC":"GBR"}]}']
        self.assertEqual(
            check_name_grounding(
                "Caleb Whitford of Great Britain won at the Los Angeles Summer Olympics (Los Angeles Olympic diving).",
                "Who won?",
                obs_with,
            ),
            [],
        )

        # Without GBR or LA28 in observations, both Great Britain and Los Angeles remain ungrounded
        obs_without = ['{"rows":[{"doc_id":"Q116496010","gold":"Quan Hongchan","goldNOC":"CHN"}]}']
        self.assertEqual(
            check_name_grounding(
                "Quan Hongchan of Great Britain won at the Los Angeles Summer Olympics.",
                "Who won?",
                obs_without,
            ),
            ["Great Britain", "Los Angeles"],
        )
