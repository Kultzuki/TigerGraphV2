import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from round2.tool_schemas import canonical_tool_call  # noqa: E402


class RepeatedOutputsTests(unittest.TestCase):
    def test_repeated_outputs_stay_aligned_with_asks(self):
        _, extra = canonical_tool_call("olympic_medals", {
            "mode": "counts", "year": 2024, "season": "Summer", "sport": "fencing", "color": "gold",
            "outputs": ["maximum", "maximum"], "asks": ["nation with most golds", "how many golds"]})
        self.assertEqual(extra["outputs"], ["maximum", "maximum"])
        self.assertEqual(extra["direct_view"], "maximum")


if __name__ == "__main__":
    unittest.main()
