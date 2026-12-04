import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))

import replay  # noqa: E402


class ReplayTests(unittest.TestCase):
    def test_request_key_ignores_key_order(self):
        self.assertEqual(replay.request_key("u", {"a": 1, "b": [1, 2]}), replay.request_key("u", {"b": [1, 2], "a": 1}))
        self.assertNotEqual(replay.request_key("u", {"a": 1}), replay.request_key("u", {"a": 2}))

    def test_replay_returns_recorded_response_and_flags_misses(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "responses.jsonl"
            record = {"key": replay.request_key("u", {"m": 1}), "status": 200, "headers": {"content-type": "x"},
                      "body": {"ok": True}, "text": ""}
            path.write_text(json.dumps(record) + "\n")
            session = replay.ReplaySession(path)
            response = session.post("u", json={"m": 1})
            self.assertEqual((response.status_code, response.json()), (200, {"ok": True}))
            with self.assertRaises(Exception):
                session.post("u", json={"m": 2})
            self.assertEqual(len(session.misses), 1)

    def test_normalized_trace_drops_volatile_fields_and_float_jitter(self):
        a = [{"step": 1, "tool": "run_gsql", "ms": 5, "timestamp": "t1", "invocation_id": "x", "score": 3.96151},
             {"step": 2, "tool": "rate_limit_wait", "ms": 40}]
        b = [{"step": 1, "tool": "run_gsql", "ms": 9, "timestamp": "t2", "invocation_id": "y", "score": 3.96158}]
        self.assertTrue(replay.same(replay.normalized_trace(a), replay.normalized_trace(b)))
        self.assertFalse(replay.same([{"score": 3.9}], [{"score": 4.1}]))


if __name__ == "__main__":
    unittest.main()
