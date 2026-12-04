"""Offline checks of the client-side rate limiter, its trace stage, and runner pacing."""

import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from round2.model import Model, ModelSettings, obj, text
from round2.ratelimit import RateLimiter, parse_ratelimit_headers
from round2.runner import run_questions
from round2.trace import TraceRecorder

BASETEN_URL = "https://inference.baseten.co/v1/chat/completions"


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def limiter(rpm, tpm):
    clock = FakeClock()
    return RateLimiter(rpm, tpm, clock=clock, sleep=clock.sleep), clock


class RateLimiterTests(unittest.TestCase):
    def test_disabled_limiter_never_waits(self):
        disabled, clock = limiter(0, 0)
        self.assertFalse(disabled.enabled)
        for _ in range(1000):
            self.assertEqual(disabled.acquire(1, 10_000_000), 0.0)
        self.assertEqual(disabled.wait_until_available(3, 12_000), 0.0)
        self.assertEqual(disabled.delay(5, 5), 0.0)
        disabled.observe({"x-ratelimit-remaining-requests": "0"})
        self.assertEqual(disabled.acquire(), 0.0)
        self.assertEqual(clock.sleeps, [])

    def test_request_bucket_refills_continuously(self):
        bucket, clock = limiter(60, 0)  # one request per second
        for _ in range(60):
            self.assertEqual(bucket.acquire(), 0.0)
        self.assertAlmostEqual(bucket.delay(), 1.0)
        self.assertAlmostEqual(bucket.acquire(), 1.0)
        self.assertAlmostEqual(clock.sleeps[-1], 1.0)
        clock.now += 0.25
        self.assertAlmostEqual(bucket.acquire(), 0.75)
        clock.now += 600  # refill is capped at capacity
        for _ in range(60):
            self.assertEqual(bucket.acquire(), 0.0)
        self.assertAlmostEqual(bucket.delay(2), 2.0)

    def test_token_bucket_waits_for_the_larger_deficit_and_clamps_to_capacity(self):
        bucket, clock = limiter(120, 6000)  # 2 requests and 100 tokens per second
        self.assertEqual(bucket.acquire(1, 5000), 0.0)
        self.assertAlmostEqual(bucket.delay(1, 2000), 10.0)  # 1000 left, 1000 more at 100/s
        self.assertAlmostEqual(bucket.acquire(1, 2000), 10.0)
        clock.now += 60
        # A request larger than the bucket waits for a full bucket, never forever.
        self.assertEqual(bucket.acquire(1, 1_000_000), 0.0)
        self.assertAlmostEqual(bucket.acquire(1, 1_000_000), 60.0)

    def test_observe_lowers_but_never_raises(self):
        bucket, _ = limiter(100, 10_000)
        bucket.observe({"x-ratelimit-remaining-requests": "2", "x-ratelimit-remaining-tokens": "500"})
        self.assertEqual(bucket.acquire(2, 500), 0.0)
        self.assertGreater(bucket.delay(1, 0), 0.0)
        fresh, _ = limiter(100, 10_000)
        fresh.acquire(50, 5000)
        fresh.observe({"x-ratelimit-remaining-requests": "100", "x-ratelimit-remaining-tokens": "10000"})
        self.assertAlmostEqual(fresh.delay(51, 0), 0.6)  # still 50 left, not 100
        fresh.observe({"unrelated": "1"})
        fresh.observe(MagicMock())  # unparseable headers are ignored
        self.assertAlmostEqual(fresh.delay(51, 0), 0.6)

    def test_wait_until_available_does_not_consume(self):
        bucket, clock = limiter(6, 12_000)
        for _ in range(5):
            self.assertEqual(bucket.wait_until_available(3, 12_000), 0.0)
        bucket.acquire(5, 0)
        self.assertAlmostEqual(bucket.wait_until_available(3, 0), 20.0)  # 1 left, 2 more at 0.1/s
        self.assertEqual(bucket.acquire(3, 0), 0.0)
        self.assertEqual(len(clock.sleeps), 1)

    def test_parse_ratelimit_headers(self):
        self.assertIsNone(parse_ratelimit_headers({}))
        self.assertIsNone(parse_ratelimit_headers(None))
        self.assertEqual(parse_ratelimit_headers({"x-ratelimit-limit-requests": "120",
                                                  "x-ratelimit-remaining-tokens": "bad"}),
                         {"limit_requests": 120})


def ask_reply():
    response = MagicMock(status_code=200, headers={})
    response.json.return_value = {"usage": {"prompt_tokens": 4, "completion_tokens": 1}, "choices": [
        {"finish_reason": "tool_calls", "message": {"tool_calls": [{"function": {
            "name": "check", "arguments": '{"key":"yes"}'}}]}}]}
    return response


class ModelRateLimitTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.trace = TraceRecorder("unit", self.directory / "log.jsonl")
        self.cfg = ModelSettings("m", BASETEN_URL, "k", 10, 10, 10, 0, 30)

    def test_wait_stage_only_when_the_limiter_waits(self):
        bucket, clock = limiter(1, 0)
        with patch("requests.Session.post", side_effect=[ask_reply(), ask_reply()]):
            model = Model(self.cfg, self.trace, limiter=bucket)
            model.ask("check", "choose", {}, obj(key=text("yes")))
            self.assertEqual([s["tool"] for s in self.trace.steps], ["check"])
            model.ask("check", "choose", {}, obj(key=text("yes")))
        self.assertEqual([s["tool"] for s in self.trace.steps], ["check", "rate_limit_wait", "check"])
        self.assertEqual(self.trace.steps[1]["wait_ms"], 60_000)
        self.assertAlmostEqual(sum(clock.sleeps), 60.0)

    def test_token_estimate_includes_max_tokens(self):
        bucket = MagicMock(enabled=True)
        bucket.delay.return_value = 0.0
        with patch("requests.Session.post", return_value=ask_reply()):
            Model(self.cfg, self.trace, limiter=bucket).ask("check", "choose", {}, obj(key=text("yes")),
                                                             max_tokens=700)
        (requests, tokens), _ = bucket.acquire.call_args
        self.assertEqual(requests, 1)
        self.assertGreater(tokens, 700)
        self.assertLess(tokens, 900)
        bucket.observe.assert_called_once()
        self.assertEqual([s["tool"] for s in self.trace.steps], ["check"])

    def test_model_without_limiter_has_no_wait_stage(self):
        with patch("requests.Session.post", side_effect=[ask_reply(), ask_reply()]):
            model = Model(self.cfg, self.trace)
            model.ask("check", "choose", {}, obj(key=text("yes")))
            model.ask("check", "choose", {}, obj(key=text("yes")))
        self.assertEqual([s["tool"] for s in self.trace.steps], ["check", "check"])


class PacingLimiter:
    """Sleeps for real in wait_until_available so pacing would show in latency_ms if it were inside."""

    def __init__(self, events):
        self.events = events
        self.enabled = False

    def wait_until_available(self, requests, tokens):
        self.events.append(("pace", requests, tokens))
        time.sleep(0.3)
        return 0.3

    def delay(self, requests=1, tokens=0):
        return 0.0

    def acquire(self, requests=1, tokens=0):
        return 0.0

    def observe(self, headers):
        pass


class RunnerPacingTests(unittest.TestCase):
    def test_pacing_stays_out_of_latency_and_manifest_records_provider_fields(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            source = directory / "questions.jsonl"
            source.write_text("".join(json.dumps({"qid": f"q{i}", "question": f"Question {i}"}) + "\n"
                                      for i in range(2)))
            output = directory / "answers.jsonl"
            cfg = ModelSettings("m", BASETEN_URL, "k", 5, 5, 5, 0, 10, rpm=110, tpm=2_000_000)
            events: list = []
            models: list = []

            class FakeAgent:
                def __init__(self, conn, trace, model, *, catalog=None):
                    self.trace, self.model = trace, model
                    events.append(("trace", trace.qid))
                    models.append(model)

                def answer(self, question):
                    with self.trace.stage("rate_limit_wait", wait_ms=5):
                        pass
                    with self.trace.llm_call("agent_turn_1") as usage:
                        usage.report(10, 2)
                        usage.served_model = "served-" + self.trace.qid
                        usage.ratelimit = {"limit_requests": 120, "remaining_requests": 100 + len(events),
                                           "limit_tokens": 2097154, "remaining_tokens": 2_000_000 - len(events)}
                    return self.trace.answer("answered", "x", "because", [])

            with (patch("round2.runner.ModelSettings.load", return_value=cfg), patch("round2.runner.connect"),
                  patch("round2.runner.load_corpus_catalog", return_value=None),
                  patch("round2.runner.warmup_local_models"),
                  patch("round2.runner.RateLimiter.from_settings", return_value=PacingLimiter(events)),
                  patch("round2.runner.Agent", FakeAgent)):
                meta = run_questions(MagicMock(graph="unit"), source, output)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            manifest = json.loads(Path(meta["metadata"]).read_text())
        self.assertEqual(events[:2], [("pace", 3, 12_000), ("trace", "q0")])
        self.assertEqual(events[2:], [("pace", 3, 12_000), ("trace", "q1")])
        for row in rows:
            self.assertLess(row["latency_ms"], 250)
        self.assertEqual(meta["pacing_wait_ms"], 600)
        self.assertGreaterEqual(meta["rate_limit_wait_ms"], 0)
        self.assertEqual(meta["session_affinity"], "run")
        self.assertRegex(meta["session_id"], r"^[0-9a-f]{32}$")
        self.assertEqual({m.session_id for m in models}, {meta["session_id"]})
        self.assertEqual(meta["served_models"], {"served-q0": 1, "served-q1": 1})
        self.assertEqual(meta["rate_limits"], {
            "rpm": 110, "tpm": 2_000_000, "observed_limit_requests": 120, "observed_limit_tokens": 2097154,
            "observed_min_remaining_requests": 102, "observed_min_remaining_tokens": 1_999_996})
        self.assertEqual(meta["state"], "complete")
        self.assertEqual(manifest["pacing_wait_ms"], 600)
        self.assertEqual(manifest["served_models"], {"served-q0": 1, "served-q1": 1})


if __name__ == "__main__":
    unittest.main()
