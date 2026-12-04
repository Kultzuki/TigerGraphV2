"""Offline tests for the independent judge: settings, verdict cache, paired blinding, cost, probe import."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import requests

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import judge_public  # noqa: E402
import judge_settings  # noqa: E402
import paired_public  # noqa: E402
from round2.config import ConfigurationError  # noqa: E402

JUDGE_ENV = {
    "ROUND2_MODEL_URL": "https://inference.baseten.co/v1/chat/completions",
    "ROUND2_MODEL": "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast",
    "ROUND2_MODEL_API_KEY": "runtime-key",
    "ROUND2_BUILD_MODEL": "deepseek-flash",
    "ROUND2_JUDGE_MODEL": "gemini-4-hydrogen",
    "ROUND2_JUDGE_API_KEY": "judge-key",
    "ROUND2_JUDGE_REASONING_EFFORT": "Medium",
}


def hermetic_env(env: dict):
    """Ignore the real .env and the real environment; use only `env`."""
    patches = [mock.patch.dict(os.environ, env, clear=True),
               mock.patch.object(judge_settings, "dotenv_values", return_value={}),
               mock.patch("round2.model.dotenv_values", return_value={})]

    class Ctx:
        def __enter__(self):
            for p in patches:
                p.start()

        def __exit__(self, *exc):
            for p in reversed(patches):
                p.stop()

    return Ctx()


class FakeClient:
    model_name = "gemini-4-neon"

    def __init__(self, verdict):
        self.verdict = verdict
        self.calls = []

    def ask(self, name, instructions, data, schema, check=None):
        self.calls.append((name, instructions, data))
        return check(self.verdict) if check else self.verdict


GOLD = {"qid": "q-1", "question": "Who won?", "status": "answered", "answer": {"winner": "Ada"}, "note": ""}
ANSWER = {"qid": "q-1", "status": "answered", "answer": "Ada won.", "explanation": "Per doc 1."}
VERDICT = {"facts": [{"fact": "Ada won", "present": True}], "extra_wrong": 0, "extra_items": []}


class JudgeSettingsTests(unittest.TestCase):
    def test_settings_resolve_judge_provider(self):
        with hermetic_env(JUDGE_ENV):
            settings = judge_settings.judge_model_settings()
        self.assertEqual(settings.url, judge_settings.DEFAULT_JUDGE_URL)
        self.assertEqual(settings.model, "gemini-4-hydrogen")
        self.assertEqual(settings.build_model, "gemini-4-hydrogen")
        self.assertEqual(settings.key, "judge-key")
        self.assertEqual(settings.reasoning_effort, "medium")
        self.assertTrue(settings.thinking)
        self.assertEqual(settings.thinking_param, "auto")

    def test_defaults_and_environment_wins_over_dotenv(self):
        env = {k: v for k, v in JUDGE_ENV.items() if not k.startswith("ROUND2_JUDGE_")}
        env["ROUND2_JUDGE_API_KEY"] = "from-env"
        with hermetic_env(env), mock.patch.object(judge_settings, "dotenv_values",
                                                  return_value={"ROUND2_JUDGE_API_KEY": "from-dotenv",
                                                                "ROUND2_JUDGE_MODEL": "gemini-4-neon"}):
            settings = judge_settings.judge_model_settings()
        self.assertEqual(settings.key, "from-env")
        self.assertEqual(settings.model, "gemini-4-neon")
        self.assertEqual(settings.reasoning_effort, "low")

    def test_build_client_sends_judge_model_effort_and_no_seed(self):
        from round2.model import BuildModelClient
        with hermetic_env(JUDGE_ENV):
            client = BuildModelClient(judge_settings.judge_model_settings(), session=mock.Mock())
        response = mock.Mock(status_code=200, headers={})
        response.json.return_value = {"choices": [{"finish_reason": "stop", "message": {"tool_calls": [
            {"function": {"name": "grade_answer", "arguments": json.dumps(VERDICT)}}]}}]}
        client._session.post.return_value = response
        client.ask("grade_answer", "x", {}, judge_public.SCHEMA)
        args, kwargs = client._session.post.call_args
        self.assertEqual(args[0], judge_settings.DEFAULT_JUDGE_URL)
        self.assertEqual(kwargs["headers"], {"Authorization": "Bearer judge-key"})
        self.assertEqual(kwargs["json"]["model"], "gemini-4-hydrogen")
        self.assertEqual(kwargs["json"]["reasoning_effort"], "medium")
        self.assertNotIn("seed", kwargs["json"])
        self.assertEqual(client.model_name, "gemini-4-hydrogen")

    def test_empty_key_raises(self):
        env = {**JUDGE_ENV, "ROUND2_JUDGE_API_KEY": "  "}
        with hermetic_env(env), self.assertRaisesRegex(ConfigurationError, "ROUND2_JUDGE_API_KEY"):
            judge_settings.judge_model_settings()

    def test_invalid_url_and_effort_raise(self):
        for extra in ({"ROUND2_JUDGE_MODEL_URL": "http://generativelanguage.googleapis.com/v1"},
                      {"ROUND2_JUDGE_MODEL_URL": "https://example.com/v1?key=x"},
                      {"ROUND2_JUDGE_MODEL_URL": "https://user:pw@example.com/v1"},
                      {"ROUND2_JUDGE_REASONING_EFFORT": "max"}):
            with self.subTest(extra=extra), hermetic_env({**JUDGE_ENV, **extra}), \
                    self.assertRaises(ConfigurationError):
                judge_settings.judge_model_settings()

    def test_estimate_cost(self):
        usage = {"prompt_tokens": 1_000_000, "completion_tokens": 100_000, "cached_tokens": 400_000}
        self.assertAlmostEqual(judge_settings.estimate_cost("gemini-4-neon", usage),
                               0.6 * 3.00 + 0.4 * 0.15 + 0.1 * 15.00)
        self.assertAlmostEqual(judge_settings.estimate_cost("models/gemini-4-hydrogen", usage),
                               0.6 * 1.50 + 0.4 * 0.075 + 0.1 * 7.50)
        self.assertIsNone(judge_settings.estimate_cost("unknown-model", usage))
        self.assertIsNone(judge_settings.estimate_cost("gemini-4-neon", None))


class JudgeCacheTests(unittest.TestCase):
    def key(self, **changes):
        parts = {"judge_model": "gemini-4-neon", "prompt_version": judge_public.PROMPT_VERSION, "gold": GOLD,
                 "status": "answered", "answer": "Ada won.", "explanation": "Per doc 1.", **changes}
        return judge_settings.cache_key(**parts)

    def test_cache_key_is_stable_and_sensitive(self):
        self.assertEqual(self.key(), self.key(gold=dict(reversed(list(GOLD.items())))))
        self.assertNotEqual(self.key(), self.key(answer="Bob won."))
        self.assertNotEqual(self.key(), self.key(status="not_in_corpus"))
        self.assertNotEqual(self.key(), self.key(judge_model="gemini-4-hydrogen"))
        other_version = judge_settings.prompt_version(judge_public.INSTRUCTIONS + " ", judge_public.SCHEMA,
                                                      judge_public.METHOD)
        self.assertNotEqual(judge_public.PROMPT_VERSION, other_version)
        self.assertNotEqual(self.key(), self.key(prompt_version=other_version))

    def test_cache_hit_skips_client_and_persists(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.jsonl"
            first = FakeClient(VERDICT)
            cache = judge_settings.JudgeCache(path)
            row = judge_public.grade(first, GOLD, ANSWER, cache)
            self.assertEqual(len(first.calls), 1)
            self.assertEqual((cache.hits, cache.asked), (0, 1))
            self.assertEqual(len(path.read_text().splitlines()), 1)

            second = FakeClient({"facts": [], "extra_wrong": 0, "extra_items": []})
            reloaded = judge_settings.JudgeCache(path)
            again = judge_public.grade(second, GOLD, ANSWER, reloaded)
            self.assertEqual(second.calls, [])
            self.assertEqual(again, row)
            self.assertEqual((reloaded.hits, reloaded.asked), (1, 0))

            changed = judge_public.grade(FakeClient(VERDICT), GOLD,
                                         {**ANSWER, "answer": "Ada won in 2024."}, reloaded)
            self.assertEqual(changed["score"], 1.0)
            self.assertEqual(reloaded.asked, 1)

    def test_failed_verdict_is_not_stored(self):
        class Failing(FakeClient):
            def ask(self, *args, **kwargs):
                raise RuntimeError("provider down")

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.jsonl"
            with self.assertRaises(RuntimeError):
                judge_public.grade(Failing(None), GOLD, ANSWER, judge_settings.JudgeCache(path))
            self.assertFalse(path.exists())

    def test_no_cache_bypasses(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.jsonl"
            judge_public.grade(FakeClient(VERDICT), GOLD, ANSWER, judge_settings.JudgeCache(path))
            client = FakeClient(VERDICT)
            disabled = judge_settings.JudgeCache(path, enabled=False)
            judge_public.grade(client, GOLD, ANSWER, disabled)
            judge_public.grade(client, GOLD, ANSWER, disabled)
            self.assertEqual(len(client.calls), 2)
            self.assertEqual(disabled.hits, 0)
            self.assertEqual(len(path.read_text().splitlines()), 1)

    def test_main_reports_usage_and_cache_hits(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "gold.jsonl").write_text(json.dumps(GOLD) + "\n")
            (tmp / "answers.jsonl").write_text(json.dumps(ANSWER) + "\n")
            base = ["judge_public.py", str(tmp / "gold.jsonl"), str(tmp / "answers.jsonl"),
                    "--out", str(tmp / "score.json"), "--cache", str(tmp / "c.jsonl")]

            def run(argv, client):
                with mock.patch.object(judge_public, "judge_model_settings"), \
                        mock.patch.object(judge_public, "BuildModelClient", return_value=client), \
                        mock.patch.object(sys, "argv", argv), mock.patch("sys.stdout"):
                    judge_public.main()
                return json.loads((tmp / "score.json").read_text())

            first = FakeClient(VERDICT)
            first.usage = {"calls": 1, "prompt_tokens": 1000, "completion_tokens": 100, "cached_tokens": 0}
            result = run(base, first)
            self.assertEqual(result["judge_model"], "gemini-4-neon")
            self.assertEqual(result["accuracy_pct"], 100.0)
            self.assertEqual(result["judge_usage"], {
                "cache_hits": 0, "judged": 1, "model_calls": 1, "prompt_tokens": 1000,
                "completion_tokens": 100, "cached_tokens": 0, "estimated_cost_usd": 0.0045})

            cached = FakeClient(VERDICT)  # no `usage` attribute: token fields are null
            result = run(base, cached)
            self.assertEqual(cached.calls, [])
            self.assertEqual(result["judge_usage"]["cache_hits"], 1)
            self.assertIsNone(result["judge_usage"]["prompt_tokens"])
            self.assertIsNone(result["judge_usage"]["estimated_cost_usd"])

            bypass = FakeClient(VERDICT)
            run(base + ["--no-cache"], bypass)
            self.assertEqual(len(bypass.calls), 1)


PAIR_GOLD = {"qid": "q-7", "question": "Who won?", "status": "answered", "answer": {"winner": "Ada"},
             "note": ""}
CANDIDATE = {"status": "answered", "answer": "Ada won.", "explanation": "e1"}
BASELINE = {"status": "answered", "answer": "Bob won.", "explanation": "e2"}


class PairedTests(unittest.TestCase):
    def test_order_is_deterministic_per_qid_and_varies(self):
        orders = {qid: paired_public.display_order(qid) for qid in (f"q-{i}" for i in range(40))}
        self.assertEqual(orders, {qid: paired_public.display_order(qid) for qid in orders})
        self.assertEqual(set(orders.values()), {("candidate", "baseline"), ("baseline", "candidate")})

    def test_verdicts_map_back_and_labels_are_hidden(self):
        qids = [f"q-{i}" for i in range(8)]
        self.assertEqual(len({paired_public.display_order(q) for q in qids}), 2)
        for qid in qids:
            gold = {**PAIR_GOLD, "qid": qid}
            labels = paired_public.display_order(qid)
            # The judge marks the fact present only for whichever slot holds the candidate.
            slot = "a" if labels[0] == "candidate" else "b"
            verdict = {"facts": [{"fact": "Ada won", "a": slot == "a", "b": slot == "b"}], "a_extra": 0,
                       "b_extra": 0}
            client = FakeClient(verdict)
            row = paired_public.grade(client, gold, CANDIDATE, BASELINE)
            self.assertEqual((row["candidate"], row["baseline"]), (1.0, 0.0), qid)
            name, instructions, payload = client.calls[0]
            shown = json.dumps(payload)
            for word in ("candidate", "baseline", "version"):
                self.assertNotIn(word, shown)
            self.assertNotIn("candidate", instructions + name)
            self.assertNotIn("baseline", instructions + name)
            self.assertEqual(payload[slot]["answer"], CANDIDATE["answer"])

    def test_paired_cache_hit(self):
        verdict = {"facts": [{"fact": "Ada won", "a": True, "b": True}], "a_extra": 0, "b_extra": 1}
        with TemporaryDirectory() as tmp:
            cache = judge_settings.JudgeCache(Path(tmp) / "c.jsonl")
            first = paired_public.grade(FakeClient(verdict), PAIR_GOLD, CANDIDATE, BASELINE, cache)
            client = FakeClient(None)
            second = paired_public.grade(client, PAIR_GOLD, CANDIDATE, BASELINE,
                                         judge_settings.JudgeCache(Path(tmp) / "c.jsonl"))
            self.assertEqual(client.calls, [])
            self.assertEqual(first, second)


class ProbeImportTests(unittest.TestCase):
    def test_probe_imports_without_network(self):
        def refuse(*args, **kwargs):
            raise AssertionError("network call during import")

        spec = importlib.util.spec_from_file_location("probe_provider_under_test",
                                                      ROOT / "scripts" / "probe_provider.py")
        module = importlib.util.module_from_spec(spec)
        with mock.patch.object(requests.Session, "request", refuse), \
                mock.patch.object(requests, "request", refuse), \
                mock.patch("round2.model.ModelSettings.load", side_effect=refuse):
            spec.loader.exec_module(module)
        self.assertTrue(callable(module.main))
        self.assertGreater(len(module.FILLER) // 4, 2500)


if __name__ == "__main__":
    unittest.main()
