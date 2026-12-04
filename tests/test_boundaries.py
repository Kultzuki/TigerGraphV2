"""Static boundary and configuration audits for Round 2 runtime sources."""

import ast
import json
import re
import unittest
from pathlib import Path

from round2.config import ROOT
from round2.runner import SOURCE_ROOTS, source_digest

FORBIDDEN_PATTERNS = (
    ("public QID", re.compile(r"r2-pub-\d+")),
    ("hidden QID", re.compile(r"r2-hid-\d+")),
    ("public questions filename", re.compile(r"questions_public\.jsonl", re.IGNORECASE)),
    ("hidden questions filename", re.compile(r"questions_hidden\.jsonl", re.IGNORECASE)),
)

ENV_KEY_PATTERN = re.compile(r"^(?:TG|ROUND2)_[A-Z0-9_]+$")
ENV_EXAMPLE_KEY_RE = re.compile(r"^\s*#?\s*((?:TG|ROUND2)_[A-Z0-9_]+)\s*=")

EXPECTED_ENV_KEYS = {
    # Settings.load()
    "TG_HOST",
    "TG_GRAPH",
    "TG_USERNAME",
    "TG_PASSWORD",
    "TG_SECRET",
    "TG_API_TOKEN",
    "TG_GSQL_PORT",
    "TG_RESTPP_PORT",
    # LocalModelSettings.load()
    "ROUND2_EMBED_PROVIDER",
    "ROUND2_EMBED_MODEL",
    "ROUND2_EMBED_DIM",
    "ROUND2_RERANK_MODEL",
    "ROUND2_DEVICE",
    "ROUND2_EMBED_REVISION",
    "ROUND2_RERANK_REVISION",
    # ModelSettings.load()
    "ROUND2_MODEL_URL",
    "ROUND2_MODEL",
    "ROUND2_MODEL_API_KEY",
    "ROUND2_PASSAGE_RANK",
    "ROUND2_SEED",
    "ROUND2_BUILD_MODEL",
    "ROUND2_MAX_MODEL_CALLS",
    "ROUND2_MAX_TOOL_CALLS",
    "ROUND2_MAX_GRAPH_CALLS",
    "ROUND2_RETRIES",
    "ROUND2_MODEL_TIMEOUT",
    "ROUND2_FOLLOWUPS",
    "ROUND2_THINKING",
    "ROUND2_REASONING_EFFORT", "ROUND2_THINKING_PARAM",
    "ROUND2_SESSION_AFFINITY",
    "ROUND2_RPM",
    "ROUND2_TPM",
    "ROUND2_MAX_AGENT_TURNS",
    "ROUND2_TEMPERATURE",
    "ROUND2_INPUT_PRICE_PER_M",
    "ROUND2_CACHE_HIT_PRICE_PER_M",
    "ROUND2_OUTPUT_PRICE_PER_M",
}


def _runtime_py_files() -> list[Path]:
    return sorted(
        p for p in (ROOT / "src" / "round2").rglob("*.py")
        if "__pycache__" not in p.parts
    )


def _runtime_gsql_files() -> list[Path]:
    return sorted((ROOT / "graph").rglob("*.gsql"))


def _extract_env_keys_from_load(path: Path, class_name: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    keys: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "load":
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            if ENV_KEY_PATTERN.fullmatch(sub.value):
                                keys.add(sub.value)
    return keys


class BoundaryAuditTests(unittest.TestCase):
    def test_no_benchmark_identifiers_or_filenames_in_runtime_sources(self):
        py_files = _runtime_py_files()
        gsql_files = _runtime_gsql_files()
        self.assertTrue(py_files, "Expected Python files under src/round2/")
        self.assertTrue(gsql_files, "Expected GSQL files under graph/")

        violations: list[str] = []
        for path in [*py_files, *gsql_files]:
            text = path.read_text(encoding="utf-8")
            rel = path.relative_to(ROOT)
            for label, pattern in FORBIDDEN_PATTERNS:
                for match in pattern.finditer(text):
                    violations.append(f"{rel}: matched {label} {match.group(0)!r}")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_runtime_never_imports_evaluation(self):
        violations: list[str] = []
        for path in _runtime_py_files():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            rel = path.relative_to(ROOT)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "evaluation" or alias.name.startswith("evaluation."):
                            violations.append(f"{rel}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "evaluation" or mod.startswith("evaluation."):
                        violations.append(f"{rel}:{node.lineno}: from {mod} import ...")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_required_config_files_and_env_example_coverage(self):
        for name in ("pyproject.toml", "uv.lock", ".env.example"):
            self.assertTrue((ROOT / name).is_file(), f"Missing required file: {name}")

        env_example_text = (ROOT / ".env.example").read_text(encoding="utf-8")
        documented_keys = {
            match.group(1)
            for line in env_example_text.splitlines()
            if (match := ENV_EXAMPLE_KEY_RE.match(line))
        }

        extracted_keys = (
            _extract_env_keys_from_load(ROOT / "src/round2/config.py", "Settings")
            | _extract_env_keys_from_load(ROOT / "src/round2/config.py", "LocalModelSettings")
            | _extract_env_keys_from_load(ROOT / "src/round2/model.py", "ModelSettings")
        )
        self.assertEqual(extracted_keys, EXPECTED_ENV_KEYS)

        missing = sorted(extracted_keys - documented_keys)
        self.assertEqual(missing, [], f"Keys missing from .env.example: {missing}")

    def test_source_roots_and_digest_cover_runtime_files(self):
        self.assertIn("src/round2", SOURCE_ROOTS)
        self.assertIn("graph", SOURCE_ROOTS)
        for root_entry in SOURCE_ROOTS:
            self.assertTrue((ROOT / root_entry).exists(), f"Missing SOURCE_ROOTS entry: {root_entry}")

        digest = source_digest()
        self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertEqual(digest, source_digest())

    def test_dev_generalization_fixture_has_zero_overlap_with_public(self):
        fixture_path = ROOT / "tests/fixtures/dev_generalization.jsonl"
        self.assertTrue(fixture_path.is_file(), "Missing tests/fixtures/dev_generalization.jsonl")
        dev_rows = [json.loads(line) for line in fixture_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(dev_rows), 25)
        self.assertLessEqual(len(dev_rows), 60)

        seen_qids: set[str] = set()
        seen_questions: set[str] = set()
        for row in dev_rows:
            self.assertIn(row["expected_status"], {"answered", "partial", "not_in_corpus"})
            self.assertTrue(isinstance(row.get("qid"), str) and row["qid"].strip())
            self.assertTrue(isinstance(row.get("question"), str) and row["question"].strip())
            self.assertIsInstance(row.get("expected_facts"), list)
            self.assertIsInstance(row.get("gold_doc_ids"), list)
            self.assertNotIn(row["qid"], seen_qids)
            seen_qids.add(row["qid"])
            seen_questions.add(" ".join(row["question"].casefold().split()))

        pub_path = ROOT / "hackathon-resources-round2/questions_public.jsonl"
        if pub_path.is_file():
            pub_rows = [json.loads(line) for line in pub_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            pub_qids = {r["qid"] for r in pub_rows}
            pub_questions = {" ".join(r["question"].casefold().split()) for r in pub_rows}
            self.assertEqual(seen_qids & pub_qids, set())
            self.assertEqual(seen_questions & pub_questions, set())

    def test_no_regex_on_question_wording_in_runtime_sources(self):
        regex_methods = {"search", "match", "findall", "fullmatch", "finditer", "sub"}
        question_vars = {"question", "direct_question"}
        violations: list[str] = []
        for path in _runtime_py_files():
            if path.name == "grounding.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            rel = path.relative_to(ROOT)
            if path.name == "answer_views.py":
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef):
                        arg_names = [a.arg for a in (*node.args.args, *node.args.kwonlyargs)]
                        for qv in question_vars:
                            if qv in arg_names:
                                violations.append(f"{rel}:{node.lineno}: {node.name}() accepts {qv!r}")
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in regex_methods:
                    for arg in (*node.args, *(kw.value for kw in node.keywords)):
                        if isinstance(arg, ast.Name) and arg.id in question_vars:
                            violations.append(f"{rel}:{node.lineno}: regex .{node.func.attr}({arg.id})")
        self.assertEqual(violations, [], "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
