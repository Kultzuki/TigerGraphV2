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
    "ROUND2_COMPOSER",
    "ROUND2_FOLLOWUP_ROUNDS",
    "ROUND2_AGENT",
}


SPAN_WORDS = 6
SPAN_WORD_RE = re.compile(r"[\w'’+.-]+")
GOLD_NAME_RE = re.compile(r"[A-Z][\w'’.-]+(?: [A-Z][\w'’.-]+)+")
EVENT_PREFIXES = ("Men's", "Women's", "Mixed", "Men’s", "Women’s")
PUBLIC_QUESTIONS = ROOT / "hackathon-resources-round2/questions_public.jsonl"
# Known hits, listed so that any new one fails. They are example questions in the console UI's
# preset list (console.html, since v3.2), not prompts: "Who won the men's decathlon at Paris
# 2024?" and "How many nations competed in the women's marathon ...". They ask different
# questions from the public ones that share the wording. No Python runtime module has a hit.
KNOWN_CONSOLE_SPANS = frozenset({
    ("src/round2/static/console.html", "how many nations competed in the"),
    ("src/round2/static/console.html", "the men's decathlon at paris 2024"),
})

# 6-word spans that the v3.4 dev questions (tests/fixtures/dev_generalization.jsonl) already share
# with public questions, found when the span check was added in v4 Phase 1. They are listed so the
# check can run: these exact (qid, span) pairs pass, any other shared span fails, including in
# dev_v2. dev-007 follows r2-pub-001's wording closely. Rewriting these questions removes entries.
KNOWN_DEV_SPANS: dict[str, tuple[str, ...]] = {
    "dev-001": (
        '2024 summer olympics had the most',
        'at the 2024 summer olympics had',
        'event at the 2024 summer olympics',
        'the 2024 summer olympics had the',
    ),
    "dev-002": (
        '2024 summer olympics had the most',
        'at the 2024 summer olympics had',
        'event at the 2024 summer olympics',
        'the 2024 summer olympics had the',
    ),
    "dev-003": (
        '2024 summer olympics had the most',
        'at the 2024 summer olympics had',
        'event at the 2024 summer olympics',
        'the 2024 summer olympics had the',
    ),
    "dev-004": (
        'editions with the most and fewest',
        'give the number of nations in',
        'in the corpus and identify the',
        "number of nations in the men's",
        'the editions with the most and',
        'the number of nations in the',
    ),
    "dev-005": (
        'across the corpus with the maximum',
        'corpus with the maximum and minimum',
        'number of nations in the olympic',
        'the corpus with the maximum and',
        'the number of nations in the',
        'trace the number of nations in',
        'with the maximum and minimum editions',
    ),
    "dev-006": (
        'at the summer olympics held immediately',
        'summer olympics held immediately after 2024',
        'the summer olympics held immediately after',
    ),
    "dev-007": (
        'at more than one games give',
        'athlete the category and the years',
        'category at more than one games',
        'each athlete the category and the',
        'games give each athlete the category',
        'give each athlete the category and',
        'more than one games give each',
        'olympic weight category at more than',
        'one games give each athlete the',
        'same olympic weight category at more',
        'than one games give each athlete',
        'the same olympic weight category at',
        'weight category at more than one',
        'won the same olympic weight category',
    ),
    "dev-008": (
        "who won the women's 10 metre",
    ),
    "dev-012": (
        'film in the corpus grossed less',
        'in the corpus grossed less than',
    ),
    "dev-013": (
        'and who had preceded that person',
    ),
    "dev-014": (
        'and who had preceded that person',
    ),
    "dev-026": (
        'what was the box-office gross of',
    ),
    "dev-031": (
        '2024 summer olympics and how many',
        'at the 2024 summer olympics and',
        'the 2024 summer olympics and how',
    ),
    "dev-033": (
        'event at the 2024 summer olympics',
        'shooting event at the 2024 summer',
    ),
    "dev-045": (
        'how many athletes competed in the',
    ),
}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _public_rows() -> list[dict] | None:
    return _read_jsonl(PUBLIC_QUESTIONS) if PUBLIC_QUESTIONS.is_file() else None


def _words(text: str) -> list[str]:
    """Casefolded word tokens; sentence punctuation at a token's edge is dropped ("games." -> "games")."""
    words = (w.strip(".-'’") for w in SPAN_WORD_RE.findall(text.casefold()))
    return [w for w in words if w]


def _spans(text: str, size: int = SPAN_WORDS) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[i:i + size]) for i in range(len(words) - size + 1)}


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _gold_names(rows: list[dict]) -> dict[str, str]:
    """Multi-word capitalised names in the public gold answers, mapped to a qid that has them.

    Olympic event names ("Men's ...", "Women's ...", "Mixed ...") are generic, and NOC codes are
    not names; both are skipped. A trailing sentence period is dropped."""
    names: dict[str, str] = {}
    for row in rows:
        for text in _strings(row.get("answer")):
            for match in GOLD_NAME_RE.finditer(text):
                name = match.group(0).rstrip(".")
                if len(name) < 8 or name.startswith(EVENT_PREFIXES):
                    continue
                if all(re.fullmatch(r"[A-Z]{3}", w) for w in name.split()):
                    continue
                names.setdefault(name, row["qid"])
    return names


def _runtime_py_files() -> list[Path]:
    return sorted(
        p for p in (ROOT / "src" / "round2").rglob("*.py")
        if "__pycache__" not in p.parts
    )


def _runtime_text_files() -> list[Path]:
    """Every runtime source under src/round2 (Python plus static assets such as console.html)."""
    return sorted(
        p for p in (ROOT / "src" / "round2").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".py", ".html", ".js", ".css", ".txt", ".md", ".json"}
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

    def _check_dev_fixture(self, fixture_path: Path, min_rows: int, max_rows: int,
                           splits: frozenset[str] | None) -> None:
        dev_rows = _read_jsonl(fixture_path)
        rel = fixture_path.relative_to(ROOT)
        self.assertGreaterEqual(len(dev_rows), min_rows, rel)
        self.assertLessEqual(len(dev_rows), max_rows, rel)
        seen_qids: set[str] = set()
        seen_questions: set[str] = set()
        for row in dev_rows:
            self.assertIn(row["expected_status"], {"answered", "partial", "not_in_corpus"})
            self.assertTrue(isinstance(row.get("qid"), str) and row["qid"].strip())
            self.assertTrue(isinstance(row.get("question"), str) and row["question"].strip())
            self.assertIsInstance(row.get("expected_facts"), list)
            self.assertIsInstance(row.get("gold_doc_ids"), list)
            if splits is not None and "split" in row:
                self.assertIn(row["split"], splits, f"{rel} {row['qid']}")
            self.assertNotIn(row["qid"], seen_qids, f"{rel}: duplicate qid")
            seen_qids.add(row["qid"])
            seen_questions.add(" ".join(row["question"].casefold().split()))
        pub_rows = _public_rows()
        if pub_rows is not None:
            pub_qids = {r["qid"] for r in pub_rows}
            pub_questions = {" ".join(r["question"].casefold().split()) for r in pub_rows}
            self.assertEqual(seen_qids & pub_qids, set(), rel)
            self.assertEqual(seen_questions & pub_questions, set(), rel)
            pub_spans = set().union(*(_spans(r["question"]) for r in pub_rows))
            shared = sorted(
                f"{row['qid']}: {' '.join(span)!r}"
                for row in dev_rows for span in _spans(row["question"]) & pub_spans
                if " ".join(span) not in KNOWN_DEV_SPANS.get(row["qid"], ())
            )
            self.assertEqual(shared, [], f"{rel} shares {SPAN_WORDS}-word spans with public questions:\n"
                             + "\n".join(shared))

    def test_dev_generalization_fixture_has_zero_overlap_with_public(self):
        fixture_path = ROOT / "tests/fixtures/dev_generalization.jsonl"
        self.assertTrue(fixture_path.is_file(), "Missing tests/fixtures/dev_generalization.jsonl")
        self._check_dev_fixture(fixture_path, 25, 60, splits=None)

    def test_dev_v2_fixture_has_zero_overlap_with_public(self):
        fixture_path = ROOT / "tests/fixtures/dev_v2.jsonl"
        if not fixture_path.is_file():
            self.skipTest("tests/fixtures/dev_v2.jsonl not written yet")
        self._check_dev_fixture(fixture_path, 1, 200, splits=frozenset({"tune", "holdout"}))

    def test_no_public_question_span_in_runtime_sources(self):
        pub_rows = _public_rows()
        if pub_rows is None:
            self.skipTest("public questions file absent")
        pub_spans: dict[tuple[str, ...], str] = {}
        for row in pub_rows:
            for span in _spans(row["question"]):
                pub_spans.setdefault(span, row["qid"])
        violations: list[str] = []
        for path in _runtime_text_files():
            rel = str(path.relative_to(ROOT))
            for span in sorted(_spans(path.read_text(encoding="utf-8")) & pub_spans.keys()):
                if (rel, " ".join(span)) not in KNOWN_CONSOLE_SPANS:
                    violations.append(f"{rel}: {' '.join(span)!r} ({pub_spans[span]})")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_no_public_gold_names_in_runtime_sources(self):
        pub_rows = _public_rows()
        if pub_rows is None:
            self.skipTest("public questions file absent")
        names = _gold_names(pub_rows)
        self.assertTrue(names, "expected multi-word names in the public gold answers")
        violations: list[str] = []
        for path in _runtime_text_files():
            text = " ".join(path.read_text(encoding="utf-8").casefold().split())
            for name, qid in sorted(names.items()):
                if " ".join(name.casefold().split()) in text:
                    violations.append(f"{path.relative_to(ROOT)}: {name!r} ({qid})")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_runtime_py_files_cover_every_runtime_module(self):
        listed = set(_runtime_py_files())
        on_disk = {p for p in (ROOT / "src" / "round2").rglob("*.py") if "__pycache__" not in p.parts}
        self.assertEqual(on_disk - listed, set())
        self.assertIn(ROOT / "src/round2/react_agent.py", listed)
        self.assertTrue(set(_runtime_text_files()) >= listed)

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
