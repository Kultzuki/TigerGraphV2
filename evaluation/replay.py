"""Record model responses from a live run, replay them through changed code, and diff the answers.

A refactor that claims "no behaviour change" must send byte-identical model requests and produce the
same answers when it receives the same model responses. The model is not deterministic, so a fresh
live run cannot show that; a replay can.

    record  --questions Q --out DIR        live run; saves every model response by request hash
    replay  --questions Q --recording DIR --out DIR2
                                           same run with recorded responses; a request that was never
                                           recorded is a behaviour change and fails the question
    compare DIR/answers.jsonl DIR2/answers.jsonl
                                           status, answer, explanation, citations and the trace
                                           (without timings, ids and timestamps) per question

TigerGraph queries run live in both modes; the graph and the local models are the same.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
from collections import defaultdict
from pathlib import Path

import requests
from requests.structures import CaseInsensitiveDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from round2 import model as model_module  # noqa: E402
from round2.config import Settings  # noqa: E402
from round2.runner import run_questions  # noqa: E402

KEPT_HEADERS = ("content-type", "retry-after", "x-ratelimit-limit-requests", "x-ratelimit-remaining-requests",
                "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens")
# bridge_entities: a diagnostic top-10 list in inspect_coverage steps; ties at the cut-off swap entries.
VOLATILE_STEP_KEYS = frozenset({"ms", "timestamp", "invocation_id", "ratelimit", "system_fingerprint", "wait_ms",
                                "bridge_entities"})


def request_key(url: str, payload) -> str:
    return hashlib.sha256(json.dumps([url, payload], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class _Response:
    def __init__(self, record: dict):
        self.status_code = record["status"]
        self.headers = CaseInsensitiveDict(record.get("headers") or {})
        self._body = record.get("body")
        self.text = record.get("text", "")

    def json(self):
        if self._body is None:
            raise ValueError("no JSON body")
        return self._body


class RecordingSession:
    def __init__(self, path: Path):
        self._real = requests.Session()
        self._path = path
        self._lock = threading.Lock()

    def post(self, url, json=None, **kwargs):  # noqa: A002 - mirrors requests.Session.post
        response = self._real.post(url, json=json, **kwargs)
        try:
            body = response.json()
        except ValueError:
            body = None
        record = {"key": request_key(url, json), "status": response.status_code,
                  "headers": {k: response.headers[k] for k in KEPT_HEADERS if k in response.headers},
                  "body": body, "text": "" if body is not None else response.text[:2000]}
        with self._lock, self._path.open("a", encoding="utf-8") as stream:
            stream.write(_dumps(record) + "\n")
        return response


class ReplaySession:
    def __init__(self, path: Path):
        self._records: dict[str, list[dict]] = defaultdict(list)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                self._records[record["key"]].append(record)
        self._lock = threading.Lock()
        self.misses: list[dict] = []

    def post(self, url, json=None, **kwargs):  # noqa: A002
        key = request_key(url, json)
        with self._lock:
            queue = self._records.get(key)
            if queue:
                return _Response(queue.pop(0) if len(queue) > 1 else queue[0])
            messages = (json or {}).get("messages") or []
            self.misses.append({"key": key, "model": (json or {}).get("model"), "messages": len(messages),
                                "last_message": str(messages[-1].get("content") if messages else "")[:300]})
        raise requests.ConnectionError(f"replay miss: request {key[:12]} was never recorded")


def _dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _run(questions: Path, out: Path, session) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    model_module._http_session = lambda: session  # every Model and BuildModelClient uses this factory
    return run_questions(Settings.load(), questions, out / "answers.jsonl")


# Steps that depend on wall-clock pacing, not on code behaviour.
TIMING_STEPS = frozenset({"rate_limit_wait", "model_backoff"})


def same(a, b, rel: float = 1e-3) -> bool:
    """Deep equality where floats may differ slightly: local embedding and reranker scores jitter in
    the 6th-8th significant digit between runs on the same machine."""
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= rel * max(abs(float(a)), abs(float(b)), 1e-9)
        except (TypeError, ValueError):
            return False
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], rel) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, rel) for x, y in zip(a, b))
    return a == b


def _tie_order(value):
    """Lists of scored items: entries with equal scores may come back in either order (graph ties)."""
    if isinstance(value, list):
        items = [_tie_order(v) for v in value]
        if items and all(isinstance(v, dict) and isinstance(v.get("score"), (int, float)) for v in items):
            return sorted(items, key=lambda v: (-round(float(v["score"]), 6), json.dumps(v, sort_keys=True)))
        return items
    if isinstance(value, dict):
        return {k: _tie_order(v) for k, v in value.items()}
    return value


def normalized_trace(steps: list[dict]) -> list[dict]:
    return [_tie_order({k: v for k, v in step.items() if k not in VOLATILE_STEP_KEYS and k != "step"})
            for step in steps if step.get("tool") not in TIMING_STEPS]


def compare(a_path: Path, b_path: Path) -> int:
    a = {json.loads(line)["qid"]: json.loads(line) for line in a_path.open(encoding="utf-8") if line.strip()}
    b = {json.loads(line)["qid"]: json.loads(line) for line in b_path.open(encoding="utf-8") if line.strip()}
    differing = 0
    for qid in sorted(set(a) | set(b)):
        if qid not in a or qid not in b:
            print(f"{qid}: present in only one file")
            differing += 1
            continue
        diffs = [field for field in ("status", "answer", "explanation", "citations", "input_tokens", "output_tokens")
                 if a[qid].get(field) != b[qid].get(field)]
        ta, tb = normalized_trace(a[qid]["trace"]), normalized_trace(b[qid]["trace"])
        if not same(ta, tb):
            first = next((i for i, (x, y) in enumerate(zip(ta, tb)) if not same(x, y)), min(len(ta), len(tb)))
            diffs.append(f"trace (first difference at step {first + 1}: "
                         f"{_dumps(ta[first])[:240] if first < len(ta) else '-'} != "
                         f"{_dumps(tb[first])[:240] if first < len(tb) else '-'})")
        if diffs:
            differing += 1
            print(f"{qid}: differs in {', '.join(diffs)}")
    print(f"{len(a)} vs {len(b)} answers; {differing} differ")
    return 1 if differing else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--questions", type=Path, required=True)
    rec.add_argument("--out", type=Path, required=True)
    rep = sub.add_parser("replay")
    rep.add_argument("--questions", type=Path, required=True)
    rep.add_argument("--recording", type=Path, required=True)
    rep.add_argument("--out", type=Path, required=True)
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("a", type=Path)
    cmp_.add_argument("b", type=Path)
    args = parser.parse_args(argv)
    if args.command == "record":
        args.out.mkdir(parents=True, exist_ok=True)
        recording = args.out / "responses.jsonl"
        recording.unlink(missing_ok=True)
        meta = _run(args.questions, args.out, RecordingSession(recording))
        print(f"recorded {sum(1 for _ in recording.open())} responses; state {meta.get('state')}")
        return 0
    if args.command == "replay":
        session = ReplaySession(args.recording / "responses.jsonl")
        try:
            meta = _run(args.questions, args.out, session)
            print(f"replayed; state {meta.get('state')}")
        finally:
            if session.misses:
                (args.out / "misses.json").parent.mkdir(parents=True, exist_ok=True)
                (args.out / "misses.json").write_text(json.dumps(session.misses, indent=1, ensure_ascii=False))
                print(f"{len(session.misses)} replay miss(es); see {args.out / 'misses.json'}")
        return 1 if session.misses else 0
    return compare(args.a, args.b)


if __name__ == "__main__":
    raise SystemExit(main())
