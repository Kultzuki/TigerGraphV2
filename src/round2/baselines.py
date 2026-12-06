"""Single-retrieval, single-LLM-call baselines for comparison with the agentic pipeline.

`rag`: TigerGraph HNSW vector search over passages only. With lex_top_k=0 no lexical seeds are
sent, and with num_iters=0 tg_hipporag_ppr skips the PageRank loop, so each passage's score is its
normalised vector similarity and the ranking is the vector-search order; reranking and the linked
claim/film enrichment are off.
`graphrag`: the full hipporag_search defaults (vector + lexical seeds, Personalized PageRank over the
mention graph, cross-encoder rerank, linked claim ledger and film credits).

Both make one retrieval and one forced function call and write the same answer line as the agent.
"""

import json
from collections import defaultdict
from typing import Any

from .evidence_tools import EvidenceTools
from .model import DecisionError, array, obj, text
from .evidence_refs import EvidenceRegistry, check_item
from .grounding import content_words, split_sentences
from .tool_schemas import format_tool_observation

PIPELINES: dict[str, dict[str, Any]] = {
    "rag": {"limit": 16, "lex_top_k": 0, "num_iters": 0, "rerank": False, "enrich": False},
    "graphrag": {"limit": 8},
}
# Optional named text-only variants for offline/paired benchmarking against the default baselines.
BASELINE_VARIANTS: dict[str, dict[str, Any]] = {
    "rag_hybrid": {"limit": 12, "lex_top_k": 12, "num_iters": 0, "rerank": False, "enrich": False},
}
AGENT_NAMES = {name: f"baseline_{name}" for name in PIPELINES}
PAYLOAD_CHARS = 12_000
ANSWER_MAX_TOKENS = 900
THINKING_HEADROOM = 4000
GRAPH_CONTEXT_KEYS = ("linked_claim_ledger", "linked_claim_events", "linked_film_credits")
DOC_REF_KEYS = ("doc_id", "doc_ids", "source_doc_ids", "supporting_doc_ids")

ANSWER_SCHEMA = obj(
    status=text("answered", "partial", "not_in_corpus"),
    facts=array(obj(statement=text(), citations=array(text()))),
    missing=text(),
)

INSTRUCTIONS = (
    "Use only the supplied passages and graph_context. Return an ordered list of concise atomic "
    "facts, each with just the document IDs that establish its statement. Include each requested "
    "value, unit, subject, and any qualifying source or time. Preserve competing versions as "
    "attributed facts. For an unsupported part name the missing request in missing. "
    "Use answered if complete, partial if only some results are supported, and not_in_corpus "
    "if no requested fact is supported."
)


def _size(data: dict) -> int:
    return len(json.dumps(data, ensure_ascii=False, separators=(",", ":")))


def _claim_key(row):
    return (tuple(sorted(row.get("event_ids") or ())), row.get("topic_key"), row.get("population_scope"))


_DISPOSITION_RANK = {
    "authoritative": 0,
    "provisional": 1,
    "superseded": 2,
    "retracted": 3,
    "unconfirmed": 4,
    "reported_only": 5,
}


def _prioritize_group(group, group_verdicts):
    """Order claims so establishing sources and distinct competing dispositions/values come first."""
    establishing = {doc_id for v in group_verdicts for doc_id in (v.get("supporting_doc_ids") or ())}
    seen_buckets = set()
    ordered = []
    for idx, row in enumerate(group):
        disp = str(row.get("disposition") or "")
        bucket = (disp, str(row.get("value_text") or "").strip().casefold())
        is_est = row.get("doc_id") in establishing
        is_first_bucket = bucket not in seen_buckets
        seen_buckets.add(bucket)
        ordered.append((
            0 if is_est else 1,
            0 if is_first_bucket else 1,
            _DISPOSITION_RANK.get(disp, 9),
            idx,
            row,
        ))
    ordered.sort(key=lambda item: item[:4])
    return [item[4] for item in ordered]


def _graph_context(summary, question, budget):
    """Keep a verdict with the entire competing group (or a conflict-preserving subset when oversized)."""
    context = {}
    ledger = summary.get("linked_claim_ledger") or {}
    groups = defaultdict(list)
    for row in ledger.get("rows", []):
        groups[_claim_key(row)].append(row)
    wanted = set(content_words(question))
    def relevance(pair):
        key, rows = pair
        terms = content_words(" ".join(str(r.get(k, "")) for r in rows
                                       for k in ("topic_key", "population_scope", "value_text", "exact_quote")))
        return -len(wanted.intersection(terms))
    rows, verdicts = [], []
    ledger_summary = ledger.get("summary") or {}
    for key, group in sorted(groups.items(), key=relevance):
        docs = {r["doc_id"] for r in group}
        group_verdicts = [v for v in ledger_summary.get("verdicts", []) if _claim_key(v) == key]
        matches = [v for v in group_verdicts if set(v.get("supporting_doc_ids", [])) <= docs]
        candidate = {"rows": rows + group}
        if verdicts or matches:
            candidate["summary"] = {"verdicts": verdicts + matches}
        if _size({"linked_claim_ledger": candidate}) <= budget:
            context["linked_claim_ledger"] = candidate
            rows.extend(group)
            verdicts.extend(matches)
            continue
        # Oversized group: preserve establishing source(s), distinct competing records, and matching verdict.
        kept = []
        for row in _prioritize_group(group, group_verdicts):
            trial_rows = rows + kept + [row]
            trial_docs = {r["doc_id"] for r in kept + [row]}
            trial_matches = [v for v in group_verdicts if set(v.get("supporting_doc_ids", [])) <= trial_docs]
            trial_candidate = {"rows": trial_rows}
            if verdicts or trial_matches:
                trial_candidate["summary"] = {"verdicts": verdicts + trial_matches}
            if _size({"linked_claim_ledger": trial_candidate}) <= budget:
                kept.append(row)
                context["linked_claim_ledger"] = trial_candidate
        if kept:
            kept_docs = {r["doc_id"] for r in kept}
            kept_matches = [v for v in group_verdicts if set(v.get("supporting_doc_ids", [])) <= kept_docs]
            rows.extend(kept)
            verdicts.extend(kept_matches)
    meta_budget = min(1800, max(0, budget - _size(context)))
    meta_used = 0
    for name, entries in (("linked_events", ledger_summary.get("events")),
                          ("linked_film_credits", summary.get("linked_film_credits")),
                          ("linked_claim_events", summary.get("linked_claim_events"))):
        for entry in entries or ():
            trial = {**context, name: [*context.get(name, ()), entry]}
            delta = _size(trial) - _size(context)
            if _size(trial) <= budget and meta_used + delta <= meta_budget:
                context = trial
                meta_used += delta
    return context


def _dedup_overlapping_passages(rows):
    """Merge or trim overlapping/adjacent passage spans from the same document so repeated
    chunk boundaries and duplicate headers do not consume prompt tokens."""
    by_doc_spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
    out = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("doc_id"), str):
            continue
        doc = row["doc_id"]
        text_val = row.get("text") or ""
        start = row.get("start_offset")
        end = row.get("end_offset")
        if type(start) is int and type(end) is int and end > start:
            # Drop passages completely covered by an already-kept span of the same doc.
            if any(s <= start and end <= e for s, e in by_doc_spans[doc]):
                continue
            # Trim overlapping prefix/suffix against already-kept spans of the same doc.
            adj_start, adj_end = start, end
            for s, e in by_doc_spans[doc]:
                if s <= adj_start < e < adj_end:
                    adj_start = e
                elif adj_start < s < adj_end <= e:
                    adj_end = s
            if adj_end <= adj_start:
                continue
            if adj_start != start or adj_end != end:
                trimmed = text_val[adj_start - start:adj_end - start].strip()
                if not trimmed:
                    continue
                row = {**row, "text": trimmed, "start_offset": adj_start, "end_offset": adj_end}
            by_doc_spans[doc].append((adj_start, adj_end))
        out.append(row)
    return out


def _ranked_rows(rows):
    # Deduplicate overlapping passage spans first, then preserve retrieval order within each
    # round of distinct documents while deduplicating repeated sentences.
    rows = _dedup_overlapping_passages(rows)
    by_doc = defaultdict(list)
    seen = defaultdict(set)
    for row in rows:
        doc = row["doc_id"]
        sentences = []
        for sentence in split_sentences(row.get("text", "")):
            key = " ".join(sentence.casefold().split())
            if key and key not in seen[doc]:
                sentences.append(sentence)
                seen[doc].add(key)
        if sentences:
            by_doc[doc].append((row, sentences))
    return [entry for i in range(max(map(len, by_doc.values()), default=0))
            for group in by_doc.values() if i < len(group) for entry in [group[i]]]


def build_payload(question: str, obs: dict, *, graph_context: bool, cap: int = PAYLOAD_CHARS) -> dict:
    data = {"question": question, "passages": []}
    room = max(0, cap - _size(data) - 20)
    raw_rows = list(obs.get("rows") or ())
    if graph_context:
        # Preserve the full claim ledger up to 60% of payload (metadata separately capped at 1800 chars),
        # while keeping source_record passages intact so details outside short ledger quotes are not lost.
        context_budget = room * 3 // 5
        context = _graph_context(obs.get("summary") or {}, question, context_budget)
        if context:
            data["graph_context"] = context
    rows = _ranked_rows(raw_rows)
    wanted = set(content_words(question))
    for index, (row, sentences) in enumerate(rows):
        passage = {"doc_id": row["doc_id"], "title": row.get("title", ""), "text": ""}
        available = cap - _size({**data, "passages": [*data["passages"], passage]})
        if available < 1:
            continue
        share = max(1, available // (len(rows) - index))
        ranked = sorted(enumerate(sentences), key=lambda pair: -len(wanted.intersection(content_words(pair[1]))))
        chosen = {}
        used = 0
        for pos, sentence in ranked:
            size = len(json.dumps(sentence, ensure_ascii=False)) - 2 + bool(chosen)
            if size + used <= share:
                chosen[pos] = sentence
                used += size
        if not chosen:
            # A long answer-bearing sentence can exceed the per-passage share while still fitting in available room.
            for pos, sentence in ranked:
                size = len(json.dumps(sentence, ensure_ascii=False)) - 2
                if size <= available:
                    chosen[pos] = sentence
                    break
        if not chosen:
            continue
        passage["text"] = " ".join(chosen[i] for i in sorted(chosen))
        if len(chosen) < len(sentences):
            passage["text_truncated"] = True
        if _size({**data, "passages": [*data["passages"], passage]}) <= cap:
            data["passages"].append(passage)
    return data


def _shown_registry(data):
    rows = list(data["passages"])
    context = data.get("graph_context", {})
    ledger = context.get("linked_claim_ledger", {})
    # Links and quote locators refer to other documents. A claim itself belongs to its issuer.
    for row in ledger.get("rows", []):
        rows.append({k: v for k, v in row.items() if k not in ("links", "quote_ref")})
    rows.extend(ledger.get("summary", {}).get("verdicts", []))
    for key in ("linked_events", "linked_film_credits"):
        rows.extend(context.get(key, []))
    registry = EvidenceRegistry()
    obs = {"rows": rows}
    registry.register(registry.assign(obs), obs)
    return registry


class BaselinePipeline:
    """One hipporag_search, one forced `answer` call, citations restricted to what was shown."""

    def __init__(self, conn, trace, model, *, pipeline: str, variant: str | None = None,
                 catalog=None, evidence: EvidenceTools | None = None):
        if pipeline not in PIPELINES:
            raise ValueError(f"Unknown baseline pipeline {pipeline!r}; choose one of {sorted(PIPELINES)}.")
        if variant is not None and variant not in BASELINE_VARIANTS:
            raise ValueError(f"Unknown baseline variant {variant!r}; choose one of {sorted(BASELINE_VARIANTS)}.")
        self.pipeline = pipeline
        self.variant = variant
        self.trace = trace
        self.model = model
        self.catalog = catalog
        self.evidence = evidence if evidence is not None else EvidenceTools(conn, trace)

    def _expand_graph_claims(self, result) -> None:
        """One scoped expansion: bounded claim-ledger when >2 events link, plus the top
        unretrieved establishing event article alongside its linked records."""
        summary = result.summary if isinstance(result.summary, dict) else None
        if not summary:
            return
        max_calls = self.trace.max_graph_calls if self.trace.max_graph_calls is not None else 40
        linked_events = summary.get("linked_claim_events") or ()
        if "linked_claim_ledger" not in summary and len(linked_events) > 2 and self.trace.graph_calls < max_calls - 1:
            doc_rank = {}
            for idx, row in enumerate(result.rows):
                doc_id = row.get("doc_id")
                if isinstance(doc_id, str) and doc_id not in doc_rank:
                    doc_rank[doc_id] = idx
            ranked = sorted(
                linked_events,
                key=lambda ev: (
                    -len(ev.get("source_doc_ids") or ()),
                    min((doc_rank.get(d, len(doc_rank)) for d in (ev.get("source_doc_ids") or ())),
                        default=len(doc_rank)),
                    ev.get("event_id", ""),
                ),
            )[:4]
            event_ids = [ev["event_id"] for ev in ranked if isinstance(ev.get("event_id"), str) and ev["event_id"]]
            if event_ids:
                policy_mode, policy_at = self.evidence.time_policy or ("current", None)
                ledger_res = self.evidence.get_claim_ledger(event_ids=event_ids, mode=policy_mode, at=policy_at)
                summary["linked_claim_ledger"] = {"rows": ledger_res.rows, "summary": ledger_res.summary}

        # Fetch at most 1 unretrieved establishing event article linked to the claim cluster.
        if 1 <= len(linked_events) <= 2 and self.trace.graph_calls < max_calls - 1:
            existing_docs = {r.get("doc_id") for r in result.rows if isinstance(r, dict)}
            target_doc = None
            for ev in linked_events:
                for did in ev.get("doc_ids") or ():
                    if isinstance(did, str) and did and did not in existing_docs:
                        target_doc = did
                        break
                if target_doc:
                    break
            if target_doc:
                try:
                    ev_res = self.evidence.document_passages(target_doc)
                    if ev_res.rows:
                        # Append lead/infobox passages of the establishing event article after retrieved passages
                        # so higher-ranked deciding passages are never crowded out.
                        result.rows = [*result.rows, *ev_res.rows[:2]]
                        with self.trace.stage("graphrag_establishing_article", doc_id=target_doc,
                                              passages=min(2, len(ev_res.rows))):
                            pass
                except Exception:
                    pass

    def answer(self, question: str) -> dict:
        params = BASELINE_VARIANTS[self.variant] if self.variant is not None else PIPELINES[self.pipeline]
        result = self.evidence.hipporag_search(question.strip()[:1024], **params)
        if self.pipeline == "graphrag":
            self._expand_graph_claims(result)
        obs = format_tool_observation("hipporag_search", result)
        obs["rows"] = result.rows  # Pack from original sentences, before tool-chat excerpting.
        data = build_payload(question, obs, graph_context=self.pipeline == "graphrag")

        retrieved = list(dict.fromkeys(row["doc_id"] for row in result.rows))
        registry = _shown_registry(data)

        # Models that always think (Gemini 3.x) count thinking inside max_tokens.
        thinking = getattr(getattr(self.model, "settings", None), "thinking", False)
        reply = self.model.ask("answer", INSTRUCTIONS, data, ANSWER_SCHEMA,
                               max_tokens=ANSWER_MAX_TOKENS + (THINKING_HEADROOM if thinking else 0))
        status = reply["status"]
        statements, citations, dropped = [], [], []
        rejected = 0
        shown_docs = registry.docs()
        for item in reply["facts"]:
            statement = item["statement"].strip()
            proposed = set(item["citations"])
            valid_docs = sorted(proposed & shown_docs)
            if statement and valid_docs:
                statements.append(statement)
                citations.extend(valid_docs)
                dropped.extend(sorted(proposed - shown_docs))
            else:
                rejected += 1
                dropped.extend(sorted(proposed))
        if statements:
            status = "partial" if rejected or reply["missing"].strip() or status != "answered" else "answered"
        elif status != "not_in_corpus" or rejected:
            with self.trace.stage("baseline_validation_error", rejected_facts=rejected):
                pass
            status = "not_in_corpus"
        citations = list(dict.fromkeys(citations))
        answer = " ".join(statements) or "The retrieved evidence does not establish the requested result."
        if status == "partial":
            answer += " Not established: " + (reply["missing"].strip() or "the remaining requested information") + "."
        explanation = ("The cited evidence supports the stated results." if statements else
                       "The passage search exhausted its evidence budget without establishing the requested result.")
        with self.trace.stage("baseline_answer", pipeline=self.pipeline, status=status,
                              retrieved_doc_ids=retrieved, shown_doc_ids=sorted(registry.docs()),
                              passages=len(data["passages"]), graph_context="graph_context" in data,
                              payload_chars=_size(data), citations=citations, rejected_facts=rejected,
                              dropped_citations=list(dict.fromkeys(dropped)), fallback_citations=False):
            pass
        return self.trace.answer(status, answer, explanation, citations)


def baseline_factory(pipeline: str, *, variant: str | None = None):
    """An agent factory for runner.run_questions."""
    if pipeline not in PIPELINES:
        raise ValueError(f"Unknown baseline pipeline {pipeline!r}; choose one of {sorted(PIPELINES)}.")
    if variant is not None and variant not in BASELINE_VARIANTS:
        raise ValueError(f"Unknown baseline variant {variant!r}; choose one of {sorted(BASELINE_VARIANTS)}.")

    def make(conn, trace, model, catalog):
        return BaselinePipeline(conn, trace, model, pipeline=pipeline, variant=variant, catalog=catalog)

    return make
