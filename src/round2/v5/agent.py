"""The v5 plan-expand-compose agent.

Per question:
1. plan     one model call issues every retrieval in parallel (the fast path answers from code when
            one structured call covers every asked result);
2. expand   code reads the full passages of the top excerpted articles (no model call);
3. compose  one composer call writes submit_answer from all observations; code validates every item
            (a second call fixes a rejection, validated as final so its supported items stand);
4. refine   only if an asked result is still unestablished: up to ROUND2_FOLLOWUP_ROUNDS compact
            retrieval rounds, each followed by a composition. The best validated composition (most
            established asked items) is kept; an abstention first gets a corpus-wide search in code.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from ..composer import (
    MIN_CALLS_TO_COMPOSE,
    absence_check,
    better_submission,
    compose,
    declared_asks,
    established_count,
)
from ..evidence_refs import apply_policy
from ..executor import canonicalize_with_catalog, resolve_claim_event_from_scope
from ..ledger import EvidenceLedger, _dumps
from ..projection import batch_projection
from ..model import DecisionError
from ..react_agent import ReActAgent
from ..tool_schemas import TIGERGRAPH_TOOL_NAMES, TIGERGRAPH_TOOLS, TIME_POLICY_TOOL
from .drafts import DraftBook
from ..validator import validate_submission
from .expand import expand, expansion_digest
from .followup import FOLLOWUP_ROUNDS, compact_messages, established_items, followup_note, has_new_evidence
from .prompts import FOLLOWUP_PROMPT_NOTE, PLANNER_PROMPT

AGENT_NAME = "v5_plan_expand_compose"
POLICY_TOOL = TIME_POLICY_TOOL["function"]["name"]

# The planner retrieves; the composer submits.
RETRIEVAL_TOOLS = [*TIGERGRAPH_TOOLS, TIME_POLICY_TOOL]


def compact_retrieval_tools(tools: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Compact typed planner tool schema: strips verbose parameter prose while preserving
    exact tool names, parameter types, enums, required keys, and additionalProperties=False."""
    compact: list[dict[str, Any]] = []
    for tool in (RETRIEVAL_TOOLS if tools is None else tools):
        t = copy.deepcopy(tool)
        fn = t.get("function") or {}
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        for pname, pspec in props.items():
            if isinstance(pspec, dict) and "description" in pspec and pname != "outputs":
                # Keep outputs descriptions (critical for mode/view pairing); drop other long redundant prose.
                if len(pspec["description"]) > 45:
                    pspec.pop("description", None)
        compact.append(t)
    return compact


COMPACT_RETRIEVAL_TOOLS = compact_retrieval_tools()
# Plan attempts when a planner turn calls no usable tool.
PLAN_ATTEMPTS = 2
# ReAct turns of the last-resort fallback (the last one forces submit_answer).
REACT_FALLBACK_TURNS = 3


_SCOPE_ARG_KEYS = (
    "year", "years", "year_from", "year_to", "season", "sport", "discipline",
    "gender", "event_format", "event_name", "series_id", "event_id",
    "person_name", "person_id", "holder_name", "holder_id", "office", "title", "doc_id", "color", "noc",
)
_OUTPUT_SHAPES = {
    "series": "trend",
    "maximum": "comparison",
    "minimum": "comparison",
    "film_ratio_max": "comparison",
    "list": "list",
    "winners": "list",
    "medallists": "list",
    "repeat_winners": "list",
    "athlete_counts": "list",
    "athlete_career": "list",
    "holders": "list",
    "predecessors": "list",
    "successors": "list",
    "film_filter": "list",
    "nations": "list",
    "competitors": "scalar",
    "count": "scalar",
    "service_duration": "scalar",
}


_OUTPUT_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "athlete_career": ("year", "event", "medal"),
    "repeat_winners": ("athlete", "event", "years"),
    "athlete_counts": ("athlete", "count"),
    "series": ("year", "value"),
    "ranking": ("rank", "items"),
}


def _infer_slot_shape(tool_name: str, args: dict[str, Any], output_name: str | None) -> str:
    if output_name and output_name in _OUTPUT_SHAPES:
        return _OUTPUT_SHAPES[output_name]
    mode = str(args.get("mode") or "")
    if mode == "trend":
        return "trend"
    if mode == "extrema":
        return "comparison"
    if mode in {"list", "results"} or tool_name in {"athlete_results", "films"}:
        return "list"
    if tool_name in {"get_claim_ledger", "hipporag_search"}:
        return "verdict"
    return "scalar"


def extract_plan_slots(calls: list[Any]) -> list[dict[str, Any]]:
    """Extract typed requested-result (and context/locator) slot specs from a retrieval turn's tool calls."""
    parsed: list[tuple[Any, dict[str, Any]]] = []
    for tc in calls:
        try:
            args = json.loads(tc.arguments_raw) if tc.arguments_raw.strip() else {}
        except json.JSONDecodeError:
            args = {}
        if isinstance(args, dict):
            parsed.append((tc, args))
    # If another call already declares requested asks, a read_event_evidence locator call is supporting context.
    other_has_asks = any(
        bool(args.get("asks"))
        for tc, args in parsed
        if not (tc.name == "olympic_events" and args.get("read_event_evidence"))
    )
    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tc, args in parsed:
        raw_asks = args.get("asks")
        if isinstance(raw_asks, str):
            raw_asks = [raw_asks]
        outputs = args.get("outputs") if isinstance(args.get("outputs"), list) else []
        scope = {k: args[k] for k in _SCOPE_ARG_KEYS if args.get(k) not in (None, "", [])}
        # If the planner omitted `asks` on a structured call with typed `outputs` (e.g. repeat_winners
        # or athlete_career), synthesize a slot from the output name so required_fields still apply.
        if not isinstance(raw_asks, list) or not raw_asks:
            if outputs:
                raw_asks = [str(o).replace("_", " ") for o in outputs if isinstance(o, str) and o.strip()]
            else:
                continue
        role = "context" if (tc.name == "olympic_events" and args.get("read_event_evidence") and other_has_asks) else "requested"
        for idx, item in enumerate(raw_asks):
            out_name = outputs[idx] if idx < len(outputs) else (outputs[0] if len(outputs) == 1 else None)
            inferred_fields = _OUTPUT_REQUIRED_FIELDS.get(out_name or "", ())
            if isinstance(item, dict):
                label = str(item.get("label") or item.get("item") or "").strip()
                shape = str(item.get("shape") or "") or _infer_slot_shape(tc.name, args, out_name)
                item_scope = {**scope, **(item.get("scope") if isinstance(item.get("scope"), dict) else {})}
                item_role = str(item.get("role") or role)
                req_fields = tuple(item.get("required_fields") or inferred_fields)
            elif isinstance(item, str):
                label = item.strip()
                shape = _infer_slot_shape(tc.name, args, out_name)
                item_scope = scope
                item_role = role
                req_fields = inferred_fields
            else:
                continue
            if not label or label.casefold() in seen:
                continue
            seen.add(label.casefold())
            specs.append({
                "label": label, "shape": shape, "scope": item_scope,
                "role": item_role, "required_fields": req_fields,
            })
    return specs


# Deterministic execution priority for independent retrievals in a single turn:
# structured graph lookups first, then claim ledger, then prose/table reads.
_TOOL_EXEC_PRIORITY = {
    "olympic_events": 0,
    "olympic_medals": 1,
    "athlete_results": 2,
    "films": 3,
    "office_succession": 4,
    "get_claim_ledger": 5,
    "hipporag_search": 6,
    "document_passages": 7,
    "inspect_tables": 8,
}


def _canonical_args(raw: str) -> str:
    try:
        return json.dumps(json.loads(raw) if raw.strip() else {}, sort_keys=True, ensure_ascii=False)
    except json.JSONDecodeError:
        return raw


def _combine_asks(items: list[dict[str, Any]]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for args in items:
        raw_asks = args.get("asks")
        if isinstance(raw_asks, str):
            raw_asks = [raw_asks]
        if not isinstance(raw_asks, list):
            continue
        for ask in raw_asks:
            if isinstance(ask, str) and ask.strip() and ask.strip().casefold() not in seen:
                seen.add(ask.strip().casefold())
                merged.append(ask.strip())
    return merged


def _clean_key_dict(args: dict[str, Any], *, drop: frozenset[str] = frozenset()) -> str:
    cleaned = {
        k: v for k, v in args.items()
        if k not in drop and v not in (None, "", [], {})
    }
    return json.dumps(cleaned, sort_keys=True, ensure_ascii=False)


def _outputs_compatible(args: dict[str, Any]) -> bool:
    outputs = args.get("outputs")
    if outputs in (None, []):
        return True
    return isinstance(outputs, list) and len(set(o for o in outputs if isinstance(o, str))) <= 1


def coalesce_turn_calls(
    calls: list[Any],
    catalog: Any = None,
) -> tuple[list[tuple[Any, str, str]], dict[str, dict[str, Any]]]:
    """Canonicalize, deduplicate, and merge equivalent sibling structured calls in a single turn.

    When a typed olympic_events read_event_evidence call resolves via typed (year, series_id)
    to a unique claim-bearing Event in the graph catalog, route it to get_claim_ledger(event_ids=[ev])
    (and expand reads the establishing event article). Free-text hipporag_search queries are never
    regex-matched or rewritten.

    Returns (effective_calls, absorbed_outputs) where effective_calls is a list of
    (ToolCall, effective_tool_name, effective_arguments_raw) and absorbed_outputs maps each
    duplicate/merged ToolCall.id to its pointer tool-output dict.
    """
    absorbed: dict[str, dict[str, Any]] = {}
    # Step 1: parse + catalog-canonicalize non-policy calls; collapse post-canonicalization duplicates.
    entries: list[dict[str, Any]] = []
    seen_exact: dict[tuple[str, str], dict[str, Any]] = {}
    resolved_claim_keys: dict[tuple[int, str], dict[str, Any]] = {}
    for tc in calls:
        if tc.name == POLICY_TOOL:
            entries.append({"tc": tc, "name": tc.name, "raw": tc.arguments_raw, "args": None})
            continue
        try:
            parsed = json.loads(tc.arguments_raw) if tc.arguments_raw.strip() else {}
        except json.JSONDecodeError:
            entries.append({"tc": tc, "name": tc.name, "raw": tc.arguments_raw, "args": None})
            continue
        if not isinstance(parsed, dict):
            entries.append({"tc": tc, "name": tc.name, "raw": tc.arguments_raw, "args": None})
            continue
        eff_name = tc.name
        canon = canonicalize_with_catalog(eff_name, parsed, catalog)
        resolved_ev = None
        if (
            eff_name == "olympic_events"
            and canon.get("read_event_evidence") is True
            and (canon.get("mode") or "list") == "list"
            and not canon.get("outputs")
        ):
            resolved_ev = resolve_claim_event_from_scope(canon, catalog)
            if resolved_ev is not None:
                eff_name = "get_claim_ledger"
                routed: dict[str, Any] = {"event_ids": [resolved_ev[0]]}
                if canon.get("asks"):
                    routed["asks"] = canon["asks"]
                canon = canonicalize_with_catalog(eff_name, routed, catalog)
        exact_key = (eff_name, _clean_key_dict(canon, drop=frozenset({"asks"}) if _outputs_compatible(canon) else frozenset()))
        if exact_key in seen_exact:
            orig = seen_exact[exact_key]
            if _outputs_compatible(orig["args"]) and _outputs_compatible(canon):
                combined = _combine_asks([orig["args"], canon])
                if combined:
                    orig["args"]["asks"] = combined
            absorbed[tc.id] = {
                "duplicate_of_call": orig["tc"].id,
                "note": "equivalent to an earlier call in this turn",
            }
            continue
        entry = {"tc": tc, "name": eff_name, "raw": tc.arguments_raw, "args": canon}
        seen_exact[exact_key] = entry
        entries.append(entry)
        if resolved_ev is not None:
            resolved_claim_keys[(resolved_ev[2], resolved_ev[1])] = entry
        elif eff_name == "get_claim_ledger" and catalog is not None and catalog.claim_events:
            eids = canon.get("event_ids") or ()
            if len(eids) == 1:
                for ce in catalog.claim_events:
                    if ce[0] == eids[0]:
                        resolved_claim_keys[(ce[2], ce[1])] = entry
                        break

    # Step 1b: if a turn resolved a dispute search to get_claim_ledger(event_ids=[ev]), absorb any
    # redundant olympic_events list lookup for the exact same (year, series_id) into that ledger call.
    if resolved_claim_keys:
        dropped_ids: set[str] = set()
        for entry in entries:
            if entry["name"] != "olympic_events" or entry["args"] is None:
                continue
            args = entry["args"]
            mode = args.get("mode") or "list"
            if mode != "list":
                continue
            yr = args.get("year")
            sid = args.get("series_id")
            if type(yr) is int and isinstance(sid, str) and (yr, sid) in resolved_claim_keys:
                target = resolved_claim_keys[(yr, sid)]
                combined = _combine_asks([target["args"], args])
                if combined:
                    target["args"]["asks"] = combined
                dropped_ids.add(entry["tc"].id)
                absorbed[entry["tc"].id] = {
                    "merged_into_call": target["tc"].id,
                    "note": "covered by resolved event claim ledger and establishing article read",
                }
        entries = [e for e in entries if e["tc"].id not in dropped_ids]

    # Step 2: merge sibling single-year olympic_events / olympic_medals calls into one years=[...] call.
    year_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in entries:
        eff_name, args = entry["name"], entry["args"]
        if (
            args is None
            or eff_name not in {"olympic_events", "olympic_medals"}
            or type(args.get("year")) is not int
            or any(args.get(k) not in (None, "", [], False) for k in ("years", "year_from", "year_to", "relative_edition", "read_event_evidence"))
            or not _outputs_compatible(args)
        ):
            continue
        gkey = (eff_name, _clean_key_dict(args, drop=frozenset({"year", "asks"})))
        year_groups.setdefault(gkey, []).append(entry)

    dropped_ids = set()
    for group in year_groups.values():
        if len(group) < 2:
            continue
        years = sorted({e["args"]["year"] for e in group})
        if len(years) < 2:
            continue
        group.sort(key=lambda e: (e["args"]["year"], e["tc"].id))
        primary = group[0]
        merged_args = {k: v for k, v in primary["args"].items() if k != "year"}
        merged_args["years"] = years
        combined = _combine_asks([e["args"] for e in group])
        if combined:
            merged_args["asks"] = combined
        if isinstance(merged_args.get("outputs"), list) and merged_args["outputs"]:
            merged_args["outputs"] = [merged_args["outputs"][0]]
        primary["args"] = merged_args
        for other in group[1:]:
            dropped_ids.add(other["tc"].id)
            absorbed[other["tc"].id] = {
                "merged_into_call": primary["tc"].id,
                "note": "merged sibling edition calls into a single multi-year query",
            }
    entries = [e for e in entries if e["tc"].id not in dropped_ids]

    # Step 3: merge complementary binary event_format ('individual' + 'team') sibling calls.
    fmt_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in entries:
        eff_name, args = entry["name"], entry["args"]
        if (
            args is None
            or eff_name not in {"olympic_events", "olympic_medals", "athlete_results"}
            or args.get("read_event_evidence")
            or not _outputs_compatible(args)
        ):
            continue
        fmt = args.get("event_format")
        if eff_name == "athlete_results":
            eff_fmt = fmt if fmt in ("individual", "team") else ("individual" if not fmt and not args.get("event_name") else "")
        else:
            eff_fmt = fmt if fmt in ("individual", "team") else ""
        if eff_fmt not in ("individual", "team"):
            continue
        gkey = (eff_name, _clean_key_dict(args, drop=frozenset({"event_format", "asks"})))
        fmt_groups.setdefault(gkey, []).append((eff_fmt, entry))

    dropped_ids = set()
    for (tool_name, _), pairs in fmt_groups.items():
        by_fmt = {eff: e for eff, e in pairs}
        if len(pairs) != 2 or set(by_fmt) != {"individual", "team"}:
            continue
        primary = by_fmt["individual"]
        secondary = by_fmt["team"]
        merged_args = {k: v for k, v in primary["args"].items() if k != "event_format"}
        if tool_name == "athlete_results":
            merged_args["event_format"] = "individual_and_team"
        combined = _combine_asks([primary["args"], secondary["args"]])
        if combined:
            merged_args["asks"] = combined
        if isinstance(merged_args.get("outputs"), list) and merged_args["outputs"]:
            merged_args["outputs"] = [merged_args["outputs"][0]]
        primary["args"] = merged_args
        dropped_ids.add(secondary["tc"].id)
        absorbed[secondary["tc"].id] = {
            "merged_into_call": primary["tc"].id,
            "note": "merged complementary individual and team calls into a single query",
        }
    entries = [e for e in entries if e["tc"].id not in dropped_ids]

    effective: list[tuple[Any, str, str]] = []
    for entry in entries:
        raw = json.dumps(entry["args"], sort_keys=True, ensure_ascii=False) if entry["args"] is not None else entry["raw"]
        effective.append((entry["tc"], entry["name"], raw))
    return effective, absorbed


class PlanComposeAgent(ReActAgent):
    """v5 agent; reuses the v4 executor, tools, composer, validator and finalize (not its ReAct loop)."""

    def __init__(self, conn, trace, model, **kwargs) -> None:
        super().__init__(conn, trace, model, **kwargs)
        catalog = kwargs.get("catalog")
        self.react_prompt = self.system_prompt  # v4's prompt, for the last-resort ReAct fallback
        self.system_prompt = PLANNER_PROMPT + (catalog.prompt_block() if catalog is not None else "")
        # v5 answers complete single-tool structured projections in 1 LLM call (no extra review call).
        self.executor.skip_direct_review = True

    def answer(self, question: str) -> dict[str, Any]:
        ledger = self._new_ledger(question)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question},
        ]
        asks: list[str] = []
        slot_specs: list[dict[str, Any]] = []
        # 1. plan; a plan whose calls were rejected (bad arguments) gets one fix turn that sees the errors
        turns = 0
        for attempt in range(PLAN_ATTEMPTS):
            turns += 1
            errors_before = self._tool_errors()
            calls, direct = self._retrieval_turn("plan" if attempt == 0 else f"plan_fix_{attempt}",
                                                 messages, messages, ledger,
                                                 allow_direct=ledger.tool_calls_succeeded == 0)
            if direct is not None:
                return self._finalize(question, direct, ledger, turns=turns)
            new_specs = extract_plan_slots(calls)
            seen_labels = {s["label"].casefold() for s in slot_specs}
            for spec in new_specs:
                if spec["label"].casefold() not in seen_labels:
                    slot_specs.append(spec)
                    seen_labels.add(spec["label"].casefold())
            asks = [s["label"] for s in slot_specs if s.get("role") != "context"] or list(dict.fromkeys([*asks, *declared_asks(calls)]))
            failed = self._tool_errors() - errors_before
            if calls and not failed:
                break
            messages.append({"role": "user", "content": (
                "Some calls above returned an error. Call them again with corrected arguments (only those)."
                if calls else "Call the retrieval tools that can answer the question.")})
        extra = []
        if ledger.tool_calls_succeeded == 0:
            # No usable retrieval: one corpus-wide search in code gives the composer something to read.
            checked = absence_check(question, ledger, self.executor, trace=self.trace)
            if checked:
                extra.append(checked)
        book = DraftBook()
        for spec in slot_specs:
            book.identify(spec["label"], scope=spec.get("scope"), shape=spec.get("shape", "scalar"),
                          role=spec.get("role", "requested"), required_fields=spec.get("required_fields", ()))
        for label in asks:
            book.identify(label)
        with self.trace.stage("requested_facts", requests=dict(book.labels), slots=book.slot_summary()):
            pass
        # 2. expand
        extra.extend(expand(ledger, self.executor, self.trace))
        # 3. compose
        composed = compose(question, messages, ledger, asks, model=self.model, trace=self.trace,
                           executor=self.executor, extra=extra, book=book)
        if composed.accepted is not None:
            return self._finalize(question, composed.accepted, ledger, turns=turns)
        # 4. refine
        return self._refine(question, messages, ledger, composed, asks, extra, book, turns)

    # ---------------------------------------------------------------- steps

    def _tool_errors(self) -> int:
        """Retrieval calls rejected so far (bad arguments, unknown tool), from the trace."""
        return sum(1 for s in self.trace.steps if s.get("tool") == "tool_error")

    def _retrieval_turn(self, step: str, request: list[dict[str, Any]], messages: list[dict[str, Any]],
                        ledger: EvidenceLedger, *, allow_direct: bool = False):
        """One retrieval model call over `request`; runs its tool calls (time policy first) and appends
        the assistant message and tool results to `messages`. Returns (calls run, direct answer)."""
        try:
            result = self.model.chat_turn(step, request, COMPACT_RETRIEVAL_TOOLS, tool_choice="required")
        except DecisionError:
            return [], None
        calls = [tc for tc in result.tool_calls if tc.name in TIGERGRAPH_TOOL_NAMES or tc.name == POLICY_TOOL]
        if not calls:
            return [], None
        keep = {tc.id for tc in calls}
        messages.append({**result.raw_message,
                         "tool_calls": [c for c in result.raw_message.get("tool_calls") or () if c["id"] in keep]})
        # Canonicalize, deduplicate, and merge equivalent sibling structured calls before executing.
        effective_calls, absorbed = coalesce_turn_calls(calls, self.executor.catalog)
        outputs: dict[str, tuple[dict[str, Any], Any]] = {
            cid: (note, None) for cid, note in absorbed.items()
        }
        retrievals = sorted(
            ((tc, eff_name, raw) for tc, eff_name, raw in effective_calls if eff_name != POLICY_TOOL),
            key=lambda item: (_TOOL_EXEC_PRIORITY.get(item[1], 99), item[1], _canonical_args(item[2])),
        )
        for tc, eff_name, raw in effective_calls:
            if eff_name == POLICY_TOOL:
                outputs[tc.id] = (self._set_policy(raw, ledger, messages), None)
        # The fast path: the plan's only retrieval, before any result has returned.
        direct_ok = allow_direct and len(retrievals) == 1 and ledger.tool_calls_succeeded == 0
        turn_policy = ledger.policy
        # On the initial plan turn, allow lexical-first passage retrieval when scope is clear;
        # follow-up rounds always escalate to full hybrid embeddings + PPR + reranking.
        self.executor.lexical_first = (step == "plan")
        try:
            for tc, eff_name, raw in retrievals:
                obs, direct, record = self._execute_tool_call(eff_name, raw, ledger,
                                                              allow_direct=direct_ok, messages=messages)
                if direct is not None:
                    return calls, direct
                outputs[tc.id] = (obs, record)
        finally:
            self.executor.lexical_first = False
        ordered_output_calls = [
            *(tc for tc, eff_name, _ in effective_calls if eff_name == POLICY_TOOL),
            *(tc for tc, _, _ in retrievals),
            *(tc for tc in calls if tc.id in absorbed),
        ]
        for tc in ordered_output_calls:
            obs, record = outputs[tc.id]
            if record is not None and ledger.policy != turn_policy:
                # A later call in this turn set the time policy implicitly; filter this one too.
                obs, _ = apply_policy(record.raw, ledger.clock, ledger.policy, resolved_under=record.resolved_under)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": _dumps(obs)})
            if record is not None:
                record.message_index = len(messages) - 1
        if allow_direct and len(retrievals) > 1:
            batch = batch_projection(
                [outputs[tc.id][1] for tc, _, _ in retrievals], ledger, self.trace, self.model,
                skip_review=getattr(self.executor, "skip_direct_review", False),
            )
            if batch is not None:
                return calls, batch
        return calls, None

    def _refine(self, question: str, messages: list[dict[str, Any]], ledger: EvidenceLedger, composed: Any,
                asks: list[str], extra: list[tuple[str, Any]], book: DraftBook, turns: int = 1) -> dict[str, Any]:
        cfg = self.model.settings
        rounds = getattr(cfg, "followup_rounds", FOLLOWUP_ROUNDS)
        best = composed.candidate
        missing = list(composed.missing) or [f"{n.get('what')} ({n.get('why')})" for n in composed.needs
                                             if isinstance(n, dict)]
        for round_no in range(1, rounds + 1):
            if (cfg.max_model_calls - self.model.calls < MIN_CALLS_TO_COMPOSE
                    or ledger.graph_budget_exhausted or self.trace.graph_calls >= cfg.max_graph_calls
                    or ledger.tool_calls_executed >= cfg.max_tool_calls):
                break
            turns += 1
            note = followup_note(missing, established_items(best), round_no, rounds, expansion_digest(extra),
                                 unresolved_slots=book.unresolved_slots())
            request = [*compact_messages(messages), {"role": "user", "content": FOLLOWUP_PROMPT_NOTE + "\n" + note}]
            before = len(ledger.observations)
            policy_before = ledger.policy
            calls, _ = self._retrieval_turn(f"followup_{round_no}", request, messages, ledger)
            if ledger.policy != policy_before:
                # A changed time policy can hide sources that the earlier draft cited.
                best = None
            extra = [*extra, *expand(ledger, self.executor, self.trace)] if calls else extra
            last = round_no == rounds
            if not calls or (not has_new_evidence(ledger, before) and ledger.policy == policy_before and not last):
                missing = ["the last round retrieved nothing new; use a different tool or phrasing", *missing]
                continue
            composed = compose(question, messages, ledger, asks, model=self.model, trace=self.trace,
                               executor=self.executor, settle_any=last, extra=extra, book=book)
            best = better_submission(best, composed.accepted or composed.candidate)
            if composed.accepted is not None and composed.accepted.get("status") == "answered":
                break
            missing = list(composed.missing) or missing
        if (best is None or best.get("status") == "not_in_corpus") and not ledger.broad_search_done \
                and cfg.max_model_calls - self.model.calls >= 2:
            # An abstention needs a corpus-wide search first; code runs it and composes once more.
            checked = absence_check(question, ledger, self.executor, trace=self.trace)
            if checked is not None:
                composed = compose(question, messages, ledger, asks, model=self.model, trace=self.trace,
                                   executor=self.executor, settle_any=True, extra=[*extra, checked], book=book)
                best = better_submission(best, composed.accepted or composed.candidate)
        if best is None:
            # Nothing validated: one forced composition that settles whatever the evidence supports.
            composed = compose(question, messages, ledger, asks, model=self.model, trace=self.trace,
                               executor=self.executor, settle_any=True, extra=extra, book=book)
            best = composed.accepted or composed.candidate
        if best is None:
            # Last resort: the v4 ReAct loop over the same evidence, which ends in a forced submission.
            with self.trace.stage("react_fallback", reason="; ".join(missing)[:300]):
                pass
            messages[0] = {"role": "system", "content": self.react_prompt}
            return self._run_loop(messages, ledger, first_turn=turns + 1, max_turns=turns + REACT_FALLBACK_TURNS)
        # A policy change or a new claim dossier can invalidate an earlier candidate even
        # when the follow-up failed to submit. Rebuild from currently visible support.
        if book.labels:
            items = book.assemble([], ledger)
            asked_items = [i for i in items if i.get("kind") != "context"]
            established_n = sum(1 for i in asked_items if i.get("established"))
            if established_n == 0:
                status = "not_in_corpus"
            elif established_n < len(asked_items):
                status = "partial"
            else:
                status = "partial" if best.get("status") == "partial" else "answered"
            raw = _dumps({"status": status, "explanation": best.get("explanation", ""), "requested_items": items})
            refreshed, _ = validate_submission(question, raw, ledger, final_chance=True, trace=self.trace)
            if refreshed:
                best = refreshed
        with self.trace.stage("settle", status=best.get("status"), established=established_count(best)):
            pass
        return self._finalize(question, best, ledger, turns=turns)
