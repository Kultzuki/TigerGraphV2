"""Tool execution shared by the agents: dispatch, caching, budgets, the time policy and observations."""

from __future__ import annotations

import json
from typing import Any

from .evidence_refs import TimePolicy, apply_policy
from .evidence_tools import EvidenceTools
from .graph import GraphError
from .ledger import (
    EvidenceLedger,
    ShownObservation,
    _dumps,
    _inject_row_docs,
    _json_safe,
    _logged_args,
    _ungrounded_year,
)
from .model import Model
from .projection import direct_answer
from .tool_results import ToolResult
from .tool_schemas import (
    TIME_POLICY_TOOL,
    canonical_tool_call,
    dispatch_tool,
    extract_doc_ids,
    format_tool_observation,
)
from .tools import CorpusCatalog, StructuredTools
from .trace import GraphCallLimit, TraceRecorder

POLICY_TOOL = TIME_POLICY_TOOL["function"]["name"]
# Per-call modes that name an instant; the first one sets the question's time policy.
DATED_MODES = frozenset({"known_by", "valid_at"})


class ToolExecutor:
    """Runs one agent's tool calls against TigerGraph and records what each observation shows."""

    def __init__(
        self,
        trace: TraceRecorder,
        model: Model,
        *,
        structured: StructuredTools,
        evidence: EvidenceTools,
        catalog: CorpusCatalog | None = None,
    ) -> None:
        self.trace = trace
        self.model = model  # read for its settings (budgets); the fast path's review also calls it
        self.structured = structured
        self.evidence = evidence
        self.catalog = catalog

    def new_ledger(self, question: str = "") -> EvidenceLedger:
        ledger = EvidenceLedger(question=question)
        for doc, published, valid_from, valid_until in getattr(self.catalog, "claim_times", ()) or ():
            ledger.clock.learn(doc, published, valid_from, valid_until)
        if hasattr(self.evidence, "time_policy"):
            self.evidence.time_policy = None
        return ledger

    def _maybe_add_catalog_note(
        self,
        tc_name: str,
        raw_args: dict[str, Any],
        result: ToolResult,
        obs: dict[str, Any],
    ) -> None:
        if self.catalog is None or tc_name not in {"olympic_events", "olympic_medals"} or result.rows:
            return
        req_years: list[int] = []
        if type(raw_args.get("year")) is int:
            req_years.append(raw_args["year"])
        if isinstance(raw_args.get("years"), list):
            req_years.extend(y for y in raw_args["years"] if type(y) is int)
        if not req_years:
            return
        season = str(raw_args.get("season") or "").strip().title()
        if season == "Summer":
            known = set(self.catalog.summer_years)
        elif season == "Winter":
            known = set(self.catalog.winter_years)
        else:
            known = set(self.catalog.summer_years) | set(self.catalog.winter_years)
        absent = sorted({y for y in req_years if y not in known})
        if absent:
            obs["catalog_note"] = (
                f"Edition(s) {absent} are not in the loaded Olympic corpus. "
                "Do not retry structured Olympic queries for them; run at most one broad hipporag_search if needed, then submit."
            )

    # ---------------------------------------------------------------- observations

    def show(self, tc_name: str, obs: dict[str, Any], ledger: EvidenceLedger, *, ledger_bound: bool) -> tuple[dict[str, Any], ShownObservation]:
        """Number an observation's rows, apply the time policy, and register what is shown."""
        _inject_row_docs(obs)
        n = ledger.registry.assign(obs)
        resolved_under = ledger.policy if ledger_bound else None
        shown, withheld = apply_policy(obs, ledger.clock, ledger.policy, resolved_under=resolved_under)
        ledger.registry.register(n, shown)
        record = ShownObservation(n, tc_name, obs, resolved_under)
        ledger.observations.append(record)
        ledger.withheld.update(withheld)
        if withheld:
            with self.trace.stage("apply_time_policy", tool_name=tc_name, policy=ledger.policy.describe(),
                                  withheld_docs=withheld):
                pass
        return shown, record

    def set_policy(self, raw: str, ledger: EvidenceLedger, messages: list[dict[str, Any]]) -> dict[str, Any]:
        try:
            args = json.loads(raw) if raw.strip() else {}
            policy = TimePolicy.parse(args.get("mode"), args.get("at"))
        except (json.JSONDecodeError, ValueError, AttributeError) as exc:
            with self.trace.stage("tool_error", tool_name=POLICY_TOOL, error="ValueError", message=str(exc)[:200]):
                pass
            return {"error": str(exc)}
        year = _ungrounded_year(policy, args.get("at"), ledger)
        if year:
            with self.trace.stage("tool_error", tool_name=POLICY_TOOL, error="UngroundedInstant",
                                  mode=policy.mode, at=policy.at):
                pass
            return {"error": f"the question names no instant in {year}; set a time policy only for a date the "
                             "question or the evidence gives."}
        return self.install_policy(policy, ledger, messages)

    def _implicit_policy(self, tc_name: str, raw_args: dict[str, Any], ledger: EvidenceLedger,
                         messages: list[dict[str, Any]] | None) -> tuple[TimePolicy | None, str]:
        """A dated per-call mode (known_by/valid_at + at) with no policy yet sets it, as set_time_policy does,
        when the question or the evidence names its year. Returns (policy set, ungrounded year)."""
        if tc_name != "get_claim_ledger" or ledger.policy is not None or raw_args.get("mode") not in DATED_MODES:
            return None, ""
        try:
            policy = TimePolicy.parse(raw_args.get("mode"), raw_args.get("at"))
        except (ValueError, TypeError):
            return None, ""  # The tool call itself reports the malformed instant.
        year = _ungrounded_year(policy, raw_args.get("at"), ledger)
        if year:
            with self.trace.stage("tool_error", tool_name=POLICY_TOOL, error="UngroundedInstant", implicit=True,
                                  implicit_from=tc_name, mode=policy.mode, at=policy.at):
                pass
            return None, year
        self.install_policy(policy, ledger, messages, implicit_from=tc_name)
        return policy, ""

    def install_policy(self, policy: TimePolicy, ledger: EvidenceLedger, messages: list[dict[str, Any]] | None,
                        *, implicit_from: str = "") -> dict[str, Any]:
        """Make `policy` the question's time policy and re-filter everything shown so far."""
        ledger.policy = policy
        if hasattr(self.evidence, "time_policy"):
            self.evidence.time_policy = (policy.mode, policy.at)
        withheld: set[str] = set()
        rerendered = 0
        for record in ledger.observations:
            shown, hidden = apply_policy(record.raw, ledger.clock, policy, resolved_under=record.resolved_under)
            ledger.registry.register(record.n, shown)
            withheld.update(hidden)
            ledger.withheld.update(hidden)
            if record.message_index is not None and messages is not None:
                messages[record.message_index]["content"] = _dumps(shown)
                rerendered += 1
        implicit = {"implicit": True, "tool_name": implicit_from} if implicit_from else {}
        with self.trace.stage("set_time_policy", mode=policy.mode, at=policy.at, earlier_observations=rerendered,
                              withheld_docs=sorted(withheld), **implicit):
            pass
        return {
            "time_policy": {"mode": policy.mode, "at": policy.at},
            "earlier_observations_filtered": rerendered,
            "withheld_docs": sorted(withheld),
            "note": "Sources published after this instant are hidden in every observation (earlier ones included) "
                    "and cannot support the answer; claim ledgers resolve under this policy.",
        }

    def execute(
        self,
        tc_name: str,
        tc_args_raw: str,
        ledger: EvidenceLedger,
        *,
        allow_direct: bool = False,
        messages: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None, ShownObservation | None]:
        cfg = self.model.settings
        try:
            raw_args = json.loads(tc_args_raw) if tc_args_raw.strip() else {}
        except json.JSONDecodeError as exc:
            with self.trace.stage("tool_error", tool_name=tc_name, error="JSONDecodeError"):
                pass
            return {"error": f"Invalid JSON arguments for {tc_name}: {exc}"}, None, None

        if not isinstance(raw_args, dict):
            with self.trace.stage("tool_error", tool_name=tc_name, error="TypeError"):
                pass
            return {"error": f"Arguments for {tc_name} must be a JSON object."}, None, None

        policy_note = ""
        # A dated mode with no policy yet becomes the question's policy; an existing policy always wins.
        implicit, ungrounded = self._implicit_policy(tc_name, raw_args, ledger, messages)
        if tc_name == "get_claim_ledger" and ledger.policy is not None:
            if raw_args.get("mode") != ledger.policy.mode or raw_args.get("at") != ledger.policy.at:
                policy_note = f"mode/at set by the question's time policy ({ledger.policy.describe()})."
            raw_args = {**raw_args, "mode": ledger.policy.mode, "at": ledger.policy.at}
        if implicit is not None:
            policy_note = (f"This call's mode/at set the question's time policy ({implicit.describe()}), as "
                           "set_time_policy does: sources not available then are hidden in every observation.")
        elif ungrounded:
            return {"error": f"Neither the question nor a dated source shown so far states {ungrounded}, so this "
                             "call's mode/at was not run. Retrieve the dated source first, or omit mode/at."}, None, None

        try:
            tg_args, extra_filters = canonical_tool_call(tc_name, raw_args)
        except ValueError as exc:
            with self.trace.stage("tool_error", tool_name=tc_name, error="ValueError", message=str(exc)[:200]):
                pass
            return {"error": str(exc), **({"policy_note": policy_note} if implicit or ungrounded else {})}, None, None

        cache_key = json.dumps(
            {"tool": tc_name, "tg_args": _json_safe(tg_args), "policy": ledger.policy.describe() if ledger.policy else ""},
            sort_keys=True, ensure_ascii=False,
        )
        if cache_key in ledger.cache:
            cached_result, _ = ledger.cache[cache_key]
            ledger.tools_used.add(tc_name)
            with self.trace.stage("select_tool", tool_name=tc_name, arguments=_logged_args(raw_args), cached=True):
                pass
            if extra_filters == ledger.cache_filters.get(cache_key):
                return {
                    "cached": True,
                    "note": "This exact call already ran in this question; its full result is above. "
                            "Use it, change the arguments, or call submit_answer.",
                }, None, None
            obs = format_tool_observation(tc_name, cached_result, extra_filters=extra_filters)
            obs["cached"] = True
            shown, record = self.show(tc_name, obs, ledger, ledger_bound=tc_name in {"get_claim_ledger", "hipporag_search"})
            return shown, None, record

        if ledger.tool_calls_executed >= cfg.max_tool_calls:
            return {"error": "Tool call budget (ROUND2_MAX_TOOL_CALLS) reached. Call submit_answer with collected evidence."}, None, None
        if ledger.graph_budget_exhausted or self.trace.graph_calls >= cfg.max_graph_calls:
            return {"error": "Graph call budget (ROUND2_MAX_GRAPH_CALLS) reached. Call submit_answer with collected evidence."}, None, None

        ledger.tool_calls_executed += 1
        ledger.tools_used.add(tc_name)
        with self.trace.stage("select_tool", tool_name=tc_name, arguments=_logged_args(raw_args)):
            pass

        broadened: dict[str, Any] = {}
        try:
            result, extra = dispatch_tool(tc_name, raw_args, self.structured, self.evidence)
            scoped = {k: raw_args[k] for k in ("document_kind", "doc_ids") if raw_args.get(k)}
            if (tc_name == "hipporag_search" and not result.rows and scoped and not ledger.broad_search_done
                    and self.trace.graph_calls < cfg.max_graph_calls):
                # An empty search restricted by kind or document can be a wrong scope, not an absence:
                # repeat it once over the whole corpus before anything treats the result as absent.
                broad_args = {k: v for k, v in raw_args.items() if k not in scoped}
                with self.trace.stage("broaden_search", tool_name=tc_name, dropped=sorted(scoped)):
                    pass
                result, extra = dispatch_tool(tc_name, broad_args, self.structured, self.evidence)
                tg_args, _ = canonical_tool_call(tc_name, broad_args)
                broadened = scoped
        except ValueError as exc:
            with self.trace.stage("tool_error", tool_name=tc_name, error="ValueError", message=str(exc)[:200]):
                pass
            return {"error": str(exc)}, None, None
        except GraphCallLimit:
            # A paged tool ran out of graph calls mid-way (trace already holds graph_call_limit). Its
            # partial rows are incomplete, so nothing is shown; the next model turn must submit.
            ledger.graph_budget_exhausted = True
            with self.trace.stage("tool_error", tool_name=tc_name, error="GraphCallLimit"):
                pass
            return {"error": f"Graph call budget (ROUND2_MAX_GRAPH_CALLS) reached during {tc_name}; its result is "
                             "incomplete and not shown. Call submit_answer with the evidence already collected."}, None, None

        ledger.tool_calls_succeeded += 1
        if tc_name == "get_claim_ledger":
            ledger.clock.learn_claims(result.rows)
        lcl = result.summary.get("linked_claim_ledger") if isinstance(result.summary, dict) else None
        if isinstance(lcl, dict):
            ledger.clock.learn_claims(lcl.get("rows") or ())
        doc_ids = extract_doc_ids(tc_name, result)
        lcl_summary = lcl.get("summary") if isinstance(lcl, dict) else None
        lcl_verdicts = (lcl_summary.get("verdicts") or ()) if isinstance(lcl_summary, dict) else ()
        if (
            result.rows
            or result.summary.get("vacancies")
            or result.summary.get("verdicts")
            or (isinstance(lcl, dict) and (lcl.get("rows") or lcl_verdicts))
        ):
            ledger.has_evidence = True
        verdicts_to_check = (
            (result.summary.get("verdicts") or ())
            if tc_name == "get_claim_ledger"
            else (lcl_verdicts if tc_name == "hipporag_search" else ())
        )
        if any(
            isinstance(v, dict) and v.get("state") in {"unconfirmed_or_unavailable", "no_authoritative_evidence"}
            for v in verdicts_to_check
        ):
            ledger.has_authoritative_unavailability = True
        ledger.cache[cache_key] = (result, doc_ids)
        ledger.cache_filters[cache_key] = extra_filters

        coverage_extra: dict[str, Any] = {}
        if tc_name == "get_claim_ledger" and result.summary.get("resolution_notes"):
            coverage_extra["resolution_notes"] = list(result.summary["resolution_notes"])
        elif tc_name == "hipporag_search" and isinstance(lcl_summary, dict) and lcl_summary.get("resolution_notes"):
            coverage_extra["resolution_notes"] = list(lcl_summary["resolution_notes"])
        if tc_name == "hipporag_search" and result.summary.get("bridge_entities"):
            coverage_extra["bridge_entities"] = [
                {k: item[k] for k in ("label", "entity_type", "score") if k in item}
                for item in result.summary["bridge_entities"][:10]
                if isinstance(item, dict)
            ]
        visible_docs = sorted(d for d in doc_ids if ledger.clock.visible(d, ledger.policy))
        with self.trace.stage(
            "inspect_coverage",
            tool_name=tc_name,
            matched=result.coverage.matched,
            scanned=result.coverage.scanned,
            truncated=result.coverage.truncated,
            gaps=sorted({g.reason for g in result.coverage.gaps}),
            evidence_doc_ids=visible_docs,
            **coverage_extra,
        ):
            pass

        if tc_name == "hipporag_search":
            ledger.hipporag_calls += 1
            ledger.broad_search_done |= not tg_args.get("document_kind") and not tg_args.get("doc_ids")
        obs = format_tool_observation(
            tc_name,
            result,
            extra_filters=extra,
            already_shown_passage_ids=ledger.shown_passage_ids,
            compact_repeat=(tc_name == "hipporag_search" and ledger.hipporag_calls >= 2),
        )
        if policy_note:
            obs["policy_note"] = policy_note
        if broadened:
            obs["scope_note"] = (f"The search restricted by {sorted(broadened)} found nothing, so code repeated it over "
                                 "the whole corpus; these rows come from that corpus-wide search.")
        self._maybe_add_catalog_note(tc_name, raw_args, result, obs)
        self._add_fallbacks(tc_name, raw_args, result, obs, ledger)

        if allow_direct and extra.get("outputs"):
            direct = direct_answer(tc_name, result, extra, obs, ledger, trace=self.trace, model=self.model)
            if direct is not None:
                return {}, direct, None

        shown, record = self.show(tc_name, obs, ledger, ledger_bound=tc_name in {"get_claim_ledger", "hipporag_search"})
        if tc_name in {"hipporag_search", "document_passages"}:
            for row in shown.get("rows") or ():
                if (
                    isinstance(row, dict)
                    and row.get("text")
                    and not row.get("text_truncated")
                    and isinstance(row.get("passage_id"), str)
                ):
                    ledger.shown_passage_ids.add(row["passage_id"])
        return shown, None, record

    def _add_fallbacks(self, tc_name: str, raw_args: dict[str, Any], result: ToolResult, obs: dict[str, Any], ledger: EvidenceLedger) -> None:
        cfg = self.model.settings
        if (
            tc_name in {"olympic_events", "olympic_medals"}
            and not result.rows
            and isinstance(raw_args.get("event_name"), str)
            and raw_args["event_name"].strip()
            and "catalog_note" not in obs
            and self.trace.graph_calls < cfg.max_graph_calls - 1
        ):
            parts = [
                str(raw_args.get("sport") or "").strip(),
                str(raw_args.get("gender") or "").strip(),
                raw_args["event_name"].strip(),
            ]
            series_query = " ".join(p for p in parts if p)
            try:
                suggested = self.evidence.search_event_series(
                    series_query,
                    sport=str(raw_args.get("sport") or ""),
                    season=str(raw_args.get("season") or ""),
                    gender=str(raw_args.get("gender") or ""),
                    top_k=5,
                )
            except (GraphError, ValueError, RuntimeError):
                suggested = []
            if suggested:
                obs["suggested_event_series"] = suggested
                obs["hint"] = "No exact event_name match; retry with one of these corpus series_id values if relevant."
        if (
            tc_name == "films"
            and not result.rows
            and isinstance(raw_args.get("title"), str)
            and raw_args["title"].strip()
            and self.trace.graph_calls < cfg.max_graph_calls - 2
        ):
            try:
                lex_res = self.evidence.search_passages(
                    raw_args["title"].strip(),
                    match="all",
                    limit=5,
                    rank="diverse",
                )
            except (GraphError, ValueError, RuntimeError):
                lex_res = None
            if lex_res is not None and lex_res.rows:
                lex_docs = extract_doc_ids("hipporag_search", lex_res)
                ledger.has_evidence = True
                with self.trace.stage(
                    "inspect_coverage",
                    tool_name="hipporag_search",
                    matched=lex_res.coverage.matched,
                    scanned=lex_res.coverage.scanned,
                    truncated=lex_res.coverage.truncated,
                    gaps=[],
                    evidence_doc_ids=sorted(d for d in lex_docs if ledger.clock.visible(d, ledger.policy)),
                ):
                    pass
                lex_obs = format_tool_observation(
                    "hipporag_search",
                    lex_res,
                    extra_filters={"lexical_only": True},
                    already_shown_passage_ids=ledger.shown_passage_ids,
                )
                for row in lex_obs.get("rows") or ():
                    if (
                        isinstance(row, dict)
                        and row.get("text")
                        and not row.get("text_truncated")
                        and isinstance(row.get("passage_id"), str)
                    ):
                        ledger.shown_passage_ids.add(row["passage_id"])
                obs["indirect_film_mentions"] = lex_obs.get("rows") or []
                obs["hint"] = "No dedicated Film article for this title; inspect these corpus passages mentioning it."
