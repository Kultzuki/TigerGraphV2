// The answer's trace: a waterfall of every step's time, then the steps grouped under the agent
// turn that issued them. TigerGraph steps expand to show the installed query's parameters; the
// validator, coverage and time-policy steps expand to show their item checks and withheld docs.

import { useMemo, useState, type ReactNode } from "react";
import {
  compactArgs,
  droppedItems,
  droppedSentences,
  int,
  isLLM,
  seconds,
  shortJSON,
  stepState,
  stepSummary,
  stepTitle,
  validationItems,
} from "../lib/format";
import type { TraceStep } from "../lib/types";

type Lane = "llm" | "graph" | "local";

// A cache hit is a reused response, not a TigerGraph request, so it sits in the local lane.
const laneOf = (s: TraceStep): Lane => (isLLM(s) ? "llm" : s.tigergraph && s.tool !== "graph_cache_hit" ? "graph" : "local");

const STATE_ICON = { ok: "✓", warn: "!", fail: "✕" } as const;
const STATE_LABEL = { ok: "passed", warn: "gaps", fail: "failed" } as const;

const listOf = (value: unknown): string[] => (Array.isArray(value) ? value.map((v) => (typeof v === "string" ? v : JSON.stringify(v))) : []);

function Waterfall({ steps, total }: { steps: TraceStep[]; total: number }) {
  const sum = Math.max(1, steps.reduce((n, s) => n + s.ms, 0));
  let offset = 0;
  return (
    <div className="waterfall" aria-label="Time per step">
      <div className="waterfall-track">
        {steps.map((s) => {
          const left = (offset / sum) * 100;
          offset += s.ms;
          if (s.ms <= 0) return null;
          return (
            <span
              key={s.step}
              className={`waterfall-seg lane-${laneOf(s)}`}
              style={{ left: `${left}%`, width: `${Math.max(0.6, (s.ms / sum) * 100)}%` }}
              title={`${s.step}. ${stepTitle(s)} · ${seconds(s.ms)}`}
            />
          );
        })}
      </div>
      <div className="waterfall-legend">
        <span className="lane-key lane-llm">LLM</span>
        <span className="lane-key lane-graph">TigerGraph</span>
        <span className="lane-key lane-local">Local</span>
        <span className="waterfall-total">{seconds(total)} wall clock</span>
      </div>
    </div>
  );
}

function StateChip({ step }: { step: TraceStep }) {
  const state = stepState(step);
  if (!state) return null;
  const label =
    step.tool === "validate_answer" && state === "warn"
      ? "rebuilt"
      : step.tool === "submit_rejected"
        ? "rejected"
        : step.tool === "set_time_policy" || step.tool === "apply_time_policy"
          ? "applied"
          : step.tool === "graph_cache_hit"
            ? "cached"
            : STATE_LABEL[state];
  return (
    <span className={`chip chip-state chip-${state}`}>
      <span aria-hidden>{STATE_ICON[state]}</span> {label}
    </span>
  );
}

function Detail({ step }: { step: TraceStep }) {
  const summary = stepSummary(step);
  if (summary !== null) {
    const tone = stepState(step);
    return (
      <>
        <StateChip step={step} />
        <span className={tone === "fail" || tone === "warn" ? "warn-text" : "dim"} title={step.tool === "submit_rejected" ? String(step.reason ?? "") : undefined}>
          {shortJSON(summary, 240)}
        </span>
      </>
    );
  }
  switch (step.tool) {
    case "select_tool":
      return (
        <>
          <span className="chip chip-tool">{step.tool_name}</span>
          {step.cached && <span className="chip chip-muted">repeat · cached</span>}
          <span className="mono dim">{shortJSON(compactArgs(step.arguments), 180)}</span>
        </>
      );
    case "run_gsql":
      return (
        <>
          <span className="mono">{step.query}</span>
          <span className="dim">{int(step.rows)} rows</span>
        </>
      );
    case "inspect_coverage":
      return (
        <span className="dim">
          {step.tool_name} · matched {int(step.matched)} / scanned {int(step.scanned)} · {step.evidence_doc_ids?.length ?? 0} docs
          {step.truncated ? " · truncated" : ""}
        </span>
      );
    case "direct_projection":
      return (
        <span className={step.passed ? "ok-text" : "dim"}>
          {step.view} {step.passed ? "· answer rendered by code" : "· incomplete, model continues"}
        </span>
      );
    case "grounding_check":
      return step.passed ? (
        <span className="ok-text">every number and name found in the evidence</span>
      ) : (
        <span className="warn-text">
          rejected {[...(step.ungrounded_numbers ?? []), ...(step.ungrounded_names ?? [])].join(", ")}
        </span>
      );
    case "verified_fact":
      return (
        <span className="dim">
          {step.kind ?? "fact"} · {step.supported ? "established" : "not established"} ·{" "}
          {Array.isArray(step.citations) ? step.citations.length : 0} docs
        </span>
      );
    case "verify_answer":
      return (
        <span className="dim">
          {String(step.status ?? "")} · {String(step.citations ?? 0)} citations · {String(step.turns ?? "")} turns
          {typeof step.time_policy === "string" && step.time_policy ? ` · ${step.time_policy}` : ""}
        </span>
      );
    case "tool_error":
      return <span className="warn-text">{step.tool_name} · {step.error}</span>;
    default:
      return null;
  }
}

// Expanded body for the check steps, or null when there is nothing beyond the summary line.
function checkBody(step: TraceStep): ReactNode | null {
  if (step.tool === "validate_answer") {
    const items = validationItems(step);
    const sentences = droppedSentences(step);
    const dropped = droppedItems(step);
    if (!items.length && !sentences.length && !dropped.length) return null;
    return (
      <>
        {items.length > 0 && (
          <ul className="trace-checks">
            {items.map((item, i) => (
              <li key={i} className={item.ok ? "is-ok" : "is-bad"}>
                <span className="trace-check-icon" aria-hidden>{item.ok ? "✓" : "✕"}</span>
                <span>
                  {item.item || `item ${i + 1}`}
                  {item.kind && item.kind !== "fact" && <span className="dim"> · {item.kind}</span>}
                  {item.reasons.length > 0 && <span className="warn-text"> · {item.reasons.join("; ")}</span>}
                </span>
              </li>
            ))}
          </ul>
        )}
        {dropped.length > 0 && <div className="warn-text">Dropped from the answer: {dropped.join("; ")}</div>}
        {sentences.length > 0 && (
          <div className="warn-text">
            Dropped from the explanation:
            <ul className="trace-checks">
              {sentences.map((s, i) => (
                <li key={i} className="is-bad">
                  <span className="trace-check-icon" aria-hidden>✕</span>
                  <span>{s}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </>
    );
  }
  if (step.tool === "submit_rejected") {
    return step.reason ? <pre>{String(step.reason)}</pre> : null;
  }
  if (step.tool === "coverage_check") {
    const rows: [string, string[]][] = [
      ["declared outputs", listOf(step.outputs)],
      ["asks", listOf(step.asks)],
      ["gaps", listOf(step.gaps)],
      ["editions requested", listOf(step.editions_requested)],
      ["editions covered", listOf(step.editions_covered)],
      ["editions missing", listOf(step.editions_missing)],
      ["editions unresolved", listOf(step.editions_unresolved)],
    ];
    if (step.tool_name) rows.unshift(["tool", [String(step.tool_name)]]);
    if (typeof step.matched === "number")
      rows.push(["rows", [`matched ${int(step.matched)} / scanned ${int(step.scanned)}${step.truncated ? " · truncated" : ""}`]]);
    const shown = rows.filter(([, v]) => v.length);
    if (!shown.length) return null;
    return (
      <dl className="trace-kv">
        {shown.map(([k, v]) => (
          <div key={k} className="trace-kv-row">
            <dt>{k}</dt>
            <dd className={k === "gaps" || k.includes("missing") || k.includes("unresolved") ? "warn-text" : undefined}>{v.join(", ")}</dd>
          </div>
        ))}
      </dl>
    );
  }
  if (step.tool === "set_time_policy" || step.tool === "apply_time_policy") {
    const docs = listOf(step.withheld_docs ?? step.excluded_docs ?? step.excluded_doc_ids);
    if (!docs.length) return null;
    return (
      <div>
        <span className="dim">withheld </span>
        <span className="mono">{docs.join(", ")}</span>
      </div>
    );
  }
  return null;
}

function Row({ step }: { step: TraceStep }) {
  const [open, setOpen] = useState(false);
  const lane = laneOf(step);
  const graphParams = lane === "graph" && !!step.params;
  const check = graphParams ? null : checkBody(step);
  const expandable = graphParams || check !== null;
  const state = stepState(step);
  const rowState = state === "fail" || state === "warn" || step.tool === "tool_error" ? " is-warn" : state === "ok" ? " is-ok" : "";
  return (
    <li className={`trace-row lane-${lane}${rowState}${expandable ? " is-expandable" : ""}`}>
      <button type="button" className="trace-row-main" onClick={() => expandable && setOpen(!open)} aria-expanded={expandable ? open : undefined}>
        <span className="trace-num">{step.step}</span>
        <span className="trace-pip" />
        <span className="trace-title">{lane === "graph" ? "TigerGraph" : stepTitle(step)}</span>
        <span className="trace-detail">
          <Detail step={step} />
        </span>
        <span className="trace-ms">{step.ms ? seconds(step.ms) : ""}</span>
      </button>
      {open && graphParams && (
        <div className="trace-params">
          <div className="trace-params-head">
            <span>params</span>
            {step.timestamp && <span className="dim">{step.timestamp}</span>}
          </div>
          <pre>{JSON.stringify(step.params, null, 2)}</pre>
          {step.invocation_id && <div className="dim mono">invocation {step.invocation_id}</div>}
        </div>
      )}
      {open && check !== null && <div className="trace-params">{check}</div>}
    </li>
  );
}

export function Trace({ steps, latency }: { steps: TraceStep[]; latency: number }) {
  const groups = useMemo(() => {
    const out: { head: TraceStep | null; rows: TraceStep[] }[] = [];
    for (const step of steps) {
      if (isLLM(step)) out.push({ head: step, rows: [] });
      else if (!out.length) out.push({ head: null, rows: [step] });
      else out[out.length - 1]!.rows.push(step);
    }
    return out;
  }, [steps]);

  return (
    <div className="trace">
      <Waterfall steps={steps} total={latency} />
      <ol className="trace-groups">
        {groups.map((group, i) => (
          <li key={i} className="trace-group">
            {group.head && (
              <div className="trace-turn">
                <span className="trace-num">{group.head.step}</span>
                <span className="turn-badge">{stepTitle(group.head)}</span>
                <span className="dim">
                  {int(group.head.input_tokens)} in · {int(group.head.output_tokens)} out
                  {group.head.cache_hit_tokens ? ` · ${Math.round((100 * Number(group.head.cache_hit_tokens)) / Math.max(1, Number(group.head.input_tokens)))}% cached` : ""}
                </span>
                <span className="trace-ms">{seconds(group.head.ms)}</span>
              </div>
            )}
            {group.rows.length > 0 && (
              <ul className="trace-rows">
                {group.rows.map((step) => (
                  <Row key={step.step} step={step} />
                ))}
              </ul>
            )}
          </li>
        ))}
      </ol>
    </div>
  );
}
