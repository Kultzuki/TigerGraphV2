// The answer's trace: a waterfall of every step's time, then the steps grouped under the agent
// turn that issued them. TigerGraph steps expand to show the installed query's parameters.
import { useMemo, useState } from "react";
import { compactArgs, int, isLLM, seconds, shortJSON, stepTitle } from "../lib/format";
import type { TraceStep } from "../lib/types";

type Lane = "llm" | "graph" | "local";
const laneOf = (s: TraceStep): Lane => (isLLM(s) ? "llm" : s.tigergraph ? "graph" : "local");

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

function Detail({ step }: { step: TraceStep }) {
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
    case "submit_rejected":
      return <span className="warn-text">{shortJSON(step.reason, 220)}</span>;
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
        </span>
      );
    case "tool_error":
      return <span className="warn-text">{step.tool_name} · {step.error}</span>;
    default:
      return null;
  }
}

function Row({ step }: { step: TraceStep }) {
  const [open, setOpen] = useState(false);
  const lane = laneOf(step);
  const expandable = lane === "graph" && step.params;
  return (
    <li className={`trace-row lane-${lane}${step.tool === "submit_rejected" || step.tool === "tool_error" ? " is-warn" : ""}`}>
      <button type="button" className="trace-row-main" onClick={() => expandable && setOpen(!open)} aria-expanded={expandable ? open : undefined}>
        <span className="trace-num">{step.step}</span>
        <span className="trace-pip" />
        <span className="trace-title">{lane === "graph" ? "TigerGraph" : stepTitle(step)}</span>
        <span className="trace-detail">
          <Detail step={step} />
        </span>
        <span className="trace-ms">{step.ms ? seconds(step.ms) : ""}</span>
      </button>
      {open && expandable && (
        <div className="trace-params">
          <div className="trace-params-head">
            <span>params</span>
            {step.timestamp && <span className="dim">{step.timestamp}</span>}
          </div>
          <pre>{JSON.stringify(step.params, null, 2)}</pre>
          {step.invocation_id && <div className="dim mono">invocation {step.invocation_id}</div>}
        </div>
      )}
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
