// Each fact the answer asserts, beside the documents that support it. The rows come from the
// trace's verified_fact steps, which the validator writes for every requested item:
//   validated=false            the item failed validation against the rows it cited
//   supported=true             validated, established, and backed by the cited rows
//   kind="context"             background the model gave, validated but not a requested item
//   otherwise                  validated but not established (the corpus does not state it)
// v4 steps may carry qualifiers: context items the validator attached to the fact they qualify,
// each with its value and documents; they render under their fact.
import type { Qualifier, TraceStep } from "../lib/types";
import { Value } from "./AnswerBody";

export type FactState = "supported" | "not_established" | "failed" | "context";

export interface FactRow {
  step: number;
  request: string;
  kind: string | null;
  value: unknown;
  citations: string[];
  support: string[];
  computation: string | null;
  state: FactState;
  reason?: string;
  qualifiers: Qualifier[];
}

function computationText(value: unknown): string | null {
  if (!value || typeof value !== "object") return null;
  const c = value as Record<string, unknown>;
  const op = typeof c.op === "string" ? c.op : "";
  if (!op) return null;
  if (op.startsWith("view:")) return `computed by code (${op.slice(5)} view)`;
  const field = typeof c.field === "string" ? ` of ${c.field.replace(/_/g, " ")}` : "";
  const operands = Array.isArray(c.operands) && c.operands.length ? ` over ${c.operands.length} value${c.operands.length === 1 ? "" : "s"}` : "";
  return `${op}${field}${operands}, repeated by code`;
}

export function factsOf(trace: TraceStep[]): FactRow[] {
  return trace
    .filter((s) => s.tool === "verified_fact" && typeof s.request === "string")
    .map((s) => {
      const citations = Array.isArray(s.citations) ? (s.citations as string[]) : [];
      const support = Array.isArray(s.support) ? (s.support as unknown[]).map(String) : [];
      const kind = typeof s.kind === "string" ? s.kind : null;
      const state: FactState =
        s.validated === false ? "failed" : kind === "context" ? "context" : s.supported === true ? "supported" : "not_established";
      return {
        step: s.step,
        request: String(s.request),
        kind,
        value: s.value,
        citations,
        support,
        computation: computationText(s.computation),
        state,
        reason: typeof s.reason === "string" && s.reason.trim() ? s.reason.trim() : undefined,
        qualifiers: (Array.isArray(s.qualifiers) ? s.qualifiers : [])
          .filter((q): q is Qualifier => !!q && typeof q === "object" && typeof q.item === "string")
          .map((q) => ({ item: q.item, value: q.value, citations: Array.isArray(q.citations) ? q.citations.map(String) : [] })),
      };
    });
}

export const FACT_LABEL: Record<FactState, string> = {
  supported: "Supported",
  not_established: "Not established",
  failed: "Failed validation",
  context: "Context",
};
const FACT_ICON: Record<FactState, string> = { supported: "✓", not_established: "–", failed: "✕", context: "i" };

interface Props {
  facts: FactRow[];
  explanation?: string;
  titleOf: (doc: string) => string;
  onCitation?: (doc: string) => void;
  onTrace: (step: number) => void;
}

export function Facts({ facts, explanation, titleOf, onCitation, onTrace }: Props) {
  if (!facts.length) return null;
  const asked = facts.filter((f) => f.kind !== "context");
  const supported = asked.filter((f) => f.state === "supported").length;
  return (
    <section className="answer-section facts" aria-label="Facts and their sources">
      <div className="citations-head">
        <h4>Facts and their sources</h4>
        <span className="dim">
          {supported} of {asked.length} requested item{asked.length === 1 ? "" : "s"} supported
        </span>
      </div>
      <ul className="fact-list">
        {facts.map((f) => {
          // The validator falls back to the whole explanation as an item's reason; showing it again
          // beside every item only repeats the explanation below.
          const reason = f.reason && f.reason !== explanation?.trim() && f.state !== "supported" ? f.reason : undefined;
          return (
            <li key={f.step} className={`fact fact-${f.state}`}>
              <div className="fact-head">
                <span className={`fact-state state-${f.state}`}>
                  <span aria-hidden>{FACT_ICON[f.state]}</span> {FACT_LABEL[f.state]}
                </span>
                {f.kind && f.kind !== "fact" && f.kind !== "context" && <span className="fact-kind">{f.kind}</span>}
                {f.state === "context" && <span className="fact-kind">background, not a requested item</span>}
                <span className="fact-request">{f.request}</span>
              </div>
              <div className="fact-value">
                <Value value={f.value} depth={1} />
              </div>
              {f.qualifiers.length > 0 && (
                <ul className="fact-qualifiers" aria-label="Qualifiers of this fact">
                  {f.qualifiers.map((q, i) => (
                    <li key={i} className="fact-qualifier">
                      <span className="fact-qualifier-item">{q.item}</span>
                      {q.value !== undefined && q.value !== null && (
                        <span className="fact-qualifier-value">
                          <Value value={q.value} depth={2} />
                        </span>
                      )}
                      {(q.citations ?? []).map((doc) => (
                        <button
                          key={doc}
                          type="button"
                          className="fact-doc"
                          title={titleOf(doc)}
                          aria-label={`Show document ${doc}: ${titleOf(doc)}`}
                          onClick={() => onCitation?.(doc)}
                        >
                          <span className="mono">{doc}</span>
                        </button>
                      ))}
                    </li>
                  ))}
                </ul>
              )}
              <div className="fact-sources">
                <span className="fact-sources-label">Sources</span>
                {f.citations.map((doc) => (
                  <button
                    key={doc}
                    type="button"
                    className="fact-doc"
                    title={titleOf(doc)}
                    aria-label={`Show document ${doc}: ${titleOf(doc)}`}
                    onClick={() => onCitation?.(doc)}
                  >
                    <span className="mono">{doc}</span>
                    {titleOf(doc) !== doc && <span className="fact-doc-title">{titleOf(doc)}</span>}
                  </button>
                ))}
                {!f.citations.length && (
                  <span className="dim">
                    {f.state === "context"
                      ? "no document cited"
                      : f.state === "supported" && f.support.some((r) => /\.s$/.test(r))
                        ? "supported by the tool's code-computed summary"
                        : f.state === "supported"
                          ? "no document cited for this item"
                          : "no document establishes it"}
                  </span>
                )}
                <button type="button" className="fact-trace" onClick={() => onTrace(f.step)} aria-label={`Open the trace at step ${f.step} for this fact`}>
                  trace step {f.step} →
                </button>
              </div>
              {(f.computation || f.support.length > 0) && (
                <div className="fact-meta dim">
                  {f.computation && <span>{f.computation}</span>}
                  {f.support.length > 0 && (
                    <span title="Row references the validator checked this value against (oN.M = row M of observation N, oN.s = its code-computed summary)">
                      checked against rows <span className="mono">{f.support.slice(0, 8).join(", ")}{f.support.length > 8 ? ` +${f.support.length - 8}` : ""}</span>
                    </span>
                  )}
                </div>
              )}
              {reason && <div className="fact-reason">{reason}</div>}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
