// One answer line, as a judge reads it: status and where the answer came from, the answer, each
// fact beside its documents, the explanation, citations that fly the graph to their documents,
// cost, the checks the code ran, and the full trace.
import { useId, useMemo, useState, type KeyboardEvent, type ReactNode } from "react";
import { costOf, instant, int, policyLabel, seconds, summarize, usd } from "../lib/format";
import type { AnswerLine, RunMeta, Split, Status, TraceStep, Verdict } from "../lib/types";
import { AnswerBody } from "./AnswerBody";
import { Explanation } from "./Explanation";
import { Facts, factsOf } from "./Facts";
import { Check, StatusBadge } from "./Bits";
import { Trace } from "./Trace";

interface Props {
  row: AnswerLine;
  meta?: RunMeta;
  source: "live" | "recorded";
  split?: Split;
  titleOf: (doc: string) => string;
  onCitation?: (doc: string) => void;
  actions?: ReactNode;
  compact?: boolean;
}

// What each status means under the system's rules (the status is derived from the validated items).
const STATUS_NOTE: Partial<Record<Status, string>> = {
  partial: "Partial: some requested results are established by the cited documents; the rest are not in the corpus.",
  not_in_corpus: "Not in corpus: the corpus does not establish the requested result. The agent says so only after a corpus-wide search or an authoritative record of unavailability.",
};

const TABS = ["answer", "trace", "checks"] as const;
type Tab = (typeof TABS)[number];

const docsOf = (value: unknown): string[] => (Array.isArray(value) ? value.filter((d): d is string => typeof d === "string" && !!d) : []);

/** The question's time policy as the trace records it: where it was set and what it withheld. */
function timePolicyTrace(trace: TraceStep[]) {
  const set = trace.find((t) => t.tool === "set_time_policy");
  const applied = trace.filter((t) => t.tool === "apply_time_policy");
  const withheld = [...new Set([...trace.filter((t) => t.tool === "set_time_policy" || t.tool === "apply_time_policy").flatMap((t) => docsOf(t.withheld_docs ?? t.excluded_docs))])];
  return { step: set?.step ?? applied[0]?.step, applied: applied.length, withheld };
}

/** Claim-resolution verdicts, when the trace carries them (newer exports). */
function verdictsOf(trace: TraceStep[]): { step: number; verdict: Verdict }[] {
  const out: { step: number; verdict: Verdict }[] = [];
  const seen = new Set<string>();
  for (const t of trace) {
    if (!Array.isArray(t.verdicts)) continue;
    for (const v of t.verdicts as Verdict[]) {
      if (!v || typeof v !== "object" || typeof v.state !== "string") continue;
      const key = `${v.topic_key}|${v.population_scope}|${v.state}|${v.value_text}`;
      if (seen.has(key)) continue;
      seen.add(key);
      out.push({ step: t.step, verdict: v });
    }
  }
  return out;
}

export function AnswerCard({ row, meta, source, split, titleOf, onCitation, actions, compact }: Props) {
  const [tab, setTab] = useState<Tab>("answer");
  const uid = useId();
  const [focus, setFocus] = useState<number | undefined>(undefined);
  const s = useMemo(() => summarize(row), [row]);
  const facts = useMemo(() => factsOf(row.trace), [row]);
  const cost = costOf(row, meta);
  const cited = new Set(row.citations);
  const citedRetrieved = row.citations.every((d) => s.retrieved.has(d));
  const logMatch = row.proof_audit?.request_log_1to1_match;
  const failed = facts.filter((f) => f.state === "failed").length;
  const missing = facts.filter((f) => f.state === "not_established").length;
  const explanation = (row.explanation ?? "").trim();
  const policy = useMemo(() => timePolicyTrace(row.trace), [row]);
  const verdicts = useMemo(() => verdictsOf(row.trace), [row]);
  const known = useMemo(
    () => new Set([...row.citations, ...s.factCitations, ...s.retrieved, ...policy.withheld]),
    [row, s, policy],
  );
  const isDoc = (token: string) => known.has(token) || titleOf(token) !== token;
  const openTrace = (step: number) => {
    setFocus(step);
    setTab("trace");
  };
  const onTabKey = (e: KeyboardEvent<HTMLButtonElement>) => {
    const i = TABS.indexOf(tab);
    const next = e.key === "ArrowRight" ? TABS[(i + 1) % TABS.length] : e.key === "ArrowLeft" ? TABS[(i + TABS.length - 1) % TABS.length] : null;
    if (!next) return;
    e.preventDefault();
    setFocus(undefined);
    setTab(next);
    document.getElementById(`${uid}-tab-${next}`)?.focus();
  };
  return (
    <article className={`answer-card${compact ? " is-compact" : ""}`}>
      <header className="answer-head">
        <div className="answer-head-row">
          <StatusBadge status={row.status} />
          <span
            className={`source-tag source-${source}`}
            title={source === "live" ? "Answered just now by the agent against TigerGraph" : `Replayed from a recorded run${meta?.model_label || meta?.model ? ` (${meta.model_label || meta.model})` : ""}; nothing was re-run`}
          >
            <span aria-hidden>{source === "live" ? "●" : "⟲"}</span>
            {source === "live" ? " Live answer · TigerGraph" : ` Recorded run · replay${split ? ` · ${split} set` : ""}`}
          </span>
          {failed > 0 && (
            <span className="answer-flag flag-bad" title="Items that failed validation against the rows they cited">
              <span aria-hidden>✕</span> {failed} failed validation
            </span>
          )}
          {missing > 0 && (
            <span className="answer-flag flag-warn" title="Requested items the corpus does not establish">
              <span aria-hidden>–</span> {missing} not established
            </span>
          )}
          {s.timePolicy && (
            <span className="answer-flag flag-time" title="The question fixes an instant; sources not available then were hidden">
              <span aria-hidden>◷</span> time policy
            </span>
          )}
          {s.validatorDrops.length > 0 && (
            <span className="answer-flag flag-warn" title={`Validator dropped: ${s.validatorDrops.join("; ")}`}>
              <span aria-hidden>✂</span> {s.validatorDrops.length} dropped by validator
            </span>
          )}
          {s.fastPath?.passed && (
            <span
              className="answer-flag flag-ok"
              title={`Code rendered the answer from one structured call${s.fastPath.reviewed ? " after an independent model review confirmed it covers the whole question" : ""}${s.coverage?.outputs.length ? ` (outputs: ${s.coverage.outputs.join(", ")})` : ""}`}
            >
              <span aria-hidden>✓</span> fast path{s.fastPath.reviewed ? " · reviewed" : ""}
            </span>
          )}
          <span className="qid mono">{row.qid}</span>
        </div>
        {row.question && <h3 className="answer-question">{row.question}</h3>}
        {STATUS_NOTE[row.status] && <p className={`status-note note-${row.status}`}>{STATUS_NOTE[row.status]}</p>}
        {s.timePolicy && (
          <div className="policy-note">
            <div className="policy-head">
              <span aria-hidden>◷</span>
              <b>
                Time policy: {s.timePolicy.mode === "valid_at" ? "valid at" : s.timePolicy.mode === "known_by" ? "known by" : s.timePolicy.mode} {instant(s.timePolicy.at)}
                {s.timePolicy.implicit ? " (implicit)" : ""}
              </b>
              {policy.step !== undefined && (
                <button type="button" className="fact-trace" onClick={() => openTrace(policy.step!)} aria-label={`Open the trace at step ${policy.step}, where the time policy was set`}>
                  trace step {policy.step} →
                </button>
              )}
            </div>
            <div className="policy-docs">
              <span className="dim">
                {s.timePolicy.mode === "valid_at" ? "Sources not in force then" : "Sources published later"} are hidden from every observation and from the citations.
              </span>
              <span className="fact-sources-label">Withheld</span>
              {policy.withheld.length ? (
                policy.withheld.map((doc) => (
                  <button key={doc} type="button" className="doc-link mono" title={titleOf(doc)} aria-label={`Show withheld document ${doc}: ${titleOf(doc)}`} onClick={() => onCitation?.(doc)}>
                    {doc}
                  </button>
                ))
              ) : (
                <span className="dim">none of the retrieved sources</span>
              )}
            </div>
          </div>
        )}
      </header>

      <div className="answer-metrics">
        <span title="Wall-clock latency">
          <b>{seconds(row.latency_ms)}</b> latency
        </span>
        <span title="Input + output tokens over every LLM call">
          <b>{int(row.input_tokens + row.output_tokens)}</b> tokens
        </span>
        <span>
          <b>{s.llmCalls}</b> LLM
        </span>
        <span>
          <b>{s.graphQueries}</b> TigerGraph
        </span>
        <span title="Estimated from the run's cache-hit and miss token prices">
          <b>{usd(cost)}</b>
        </span>
      </div>

      <div className="seg" role="tablist" aria-label="Answer views">
        {TABS.map((t) => (
          <button
            key={t}
            id={`${uid}-tab-${t}`}
            type="button"
            role="tab"
            aria-selected={tab === t}
            aria-controls={`${uid}-panel`}
            tabIndex={tab === t ? 0 : -1}
            className={tab === t ? "is-on" : ""}
            onKeyDown={onTabKey}
            onClick={() => {
              setFocus(undefined);
              setTab(t);
            }}
          >
            {t === "answer" ? "Answer" : t === "trace" ? `Trace · ${s.steps} steps` : "Checks"}
          </button>
        ))}
      </div>

      {tab === "answer" && (
        <div className="answer-main" role="tabpanel" id={`${uid}-panel`} aria-labelledby={`${uid}-tab-answer`} tabIndex={0}>
          <section className="answer-section" aria-label="Answer">
            <h4 className="section-label">Answer</h4>
            <div className="answer-body">
              <AnswerBody value={row.answer} />
            </div>
          </section>
          <Facts
            facts={facts}
            explanation={explanation}
            titleOf={titleOf}
            onCitation={onCitation}
            onTrace={openTrace}
          />
          {explanation && (
            <section className="answer-section" aria-label="How it was reached">
              <h4 className="section-label">How it was reached</h4>
              <Explanation text={explanation} isDoc={isDoc} titleOf={titleOf} onCitation={onCitation} />
            </section>
          )}
          {verdicts.length > 0 && (
            <section className="answer-section" aria-label="How disagreeing sources were resolved">
              <div className="citations-head">
                <h4>How sources were weighed</h4>
                <span className="dim">claim resolver verdicts, by code</span>
              </div>
              <ul className="verdict-list">
                {verdicts.map(({ step, verdict: v }, i) => (
                  <li key={i} className="verdict-row">
                    <span className={`verdict-state vstate-${v.state}`}>{v.state.replace(/_/g, " ")}</span>
                    <span className="verdict-topic">
                      {String(v.topic_key ?? "").replace(/_/g, " ")}
                      {v.population_scope ? <span className="dim"> · {v.population_scope}</span> : null}
                    </span>
                    {v.value_text && <span className="verdict-value">{v.value_text}</span>}
                    <span className="fact-sources">
                      {docsOf(v.supporting_doc_ids).map((doc) => (
                        <button key={doc} type="button" className="fact-doc" title={titleOf(doc)} aria-label={`Show document ${doc}: ${titleOf(doc)}`} onClick={() => onCitation?.(doc)}>
                          <span className="mono">{doc}</span>
                        </button>
                      ))}
                      <button type="button" className="fact-trace" onClick={() => openTrace(step)} aria-label={`Open the trace at step ${step} for this verdict`}>
                        trace step {step} →
                      </button>
                    </span>
                  </li>
                ))}
              </ul>
            </section>
          )}
          <section className="answer-section citations" aria-label="Citations">
            <div className="citations-head">
              <h4>Citations</h4>
              <span className="dim">
                {cited.size} cited · {s.retrieved.size} retrieved
              </span>
            </div>
            <div className="citation-list">
              {row.citations.length === 0 && (
                <span className="dim">
                  {row.status === "not_in_corpus"
                    ? "No document is cited: nothing in the corpus establishes the requested result."
                    : "No document is cited."}
                </span>
              )}
              {row.citations.map((doc) => (
                <button key={doc} type="button" className="citation" onClick={() => onCitation?.(doc)} title={titleOf(doc)} aria-label={`Show document ${doc}: ${titleOf(doc)}`}>
                  <span className="citation-id mono">{doc}</span>
                  <span className="citation-title">{titleOf(doc)}</span>
                </button>
              ))}
            </div>
          </section>
        </div>
      )}

      {tab === "trace" && (
        <div className="trace-panel" role="tabpanel" id={`${uid}-panel`} aria-labelledby={`${uid}-tab-trace`} tabIndex={0}>
          <Trace steps={row.trace} latency={row.latency_ms} focus={focus} />
        </div>
      )}

      {tab === "checks" && (
        <div className="checks" role="tabpanel" id={`${uid}-panel`} aria-labelledby={`${uid}-tab-checks`} tabIndex={0}>
          <Check ok={s.graphQueries > 0} label="Answered from TigerGraph" detail={`${s.graphQueries} installed-query calls`} />
          <Check
            ok={row.citations.length === 0 ? null : citedRetrieved}
            label="Every citation was returned by a tool"
            detail={`${row.citations.length} of ${row.citations.length} in ${s.retrieved.size} retrieved docs`}
          />
          <Check
            ok={s.directView ? true : s.groundingRuns ? s.groundingPassed : null}
            label={s.directView ? `Answer rendered by code (${s.directView})` : "Numbers and names grounded in evidence"}
            detail={s.directView ? "no model wording" : s.groundingRuns ? `${s.groundingRuns} grounding check(s)` : "no free-text value to check"}
          />
          <Check
            ok={s.verifiedFacts === 0 ? null : failed === 0}
            label={failed ? `${failed} requested item(s) failed validation` : "Every requested item checked against the rows it cites"}
            detail={s.verifiedFacts ? `${s.verifiedFacts} fact step(s)${missing ? ` · ${missing} not established` : ""}` : "no fact steps in this trace"}
          />
          <Check
            ok={s.rejections === 0 ? true : null}
            label={s.rejections === 0 ? "First submission accepted" : `Validator sent ${s.rejections} submission(s) back`}
            detail={s.rejections ? "see submit_rejected in the trace" : undefined}
          />
          {(s.composeRejections > 0 || s.escalations.length > 0) && (
            <Check
              ok={null}
              label={
                s.escalations.length
                  ? `Composer handed the question back to the agent loop${s.escalations.length > 1 ? ` ${s.escalations.length} times` : ""}`
                  : `Validator sent ${s.composeRejections} composed answer(s) back`
              }
              detail={[s.composeRejections ? `${s.composeRejections} compose attempt(s) rejected` : "", ...s.escalations].filter(Boolean).join("; ")}
            />
          )}
          {s.validations > 0 && (
            <Check
              ok={s.validatorDrops.length === 0}
              label={s.validatorDrops.length === 0 ? "Validator kept every submitted item" : `Validator dropped ${s.validatorDrops.length} unsupported item(s)`}
              detail={s.validatorDrops.length ? s.validatorDrops.join("; ") : `${s.validations} validation(s)`}
            />
          )}
          {s.coverage && (
            <Check
              ok={s.coverage.passed}
              label={s.coverage.passed ? "Fast-path coverage complete" : "Fast-path coverage has gaps"}
              detail={s.coverage.outputs.join(", ") || undefined}
            />
          )}
          {s.fastPath && (
            <Check
              ok={s.fastPath.passed ? true : null}
              label={s.fastPath.passed ? `Answer computed by code from one call${s.fastPath.reviewed ? ", confirmed by an independent model review" : ""}` : "Fast path declined; the model answered from the rows"}
              detail={s.fastPath.declined ?? undefined}
            />
          )}
          {s.timePolicy && (
            <Check
              ok
              label={`Time policy ${policyLabel(s.timePolicy)}`}
              detail={`${policy.withheld.length} source${policy.withheld.length === 1 ? "" : "s"} withheld (${s.timePolicy.mode === "valid_at" ? "not in force" : "published later"})`}
            />
          )}
          <Check
            ok={logMatch === undefined || logMatch === null ? null : logMatch}
            label="Trace matches the TigerGraph request log 1:1"
            detail={logMatch === undefined || logMatch === null ? "checked by evaluation/check_submission.py" : "invocation ids match"}
          />
          <div className="checks-foot dim">
            LLM {seconds(s.llmMs)} · TigerGraph {seconds(s.graphMs)} · local {seconds(s.localMs)} · cache hits {int(s.cacheHitTokens)} tokens
            {s.servedModels.size > 0 && <> · served by {[...s.servedModels].join(", ")}</>}
          </div>
        </div>
      )}
      {actions && <footer className="answer-actions">{actions}</footer>}
    </article>
  );
}
