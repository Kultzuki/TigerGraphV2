// One answer line, as a judge reads it: status, answer, explanation, citations that fly the
// graph to their documents, cost, the checks the code ran, and the full trace.
import { useMemo, useState, type ReactNode } from "react";
import { costOf, int, policyLabel, seconds, summarize, usd } from "../lib/format";
import type { AnswerLine, RunMeta } from "../lib/types";
import { AnswerBody } from "./AnswerBody";
import { Check, StatusBadge } from "./Bits";
import { Trace } from "./Trace";

interface Props {
  row: AnswerLine;
  meta?: RunMeta;
  source: "live" | "recorded";
  titleOf: (doc: string) => string;
  onCitation?: (doc: string) => void;
  actions?: ReactNode;
  compact?: boolean;
}

export function AnswerCard({ row, meta, source, titleOf, onCitation, actions, compact }: Props) {
  const [tab, setTab] = useState<"answer" | "trace" | "checks">("answer");
  const s = useMemo(() => summarize(row), [row]);
  const cost = costOf(row, meta);
  const cited = new Set(row.citations);
  const citedRetrieved = row.citations.every((d) => s.retrieved.has(d));
  const logMatch = row.proof_audit?.request_log_1to1_match;
  return (
    <article className={`answer-card${compact ? " is-compact" : ""}`}>
      <header className="answer-head">
        <div className="answer-head-row">
          <StatusBadge status={row.status} />
          <span className={`source-tag source-${source}`}>{source === "live" ? "Live on TigerGraph" : "Recorded run"}</span>
          {s.timePolicy && (
            <span className="answer-flag flag-time" title="Sources published after this instant were withheld from the evidence">
              <span aria-hidden>◷</span> {policyLabel(s.timePolicy)}
            </span>
          )}
          {s.validatorDrops.length > 0 && (
            <span className="answer-flag flag-warn" title={`Validator dropped: ${s.validatorDrops.join("; ")}`}>
              <span aria-hidden>✂</span> {s.validatorDrops.length} dropped by validator
            </span>
          )}
          {s.coverage && (
            <span
              className={`answer-flag ${s.coverage.passed ? "flag-ok" : "flag-warn"}`}
              title={s.coverage.outputs.length ? `Declared outputs: ${s.coverage.outputs.join(", ")}` : undefined}
            >
              <span aria-hidden>{s.coverage.passed ? "✓" : "!"}</span> fast path · {s.coverage.passed ? "coverage complete" : "coverage gaps"}
            </span>
          )}
          <span className="qid mono">{row.qid}</span>
        </div>
        {row.question && <h3 className="answer-question">{row.question}</h3>}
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
        <span title="Estimated from cache-hit and miss token prices">
          <b>{usd(cost)}</b>
        </span>
      </div>

      <nav className="seg" role="tablist">
        {(["answer", "trace", "checks"] as const).map((t) => (
          <button key={t} type="button" role="tab" aria-selected={tab === t} className={tab === t ? "is-on" : ""} onClick={() => setTab(t)}>
            {t === "answer" ? "Answer" : t === "trace" ? `Trace · ${s.steps}` : "Checks"}
          </button>
        ))}
      </nav>

      {tab === "answer" && (
        <div className="answer-main">
          <div className="answer-body">
            <AnswerBody value={row.answer} />
          </div>
          {row.explanation && <p className="answer-explanation">{row.explanation}</p>}
          <div className="citations">
            <div className="citations-head">
              <span>Citations</span>
              <span className="dim">
                {cited.size} cited · {s.retrieved.size} retrieved
              </span>
            </div>
            <div className="citation-list">
              {row.citations.length === 0 && <span className="dim">No document supports an answer.</span>}
              {row.citations.map((doc) => (
                <button key={doc} type="button" className="citation" onClick={() => onCitation?.(doc)} title={titleOf(doc)}>
                  <span className="citation-id mono">{doc}</span>
                  <span className="citation-title">{titleOf(doc)}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {tab === "trace" && <Trace steps={row.trace} latency={row.latency_ms} />}

      {tab === "checks" && (
        <div className="checks">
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
          <Check ok={s.verifiedFacts > 0} label="Requested items verified" detail={`${s.verifiedFacts} fact step(s)`} />
          <Check
            ok={s.rejections === 0 ? true : null}
            label={s.rejections === 0 ? "First submission accepted" : `Validator sent ${s.rejections} submission(s) back`}
            detail={s.rejections ? "see submit_rejected in the trace" : undefined}
          />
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
          {s.timePolicy && (
            <Check ok label={`Time policy ${policyLabel(s.timePolicy)}`} detail="later sources withheld from the evidence" />
          )}
          <Check
            ok={logMatch === undefined || logMatch === null ? null : logMatch}
            label="Trace matches the TigerGraph request log 1:1"
            detail={logMatch === undefined || logMatch === null ? "checked by evaluation/check_submission.py" : "invocation ids match"}
          />
          <div className="checks-foot dim">
            LLM {seconds(s.llmMs)} · TigerGraph {seconds(s.graphMs)} · local {seconds(s.localMs)} · cache hits {int(s.cacheHitTokens)} tokens
          </div>
        </div>
      )}
      {actions && <footer className="answer-actions">{actions}</footer>}
    </article>
  );
}
