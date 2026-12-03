// The question plate: a text box, live or recorded source, and example questions by kind.
import { useEffect, useRef, useState } from "react";
import type { Example } from "../lib/types";
import { Spinner } from "./Bits";

interface Props {
  groups: { label: string; items: Example[] }[];
  live: boolean;
  /** null while the /api health check is still pending. */
  checking?: boolean;
  source: "live" | "recorded";
  onSource: (s: "live" | "recorded") => void;
  busy: boolean;
  elapsed: number;
  error: string | null;
  suggestions: Example[];
  question: string;
  onQuestion: (q: string) => void;
  onAsk: (q: string) => void;
  onRecording: (example: Example) => void;
}


export function AskPanel({ groups, live, checking, source, onSource, busy, elapsed, error, suggestions, question, onQuestion, onAsk, onRecording }: Props) {
  const [group, setGroup] = useState(0);
  const box = useRef<HTMLTextAreaElement | null>(null);
  const current = groups[group]?.items ?? [];
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "/" && document.activeElement?.tagName !== "TEXTAREA" && document.activeElement?.tagName !== "INPUT") {
        e.preventDefault();
        box.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return (
    <section className="panel ask-panel" aria-label="Ask the graph">
      <div className="panel-head">
        <h2>{source === "live" ? "Ask the graph" : "Browse recordings"}</h2>
        <span className="kbd-hint" aria-label="Press Command or Control and Enter to submit" title="⌘/Ctrl + Enter submits; / focuses the box">
          <kbd>⌘</kbd>
          <kbd>↵</kbd>
        </span>
      </div>
      <form
        className="ask-form"
        onSubmit={(e) => {
          e.preventDefault();
          if (question.trim() && !busy) onAsk(question.trim());
        }}
      >
        <textarea
          ref={box}
          value={question}
          rows={3}
          aria-label={source === "live" ? "Question for the live agent" : "Search recorded questions"}
          maxLength={600}
          placeholder={live && source === "live" ? "Ask anything about the corpus…" : "Search public and dev questions…"}
          onChange={(e) => onQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
              e.preventDefault();
              if (question.trim() && !busy) onAsk(question.trim());
            }
          }}
        />
        <div className="ask-row">
          <div className="seg seg-sm" role="radiogroup" aria-label="Answer source">
            <button
              type="button"
              role="radio"
              aria-checked={source === "live"}
              className={source === "live" ? "is-on" : ""}
              disabled={!live}
              onClick={() => onSource("live")}
              title={live ? "Run the agent now" : "Start ./serve.sh to ask live"}
            >
              <span className={`live-dot${live ? " is-live" : ""}`} aria-hidden /> Live
            </button>
            <button type="button" role="radio" aria-checked={source === "recorded"} className={source === "recorded" ? "is-on" : ""} onClick={() => onSource("recorded")}>
              Recorded
            </button>
          </div>
          <button type="submit" className="btn btn-primary" disabled={busy || !question.trim()}>
            {busy ? <Spinner label="Asking" /> : source === "live" ? "Ask" : "Search"}
            {!busy && <span aria-hidden> →</span>}
          </button>
        </div>
      </form>
      {!live && !checking && (
        <p className="ask-note">
          <span className="ask-note-tag">Replay only</span> No live agent is reachable from this page, so answers are replayed from the recorded public and
          dev runs. Run <code>./serve.sh</code> locally to ask new questions on TigerGraph.
        </p>
      )}
      {busy && (
        <div className="ask-progress" aria-live="polite">
          <span className="progress-bar">
            <span />
          </span>
          <span>Waiting for the live answer…</span>
          <span className="mono dim">{(elapsed / 1000).toFixed(1)} s</span>
        </div>
      )}
      {error && (
        <div className="ask-error" role="alert">
          {error}
        </div>
      )}
      {suggestions.length > 0 && (
        <div className="suggestions">
          <div className="dim">
            {suggestions.length} matching recording{suggestions.length === 1 ? "" : "s"} · open one to replay it
          </div>
          {suggestions.map((s) => (
            <button key={`${s.split}:${s.qid}`} type="button" className="example" onClick={() => onRecording(s)}>
              <span className="example-split">{s.split}</span>
              <span className="example-text">{s.question}</span>
            </button>
          ))}
        </div>
      )}
      <div className="examples">
        <div className="tab-wrap" role="tablist" aria-label="Example question groups">
          {groups.map((g, i) => (
            <button key={g.label} type="button" role="tab" aria-selected={i === group} className={`tab-chip${i === group ? " is-on" : ""}`} onClick={() => setGroup(i)}>
              {g.label}
              <span className="tab-count">{g.items.length}</span>
            </button>
          ))}
        </div>
        <div className="examples-caption">
          {current.length} recorded question{current.length === 1 ? "" : "s"} · {current[0]?.split === "public" ? "public set" : "dev set, written from the corpus"}
        </div>
        <div className="example-list">
          {current.map((ex) => (
            <button
              key={`${ex.split}:${ex.qid}`}
              type="button"
              className="example"
              onClick={() => {
                onQuestion(ex.question);
                if (source === "live") onAsk(ex.question);
                else onRecording(ex);
              }}
              title={ex.question}
            >
              <span className="example-text">{ex.question}</span>
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}
