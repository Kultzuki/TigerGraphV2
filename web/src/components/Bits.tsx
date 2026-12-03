// Small shared pieces: status badge, check row, stat tile, section heading, copy button.
import { useState, type ReactNode } from "react";
import { STATUS_LABEL } from "../lib/format";
import type { Status } from "../lib/types";

export function StatusBadge({ status, size = "md" }: { status: Status; size?: "sm" | "md" }) {
  return (
    <span className={`status status-${status} status-${size}`}>
      <span className="status-dot" />
      {STATUS_LABEL[status] ?? status}
    </span>
  );
}

export function Check({ ok, label, detail }: { ok: boolean | null; label: string; detail?: ReactNode }) {
  const state = ok === null ? "na" : ok ? "ok" : "warn";
  return (
    <div className={`check check-${state}`}>
      <span className="check-icon" aria-hidden>
        {state === "ok" ? "✓" : state === "warn" ? "!" : "–"}
      </span>
      <span className="check-label">{label}</span>
      {detail !== undefined && <span className="check-detail">{detail}</span>}
    </div>
  );
}

export function Stat({ label, value, unit, hint, tone }: { label: string; value: ReactNode; unit?: string; hint?: string; tone?: "accent" | "warm" }) {
  return (
    <div className={`stat${tone ? ` stat-${tone}` : ""}`} title={hint}>
      <div className="stat-label">{label}</div>
      <div className="stat-value">
        {value}
        {unit && <span className="stat-unit">{unit}</span>}
      </div>
    </div>
  );
}

export function SectionTitle({ eyebrow, title, children }: { eyebrow?: string; title: string; children?: ReactNode }) {
  return (
    <div className="section-title">
      {eyebrow && <div className="eyebrow">{eyebrow}</div>}
      <h2>{title}</h2>
      {children && <p>{children}</p>}
    </div>
  );
}

export function CopyButton({ text }: { text: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      type="button"
      className="copy-btn"
      onClick={() => {
        void navigator.clipboard?.writeText(text).then(() => {
          setDone(true);
          window.setTimeout(() => setDone(false), 1400);
        });
      }}
    >
      {done ? "Copied" : "Copy"}
    </button>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <span className="spinner" role="status">
      <span className="spinner-orbit" />
      {label && <span>{label}</span>}
    </span>
  );
}
/** Placeholder for an answer card while it loads; the label says what is pending. */
export function AnswerSkeleton({ label }: { label: string }) {
  return (
    <div className="answer-card skeleton-card">
      <Spinner label={label} />
      <span className="skeleton-line" style={{ width: "38%" }} />
      <span className="skeleton-line" style={{ width: "92%" }} />
      <span className="skeleton-line" style={{ width: "80%" }} />
      <span className="skeleton-line" style={{ width: "64%" }} />
    </div>
  );
}
