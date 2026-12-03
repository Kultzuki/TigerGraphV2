// The explanation, readable. Code writes one sentence per asked item ("Item: stated by DOC1, DOC2.",
// "Item: computed by code (count) from DOC1.", "Item: not established; ...") and a closing sentence
// for the time policy ("Only sources published by <instant> were used; DOC were withheld."). Those
// render as rows whose document ids are buttons; the model's own sentences stay prose, with any
// document id they name made clickable too.
import type { ReactNode } from "react";
import { instant } from "../lib/format";

type Part =
  | { kind: "prose"; text: string }
  | { kind: "item"; label: string; how: string; docs: string[] }
  | { kind: "missing"; label: string; rest: string }
  | { kind: "policy"; scope: string; at: string; withheld: string[] };

// Code-written rows name documents by id: an uppercase token with a digit ("Q639481", "AB-12").
const DOC_ID = /^(?=[A-Z0-9-]*\d)[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*$/;
const STATED = /^(.{1,160}?): (stated by|computed by code \([^)]+\) from) (.+?)\.?$/;
const MISSING = /^(.{1,160}?): not established[;,]?\s*(.*?)\.?$/;
const POLICY = /^Only sources (published by|in force at) (\S+) were used(?:; (.+?) were withheld)?\.?$/;

const docList = (text: string) => text.split(/,\s*|\s+and\s+/).map((d) => d.trim()).filter(Boolean);

function parse(text: string): Part[] {
  const parts: Part[] = [];
  const prose = (t: string) => {
    const last = parts[parts.length - 1];
    if (last?.kind === "prose") last.text += ` ${t}`;
    else parts.push({ kind: "prose", text: t });
  };
  for (const para of text.split(/\n+/)) {
    for (const sentence of para.split(/(?<=\.)\s+/)) {
      const s = sentence.trim();
      if (!s) continue;
      const stated = STATED.exec(s);
      if (stated && docList(stated[3]!).every((d) => DOC_ID.test(d))) {
        parts.push({ kind: "item", label: stated[1]!, how: stated[2]!, docs: docList(stated[3]!) });
        continue;
      }
      const missing = MISSING.exec(s);
      if (missing) {
        parts.push({ kind: "missing", label: missing[1]!, rest: missing[2]! });
        continue;
      }
      const policy = POLICY.exec(s);
      if (policy) {
        const withheld = policy[3] ? docList(policy[3]) : [];
        if (withheld.every((d) => DOC_ID.test(d))) {
          parts.push({ kind: "policy", scope: policy[1]!, at: policy[2]!, withheld });
          continue;
        }
      }
      prose(s);
    }
    // A paragraph break in the source stays a break.
    parts.push({ kind: "prose", text: "" });
  }
  return parts.filter((p) => p.kind !== "prose" || p.text.trim());
}

interface Props {
  text: string;
  isDoc: (token: string) => boolean;
  titleOf: (doc: string) => string;
  onCitation?: (doc: string) => void;
}

function DocButton({ doc, titleOf, onCitation }: { doc: string; titleOf: Props["titleOf"]; onCitation?: Props["onCitation"] }) {
  return (
    <button type="button" className="doc-link mono" title={titleOf(doc)} aria-label={`Show document ${doc}: ${titleOf(doc)}`} onClick={() => onCitation?.(doc)}>
      {doc}
    </button>
  );
}

/** Text with every known document id turned into a button. */
function Linked({ text, isDoc, titleOf, onCitation }: Props) {
  const out: ReactNode[] = [];
  let last = 0;
  // Any token the app knows as a document id (cited, retrieved or titled) becomes a button.
  for (const m of text.matchAll(/[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?/g)) {
    const index = m.index ?? 0;
    if (!isDoc(m[0])) continue;
    if (index > last) out.push(text.slice(last, index));
    out.push(<DocButton key={index} doc={m[0]} titleOf={titleOf} onCitation={onCitation} />);
    last = index + m[0].length;
  }
  if (last < text.length) out.push(text.slice(last));
  return <>{out}</>;
}

function Row({ part, ...rest }: { part: Exclude<Part, { kind: "prose" }> } & Omit<Props, "text">) {
  const { isDoc, titleOf, onCitation } = rest;
  if (part.kind === "item")
    return (
      <li className="explain-item">
        <span className="explain-label">{part.label}</span>
        <span className="explain-how">
          <span className="dim">{part.how}</span>{" "}
          {part.docs.map((d) => (
            <DocButton key={d} doc={d} titleOf={titleOf} onCitation={onCitation} />
          ))}
        </span>
      </li>
    );
  if (part.kind === "missing")
    return (
      <li className="explain-item is-missing">
        <span className="explain-label">{part.label}</span>
        <span className="explain-how">
          <span className="missing-tag">
            <span aria-hidden>–</span> Not established
          </span>{" "}
          {part.rest && <Linked text={part.rest} isDoc={isDoc} titleOf={titleOf} onCitation={onCitation} />}
        </span>
      </li>
    );
  return (
    <li className="explain-item is-policy">
      <span className="explain-label">
        <span aria-hidden>◷ </span>Time policy
      </span>
      <span className="explain-how">
        only sources {part.scope} {instant(part.at)} were used
        {part.withheld.length > 0 && (
          <>
            {" "}
            · withheld{" "}
            {part.withheld.map((d) => (
              <DocButton key={d} doc={d} titleOf={titleOf} onCitation={onCitation} />
            ))}
          </>
        )}
      </span>
    </li>
  );
}

export function Explanation({ text, isDoc, titleOf, onCitation }: Props) {
  // Consecutive item rows share one list; prose sentences stay paragraphs, in the order written.
  const blocks: (Part | Exclude<Part, { kind: "prose" }>[])[] = [];
  for (const part of parse(text)) {
    const last = blocks[blocks.length - 1];
    if (part.kind === "prose") blocks.push(part);
    else if (Array.isArray(last)) last.push(part);
    else blocks.push([part]);
  }
  return (
    <div className="answer-explanation">
      {blocks.map((b, i) =>
        Array.isArray(b) ? (
          <ul key={i} className="explain-items">
            {b.map((part, j) => (
              <Row key={j} part={part} isDoc={isDoc} titleOf={titleOf} onCitation={onCitation} />
            ))}
          </ul>
        ) : (
          <p key={i}>
            <Linked text={(b as { text: string }).text} isDoc={isDoc} titleOf={titleOf} onCitation={onCitation} />
          </p>
        ),
      )}
    </div>
  );
}
