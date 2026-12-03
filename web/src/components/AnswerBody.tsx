// Renders an answer value: prose with light markdown (paragraphs, bullets, **bold**, `code`),
// "item: value" lines as a list of labelled values, a list of records as a table, and a record as a
// definition list whose nested lists and records render the same way. Never injects HTML.
import type { ReactNode } from "react";

type Rec = Record<string, unknown>;
const isRecord = (v: unknown): v is Rec => !!v && typeof v === "object" && !Array.isArray(v);
const isScalar = (v: unknown) => v === null || v === undefined || typeof v !== "object";
const label = (key: string) => key.replace(/_/g, " ");

function inline(text: string): ReactNode[] {
  const parts: ReactNode[] = [];
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0;
  let key = 0;
  for (const match of text.matchAll(pattern)) {
    const index = match.index ?? 0;
    if (index > last) parts.push(text.slice(last, index));
    const token = match[0];
    parts.push(token.startsWith("**") ? <strong key={key++}>{token.slice(2, -2)}</strong> : <code key={key++}>{token.slice(1, -1)}</code>);
    last = index + token.length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

// Code renders several validated items one per line: "- Item label: value", and an asked item
// the evidence does not establish as "- Item: not established (...)". Older answers use the same
// shape without the dash, sometimes under a lead line ("Gold medalists:"). Show them as labelled
// rows, the missing ones visibly marked, instead of a run of paragraphs.
const BULLET = /^(?:[-*•]|\d+[.)])\s+/;
const ITEM_LINE = /^([^:\n]{1,140}?):\s+(\S.*)$/;
const MISSING = /^(?:not established\b|not in the (?:loaded )?corpus\b)/i;
interface ItemLine {
  label: string;
  value: string;
  missing: boolean;
}
function parseItem(line: string): ItemLine | null {
  const m = ITEM_LINE.exec(line.replace(BULLET, ""));
  if (!m || /https?$/i.test(m[1]!)) return null;
  const value = m[2]!.trim();
  return { label: m[1]!.trim(), value, missing: MISSING.test(value) };
}
function itemLines(text: string): { lead: string[]; items: ItemLine[] } | null {
  const lines = text.split("\n").map((l) => l.trim()).filter(Boolean);
  const first = lines.findIndex((l) => parseItem(l) !== null);
  if (first < 0 || first > 2) return null;
  const items = lines.slice(first).map(parseItem);
  if (items.some((i) => i === null)) return null;
  // One "Label: value" line with no lead is ordinary prose; a dash marks it as a rendered item.
  if (items.length < 2 && !(first > 0 || BULLET.test(lines[first]!))) return null;
  return { lead: lines.slice(0, first), items: items as ItemLine[] };
}

/** A value code dumped as JSON inside an item line renders as a table or list again. */
function ItemValue({ text }: { text: string }) {
  if (/^[[{]/.test(text)) {
    try {
      return <Value value={JSON.parse(text)} depth={1} />;
    } catch {
      /* not JSON: show the text */
    }
  }
  return <>{inline(text)}</>;
}

function Prose({ text }: { text: string }) {
  const parsed = itemLines(text);
  if (parsed) {
    return (
      <>
        {parsed.lead.map((l, i) => (
          <p key={i}>{inline(l)}</p>
        ))}
        <dl className="answer-items">
          {parsed.items.map((item, i) => (
            <div key={i} className={item.missing ? "is-missing" : undefined}>
              <dt>{inline(item.label)}</dt>
              <dd>
                {item.missing && (
                  <span className="missing-tag">
                    <span aria-hidden>–</span> Missing
                  </span>
                )}
                <ItemValue text={item.value} />
              </dd>
            </div>
          ))}
        </dl>
      </>
    );
  }
  const blocks: ReactNode[] = [];
  let list: string[] = [];
  let ordered = false;
  const flush = () => {
    if (!list.length) return;
    const lis = list.map((item, i) => <li key={i}>{inline(item)}</li>);
    blocks.push(ordered ? <ol key={blocks.length}>{lis}</ol> : <ul key={blocks.length}>{lis}</ul>);
    list = [];
  };
  for (const raw of text.split("\n")) {
    const line = raw.trimEnd();
    const bullet = /^\s*[-*•]\s+(.*)$/.exec(line);
    const numbered = /^\s*\d+[.)]\s+(.*)$/.exec(line);
    if (bullet?.[1] !== undefined || numbered?.[1] !== undefined) {
      const isOrdered = !bullet;
      if (list.length && isOrdered !== ordered) flush();
      ordered = isOrdered;
      list.push((bullet?.[1] ?? numbered?.[1] ?? "").trim());
      continue;
    }
    flush();
    if (line.trim()) blocks.push(<p key={blocks.length}>{inline(line.trim())}</p>);
  }
  flush();
  return <>{blocks}</>;
}

/** One-line text for a value inside a table cell or a short list. */
export function cellText(value: unknown): string {
  if (value === null || value === undefined || value === "") return "—";
  if (Array.isArray(value)) return value.length ? value.map(cellText).join(", ") : "—";
  if (isRecord(value)) {
    // {value: 36, unit: "nation", years: [2004]} reads "36 nation · years 2004".
    const { value: v, unit, ...rest } = value;
    const head = v !== undefined ? `${cellText(v)}${typeof unit === "string" && unit ? ` ${unit}` : ""}` : "";
    const tail = Object.entries(v !== undefined ? rest : value).map(([k, x]) => `${label(k)} ${cellText(x)}`);
    return [head, ...tail].filter(Boolean).join(" · ");
  }
  return String(value);
}

function Records({ rows }: { rows: Rec[] }) {
  const columns = [...new Set(rows.flatMap((row) => Object.keys(row)))];
  return (
    <div className="table-scroll">
      <table className="answer-table">
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c} scope="col">
                {label(c)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {columns.map((c) => (
                <td key={c}>{cellText(row[c])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Any value, readable: tables for lists of records, labelled rows for records, nested to `depth`. */
export function Value({ value, depth = 0 }: { value: unknown; depth?: number }) {
  if (value === null || value === undefined || value === "") return <span className="dim">—</span>;
  if (typeof value === "string") return depth ? <span>{value}</span> : <Prose text={value} />;
  if (isScalar(value)) return <span>{String(value)}</span>;
  if (Array.isArray(value)) {
    if (!value.length) return <span className="dim">none</span>;
    if (value.every(isRecord)) return <Records rows={value} />;
    if (value.every(isScalar)) return <span>{value.map(cellText).join(", ")}</span>;
    return (
      <ul className="answer-list">
        {value.map((v, i) => (
          <li key={i}>
            <Value value={v} depth={depth + 1} />
          </li>
        ))}
      </ul>
    );
  }
  const entries = Object.entries(value as Rec);
  // Deep or flat-and-short records collapse to one line.
  if (depth >= 2 || entries.every(([, v]) => isScalar(v) || (Array.isArray(v) && v.every(isScalar)))) {
    if (depth > 0) return <span>{cellText(value)}</span>;
  }
  return (
    <dl className="answer-record">
      {entries.map(([k, v]) => {
        const block = (Array.isArray(v) && v.some((x) => !isScalar(x))) || (isRecord(v) && Object.values(v).some((x) => !isScalar(x) && !(Array.isArray(x) && x.every(isScalar))));
        return (
          <div key={k} className={block ? "is-block" : undefined}>
            <dt>{label(k)}</dt>
            <dd>
              <Value value={v} depth={depth + 1} />
            </dd>
          </div>
        );
      })}
    </dl>
  );
}

export function AnswerBody({ value }: { value: unknown }) {
  if (value === null || value === undefined || value === "") return <p className="muted">No answer.</p>;
  if (typeof value === "number" || typeof value === "boolean") return <p className="answer-scalar">{String(value)}</p>;
  return <Value value={value} />;
}
