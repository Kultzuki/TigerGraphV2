// Renders an answer value: prose with light markdown (paragraphs, bullets, **bold**, `code`),
// a list of records as a table, or a record as a definition list. Never injects HTML.
import type { ReactNode } from "react";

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

function Prose({ text }: { text: string }) {
  const blocks: ReactNode[] = [];
  let list: string[] = [];
  let ordered = false;
  const flush = () => {
    if (!list.length) return;
    const items = list.map((item, i) => <li key={i}>{inline(item)}</li>);
    blocks.push(ordered ? <ol key={blocks.length}>{items}</ol> : <ul key={blocks.length}>{items}</ul>);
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

function cell(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (Array.isArray(value)) return value.map(cell).join(", ");
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function Records({ rows }: { rows: Record<string, unknown>[] }) {
  const columns = [...new Set(rows.flatMap((row) => Object.keys(row)))].slice(0, 7);
  return (
    <div className="table-scroll">
      <table className="answer-table">
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c}>{c.replace(/_/g, " ")}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {columns.map((c) => (
                <td key={c}>{cell(row[c])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function AnswerBody({ value }: { value: unknown }) {
  if (value === null || value === undefined || value === "") return <p className="muted">No answer.</p>;
  if (typeof value === "string") return <Prose text={value} />;
  if (typeof value === "number" || typeof value === "boolean") return <p className="answer-scalar">{String(value)}</p>;
  if (Array.isArray(value)) {
    if (value.every((v) => v && typeof v === "object" && !Array.isArray(v))) return <Records rows={value as Record<string, unknown>[]} />;
    return (
      <ul>
        {value.map((v, i) => (
          <li key={i}>{cell(v)}</li>
        ))}
      </ul>
    );
  }
  const record = value as Record<string, unknown>;
  const nested = Object.values(record).find((v) => Array.isArray(v) && v.every((x) => x && typeof x === "object"));
  return (
    <div className="answer-record">
      <dl>
        {Object.entries(record)
          .filter(([, v]) => v !== nested)
          .map(([k, v]) => (
            <div key={k}>
              <dt>{k.replace(/_/g, " ")}</dt>
              <dd>{cell(v)}</dd>
            </div>
          ))}
      </dl>
      {Array.isArray(nested) && <Records rows={nested as Record<string, unknown>[]} />}
    </div>
  );
}
