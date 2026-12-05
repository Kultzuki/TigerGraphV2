// The bi-temporal claim ledger for the LA 2028 source records: one lane per source, claims placed
// at their publication time, lineage edges between them, and an as-of scrubber that re-resolves
// which claim is authoritative, superseded, provisional or only repeated at that moment.
import { useEffect, useMemo, useRef, useState } from "react";
import { ledgerLive } from "../lib/api";
import { timeLabel } from "../lib/format";
import type { Claim, ClaimsData, LedgerSnapshot, Verdict } from "../lib/types";
import { Spinner } from "../components/Bits";

const DISPOSITION: Record<string, string> = {
  authoritative: "Authoritative",
  superseded: "Superseded",
  provisional: "Provisional",
  stale_repetition: "Stale repetition",
  reported_only: "Reported only",
  lower_tier: "Lower tier",
  non_establishing: "Non-establishing",
  unconfirmed_or_unavailable: "Unconfirmed",
  conflicting: "Conflicting",
  outside_valid_time: "Outside valid time",
  valid_time_unknown: "Valid time unknown",
  announced_future: "Announced, not yet in force",
  unpublished: "Not yet published",
};
const RELATIONS = ["supersedes", "repeats", "corroborates", "contradicts", "clarifies"];
const STATE_LABEL: Record<string, string> = {
  resolved: "Resolved",
  provisional: "Provisional",
  reported_only: "Reported only",
  conflicting: "Conflicting",
  unconfirmed_or_unavailable: "Unconfirmed",
  no_authoritative_evidence: "No authoritative evidence",
  no_applicable_claims: "No applicable claims",
  announced_future: "Announced, not yet in force",
};

const epoch = (iso: string) => {
  const t = Date.parse(iso);
  return Number.isNaN(t) ? 0 : t;
};

interface Props {
  data: ClaimsData | null;
  live: boolean;
  onFocusDocs: (docs: string[]) => void;
}

export function LedgerPage({ data, live, onFocusDocs }: Props) {
  const [eventDoc, setEventDoc] = useState<string | null>(null);
  const [step, setStep] = useState<number | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [liveSnap, setLiveSnap] = useState<{ index: number; snap: LedgerSnapshot } | null>(null);
  const [liveBusy, setLiveBusy] = useState(false);
  const [useLive, setUseLive] = useState(live);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => setUseLive(live), [live]);

  const event = useMemo(() => data?.events.find((e) => e.doc === eventDoc) ?? data?.events[0] ?? null, [data, eventDoc]);
  const snapshots = data?.snapshots ?? [];
  const last = snapshots.length;
  const index = step ?? last;

  // A recorded snapshot, replaced by the live resolution when the agent is running.
  const recorded: LedgerSnapshot | null = useMemo(() => {
    if (!data) return null;
    if (index >= last) {
      return {
        at: null,
        dispositions: Object.fromEntries(data.claims.map((c) => [c.claim_id, c.disposition])),
        verdicts: data.current.verdicts,
        notes: data.current.notes,
      };
    }
    return snapshots[index] ?? null;
  }, [data, index, last, snapshots]);
  const snapshot = useLive && liveSnap?.index === index ? liveSnap.snap : recorded;

  useEffect(() => {
    if (!useLive || !data) return;
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      setLiveBusy(true);
      const at = index >= last ? null : snapshots[index]?.at ?? null;
      ledgerLive(at)
        .then((snap) => setLiveSnap({ index, snap }))
        .catch(() => setUseLive(false))
        .finally(() => setLiveBusy(false));
    }, 260);
    return () => window.clearTimeout(timer.current);
  }, [useLive, index, last, snapshots, data]);

  const claims = useMemo(() => {
    if (!data || !event) return [] as Claim[];
    const ids = new Set(event.claim_ids);
    return data.claims.filter((c) => ids.has(c.claim_id)).sort((a, b) => epoch(a.published_at) - epoch(b.published_at));
  }, [data, event]);

  const lanes = useMemo(() => {
    const byDoc = new Map<string, { doc: string; source: string; tier: number; first: number }>();
    for (const c of claims) {
      const lane = byDoc.get(c.doc_id) ?? { doc: c.doc_id, source: c.source_name, tier: c.tier, first: epoch(c.published_at) };
      lane.tier = Math.max(lane.tier, Number(c.tier));
      lane.first = Math.min(lane.first, epoch(c.published_at));
      byDoc.set(c.doc_id, lane);
    }
    return [...byDoc.values()].sort((a, b) => b.tier - a.tier || a.first - b.first);
  }, [claims]);

  useEffect(() => {
    if (event) onFocusDocs([event.doc, ...lanes.map((l) => l.doc)]);
    setPicked(null);
    // Focus only when the event changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [event?.doc]);

  if (!data) {
    return (
      <div className="page">
        <div className="panel center-pad">
          <Spinner label="Loading the claim ledger…" />
        </div>
      </div>
    );
  }

  const atISO = index >= last ? null : snapshots[index]?.at ?? null;
  const atMs = atISO ? epoch(atISO) : Infinity;
  const times = claims.map((c) => epoch(c.published_at)).filter(Boolean);
  const t0 = Math.min(...times);
  const t1 = Math.max(...times);
  const span = Math.max(3_600_000, t1 - t0);
  const W = 880;
  const LEFT = 210;
  const RIGHT = 30;
  const LANE = 46;
  const H = lanes.length * LANE + 64;
  const x = (t: number) => LEFT + ((t - t0 + span * 0.04) / (span * 1.08)) * (W - LEFT - RIGHT);
  const laneIndex = new Map(lanes.map((l, i) => [l.doc, i]));
  const position = new Map<string, { x: number; y: number }>();
  const seen = new Map<string, number>();
  for (const c of claims) {
    const key = `${c.doc_id}:${c.published_at}`;
    const k = seen.get(key) ?? 0;
    seen.set(key, k + 1);
    position.set(c.claim_id, { x: x(epoch(c.published_at)) + k * 13, y: 40 + (laneIndex.get(c.doc_id) ?? 0) * LANE + LANE / 2 });
  }
  const ids = new Set(claims.map((c) => c.claim_id));
  const edges = data.edges.filter((e) => ids.has(e.source) && ids.has(e.target));
  const disp = (c: Claim) => (epoch(c.published_at) > atMs ? "unpublished" : snapshot?.dispositions[c.claim_id] ?? "unpublished");
  const docs = new Set(lanes.map((l) => l.doc));
  const verdicts = (snapshot?.verdicts ?? []).filter((v) => v.supporting_doc_ids?.some((d) => docs.has(d)));
  const notes = (snapshot?.notes ?? []).filter((n) => !n.startsWith("Authority order") && [...docs].some((d) => n.includes(d)));
  const ticks = Array.from({ length: 5 }, (_, i) => t0 - span * 0.04 + (span * 1.08 * i) / 4);
  const pickedClaim = claims.find((c) => c.claim_id === picked) ?? null;

  return (
    <div className="page ledger-page">
      <div className="page-head">
        <div>
          <div className="eyebrow">Bi-temporal claim ledger · {data.claims.length} claims from 39 LA 2028 source records</div>
          <h1>Which source to trust, and as of when</h1>
          <p className="lede">
            Each record's claims sit in its source's lane at the time it was published. Lineage edges come from the graph. Move the scrubber to see what the
            evidence established at that moment; the agent reads the same resolution through <code>get_claim_ledger</code>.
          </p>
        </div>
      </div>
      <div className="ledger-grid">
        <aside className="panel event-list">
          <div className="panel-head">
            <h3>Events</h3>
            <span className="dim">{data.events.length}</span>
          </div>
          <div className="event-scroll">
            {data.events.map((e) => (
              <button key={e.doc} type="button" className={`event-item${event?.doc === e.doc ? " is-on" : ""}`} onClick={() => setEventDoc(e.doc)} title={e.title}>
                <span>{e.label}</span>
                <span className="count">{e.claim_ids.length}</span>
              </button>
            ))}
          </div>
        </aside>

        <section className="panel timeline-panel">
          <div className="scrubber">
            <div className="scrubber-head">
              <span className="eyebrow">As of</span>
              <b>{atISO ? timeLabel(atISO) : "Now · every record"}</b>
              <span className="scrubber-mode">
                {liveBusy ? <Spinner /> : null}
                {useLive && liveSnap?.index === index ? (
                  <span className="ok-text">resolved live on TigerGraph{liveSnap.snap.ms ? ` · ${liveSnap.snap.ms} ms` : ""}</span>
                ) : (
                  <span className="dim">recorded resolution</span>
                )}
                {live && (
                  <label className="toggle">
                    <input type="checkbox" checked={useLive} onChange={(e) => setUseLive(e.target.checked)} /> live
                  </label>
                )}
              </span>
            </div>
            <input type="range" min={0} max={last} value={index} onChange={(e) => setStep(Number(e.target.value))} aria-label="As-of time" />
            <div className="scrubber-scale dim">
              <span>{timeLabel(snapshots[0]?.at)}</span>
              <span>now</span>
            </div>
          </div>

          <div className="timeline-scroll">
            <svg className="timeline" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Claims about ${event?.label ?? ""} over time`}>
              <defs>
                {RELATIONS.map((r) => (
                  <marker key={r} id={`arrow-${r}`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                    <path d="M0 0L10 5L0 10z" className={`rel-fill-${r}`} />
                  </marker>
                ))}
              </defs>
              {ticks.map((t, i) => (
                <g key={i} className="tick">
                  <line x1={x(t)} x2={x(t)} y1={28} y2={H - 10} />
                  <text x={x(t)} y={20} textAnchor="middle">
                    {new Date(t).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "UTC" })}
                  </text>
                </g>
              ))}
              {lanes.map((lane, i) => (
                <g key={lane.doc} className="lane">
                  <rect x={8} y={40 + i * LANE + 4} width={W - 16} height={LANE - 8} rx={10} />
                  <text x={20} y={40 + i * LANE + LANE / 2 - 3} className="lane-name">
                    {lane.source.length > 26 ? `${lane.source.slice(0, 25)}…` : lane.source}
                  </text>
                  <text x={20} y={40 + i * LANE + LANE / 2 + 12} className="lane-doc">
                    {lane.doc} · tier {lane.tier}
                  </text>
                </g>
              ))}
              {edges.map((e, i) => {
                const a = position.get(e.source);
                const b = position.get(e.target);
                if (!a || !b) return null;
                const mx = (a.x + b.x) / 2;
                const my = Math.min(a.y, b.y) - 18 - Math.abs(a.y - b.y) * 0.15;
                return <path key={i} className={`rel rel-${e.relation}`} d={`M${a.x} ${a.y} Q${mx} ${my} ${b.x} ${b.y}`} markerEnd={`url(#arrow-${e.relation})`} />;
              })}
              {Number.isFinite(atMs) && atMs >= t0 - span && <line className="asof" x1={x(atMs)} x2={x(atMs)} y1={30} y2={H - 6} />}
              {claims.map((c) => {
                const p = position.get(c.claim_id)!;
                const d = disp(c);
                return (
                  <g key={c.claim_id} className={`claim disp-${d}${picked === c.claim_id ? " is-on" : ""}`} onClick={() => setPicked(c.claim_id)} tabIndex={0} role="button" aria-label={c.claim_summary}>
                    <circle cx={p.x} cy={p.y} r={picked === c.claim_id ? 8.5 : 6.5} />
                    <title>
                      {c.claim_summary} — {DISPOSITION[d] ?? d}
                    </title>
                  </g>
                );
              })}
            </svg>
          </div>
          <div className="disp-legend">
            {["authoritative", "superseded", "provisional", "stale_repetition", "reported_only", "lower_tier", "non_establishing", "unconfirmed_or_unavailable", "conflicting", "unpublished"].map((d) => (
              <span key={d} className={`disp-key disp-${d}`}>
                <i />
                {DISPOSITION[d]}
              </span>
            ))}
            <span className="rel-keys">
              {RELATIONS.map((r) => (
                <span key={r} className={`rel-key rel-${r}`}>
                  {r}
                </span>
              ))}
            </span>
          </div>
        </section>

        <aside className="ledger-side">
          {pickedClaim ? (
            <div className="panel claim-card">
              <button type="button" className="close" onClick={() => setPicked(null)} aria-label="Close">
                ×
              </button>
              <div className="eyebrow">{pickedClaim.source_class.replace(/_/g, " ")} · tier {pickedClaim.tier}</div>
              <h3>{pickedClaim.claim_summary}</h3>
              <blockquote>“{pickedClaim.exact_quote}”</blockquote>
              <dl className="kv">
                <dt>Status at cursor</dt>
                <dd className={`disp-text disp-${disp(pickedClaim)}`}>{DISPOSITION[disp(pickedClaim)] ?? disp(pickedClaim)}</dd>
                <dt>Source</dt>
                <dd>
                  {pickedClaim.source_name} <span className="mono dim">{pickedClaim.doc_id}</span>
                </dd>
                <dt>Published</dt>
                <dd>{timeLabel(pickedClaim.published_at)}</dd>
                {pickedClaim.effective_from && (
                  <>
                    <dt>Effective</dt>
                    <dd>{timeLabel(pickedClaim.effective_from)}</dd>
                  </>
                )}
                <dt>Modality</dt>
                <dd>{pickedClaim.modality}</dd>
                <dt>Topic</dt>
                <dd>
                  {pickedClaim.topic_key}
                  {pickedClaim.population_scope ? ` · ${pickedClaim.population_scope}` : ""}
                </dd>
                {pickedClaim.value_text && (
                  <>
                    <dt>Value</dt>
                    <dd>{pickedClaim.value_text}</dd>
                  </>
                )}
              </dl>
              <button type="button" className="btn btn-ghost" onClick={() => onFocusDocs([pickedClaim.doc_id, ...pickedClaim.event_docs])}>
                Show on the graph
              </button>
            </div>
          ) : (
            <div className="panel">
              <div className="panel-head">
                <h3>Verdicts</h3>
                <span className="dim">{verdicts.length}</span>
              </div>
              {verdicts.length === 0 && <p className="dim">No topic for this event is settled by the records available at this time.</p>}
              <div className="verdicts">
                {verdicts.slice(0, 12).map((v, i) => (
                  <VerdictRow key={i} v={v} titles={data.titles} />
                ))}
              </div>
            </div>
          )}
          {notes.length > 0 && (
            <div className="panel notes">
              <div className="panel-head">
                <h3>Resolution notes</h3>
              </div>
              {notes.slice(0, 6).map((n, i) => (
                <p key={i}>{n}</p>
              ))}
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}

function VerdictRow({ v, titles }: { v: Verdict; titles: Record<string, string> }) {
  return (
    <div className={`verdict state-${v.state}`}>
      <div className="verdict-head">
        <span className="verdict-topic">
          {v.topic_key.replace(/_/g, " ")}
          {v.population_scope ? <span className="dim"> · {v.population_scope}</span> : null}
        </span>
        <span className={`state-chip state-${v.state}`}>{STATE_LABEL[v.state] ?? v.state}</span>
      </div>
      {v.value_text && <div className="verdict-value">{v.value_text}</div>}
      <div className="verdict-docs">
        {v.supporting_doc_ids.map((d) => (
          <span key={d} className="mono dim" title={titles[d]}>
            {d}
          </span>
        ))}
      </div>
    </div>
  );
}
