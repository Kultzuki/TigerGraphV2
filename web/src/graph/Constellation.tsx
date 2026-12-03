// The graph as a star map. Positions come precomputed from scripts/export_web_data.py (sports,
// films, officeholders and the LA 2028 source records as clusters), so the browser only draws:
// glow sprites for 4k+ nodes, edges batched by kind, a camera that eases between views, and a
// highlight layer for the documents an answer retrieved and cited.
import { forwardRef, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import type { GraphData } from "../lib/types";

export interface Insets {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

export interface Highlight {
  cited: Set<string>;
  retrieved: Set<string>;
}

export interface ConstellationHandle {
  focusDocs: (docs: Iterable<string>, opts?: { maxZoom?: number }) => void;
  focusDoc: (doc: string) => void;
  reset: () => void;
  nodeForDoc: (doc: string) => number | undefined;
}

interface Props {
  data: GraphData;
  highlight: Highlight | null;
  insets: Insets;
  theme: string;
  dimmed: boolean;
  selected: number | null;
  onSelect: (index: number | null) => void;
}

interface Camera {
  x: number;
  y: number;
  s: number;
}

interface Tween {
  from: Camera;
  to: Camera;
  start: number;
  duration: number;
}

const COLOR_VARS: Record<string, string> = {
  summer: "--node-summer",
  winter: "--node-winter",
  la28: "--node-la28",
  series: "--node-series",
  film: "--node-film",
  person: "--node-person",
  source: "--node-source",
  claim: "--node-claim",
  other: "--node-other",
};

const EDGE_STYLE: Record<string, { color: string; alpha: number; width: number; curve: number }> = {
  series: { color: "--edge-series", alpha: 0.12, width: 0.6, curve: 0 },
  about: { color: "--node-source", alpha: 0.16, width: 0.8, curve: 0.18 },
  source: { color: "--node-source", alpha: 0.28, width: 0.7, curve: 0 },
  succession: { color: "--node-person", alpha: 0.35, width: 0.8, curve: 0.25 },
  director: { color: "--node-film", alpha: 0.16, width: 0.7, curve: 0.3 },
  supersedes: { color: "--rel-supersedes", alpha: 0.8, width: 1.1, curve: 0.35 },
  repeats: { color: "--rel-repeats", alpha: 0.7, width: 1, curve: 0.35 },
  corroborates: { color: "--rel-corroborates", alpha: 0.7, width: 1, curve: 0.35 },
  contradicts: { color: "--rel-contradicts", alpha: 0.85, width: 1.2, curve: 0.35 },
  clarifies: { color: "--rel-clarifies", alpha: 0.6, width: 1, curve: 0.35 },
};

const MIN_ZOOM = 0.25;
const MAX_ZOOM = 42;
const CELL = 14;

function hexToRgb(value: string): [number, number, number] {
  const hex = value.trim().replace("#", "");
  const full = hex.length === 3 ? hex.split("").map((c) => c + c).join("") : hex.padEnd(6, "0");
  const n = Number.parseInt(full.slice(0, 6), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function makeSprite(color: string, core: string): HTMLCanvasElement {
  const size = 96;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const g = canvas.getContext("2d");
  if (!g) return canvas;
  const [r, gr, b] = hexToRgb(color);
  const c = (a: number) => `rgba(${r},${gr},${b},${a})`;
  const grad = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grad.addColorStop(0, core === "none" ? c(1) : core);
  grad.addColorStop(0.1, c(0.95));
  grad.addColorStop(0.22, c(0.42));
  grad.addColorStop(0.48, c(0.09));
  grad.addColorStop(1, c(0));
  g.fillStyle = grad;
  g.fillRect(0, 0, size, size);
  return canvas;
}

const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

export const Constellation = forwardRef<ConstellationHandle, Props>(function Constellation(
  { data, highlight, insets, theme, dimmed, selected, onSelect },
  ref,
) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const camera = useRef<Camera>({ x: 0, y: 0, s: 1 });
  const tween = useRef<Tween | null>(null);
  const size = useRef({ w: 1, h: 1, dpr: 1 });
  const hoverRef = useRef<number | null>(null);
  const [hover, setHover] = useState<{ i: number; x: number; y: number } | null>(null);
  const props = useRef({ highlight, insets, dimmed, selected });
  props.current = { highlight, insets, dimmed, selected };
  const fitted = useRef(false);

  // Static model built once per dataset.
  const model = useMemo(() => {
    const n = data.nodes.key.length;
    const kindName = data.nodes.k.map((k) => data.kinds[k] ?? "other");
    const colorKey = kindName.map((kind, i) => {
      if (kind !== "event") return kind;
      return data.groups[data.nodes.g[i] ?? 0]?.kind === "winter" ? "winter" : "summer";
    });
    const phase = new Float32Array(n);
    for (let i = 0; i < n; i += 1) phase[i] = ((i * 2654435761) % 1000) / 1000 * Math.PI * 2;
    const byDoc = new Map<string, number[]>();
    data.nodes.doc.forEach((doc, i) => {
      if (!doc) return;
      const list = byDoc.get(doc) ?? [];
      if (kindName[i] === "claim") list.push(i);
      else list.unshift(i);
      byDoc.set(doc, list);
    });
    const grid = new Map<string, number[]>();
    for (let i = 0; i < n; i += 1) {
      const key = `${Math.floor((data.nodes.x[i] ?? 0) / CELL)}:${Math.floor((data.nodes.y[i] ?? 0) / CELL)}`;
      const cell = grid.get(key) ?? [];
      cell.push(i);
      grid.set(key, cell);
    }
    const edgesByKind = new Map<string, number[]>();
    data.edges.k.forEach((k, e) => {
      const name = data.edge_kinds[k] ?? "series";
      const list = edgesByKind.get(name) ?? [];
      list.push(e);
      edgesByKind.set(name, list);
    });
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < n; i += 1) {
      const x = data.nodes.x[i] ?? 0;
      const y = data.nodes.y[i] ?? 0;
      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
    }
    return { n, kindName, colorKey, phase, byDoc, grid, edgesByKind, bounds: { minX, minY, maxX, maxY } };
  }, [data]);

  const sprites = useRef<Map<string, HTMLCanvasElement>>(new Map());
  const palette = useRef<{
    text: string;
    muted: string;
    accent: string;
    blend: GlobalCompositeOperation;
    font: string;
    plate: string;
    colors: Record<string, string>;
  }>({
    text: "#e8edf6",
    muted: "#8a94a8",
    accent: "#5ee6d0",
    blend: "lighter",
    font: "system-ui, sans-serif",
    plate: "rgba(4,7,14,0.72)",
    colors: {},
  });

  useEffect(() => {
    const computed = getComputedStyle(document.documentElement);
    const read = (name: string, fallback: string) => computed.getPropertyValue(name).trim() || fallback;
    const colors: Record<string, string> = {};
    for (const [key, cssVar] of Object.entries(COLOR_VARS)) {
      colors[key] = read(cssVar, "#9fb4ff");
      colors[cssVar] = colors[key];
    }
    for (const edge of Object.values(EDGE_STYLE)) colors[edge.color] = read(edge.color, "#8899aa");
    const core = read("--star-core", "rgba(255,255,255,0.95)");
    const map = new Map<string, HTMLCanvasElement>();
    for (const key of Object.keys(COLOR_VARS)) map.set(key, makeSprite(colors[key] ?? "#9fb4ff", core));
    sprites.current = map;
    palette.current = {
      text: read("--text", "#e8edf6"),
      muted: read("--muted", "#8a94a8"),
      accent: read("--accent", "#5ee6d0"),
      blend: (read("--graph-blend", "lighter") as GlobalCompositeOperation) || "lighter",
      font: read("--font-sans", "system-ui, sans-serif"),
      plate: read("--graph-plate", "rgba(4,7,14,0.72)"),
      colors,
    };
  }, [theme]);

  const fitBox = useCallback(
    (minX: number, minY: number, maxX: number, maxY: number, maxZoom = 7, duration = 1100) => {
      const { w, h } = size.current;
      const pad = 56;
      const { left, right, top, bottom } = props.current.insets;
      const freeW = Math.max(120, w - left - right - pad * 2);
      const freeH = Math.max(120, h - top - bottom - pad * 2);
      const bw = Math.max(12, maxX - minX);
      const bh = Math.max(12, maxY - minY);
      const s = Math.min(maxZoom, Math.max(MIN_ZOOM, Math.min(freeW / bw, freeH / bh)));
      const freeCx = left + pad + freeW / 2;
      const freeCy = top + pad + freeH / 2;
      const cx = (minX + maxX) / 2 - (freeCx - w / 2) / s;
      const cy = (minY + maxY) / 2 - (freeCy - h / 2) / s;
      tween.current = { from: { ...camera.current }, to: { x: cx, y: cy, s }, start: performance.now(), duration };
    },
    [],
  );

  const fitAll = useCallback(
    (duration = 1100) => {
      const b = model.bounds;
      fitBox(b.minX, b.minY, b.maxX, b.maxY, 3, duration);
    },
    [fitBox, model],
  );

  useImperativeHandle(
    ref,
    () => ({
      focusDocs(docs, opts) {
        let minX = Infinity;
        let minY = Infinity;
        let maxX = -Infinity;
        let maxY = -Infinity;
        let found = 0;
        for (const doc of docs) {
          const i = model.byDoc.get(doc)?.[0];
          if (i === undefined) continue;
          found += 1;
          const x = data.nodes.x[i] ?? 0;
          const y = data.nodes.y[i] ?? 0;
          minX = Math.min(minX, x);
          maxX = Math.max(maxX, x);
          minY = Math.min(minY, y);
          maxY = Math.max(maxY, y);
        }
        if (!found) return;
        fitBox(minX, minY, maxX, maxY, opts?.maxZoom ?? (found === 1 ? 9 : 6));
      },
      focusDoc(doc) {
        const i = model.byDoc.get(doc)?.[0];
        if (i === undefined) return;
        const x = data.nodes.x[i] ?? 0;
        const y = data.nodes.y[i] ?? 0;
        fitBox(x - 6, y - 6, x + 6, y + 6, 12, 900);
        onSelect(i);
      },
      reset() {
        fitAll();
      },
      nodeForDoc(doc) {
        return model.byDoc.get(doc)?.[0];
      },
    }),
    [data, fitAll, fitBox, model, onSelect],
  );

  // Resize and the first fit.
  useEffect(() => {
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    if (!wrap || !canvas) return;
    const observer = new ResizeObserver(() => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const w = wrap.clientWidth;
      const h = wrap.clientHeight;
      size.current = { w, h, dpr };
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      if (!fitted.current && w > 0) {
        fitted.current = true;
        const b = model.bounds;
        camera.current = { x: (b.minX + b.maxX) / 2, y: (b.minY + b.maxY) / 2, s: 0.35 };
        fitAll(1800);
      }
    });
    observer.observe(wrap);
    return () => observer.disconnect();
  }, [fitAll, model]);

  // Draw loop.
  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let raf = 0;
    const { x: X, y: Y, r: R, label: LABEL } = data.nodes;
    const { s: ES, t: ET } = data.edges;

    const draw = (now: number) => {
      raf = requestAnimationFrame(draw);
      if (document.hidden) return;
      const t = tween.current;
      if (t) {
        const p = Math.min(1, (now - t.start) / t.duration);
        const e = easeInOut(p);
        // Interpolate zoom in log space so wide moves feel even.
        const s = Math.exp(Math.log(t.from.s) + (Math.log(t.to.s) - Math.log(t.from.s)) * e);
        camera.current = { x: t.from.x + (t.to.x - t.from.x) * e, y: t.from.y + (t.to.y - t.from.y) * e, s };
        if (p >= 1) tween.current = null;
      }
      const { w, h, dpr } = size.current;
      const cam = camera.current;
      const { highlight: hl, dimmed: dim, selected: sel } = props.current;
      const pal = palette.current;
      const active = !!hl && (hl.cited.size > 0 || hl.retrieved.size > 0);
      const sx = (x: number) => (x - cam.x) * cam.s + w / 2;
      const sy = (y: number) => (y - cam.y) * cam.s + h / 2;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      ctx.globalCompositeOperation = "source-over";
      const fade = dim ? 0.38 : 1;

      // Cluster halos and labels.
      ctx.textAlign = "center";
      for (const g of data.groups) {
        const gx = sx(g.x);
        const gy = sy(g.y);
        const gr = g.r * cam.s;
        if (gx + gr < -40 || gx - gr > w + 40 || gy + gr < -40 || gy - gr > h + 40) continue;
        ctx.globalAlpha = 0.05 * fade;
        ctx.strokeStyle = pal.muted;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(gx, gy, gr + 4, 0, Math.PI * 2);
        ctx.stroke();
        if (cam.s < 2.4 && gr > 16) {
          ctx.globalAlpha = (active ? 0.28 : 0.55) * fade;
          ctx.fillStyle = pal.muted;
          ctx.font = `600 ${Math.max(9, Math.min(12, 9 + gr / 40))}px ${pal.font}`;
          ctx.fillText(g.label.toUpperCase(), gx, gy - gr - 9);
        }
      }

      // Edges by kind.
      const isOn = (i: number) => {
        if (!hl) return false;
        const doc = data.nodes.doc[i] ?? "";
        return hl.cited.has(doc) || hl.retrieved.has(doc);
      };
      for (const [kind, list] of model.edgesByKind) {
        const style = EDGE_STYLE[kind] ?? EDGE_STYLE.series!;
        if (kind === "series" && cam.s < 0.7) continue;
        ctx.strokeStyle = pal.colors[style.color] ?? pal.muted;
        ctx.lineWidth = style.width * Math.min(2.2, Math.max(0.6, Math.sqrt(cam.s)));
        ctx.globalAlpha = style.alpha * fade * (active ? 0.35 : 1);
        ctx.beginPath();
        for (const e of list) {
          const a = ES[e] ?? 0;
          const b = ET[e] ?? 0;
          const x1 = sx(X[a] ?? 0);
          const y1 = sy(Y[a] ?? 0);
          const x2 = sx(X[b] ?? 0);
          const y2 = sy(Y[b] ?? 0);
          if ((x1 < 0 && x2 < 0) || (x1 > w && x2 > w) || (y1 < 0 && y2 < 0) || (y1 > h && y2 > h)) continue;
          ctx.moveTo(x1, y1);
          if (style.curve) {
            const mx = (x1 + x2) / 2 - (y2 - y1) * style.curve;
            const my = (y1 + y2) / 2 + (x2 - x1) * style.curve;
            ctx.quadraticCurveTo(mx, my, x2, y2);
          } else ctx.lineTo(x2, y2);
        }
        ctx.stroke();
        if (active) {
          ctx.globalAlpha = Math.min(1, style.alpha * 2.4) * fade;
          ctx.lineWidth = style.width * 1.6;
          ctx.beginPath();
          for (const e of list) {
            const a = ES[e] ?? 0;
            const b = ET[e] ?? 0;
            if (!(isOn(a) && isOn(b))) continue;
            const x1 = sx(X[a] ?? 0);
            const y1 = sy(Y[a] ?? 0);
            const x2 = sx(X[b] ?? 0);
            const y2 = sy(Y[b] ?? 0);
            ctx.moveTo(x1, y1);
            if (style.curve) {
              const mx = (x1 + x2) / 2 - (y2 - y1) * style.curve;
              const my = (y1 + y2) / 2 + (x2 - x1) * style.curve;
              ctx.quadraticCurveTo(mx, my, x2, y2);
            } else ctx.lineTo(x2, y2);
          }
          ctx.stroke();
        }
      }

      // Nodes.
      ctx.globalCompositeOperation = pal.blend;
      const zoomScale = Math.min(5, Math.max(0.55, Math.pow(cam.s, 0.62)));
      const time = reduced ? 0 : now * 0.0011;
      const cited: number[] = [];
      for (let i = 0; i < model.n; i += 1) {
        const px = sx(X[i] ?? 0);
        const py = sy(Y[i] ?? 0);
        if (px < -30 || px > w + 30 || py < -30 || py > h + 30) continue;
        const doc = data.nodes.doc[i] ?? "";
        let alpha = reduced ? 0.86 : 0.74 + 0.22 * Math.sin(time + (model.phase[i] ?? 0));
        let boost = 1;
        if (active && hl) {
          if (hl.cited.has(doc)) {
            alpha = 1;
            boost = 2.3;
            if (model.kindName[i] !== "claim") cited.push(i);
          } else if (hl.retrieved.has(doc)) {
            alpha = 0.85;
            boost = 1.45;
          } else alpha *= 0.2;
        }
        const sprite = sprites.current.get(model.colorKey[i] ?? "other");
        if (!sprite) continue;
        const d = (R[i] ?? 1.4) * 6.2 * zoomScale * boost;
        ctx.globalAlpha = alpha * fade;
        ctx.drawImage(sprite, px - d / 2, py - d / 2, d, d);
      }

      // Cited rings, labels, selection.
      ctx.globalCompositeOperation = "source-over";
      const pulse = reduced ? 0.5 : (Math.sin(now * 0.004) + 1) / 2;
      ctx.textAlign = "left";
      ctx.font = `500 11.5px ${pal.font}`;
      cited.slice(0, 40).forEach((i, n) => {
        const px = sx(X[i] ?? 0);
        const py = sy(Y[i] ?? 0);
        const rr = (R[i] ?? 1.4) * zoomScale * 2.2 + 5 + pulse * 3;
        ctx.globalAlpha = (0.55 + 0.3 * pulse) * fade;
        ctx.strokeStyle = pal.accent;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(px, py, rr, 0, Math.PI * 2);
        ctx.stroke();
        // On narrow screens the panels stack over the graph; labels would show through them.
        if (n < 14 && cited.length <= 24 && window.innerWidth >= 760) {
          const text = (LABEL[i] ?? "").split(" – ").pop() ?? "";
          const label = text.length > 46 ? `${text.slice(0, 45)}…` : text;
          const tw = ctx.measureText(label).width;
          ctx.globalAlpha = 0.82 * fade;
          ctx.fillStyle = pal.plate;
          ctx.beginPath();
          ctx.roundRect(px + rr + 4, py - 9, tw + 12, 18, 9);
          ctx.fill();
          ctx.globalAlpha = fade;
          ctx.fillStyle = pal.text;
          ctx.fillText(label, px + rr + 10, py + 4);
        }
      });
      const focusIndex = sel ?? hoverRef.current;
      if (focusIndex !== null && focusIndex !== undefined) {
        const px = sx(X[focusIndex] ?? 0);
        const py = sy(Y[focusIndex] ?? 0);
        const rr = (R[focusIndex] ?? 1.4) * zoomScale * 2 + 7;
        ctx.globalAlpha = 0.9;
        ctx.strokeStyle = pal.text;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(px, py, rr, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(px - rr - 6, py);
        ctx.lineTo(px - rr - 1, py);
        ctx.moveTo(px + rr + 1, py);
        ctx.lineTo(px + rr + 6, py);
        ctx.moveTo(px, py - rr - 6);
        ctx.lineTo(px, py - rr - 1);
        ctx.moveTo(px, py + rr + 1);
        ctx.lineTo(px, py + rr + 6);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [data, model]);

  // Pointer interaction: drag to pan, wheel to zoom at the cursor, click to select.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let drag: { x: number; y: number; cx: number; cy: number; moved: boolean } | null = null;
    const toWorld = (px: number, py: number) => {
      const { w, h } = size.current;
      const cam = camera.current;
      return { x: (px - w / 2) / cam.s + cam.x, y: (py - h / 2) / cam.s + cam.y };
    };
    const nearest = (px: number, py: number): number | null => {
      const p = toWorld(px, py);
      const radius = Math.max(2.5, 9 / camera.current.s);
      const span = Math.ceil(radius / CELL);
      const gx = Math.floor(p.x / CELL);
      const gy = Math.floor(p.y / CELL);
      let best: number | null = null;
      let bestD = radius * radius;
      for (let dx = -span; dx <= span; dx += 1) {
        for (let dy = -span; dy <= span; dy += 1) {
          for (const i of model.grid.get(`${gx + dx}:${gy + dy}`) ?? []) {
            const ddx = (data.nodes.x[i] ?? 0) - p.x;
            const ddy = (data.nodes.y[i] ?? 0) - p.y;
            const d = ddx * ddx + ddy * ddy;
            if (d < bestD) {
              bestD = d;
              best = i;
            }
          }
        }
      }
      return best;
    };
    const local = (e: PointerEvent | WheelEvent) => {
      const rect = canvas.getBoundingClientRect();
      return { x: e.clientX - rect.left, y: e.clientY - rect.top };
    };
    const onDown = (e: PointerEvent) => {
      const p = local(e);
      drag = { x: p.x, y: p.y, cx: camera.current.x, cy: camera.current.y, moved: false };
      canvas.setPointerCapture(e.pointerId);
      tween.current = null;
    };
    const onMove = (e: PointerEvent) => {
      const p = local(e);
      if (drag) {
        const dx = p.x - drag.x;
        const dy = p.y - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
        camera.current = { ...camera.current, x: drag.cx - dx / camera.current.s, y: drag.cy - dy / camera.current.s };
        return;
      }
      const i = nearest(p.x, p.y);
      hoverRef.current = i;
      setHover(i === null ? null : { i, x: p.x, y: p.y });
      canvas.style.cursor = i === null ? "grab" : "pointer";
    };
    const onUp = (e: PointerEvent) => {
      const p = local(e);
      if (drag && !drag.moved) onSelect(nearest(p.x, p.y));
      drag = null;
      canvas.releasePointerCapture(e.pointerId);
    };
    const onLeave = () => {
      hoverRef.current = null;
      setHover(null);
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      tween.current = null;
      const p = local(e);
      const before = toWorld(p.x, p.y);
      const factor = Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0016));
      const s = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, camera.current.s * factor));
      const { w, h } = size.current;
      camera.current = { s, x: before.x - (p.x - w / 2) / s, y: before.y - (p.y - h / 2) / s };
    };
    const onDouble = () => fitAll(900);
    canvas.addEventListener("pointerdown", onDown);
    canvas.addEventListener("pointermove", onMove);
    canvas.addEventListener("pointerup", onUp);
    canvas.addEventListener("pointerleave", onLeave);
    canvas.addEventListener("wheel", onWheel, { passive: false });
    canvas.addEventListener("dblclick", onDouble);
    return () => {
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("pointerleave", onLeave);
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("dblclick", onDouble);
    };
  }, [data, fitAll, model, onSelect]);

  const tip = hover && hover.i !== selected ? hover : null;
  return (
    <div ref={wrapRef} className={`constellation${dimmed ? " is-dimmed" : ""}`}>
      <canvas ref={canvasRef} aria-label="Graph of the corpus: Olympic events by sport, films, officeholders and LA 2028 source records" />
      {tip && (
        <div className="graph-tip" style={{ left: tip.x + 14, top: tip.y + 14 }}>
          <div className="graph-tip-kind">{data.kinds[data.nodes.k[tip.i] ?? 0]}</div>
          <div className="graph-tip-label">{data.nodes.label[tip.i]}</div>
          <div className="graph-tip-sub">{data.nodes.sub[tip.i]}</div>
        </div>
      )}
    </div>
  );
});
