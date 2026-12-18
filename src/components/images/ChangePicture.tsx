// Changing a finished picture (or one from the computer): it becomes the starting point instead of
// noise. How much changes is the "strength"; painting over part of it changes only that part.
import { Brush, Eraser, X } from "lucide-react";
import { useEffect, useRef, useState, type PointerEvent, type RefObject } from "react";
import { Select } from "../ui";

/** The picture being changed: from the gallery, or opened from the computer. */
export type ChangeSource =
  | { kind: "gallery"; id: string; url: string; width: number; height: number }
  | { kind: "file"; url: string; width: number; height: number; name: string };

/** How much to change, as sd-server's strength (the share of the picture redrawn). The fast
 *  models pull a picture back to itself below about 0.7: measured 15 Dec 2026, Z-Image changed
 *  almost nothing at 0.5 (average pixel difference 3), added blue stripes keeping the layout at
 *  0.7 (16), and drew a new picture at 0.95 (48). Keep in step with `change_strength` in images.rs. */
export const CHANGE_AMOUNTS = [
  { id: "detail", label: "Add detail", strength: 0.5, about: "Keeps the picture and sharpens it, adding finer detail." },
  { id: "small", label: "Small changes", strength: 0.7, about: "Keeps the layout and colours; the things you describe change." },
  { id: "big", label: "Bigger changes", strength: 0.82, about: "Keeps the rough layout; much can change." },
  { id: "redraw", label: "Redraw", strength: 0.95, about: "Only the rough shapes and colours stay. Best for a painted area." },
];

/** Sizes a picture can be made bigger to (long side); only the ones above its own are offered. */
const BIGGER_SIDES = [
  { long: 768, label: "Quick" },
  { long: 1024, label: "Standard" },
  { long: 1536, label: "Large" },
  { long: 2560, label: "2K" },
  { long: 3840, label: "4K" },
];

/** How much new detail "Make bigger" adds, as strength (higher than for other models: the fast
 *  ones change little below 0.5). Keep 0.55 in step with BIGGER_STRENGTH. */
export const BIGGER_DETAIL = [
  { id: "close", label: "Stay close", strength: 0.45, about: "Sharper at the new size, with little new detail." },
  { id: "detail", label: "Add detail", strength: 0.55, about: "New fine detail (hair, texture, small things); the picture stays the same." },
  { id: "more", label: "More new detail", strength: 0.65, about: "Richer detail; small things may change." },
];

/** The bigger sizes for a w×h picture, shape kept, sides multiples of 16 (as `bigger_size` in images.rs). */
export function biggerOptions(w: number, h: number) {
  return BIGGER_SIDES.filter((s) => s.long > Math.max(w, h)).map((s) => {
    const scale = s.long / Math.max(w, h);
    const side = (x: number) => Math.max(16, Math.round((x * scale) / 16) * 16);
    return { ...s, w: side(w), h: side(h) };
  });
}

/** "Make bigger": the picture, the new size and how much new detail. */
export function BiggerPanel({
  source,
  longSide,
  onLongSide,
  detail,
  onDetail,
  onCancel,
}: {
  source: ChangeSource;
  longSide: number;
  onLongSide: (long: number) => void;
  detail: string;
  onDetail: (id: string) => void;
  onCancel: () => void;
}) {
  const options = biggerOptions(source.width, source.height);
  const chosen = BIGGER_DETAIL.find((d) => d.id === detail) ?? BIGGER_DETAIL[1];
  return (
    <div className="space-y-2 rounded-lg border border-line bg-raised/50 p-2">
      <div className="flex items-center justify-between gap-2">
        <p className="truncate text-xs font-medium">
          Making bigger: {source.kind === "file" ? source.name : "a picture from the gallery"}
          <span className="font-normal text-faint"> · now {source.width}×{source.height}</span>
        </p>
        <button onClick={onCancel} className="flex shrink-0 items-center gap-1 text-xs text-faint hover:text-ink" title="Make a new picture instead">
          <X size={12} /> New picture instead
        </button>
      </div>
      <img src={source.url} alt="The picture to make bigger" className="mx-auto block max-h-56 max-w-full rounded" draggable={false} />
      {options.length === 0 ? (
        <p className="text-xs text-warn">This picture is already as big as AlienLink makes them (4K).</p>
      ) : (
        <div className="grid grid-cols-2 gap-2">
          <div className="space-y-1">
            <span className="text-xs font-medium text-muted">New size</span>
            <Select value={longSide} onChange={(e) => onLongSide(Number(e.target.value))} title="The new size, shape kept">
              {options.map((o) => (
                <option key={o.long} value={o.long}>
                  {o.label} · {o.w}×{o.h}
                </option>
              ))}
            </Select>
          </div>
          <div className="space-y-1">
            <span className="text-xs font-medium text-muted">New detail</span>
            <Select value={chosen.id} onChange={(e) => onDetail(e.target.value)} title={chosen.about}>
              {BIGGER_DETAIL.map((d) => (
                <option key={d.id} value={d.id} title={d.about}>
                  {d.label}
                </option>
              ))}
            </Select>
          </div>
        </div>
      )}
      <p className="text-xs text-faint">
        {chosen.about} Not just stretched: it's enlarged, then redrawn at the new size, so new detail is drawn in.
        {longSide >= 2560 && " 2K and 4K take a long time on a laptop GPU, and the chat model is unloaded meanwhile."}
      </p>
    </div>
  );
}

const BRUSHES = [
  { id: "small", label: "Small brush", share: 0.02 },
  { id: "medium", label: "Medium brush", share: 0.045 },
  { id: "large", label: "Large brush", share: 0.09 },
];

/** Reads an image file as a data URL with its size. */
export function readPictureFile(file: File): Promise<{ url: string; width: number; height: number }> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("Couldn't read that file."));
    reader.onload = () => {
      const url = String(reader.result);
      const img = new Image();
      img.onload = () => resolve({ url, width: img.naturalWidth, height: img.naturalHeight });
      img.onerror = () => reject(new Error("That file isn't a picture AlienLink can read (use PNG, JPEG or WebP)."));
      img.src = url;
    };
    reader.readAsDataURL(file);
  });
}

/** The painted area as sd-server wants it: a PNG, white where to redraw, black elsewhere, with a
 *  soft edge so the change blends in. Null when nothing is painted (the whole picture changes). */
export function exportMask(canvas: HTMLCanvasElement | null): string | null {
  if (!canvas) return null;
  const { width: w, height: h } = canvas;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const pixels = ctx.getImageData(0, 0, w, h).data;
  let painted = false;
  for (let i = 3; i < pixels.length; i += 4) {
    if (pixels[i] > 0) {
      painted = true;
      break;
    }
  }
  if (!painted) return null;
  // The strokes in white…
  const white = document.createElement("canvas");
  white.width = w;
  white.height = h;
  const wc = white.getContext("2d")!;
  wc.drawImage(canvas, 0, 0);
  wc.globalCompositeOperation = "source-in";
  wc.fillStyle = "#fff";
  wc.fillRect(0, 0, w, h);
  // …on black, softened at the edge.
  const out = document.createElement("canvas");
  out.width = w;
  out.height = h;
  const oc = out.getContext("2d")!;
  oc.fillStyle = "#000";
  oc.fillRect(0, 0, w, h);
  oc.filter = `blur(${Math.max(2, Math.round(w / 200))}px)`;
  oc.drawImage(white, 0, 0);
  return out.toDataURL("image/png");
}

/** The picture being changed, with a brush to paint the part to change. */
export function ChangePanel({
  source,
  amount,
  onAmount,
  maskRef,
  onCancel,
}: {
  source: ChangeSource;
  amount: string;
  onAmount: (id: string) => void;
  maskRef: RefObject<HTMLCanvasElement | null>;
  onCancel: () => void;
}) {
  const [brush, setBrush] = useState("medium");
  const [painted, setPainted] = useState(false);
  const last = useRef<{ x: number; y: number } | null>(null);
  // A new picture starts unpainted.
  useEffect(() => setPainted(false), [source.url]);

  const radius = (BRUSHES.find((b) => b.id === brush)?.share ?? 0.045) * Math.max(source.width, source.height);
  const at = (e: PointerEvent<HTMLCanvasElement>) => {
    const c = e.currentTarget;
    const r = c.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * c.width, y: ((e.clientY - r.top) / r.height) * c.height };
  };
  const paint = (from: { x: number; y: number }, to: { x: number; y: number }) => {
    const ctx = maskRef.current?.getContext("2d");
    if (!ctx) return;
    ctx.strokeStyle = ctx.fillStyle = "rgb(255, 64, 64)";
    ctx.lineWidth = radius * 2;
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(to.x, to.y, radius, 0, Math.PI * 2);
    ctx.fill();
    setPainted(true);
  };
  const clear = () => {
    const c = maskRef.current;
    c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
    setPainted(false);
  };
  const chosen = CHANGE_AMOUNTS.find((a) => a.id === amount) ?? CHANGE_AMOUNTS[1];

  return (
    <div className="space-y-2 rounded-lg border border-line bg-raised/50 p-2">
      <div className="flex items-center justify-between gap-2">
        <p className="truncate text-xs font-medium">
          Changing {source.kind === "file" ? source.name : "a picture from the gallery"}
          <span className="font-normal text-faint"> · {source.width}×{source.height}</span>
        </p>
        <button onClick={onCancel} className="flex shrink-0 items-center gap-1 text-xs text-faint hover:text-ink" title="Make a new picture instead">
          <X size={12} /> New picture instead
        </button>
      </div>
      <div className="relative mx-auto w-fit max-w-full touch-none select-none">
        <img src={source.url} alt="The picture to change" className="block max-h-72 max-w-full rounded" draggable={false} />
        <canvas
          ref={maskRef}
          width={source.width}
          height={source.height}
          className="absolute inset-0 h-full w-full cursor-crosshair rounded opacity-50"
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            const p = at(e);
            last.current = p;
            paint(p, p);
          }}
          onPointerMove={(e) => {
            if (!last.current) return;
            const p = at(e);
            paint(last.current, p);
            last.current = p;
          }}
          onPointerUp={() => (last.current = null)}
          onPointerCancel={() => (last.current = null)}
        />
      </div>
      <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
        <Brush size={13} className="shrink-0" />
        <span>{painted ? "Only the painted part changes." : "Paint over the part to change, or leave it to change the whole picture."}</span>
        <div className="ml-auto flex items-center gap-1.5">
          <Select value={brush} onChange={(e) => setBrush(e.target.value)} title="Brush size" className="h-7 w-auto py-0 text-xs">
            {BRUSHES.map((b) => (
              <option key={b.id} value={b.id}>
                {b.label}
              </option>
            ))}
          </Select>
          {painted && (
            <button onClick={clear} className="flex items-center gap-1 rounded px-1.5 py-1 hover:bg-raised hover:text-ink" title="Remove the painting">
              <Eraser size={12} /> Clear
            </button>
          )}
        </div>
      </div>
      <div className="space-y-1">
        <span className="text-xs font-medium text-muted">How much to change</span>
        <Select value={chosen.id} onChange={(e) => onAmount(e.target.value)} title={chosen.about}>
          {CHANGE_AMOUNTS.map((a) => (
            <option key={a.id} value={a.id} title={a.about}>
              {a.label}
            </option>
          ))}
        </Select>
        <p className="text-xs text-faint">{chosen.about}</p>
      </div>
    </div>
  );
}
