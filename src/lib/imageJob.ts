// The picture being made, kept outside React (like turns.ts for chats). The image engine keeps
// working when you leave the Images page; this store keeps its progress, preview and result, so
// coming back shows them instead of an empty page, and the sidebar can show that one is underway.
import { useCallback, useState, useSyncExternalStore } from "react";
import { api, errorText, type GalleryImage, type GenEvent, type GenRequest } from "./api";

export interface ImageJob {
  running: boolean;
  /** Stop was pressed; the picture ends within a few seconds. */
  stopping: boolean;
  progress: { label: string; value: number | null; elapsedMs: number } | null;
  /** Latest preview frame (data URL) while it's drawn. */
  preview: string | null;
  /** The finished picture, until the next one starts. */
  result: GalleryImage | null;
  error: string | null;
  /** When the current (or last) picture was started, for the live timer (ms since the epoch). */
  startedAt: number | null;
  /** How long the last one took in all, from Generate to finished (ms). */
  tookMs: number | null;
}

const STAGES: Record<string, string> = {
  queued: "Waiting…",
  waiting: "Waiting…",
  preparing: "Loading the image model…",
  conditioning: "Reading the description…",
  sampling: "Drawing",
  vae_decode: "Finishing the picture…",
  upscaling: "Upscaling…",
  encoding: "Saving…",
};

let state: ImageJob = { running: false, stopping: false, progress: null, preview: null, result: null, error: null, startedAt: null, tookMs: null };
const listeners = new Set<() => void>();
const finished = new Set<(img: GalleryImage) => void>();

function update(patch: Partial<ImageJob>) {
  state = { ...state, ...patch };
  listeners.forEach((l) => l());
}

function subscribe(l: () => void) {
  listeners.add(l);
  return () => listeners.delete(l);
}

/** The current picture's state; re-renders as it changes. */
export function useImageJob(): ImageJob {
  return useSyncExternalStore(subscribe, () => state);
}

/** Hears each finished picture (the gallery adds it). Returns the way to stop listening. */
export function onImageFinished(f: (img: GalleryImage) => void): () => void {
  finished.add(f);
  return () => finished.delete(f);
}

/** Forgets a finished picture (e.g. it was deleted from the gallery). */
export function forgetImageResult(id: string) {
  if (state.result?.id === id) update({ result: null });
}

function onEvent(e: GenEvent) {
  // Keep showing "Stopping…" until it has.
  if (state.stopping) return;
  if (e.type === "status") {
    update({ progress: { label: e.message, value: null, elapsedMs: 0 } });
    return;
  }
  const counted = e.total ? (e.completed ?? 0) / e.total : null;
  // A 2K/4K picture's second pass reports its own stages.
  const base = STAGES[e.stage] ?? (/hires/i.test(e.stage) ? "Adding detail at full size…" : /upscal/i.test(e.stage) ? "Enlarging…" : "Working…");
  const label = e.stage === "sampling" && e.total ? `${base}: step ${e.completed ?? 0} of ${e.total}` : base;
  update({ progress: { label, value: e.stage === "sampling" ? counted : null, elapsedMs: e.elapsedMs } });
  if (e.preview) update({ preview: e.preview });
}

// The Images page's form (description, seed, text, shape…), kept while the app is open, so leaving
// the page and coming back doesn't empty it.
const drafts = new Map<string, unknown>();

/** A form field of the Images page that keeps its value when you leave the page and come back. */
export function useDraft<T>(key: string, initial: T): [T, (value: T) => void] {
  const [value, setValue] = useState<T>(() => (drafts.has(key) ? (drafts.get(key) as T) : initial));
  const set = useCallback(
    (v: T) => {
      drafts.set(key, v);
      setValue(v);
    },
    [key],
  );
  return [value, set];
}

/** Starts a picture; it keeps going whichever page is open. One at a time. */
export async function startImage(request: GenRequest): Promise<void> {
  if (state.running) return;
  const startedAt = Date.now();
  update({
    running: true,
    stopping: false,
    error: null,
    preview: null,
    result: null,
    startedAt,
    tookMs: null,
    progress: { label: "Starting…", value: null, elapsedMs: 0 },
  });
  try {
    const img = await api.imagesGenerate(request, onEvent);
    update({ result: img });
    finished.forEach((f) => f(img));
  } catch (e) {
    // Stopped on purpose isn't an error.
    if (!state.stopping) update({ error: errorText(e) });
  } finally {
    update({ running: false, stopping: false, progress: null, preview: null, tookMs: Date.now() - startedAt });
  }
}

/** Stops the picture being made: sd-server cancels it, or is ended if it can't within seconds. */
export async function stopImage(): Promise<void> {
  if (!state.running || state.stopping) return;
  update({ stopping: true, progress: { label: "Stopping…", value: null, elapsedMs: 0 } });
  try {
    await api.imagesCancel();
  } catch (e) {
    update({ stopping: false, error: errorText(e) });
  }
}
