// Agent runs for the control center: the backend's run registry, kept live from `run-update`
// events. Like turns.ts it lives outside React, so it survives page changes, and a reloaded
// window gets the current list from the backend.
import { listen } from "@tauri-apps/api/event";
import { useSyncExternalStore } from "react";
import { api, type RunInfo, type Schedule } from "./api";

const runs = new Map<string, RunInfo>();
const listeners = new Set<() => void>();
let snapshot: RunInfo[] = [];

function changed() {
  snapshot = [...runs.values()].sort((a, b) => b.startedAt - a.startedAt);
  listeners.forEach((l) => l());
}

listen<RunInfo>("run-update", (e) => {
  runs.set(e.payload.conversationId, e.payload);
  changed();
});

api
  .listRuns()
  .then((list) => {
    for (const r of list) if (!runs.has(r.conversationId)) runs.set(r.conversationId, r);
    changed();
  })
  .catch(() => {});

/** Takes finished runs off the Recent list (the chats stay); see `api.dismissRuns`. */
export async function dismissRuns(conversationIds: string[]): Promise<void> {
  const removed = await api.dismissRuns(conversationIds);
  for (const id of removed) runs.delete(id);
  changed();
}

/** Runs of this session, newest first. */
export function useRuns(): RunInfo[] {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => snapshot,
  );
}

/** Running, waiting for the user, or a repeating task between rounds. */
export const isActive = (r: Pick<RunInfo, "status">) => r.status === "running" || r.status === "waiting" || r.status === "idle";

/** The live run of a conversation, if any. */
export function useRun(conversationId: string | null): RunInfo | undefined {
  const all = useRuns();
  return conversationId ? all.find((r) => r.conversationId === conversationId) : undefined;
}

/** "every 10 s", "every 5 min", "every 1 h". */
/** Shortest interval a repeating task can have (matches the backend's minimum). */
export const MIN_REPEAT_SECS = 5;

const UNIT_SECS: Record<string, number> = { s: 1, sec: 1, secs: 1, second: 1, seconds: 1, m: 60, min: 60, mins: 60, minute: 60, minutes: 60, h: 3600, hr: 3600, hrs: 3600, hour: 3600, hours: 3600 };

/**
 * The repeat interval a task's text asks for, in seconds: "every 15 seconds", "each 5 sec",
 * "every 2 minutes", "every minute", "every 10s". Null when the text doesn't say. Never less than
 * {@link MIN_REPEAT_SECS}.
 */
export function parseEvery(text: string): number | null {
  const t = text.toLowerCase();
  const n = t.match(/\b(?:every|each)\s+(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)\b/);
  if (n) return Math.max(MIN_REPEAT_SECS, Math.round(Number(n[1]) * UNIT_SECS[n[2]]));
  const one = t.match(/\b(?:every|each)\s+(?:single\s+)?(second|minute|hour)\b/);
  if (one) return Math.max(MIN_REPEAT_SECS, UNIT_SECS[one[1]]);
  return null;
}

/** A length of time, e.g. "45s", "12m 5s", "3h 20m", "2d 4h". */
export function span(ms: number) {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${s % 60}s`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ${m % 60}m`;
  return `${Math.floor(h / 24)}d ${h % 24}h`;
}

/**
 * How long a repeating task has been going, and how that splits into working (running rounds) and
 * idle (waiting between rounds), counting the current round or wait up to `now`. `total` is
 * the time since the task started while it's live; for a finished task, working + idle.
 */
export function taskTimes(run: RunInfo | undefined, sched: Schedule | null | undefined, now: number) {
  const working = run?.status === "running" || run?.status === "waiting";
  const busy = (run ? run.busyMs : (sched?.busyMs ?? 0)) + (working && run ? now - run.startedAt : 0);
  const idle = (run ? run.idleMs : (sched?.idleMs ?? 0)) + (run?.status === "idle" && run.idleSince ? now - run.idleSince : 0);
  const started = run?.taskStartedAt ?? (sched?.startedAt || null);
  const live = working || run?.status === "idle";
  return { total: live && started ? Math.max(now - started, busy + idle) : busy + idle, busy, idle, live };
}

export function everyLabel(secs: number) {
  if (secs % 3600 === 0) return `every ${secs / 3600} h`;
  if (secs % 60 === 0) return `every ${secs / 60} min`;
  return `every ${secs} s`;
}
