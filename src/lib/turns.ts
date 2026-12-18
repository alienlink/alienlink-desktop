// Live state of agent turns, kept outside React. Runs work in the backend and report through
// app-wide `agent-event` events, so a turn keeps streaming while the user switches pages or
// chats, and a reloaded window picks up runs that are still going.
import { listen } from "@tauri-apps/api/event";
import { useSyncExternalStore } from "react";
import { api, errorText, type AgentEvent } from "./api";
import type { FileAttachment } from "./files";
import type { Attachment } from "./images";

/** A message sent while the agent was working, shown until the agent picks it up. */
export interface QueuedMessage {
  text: string;
  images: Attachment[];
  files: FileAttachment[];
}

export interface PendingApproval {
  callId: string;
  name: string;
  arguments: string;
}

export interface TurnState {
  running: boolean;
  text: string;
  reasoning: string;
  status: string;
  approvals: PendingApproval[];
  /** Messages sent while the agent was working, not yet added to the conversation. */
  queued: QueuedMessage[];
  error: string | null;
  /** Bumped whenever the conversation on disk changed. */
  version: number;
}

const EMPTY: TurnState = {
  running: false,
  text: "",
  reasoning: "",
  status: "",
  approvals: [],
  queued: [],
  error: null,
  version: 0,
};

const turns = new Map<string, TurnState>();
const listeners = new Set<() => void>();
let globalVersion = 0;

function set(id: string, patch: Partial<TurnState> | ((t: TurnState) => Partial<TurnState>)) {
  const cur = turns.get(id) ?? EMPTY;
  const p = typeof patch === "function" ? patch(cur) : patch;
  turns.set(id, { ...cur, ...p });
  listeners.forEach((l) => l());
}

function subscribe(l: () => void) {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function useTurn(id: string | null): TurnState {
  return useSyncExternalStore(subscribe, () => (id ? turns.get(id) ?? EMPTY : EMPTY));
}

/** Changes on every sync from any chat; the sidebar uses it to refresh titles. */
export function useGlobalTurnVersion(): number {
  return useSyncExternalStore(subscribe, () => globalVersion);
}

function handle(id: string, e: AgentEvent) {
  switch (e.type) {
    case "status":
      set(id, { status: e.message, running: true });
      break;
    case "sync":
      globalVersion++;
      // A step was saved: what the status said before it ("Switching to Groq…") is over. The
      // next step says its own; a tool running shows in the Working list.
      set(id, (t) => ({ text: "", reasoning: "", status: "", version: t.version + 1 }));
      break;
    case "textDelta":
      set(id, (t) => ({ text: t.text + e.text, status: "", running: true }));
      break;
    case "reasoningDelta":
      set(id, (t) => ({ reasoning: t.reasoning + e.text, status: "", running: true }));
      break;
    case "toolApproval":
      set(id, (t) => ({ approvals: [...t.approvals, { callId: e.callId, name: e.name, arguments: e.arguments }] }));
      break;
    case "injected":
      set(id, (t) => ({ queued: t.queued.slice(e.count) }));
      break;
    case "done":
      set(id, { status: "" });
      break;
    case "error":
      set(id, { error: e.message, status: "" });
      break;
    case "finished":
      globalVersion++;
      // Messages queued for a repeating task's next round stay visible until it picks them up.
      set(id, (t) => ({ running: false, status: "", approvals: [], text: "", reasoning: "", version: t.version + 1 }));
      break;
  }
}

// One listener for every run in the app, set up when this module loads. Runs already going
// (after a window reload) are picked up from the backend.
listen<{ conversationId: string; event: AgentEvent }>("agent-event", (e) => handle(e.payload.conversationId, e.payload.event));
api
  .listRuns()
  .then((runs) => {
    for (const r of runs) {
      if (r.status === "running" || r.status === "waiting") {
        set(r.conversationId, (t) => ({
          running: true,
          status: t.status || r.activity,
          approvals: t.approvals.length ? t.approvals : r.approvals,
        }));
      }
    }
  })
  .catch(() => {});

const toInput = (images: Attachment[]) => images.map(({ mime, data }) => ({ mime, data }));
const toFiles = (files: FileAttachment[]) => files.map(({ name, text }) => ({ name, text }));

const starting = (id: string) =>
  set(id, { running: true, text: "", reasoning: "", status: "Thinking…", approvals: [], queued: [], error: null });

const failedToStart = (id: string) => (err: unknown) => set(id, { running: false, status: "", error: errorText(err) });

export function startTurn(id: string, text: string, images: Attachment[] = [], files: FileAttachment[] = []) {
  starting(id);
  api.sendMessage(id, text, toInput(images), toFiles(files)).catch(failedToStart(id));
}

/** Runs the agent again from user message `index`; with `text`, that message is edited first. */
export function rerunFrom(id: string, index: number, text?: string) {
  starting(id);
  api.rerunFrom(id, index, text).catch(failedToStart(id));
}

/** Sends a message: adds it to the agent's work if it's running (or a repeating task waiting
 *  for its next round), without interrupting it; otherwise starts a turn. */
export async function sendMessage(id: string, text: string, images: Attachment[] = [], files: FileAttachment[] = []) {
  const entry: QueuedMessage = { text, images, files };
  const running = turns.get(id)?.running;
  if (running) set(id, (s) => ({ queued: [...s.queued, entry] }));
  let accepted = false;
  try {
    accepted = await api.queueMessage(id, text, toInput(images), toFiles(files));
  } catch {
    accepted = false;
  }
  if (accepted) {
    if (!running) set(id, (s) => ({ queued: [...s.queued, entry] }));
    return;
  }
  // Nothing is running (or the turn ended just before the message arrived): start a new turn.
  set(id, (s) => ({ queued: s.queued.filter((q) => q !== entry) }));
  startTurn(id, text, images, files);
}

export function stopTurn(id: string) {
  api.cancelTurn(id);
}

/** Allows or denies a tool call. A deny can say why; the agent sees the reason. */
export function resolveApproval(id: string, callId: string, approved: boolean, reason?: string) {
  api.resolveApproval(callId, approved, reason);
  set(id, (t) => ({ approvals: t.approvals.filter((a) => a.callId !== callId) }));
}

export function clearError(id: string) {
  set(id, { error: null });
}
