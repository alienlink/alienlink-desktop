import clsx from "clsx";
import { ChevronDown, CircleCheck, Loader2, Timer, XCircle } from "lucide-react";
import { useEffect, useState } from "react";
import type { Message } from "../../lib/api";
import { formatElapsed } from "../../lib/format";
import { narrate, parseArgs } from "./ToolCallCard";

interface Step {
  label: string;
  state: "done" | "failed" | "running";
  ms: number;
}

/**
 * The steps of the reply being worked on, with how long each took and a running timer on the
 * current one, built from the chat's messages since the user's last one. Shown while the agent
 * works, whether or not the model writes a plan (small models answering a short question rarely
 * do), so a long wait shows where its time goes.
 */
export function stepsOf(turn: Message[], startedAt: number, running: boolean, status: string, writing: boolean, now: number): Step[] {
  const steps: Step[] = [];
  let t = startedAt;
  for (const m of turn) {
    if (m.role !== "assistant") continue;
    const begun = m.stats?.startedAt ?? t;
    const calls = m.toolCalls ?? [];
    steps.push({
      label: calls.length ? (m.reasoning ? "Thought about the next step" : "Chose the next step") : "Wrote the reply",
      state: "done",
      ms: m.createdAt - begun,
    });
    t = m.createdAt;
    for (const c of calls) {
      const result = turn.find((r) => r.role === "tool" && r.toolCallId === c.id);
      // In plain words with how it went: "Searched for "…" · 8 results", "Read wttr.in · got it".
      const story = narrate(c.name, parseArgs(c.arguments), result);
      const label = story.note ? `${story.label} · ${story.note}` : story.label;
      if (result) {
        steps.push({ label, state: story.failed ? "failed" : "done", ms: result.createdAt - t });
        t = result.createdAt;
      } else if (running) {
        steps.push({ label, state: "running", ms: now - t });
        return steps;
      }
    }
  }
  if (running) {
    steps.push({ label: writing ? "Writing" : status || "Thinking…", state: "running", ms: now - t });
  }
  return steps;
}

export function StepsPanel({
  turn,
  startedAt,
  running,
  status,
  writing,
}: {
  /** The chat's messages since the user's last one. */
  turn: Message[];
  /** When the user's last message was sent. */
  startedAt: number;
  running: boolean;
  /** What the agent says it's doing ("Loading model…", "Thinking…"). */
  status: string;
  /** Reply text is arriving. */
  writing: boolean;
}) {
  const [now, setNow] = useState(Date.now());
  const [open, setOpen] = useState(true);
  useEffect(() => {
    if (!running) return;
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [running]);
  const steps = stepsOf(turn, startedAt, running, status, writing, now);
  const current = steps.find((s) => s.state === "running");

  return (
    <div className="overflow-hidden rounded-xl border border-line bg-panel">
      <button
        onClick={() => setOpen(!open)}
        className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs hover:bg-hover/50"
        title={open ? "Hide the steps" : "Show the steps"}
      >
        <Timer size={14} className="shrink-0 text-accent" />
        <span className="font-medium text-ink">Working</span>
        <span className="tabular-nums text-muted">{formatElapsed(now - startedAt)}</span>
        {!open && current && <span className="min-w-0 flex-1 truncate text-muted">· {current.label}</span>}
        <span className="flex-1" />
        <ChevronDown size={14} className={clsx("shrink-0 text-faint transition-transform", !open && "-rotate-90")} />
      </button>
      {open && (
        <ol className="max-h-48 space-y-1 overflow-y-auto border-t border-line px-3 py-2">
          {steps.map((s, i) => (
            <li key={i} className="flex items-center gap-2 text-[13px] leading-snug">
              {s.state === "done" ? (
                <CircleCheck size={14} className="shrink-0 text-accent" />
              ) : s.state === "failed" ? (
                <XCircle size={14} className="shrink-0 text-danger" />
              ) : (
                <Loader2 size={14} className="shrink-0 animate-spin text-accent" />
              )}
              <span className={clsx("min-w-0 flex-1 truncate", s.state === "running" ? "font-medium text-ink" : "text-muted")}>
                {s.label}
              </span>
              <span className="shrink-0 tabular-nums text-xs text-faint">{formatElapsed(s.ms)}</span>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
