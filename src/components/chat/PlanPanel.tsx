import clsx from "clsx";
import { ChevronDown, Circle, CircleCheck, CircleDot, ListChecks, Loader2 } from "lucide-react";
import { useEffect, useState } from "react";
import { planProgress, type PlanStep } from "../../lib/plan";

/**
 * The agent's plan for a multi-step task, pinned above the message box: what it's going to do,
 * what it's doing now and what's done. Folds away once every step is done and the agent stopped.
 * `stale`: the agent answered without updating it, so it doesn't show where things stand.
 */
export function PlanPanel({ steps, running, stale = false }: { steps: PlanStep[]; running: boolean; stale?: boolean }) {
  const allDone = steps.every((s) => s.status === "done");
  const settled = allDone || stale;
  const [open, setOpen] = useState(!settled || running);
  // Open again when the agent picks the plan back up; fold it when it's finished.
  useEffect(() => {
    setOpen(!settled || running);
  }, [settled, running]);
  const current = stale ? undefined : steps.find((s) => s.status === "in_progress");

  return (
    <div className="overflow-hidden rounded-xl border border-line bg-panel">
      <button
        onClick={() => setOpen(!open)}
        className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs hover:bg-hover/50"
        title={open ? "Hide the plan" : "Show the plan"}
      >
        <ListChecks size={14} className="shrink-0 text-accent" />
        <span className="font-medium text-ink">Plan</span>
        <span className="text-muted">{planProgress(steps)}</span>
        {stale && <span className="text-faint">· not updated when the agent finished</span>}
        {!open && current && <span className="min-w-0 flex-1 truncate text-muted">· now: {current.step}</span>}
        <span className="flex-1" />
        <ChevronDown size={14} className={clsx("shrink-0 text-faint transition-transform", !open && "-rotate-90")} />
      </button>
      {open && (
        <ol className="max-h-52 space-y-1 overflow-y-auto border-t border-line px-3 py-2">
          {steps.map((s, i) => (
            <li key={i} className="flex items-start gap-2 text-[13px] leading-snug">
              <StepIcon status={s.status} running={running} stale={stale} />
              <span
                className={clsx(
                  s.status === "done" && "text-faint line-through decoration-faint/60",
                  s.status === "in_progress" && "font-medium text-ink",
                  s.status === "pending" && "text-muted",
                )}
              >
                {s.step}
              </span>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

function StepIcon({ status, running, stale }: { status: PlanStep["status"]; running: boolean; stale: boolean }) {
  const cls = "mt-0.5 shrink-0";
  if (status === "done") return <CircleCheck size={14} className={clsx(cls, "text-accent")} />;
  // Not kept up to date: an "in progress" mark would claim work that isn't going on.
  if (stale) return <Circle size={14} className={clsx(cls, "text-faint")} />;
  if (status === "in_progress") {
    // Spins only while the agent is working; a stopped run shows where it got to.
    return running ? (
      <Loader2 size={14} className={clsx(cls, "animate-spin text-accent")} />
    ) : (
      <CircleDot size={14} className={clsx(cls, "text-warn")} />
    );
  }
  return <Circle size={14} className={clsx(cls, "text-faint")} />;
}
