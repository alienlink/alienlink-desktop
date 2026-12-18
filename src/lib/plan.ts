import type { Message } from "./api";

/** One step of an agent's plan (the `update_plan` tool). */
export interface PlanStep {
  step: string;
  status: "pending" | "in_progress" | "done";
}

const STATUS: Record<string, PlanStep["status"]> = {
  pending: "pending",
  todo: "pending",
  to_do: "pending",
  not_started: "pending",
  waiting: "pending",
  in_progress: "in_progress",
  inprogress: "in_progress",
  active: "in_progress",
  doing: "in_progress",
  current: "in_progress",
  started: "in_progress",
  working: "in_progress",
  done: "done",
  completed: "done",
  complete: "done",
  finished: "done",
  ok: "done",
};

/**
 * Reads `update_plan`'s arguments the way the backend does (`parse_plan` in `tools.rs`):
 * "completed" or "in progress" for a status, `content` for `step`, a bare string for a pending
 * step. Null when it can't be read (the backend then refused it, and the agent tries again).
 */
export function parsePlan(raw: string): PlanStep[] | null {
  let args: unknown;
  try {
    args = JSON.parse(raw || "{}");
  } catch {
    return null;
  }
  const a = args as { steps?: unknown; plan?: unknown } | null;
  const list = Array.isArray(a?.steps) ? a.steps : Array.isArray(a?.plan) ? a.plan : null;
  if (!list || list.length === 0) return null;
  const steps: PlanStep[] = [];
  for (const s of list) {
    if (typeof s === "string") {
      if (!s.trim()) return null;
      steps.push({ step: s.trim(), status: "pending" });
      continue;
    }
    const o = (s ?? {}) as Record<string, unknown>;
    const text = ["step", "content", "title", "text"].map((k) => o[k]).find((v) => typeof v === "string") as string | undefined;
    const raw = typeof o.status === "string" ? o.status : "pending";
    const status = STATUS[raw.trim().toLowerCase().replace(/[ -]/g, "_")];
    if (!text?.trim() || !status) return null;
    steps.push({ step: text.trim(), status });
  }
  return steps;
}

/**
 * The agent's latest plan in a chat, from its last `update_plan` call that worked (or is still
 * running), and the index of the message that holds it.
 */
export function latestPlan(messages: Message[]): { steps: PlanStep[]; index: number } | null {
  for (let i = messages.length - 1; i >= 0; i--) {
    const calls = messages[i].toolCalls ?? [];
    for (let j = calls.length - 1; j >= 0; j--) {
      const c = calls[j];
      if (c.name !== "update_plan") continue;
      const result = messages.find((m) => m.role === "tool" && m.toolCallId === c.id);
      if (result && result.toolStatus !== "ok") continue;
      const steps = parsePlan(c.arguments);
      if (steps) return { steps, index: i };
    }
  }
  return null;
}

/**
 * The agent gave its final answer after this plan without marking every step done: the plan no
 * longer says where things stand (small models often forget to update it).
 */
export function planIsStale(messages: Message[], plan: { steps: PlanStep[]; index: number }): boolean {
  if (plan.steps.every((s) => s.status === "done")) return false;
  return messages.slice(plan.index + 1).some((m) => m.role === "assistant" && !m.toolCalls?.length && m.content.trim() !== "");
}

/** "2 of 5 done" */
export function planProgress(steps: PlanStep[]): string {
  return `${steps.filter((s) => s.status === "done").length} of ${steps.length} done`;
}
