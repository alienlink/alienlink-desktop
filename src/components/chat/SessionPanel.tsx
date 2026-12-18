import { listen } from "@tauri-apps/api/event";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import clsx from "clsx";
import { Check, ChevronDown, ChevronRight, FilePlus2, FilePen, Loader2, Square, SquareTerminal, X } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import type { View } from "../../App";
import { api, type Conversation, type McpServerStatus, type TaskInfo } from "../../lib/api";
import { useApp } from "../../lib/app-context";
import { StatusDot } from "../ui";

function tokens(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}K`;
  return String(n);
}

function duration(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${s % 60}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}

/** A collapsible section with a title, a right-side summary, and an optional title action. */
function Section({
  title,
  summary,
  onTitle,
  defaultOpen = true,
  children,
}: {
  title: string;
  summary?: ReactNode;
  onTitle?: () => void;
  defaultOpen?: boolean;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section className="border-b border-line px-4 py-3">
      <div className="flex items-center gap-1.5">
        <button onClick={() => setOpen(!open)} className="flex items-center gap-1.5 text-sm font-semibold text-ink">
          {open ? <ChevronDown size={14} className="text-faint" /> : <ChevronRight size={14} className="text-faint" />}
          {title}
        </button>
        {onTitle && (
          <button onClick={onTitle} className="text-faint hover:text-ink" title={`Open ${title}`}>
            <ChevronRight size={14} />
          </button>
        )}
        <div className="flex-1" />
        <div className="text-xs text-muted">{summary}</div>
      </div>
      {open && <div className="mt-2.5">{children}</div>}
    </section>
  );
}

// ---------- Instructions ----------

function InstructionsSection({ conv }: { conv: Conversation }) {
  const [text, setText] = useState(conv.instructions ?? "");
  const [saved, setSaved] = useState<"saved" | "saving" | null>(null);
  const [files, setFiles] = useState<string[]>([]);
  const focused = useRef(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Follow the stored value (other windows, a new chat) unless the user is typing.
  useEffect(() => {
    if (!focused.current) setText(conv.instructions ?? "");
  }, [conv.id, conv.instructions]);
  useEffect(() => {
    if (conv.workspace) api.projectInstructionFiles(conv.workspace).then(setFiles).catch(() => setFiles([]));
    else setFiles([]);
  }, [conv.workspace]);

  const save = (value: string) => {
    if (timer.current) clearTimeout(timer.current);
    setSaved("saving");
    timer.current = setTimeout(() => {
      api
        .updateConversation(conv.id, { instructions: value })
        .then(() => setSaved("saved"))
        .catch(() => setSaved(null));
    }, 600);
  };

  return (
    <Section title="Instructions" summary={saved === "saving" ? "Saving…" : saved === "saved" ? "Saved" : text.trim() ? "Set" : "None"}>
      <textarea
        value={text}
        rows={4}
        onFocus={() => (focused.current = true)}
        onBlur={() => (focused.current = false)}
        onChange={(e) => {
          setText(e.target.value);
          save(e.target.value);
        }}
        placeholder="Standing instructions for this chat, e.g. “Answer in French”, “Don't touch the tests”, “Use TypeScript strict mode”."
        className="w-full resize-y rounded-md border border-line bg-bg px-2.5 py-2 text-xs leading-relaxed outline-none focus:border-accent/60"
      />
      <p className="mt-1.5 text-[11px] text-faint">
        Added to the agent's own instructions. A working agent follows changes from its next step.
      </p>
      {files.length > 0 && (
        <p className="mt-1 text-[11px] text-faint">
          Also following from the workspace: <span className="font-mono text-muted">{files.join(", ")}</span>
        </p>
      )}
    </Section>
  );
}

// ---------- Task notes ----------

/** A repeating task's working memory: written by the agent each round, editable here. */
function TaskNotesSection({ conv }: { conv: Conversation }) {
  const [text, setText] = useState(conv.notes ?? "");
  const [saved, setSaved] = useState<"saved" | "saving" | null>(null);
  const focused = useRef(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => {
    if (!focused.current) setText(conv.notes ?? "");
  }, [conv.id, conv.notes]);
  const save = (value: string) => {
    if (timer.current) clearTimeout(timer.current);
    setSaved("saving");
    timer.current = setTimeout(() => {
      api
        .updateConversation(conv.id, { notes: value })
        .then(() => setSaved("saved"))
        .catch(() => setSaved(null));
    }, 600);
  };
  return (
    <Section title="Task notes" summary={saved === "saving" ? "Saving…" : saved === "saved" ? "Saved" : text.trim() ? "Set" : "None yet"}>
      <textarea
        value={text}
        rows={6}
        onFocus={() => (focused.current = true)}
        onBlur={() => (focused.current = false)}
        onChange={(e) => {
          setText(e.target.value);
          save(e.target.value);
        }}
        placeholder="The agent saves here how it gets the data (source, URL, how to read it) and its running state, so later rounds don't start from scratch."
        className="w-full resize-y rounded-md border border-line bg-bg px-2.5 py-2 font-mono text-[11px] leading-relaxed outline-none focus:border-accent/60"
      />
      <p className="mt-1.5 text-[11px] text-faint">Every round starts from these notes. Edit them to correct a source or the agent's state.</p>
    </Section>
  );
}

// ---------- Context ----------

const PARTS = [
  { key: "messages", label: "Messages", color: "bg-sky-500" },
  { key: "tools", label: "Built-in tools", color: "bg-orange-500" },
  { key: "mcpTools", label: "MCP tools", color: "bg-emerald-500" },
  { key: "systemPrompt", label: "System prompt", color: "bg-zinc-400" },
] as const;

function ContextSection({ conv }: { conv: Conversation | null }) {
  const { engine } = useApp();
  const c = conv?.context;
  const nCtx = c?.nCtx || engine?.nCtx || 0;
  if (!c || !nCtx) {
    return (
      <Section title="Context" summary={nCtx ? `${tokens(nCtx)} window` : undefined}>
        <p className="text-xs text-faint">Send a message to see how much of the model's context window this chat uses.</p>
      </Section>
    );
  }
  const used = c.messages + c.tools + c.mcpTools + c.systemPrompt;
  const free = Math.max(0, nCtx - used);
  const pct = (n: number) => `${((n / nCtx) * 100).toFixed(1)}%`;
  return (
    <Section
      title="Context"
      summary={
        <span>
          <span className={clsx(used / nCtx > 0.85 ? "text-warn" : "text-ink")}>{Math.round((used / nCtx) * 100)}% used</span> ·{" "}
          {tokens(used)} / {tokens(nCtx)}
        </span>
      }
    >
      <div className="mb-3 flex h-1.5 w-full overflow-hidden rounded-full bg-line">
        {PARTS.map((p) => (
          <div key={p.key} className={p.color} style={{ width: pct(c[p.key]) }} />
        ))}
      </div>
      <div className="space-y-1.5 text-xs">
        {PARTS.map((p) => (
          <div key={p.key} className="flex items-center gap-2">
            <span className={clsx("h-2.5 w-2.5 shrink-0 rounded-sm", p.color)} />
            <span className="flex-1 text-muted">{p.label}</span>
            <span className="w-14 text-right tabular-nums text-ink">{tokens(c[p.key])}</span>
            <span className="w-12 text-right tabular-nums text-faint">{pct(c[p.key])}</span>
          </div>
        ))}
        <div className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 shrink-0 rounded-sm bg-line" />
          <span className="flex-1 text-muted">Free space</span>
          <span className="w-14 text-right tabular-nums text-ink">{tokens(free)}</span>
          <span className="w-12 text-right tabular-nums text-faint">{pct(free)}</span>
        </div>
      </div>
      {(c.trimmed || !c.exact) && (
        <p className="mt-2.5 text-[11px] text-faint">
          {c.trimmed && "Older messages were shortened to fit. "}
          {!c.exact && "Sizes are estimated."}
        </p>
      )}
    </Section>
  );
}

// ---------- Connectors ----------

function ConnectorsSection({ onNavigate }: { onNavigate: (v: View) => void }) {
  const [servers, setServers] = useState<McpServerStatus[]>([]);
  useEffect(() => {
    const load = () => api.mcpStatus().then(setServers).catch(() => {});
    load();
    const t = setInterval(load, 4000);
    return () => clearInterval(t);
  }, []);
  const connected = servers.filter((s) => s.status === "connected").length;
  return (
    <Section
      title="Connectors"
      onTitle={() => onNavigate({ page: "connectors" })}
      summary={servers.length ? `${connected} connected` : "none"}
      defaultOpen={false}
    >
      {servers.length === 0 && <p className="text-xs text-faint">No connectors yet. Add Blender, GIMP and more on the Connectors page.</p>}
      <div className="space-y-1.5">
        {servers.map((s) => (
          <div key={s.name} className="flex items-center gap-2 text-xs">
            <StatusDot status={s.status} />
            <span className="flex-1 truncate text-ink">{s.name}</span>
            <span className="truncate text-faint" title={s.error ?? undefined}>
              {s.status === "connected" ? `${s.tools.length} tools` : s.status === "error" ? "error" : s.status}
            </span>
          </div>
        ))}
      </div>
    </Section>
  );
}

// ---------- Outputs ----------

function OutputsSection({ conv, onShowChanges }: { conv: Conversation; onShowChanges: () => void }) {
  const latest = new Map<string, { created: boolean; reverted: boolean }>();
  for (const ch of conv.changes) {
    const prev = latest.get(ch.path);
    latest.set(ch.path, { created: prev?.created ?? ch.before === null, reverted: ch.reverted });
  }
  const files = [...latest.entries()].filter(([, v]) => !v.reverted);
  const reveal = (rel: string) => {
    if (!conv.workspace) return;
    const sep = conv.workspace.includes("\\") ? "\\" : "/";
    revealItemInDir(`${conv.workspace}${sep}${rel.split("/").join(sep)}`).catch(() => {});
  };
  return (
    <Section title="Outputs" summary={files.length} onTitle={files.length ? onShowChanges : undefined}>
      {files.length === 0 && <p className="text-xs text-faint">Files the agent creates or edits in this chat show up here.</p>}
      <div className="space-y-0.5">
        {files.map(([path, v]) => (
          <button
            key={path}
            onClick={() => reveal(path)}
            title="Show in folder"
            className="flex w-full items-center gap-2 rounded-md px-1.5 py-1 text-left text-xs hover:bg-hover"
          >
            {v.created ? <FilePlus2 size={13} className="shrink-0 text-accent" /> : <FilePen size={13} className="shrink-0 text-muted" />}
            <span className="flex-1 truncate font-mono text-ink">{path}</span>
            <span className="shrink-0 text-faint">{v.created ? "new" : "edited"}</span>
          </button>
        ))}
      </div>
    </Section>
  );
}

// ---------- Background tasks ----------

function TaskRow({ task, now }: { task: TaskInfo; now: number }) {
  const [open, setOpen] = useState(false);
  const [output, setOutput] = useState("");
  const pre = useRef<HTMLPreElement>(null);
  const running = task.status === "running";

  useEffect(() => {
    if (!open) return;
    const load = () => api.taskOutput(task.id).then(setOutput).catch(() => {});
    load();
    if (!running) return;
    const t = setInterval(load, 1000);
    return () => clearInterval(t);
  }, [open, running, task.id]);
  useEffect(() => {
    if (pre.current) pre.current.scrollTop = pre.current.scrollHeight;
  }, [output]);

  return (
    <div className="rounded-md">
      <div className="flex items-center gap-2 rounded-md px-1.5 py-1 hover:bg-hover">
        <button onClick={() => setOpen(!open)} className="flex min-w-0 flex-1 items-center gap-2 text-left text-xs">
          <SquareTerminal size={14} className="shrink-0 text-muted" />
          <span className="flex-1 truncate font-mono text-ink" title={task.command}>
            {task.command}
          </span>
          <span className="shrink-0 tabular-nums text-faint">{duration((task.endedAt ?? now) - task.startedAt)}</span>
        </button>
        {running ? (
          <button onClick={() => api.stopTask(task.id)} title="Stop task" className="shrink-0 rounded p-0.5 text-muted hover:bg-raised hover:text-ink">
            <Square size={11} fill="currentColor" />
          </button>
        ) : task.status === "done" ? (
          <Check size={13} className="shrink-0 text-accent" />
        ) : (
          <span title={task.status === "failed" ? `Exit code ${task.exitCode}` : "Stopped"}>
            <X size={13} className={clsx("shrink-0", task.status === "failed" ? "text-danger" : "text-faint")} />
          </span>
        )}
      </div>
      {open && (
        <pre ref={pre} className="mx-1.5 mb-1.5 mt-1 max-h-56 overflow-auto whitespace-pre-wrap rounded-md bg-bg p-2 font-mono text-[11px] leading-relaxed text-muted">
          {output || (running ? "Waiting for output…" : "No output.")}
        </pre>
      )}
    </div>
  );
}

/** Tasks of one chat, or of every chat when `conversationId` is null (new-chat screen). */
function TasksSection({ conversationId }: { conversationId: string | null }) {
  const [tasks, setTasks] = useState<TaskInfo[]>([]);
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const load = () => api.listTasks(conversationId).then(setTasks).catch(() => {});
    load();
    const un = listen<TaskInfo>("task-update", (e) => (conversationId === null || e.payload.conversationId === conversationId) && load());
    return () => {
      un.then((f) => f());
    };
  }, [conversationId]);
  const running = tasks.filter((t) => t.status === "running");
  useEffect(() => {
    if (!running.length) return;
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [running.length]);
  const finished = tasks.filter((t) => t.status === "done").length;
  const failed = tasks.filter((t) => t.status === "failed").length;

  return (
    <Section
      title={conversationId ? "Background tasks" : "Background tasks (all chats)"}
      summary={running.length ? <span className="flex items-center gap-1"><Loader2 size={11} className="animate-spin" /> {running.length} running</span> : tasks.length || undefined}
    >
      {tasks.length === 0 && (
        <p className="text-xs text-faint">Long-running commands an agent starts in the background (dev servers, builds, watchers) show up here.</p>
      )}
      <div className="space-y-0.5">
        {tasks.map((t) => (
          <TaskRow key={t.id} task={t} now={now} />
        ))}
      </div>
      {tasks.length > running.length && (
        <div className="mt-2 flex gap-3 px-1.5 text-[11px]">
          <span className="text-faint">{finished} finished</span>
          {failed > 0 && <span className="text-danger">{failed} failed</span>}
        </div>
      )}
    </Section>
  );
}

// ---------- panel ----------

export function SessionPanel({
  conv,
  onNavigate,
  onShowChanges,
  onClose,
}: {
  /** The open chat, or null on the new-chat screen. */
  conv: Conversation | null;
  onNavigate: (v: View) => void;
  onShowChanges: () => void;
  onClose: () => void;
}) {
  return (
    <aside className="flex w-[340px] shrink-0 flex-col border-l border-line bg-panel">
      <div className="flex h-12 shrink-0 items-center px-4">
        <span className="text-sm font-medium">Session</span>
        <div className="flex-1" />
        <button onClick={onClose} className="rounded-md p-1 text-faint hover:bg-hover hover:text-ink" title="Close">
          <X size={15} />
        </button>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto border-t border-line">
        {conv?.schedule && <TaskNotesSection conv={conv} />}
        {conv && <InstructionsSection conv={conv} />}
        <ContextSection conv={conv} />
        <ConnectorsSection onNavigate={onNavigate} />
        {conv && <OutputsSection conv={conv} onShowChanges={onShowChanges} />}
        <TasksSection conversationId={conv?.id ?? null} />
      </div>
    </aside>
  );
}
