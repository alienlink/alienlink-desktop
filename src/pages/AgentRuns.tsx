// The Agents control center: start an agent on a task (once, or repeating every N seconds),
// see every run (needs you / active / recent), and steer runs without opening their chat:
// allow or deny tool calls, add instructions, run the next round now, stop, retry.
import { open } from "@tauri-apps/plugin-dialog";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import clsx from "clsx";
import {
  CheckCircle2,
  CircleSlash,
  Clock,
  FastForward,
  FileText,
  FolderOpen,
  ListOrdered,
  Loader2,
  MessageSquare,
  NotebookPen,
  Play,
  Repeat,
  RotateCcw,
  Send,
  ShieldAlert,
  Square,
  Trash2,
  XCircle,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type { View } from "../App";
import { Button, Card, Input, Select, TextArea } from "../components/ui";
import { api, errorText, type ChatMode, type Effort, type RoundResult, type RunApproval, type RunInfo, type RunRecord } from "../lib/api";
import { useApp } from "../lib/app-context";
import { isMac } from "../lib/platform";
import { parseEvery, span, taskTimes } from "../lib/runs";
import { relativeTime } from "../lib/format";
import { dismissRuns, everyLabel, isActive, useRuns } from "../lib/runs";
import { rerunFrom, resolveApproval, sendMessage, startTurn, stopTurn } from "../lib/turns";

const MODES: { id: ChatMode; label: string }[] = [
  { id: "ask", label: "Ask before changes" },
  { id: "acceptEdits", label: "Accept file edits" },
  { id: "plan", label: "Plan only" },
  { id: "auto", label: "Auto (no asking)" },
];

const REPEATS: { id: string; label: string; secs: number | null }[] = [
  { id: "once", label: "Run once", secs: null },
  { id: "10", label: "Every 10 seconds", secs: 10 },
  { id: "30", label: "Every 30 seconds", secs: 30 },
  { id: "60", label: "Every minute", secs: 60 },
  { id: "300", label: "Every 5 minutes", secs: 300 },
  { id: "900", label: "Every 15 minutes", secs: 900 },
  { id: "3600", label: "Every hour", secs: 3600 },
  { id: "custom", label: "Every … seconds", secs: null },
];

/** "2m 14s", "1h 5m". */
function duration(ms: number) {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${s % 60}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}

function useNow(active: boolean) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (!active) return;
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [active]);
  return now;
}

const folderName = (p: string | null) => (p ? p.split(/[\\/]/).filter(Boolean).pop() : null);

/** Markdown reduced to plain text for short previews ("**Round 6**" → "Round 6"). */
const plain = (md: string) =>
  md
    .replace(/\*\*(.+?)\*\*/g, "$1")
    .replace(/__(.+?)__/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
const clock = (ms: number) => new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

function Stats({ r }: { r: { steps: number; toolCalls: number; filesChanged: number; queued?: number; rounds?: number } }) {
  const parts = [
    r.rounds ? `${r.rounds} round${r.rounds === 1 ? "" : "s"}` : null,
    `${r.steps} step${r.steps === 1 ? "" : "s"}${r.rounds ? " this round" : ""}`,
    `${r.toolCalls} tool call${r.toolCalls === 1 ? "" : "s"}`,
    r.filesChanged ? `${r.filesChanged} file${r.filesChanged === 1 ? "" : "s"} changed` : null,
    r.queued ? `${r.queued} instruction${r.queued === 1 ? "" : "s"} waiting` : null,
  ].filter(Boolean);
  return <span>{parts.join(" · ")}</span>;
}

// ---------- start a run ----------

function NewRun() {
  const { agents, refreshConversations } = useApp();
  const [agentId, setAgentId] = useState("");
  const [workspace, setWorkspace] = useState<string | null>(null);
  const [task, setTask] = useState("");
  const [mode, setMode] = useState<ChatMode>("ask");
  const [repeat, setRepeat] = useState("once");
  const [customSecs, setCustomSecs] = useState("20");
  // Until the user picks a Repeat option themselves, it follows the task text ("every 15 seconds").
  const [repeatChosen, setRepeatChosen] = useState(false);
  const textEvery = parseEvery(task);
  useEffect(() => {
    if (repeatChosen) return;
    if (!textEvery) return setRepeat("once");
    const preset = REPEATS.find((r) => r.secs === textEvery);
    setRepeat(preset ? preset.id : "custom");
    if (!preset) setCustomSecs(String(textEvery));
  }, [textEvery, repeatChosen]);
  const [thinking, setThinking] = useState<Effort | "auto">("auto");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const agent = agents.find((a) => a.id === agentId) ?? agents.find((a) => a.id === "coder") ?? agents[0];

  useEffect(() => {
    if (agent) setMode(agent.autoApprove ? "auto" : "ask");
  }, [agent?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const needsFolder = !!agent?.tools.some((t) => t === "files" || t === "shell" || t === "apps");
  const interval = repeat === "custom" ? Math.max(5, Number(customSecs) || 0) : (REPEATS.find((r) => r.id === repeat)?.secs ?? null);
  // Auto: thinking off for tasks that repeat within a minute (it often takes longer than the
  // interval), the model's default otherwise.
  const effort: Effort = thinking === "auto" ? (interval && interval <= 60 ? "off" : "default") : thinking;

  const start = async () => {
    if (!agent || !task.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const conv = await api.createConversation({ agentId: agent.id, workspace, mode, effort, modelId: null });
      if (interval) await api.startTask(conv.id, task.trim(), interval);
      else startTurn(conv.id, task.trim());
      await refreshConversations();
      setTask("");
      setRepeatChosen(false);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card className="space-y-3 p-4">
      <div className="flex items-center gap-2">
        <Play size={15} className="text-accent" />
        <h2 className="text-sm font-semibold">Start an agent</h2>
        <span className="text-xs text-faint">It works in the background; follow it below or open its chat.</span>
      </div>
      <TextArea
        rows={3}
        value={task}
        onChange={(e) => setTask(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
            e.preventDefault();
            start();
          }
        }}
        placeholder={
          interval
            ? "What should the agent do each round? For example: check the CPU and memory use, compare with the last round and flag anything unusual"
            : "What should the agent do? For example: find why the tests fail in this project and fix it"
        }
      />
      <div className="flex flex-wrap items-center gap-2">
        <div className="w-32">
          <Select value={agent?.id ?? ""} onChange={(e) => setAgentId(e.target.value)} title="Agent">
            {agents.map((a) => (
              <option key={a.id} value={a.id}>
                {a.name}
              </option>
            ))}
          </Select>
        </div>
        <Button
          size="sm"
          onClick={async () => {
            const d = await open({ directory: true, title: "Choose the agent's workspace folder" });
            if (typeof d === "string") setWorkspace(d);
          }}
          title={workspace ?? "The folder the agent may read and change"}
        >
          <FolderOpen size={13} /> {folderName(workspace) ?? "Workspace…"}
        </Button>
        <div className="w-40">
          <Select value={mode} onChange={(e) => setMode(e.target.value as ChatMode)} title="Permissions">
            {MODES.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </Select>
        </div>
        <div className="w-40">
          <Select
            value={repeat}
            onChange={(e) => {
              setRepeat(e.target.value);
              setRepeatChosen(true);
            }}
            title="Run once, or repeat until stopped"
          >
            {REPEATS.map((r) => (
              <option key={r.id} value={r.id}>
                {r.label}
              </option>
            ))}
          </Select>
        </div>
        {repeat === "custom" && (
          <div className="w-24">
            <Input value={customSecs} onChange={(e) => setCustomSecs(e.target.value.replace(/[^0-9]/g, ""))} title="Seconds between rounds (at least 5)" />
          </div>
        )}
        <div className="w-44">
          <Select value={thinking} onChange={(e) => setThinking(e.target.value as Effort | "auto")} title="How much the model thinks before answering">
            <option value="auto">Thinking: auto{effort === "off" ? " (off)" : ""}</option>
            <option value="off">Thinking: off (fastest)</option>
            <option value="low">Thinking: low</option>
            <option value="default">Thinking: model default</option>
            <option value="high">Thinking: high (slowest)</option>
          </Select>
        </div>
        <div className="ml-auto">
          <Button variant="primary" disabled={busy || !task.trim() || !agent} onClick={start}>
            {busy ? <Loader2 size={14} className="animate-spin" /> : interval ? <Repeat size={14} /> : <Play size={14} />} Start
          </Button>
        </div>
      </div>
      {interval && (
        <p className="text-xs text-faint">
          {!repeatChosen && textEvery && "Repeat set from your text. "}A round starts {everyLabel(interval)}; each one finishes completely first, and if it takes longer, the next starts right after it.
          It runs until you stop it or the agent reports the task complete. Each round's result is saved here and appended to{" "}
          {workspace ? "agent-results.md in the workspace" : "a results file"}.
          {effort === "off" && " Thinking is off so rounds stay quick; you can change it in the chat at any time."}
          {isMac && " While it runs, AlienLink keeps the Mac from going to sleep when idle (closing the lid still sleeps it)."}
          {mode === "ask" && " In “Ask before changes” it waits for you at every command or edit; choose Auto for hands-off runs."}
        </p>
      )}
      {needsFolder && !workspace && (
        <p className="text-xs text-faint">{agent?.name} works on files: choose a workspace folder so it can read and change them.</p>
      )}
      {error && <p className="text-sm text-danger">{error}</p>}
    </Card>
  );
}

// ---------- round results ----------

function Results({ conversationId, rounds, file }: { conversationId: string; rounds: number; file: string | null }) {
  const [list, setList] = useState<RoundResult[] | null>(null);
  useEffect(() => {
    api.taskResults(conversationId).then(setList).catch(() => setList([]));
  }, [conversationId, rounds]);
  return (
    <div className="space-y-2 rounded-lg border border-line bg-bg p-2.5">
      <div className="flex items-center gap-2 text-xs">
        <span className="font-medium text-ink">Results</span>
        {file && (
          <button
            onClick={() => revealItemInDir(file).catch(() => {})}
            className="ml-auto flex items-center gap-1 text-faint hover:text-ink"
            title={file}
          >
            <FileText size={12} /> {file.split(/[\\/]/).pop()} · {isMac ? "Show in Finder" : "Show in folder"}
          </button>
        )}
      </div>
      {!list && <Loader2 size={14} className="animate-spin text-muted" />}
      {list?.length === 0 && <p className="text-xs text-faint">No results yet.</p>}
      <div className="max-h-80 space-y-2 overflow-y-auto">
        {[...(list ?? [])].reverse().map((r) => (
          <div key={`${r.round}-${r.at}`} className="border-t border-line pt-2 first:border-0 first:pt-0">
            <div className="text-[11px] text-faint">
              Round {r.round} · {clock(r.at)}
              {r.failed && <span className="text-danger"> · failed</span>}
            </div>
            <div className={clsx("whitespace-pre-wrap text-xs", r.failed ? "text-danger" : "text-muted")}>{plain(r.text)}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ---------- task timers ----------

/** "Running 2h 14m · working 1h 5m · idle 1h 9m" for a repeating task. */
function TaskTimes({ total, busy, idle, live }: { total: number; busy: number; idle: number; live: boolean }) {
  if (total <= 0) return null;
  const share = (ms: number) => (busy + idle > 0 ? ` (${Math.round((ms / (busy + idle)) * 100)}%)` : "");
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5 text-xs text-faint">
      <span className="flex items-center gap-1" title={live ? "Time since the task started" : "Working plus idle time"}>
        <Clock size={12} /> {live ? "Running" : "Ran for"} <span className="tabular-nums text-ink">{span(total)}</span>
      </span>
      <span title="Time spent running rounds">
        working <span className="tabular-nums text-muted">{span(busy)}</span>
        {share(busy)}
      </span>
      <span title="Time spent waiting between rounds">
        idle <span className="tabular-nums text-muted">{span(idle)}</span>
        {share(idle)}
      </span>
    </div>
  );
}

// ---------- task notes ----------

/** The agent's working memory for a repeating task: how it gets the data, and its running state. */
function Notes({ conversationId, rounds, onOpen }: { conversationId: string; rounds: number; onOpen: () => void }) {
  const [notes, setNotes] = useState<string | null>(null);
  useEffect(() => {
    api
      .getConversation(conversationId)
      .then((c) => setNotes(c.notes ?? ""))
      .catch(() => setNotes(""));
  }, [conversationId, rounds]);
  return (
    <div className="space-y-1.5 rounded-lg border border-line bg-bg p-2.5">
      <div className="flex items-center gap-2 text-xs">
        <span className="font-medium text-ink">Task notes</span>
        <span className="text-faint">· every round starts from these</span>
        <button onClick={onOpen} className="ml-auto text-faint hover:text-ink" title="Edit them in the chat's Session panel">
          Edit in chat
        </button>
      </div>
      {notes === null ? (
        <Loader2 size={14} className="animate-spin text-muted" />
      ) : notes.trim() ? (
        <pre className="max-h-60 overflow-y-auto whitespace-pre-wrap font-mono text-[11px] leading-relaxed text-muted">{notes}</pre>
      ) : (
        <p className="text-xs text-faint">None saved yet. The agent saves how it gets the data once it has found it.</p>
      )}
    </div>
  );
}

// ---------- a live run ----------

function describeApproval(a: RunApproval) {
  let args: Record<string, unknown> = {};
  try {
    args = JSON.parse(a.arguments || "{}");
  } catch {
    /* shown raw below */
  }
  const pick = (k: string) => (typeof args[k] === "string" ? (args[k] as string) : "");
  const what = pick("command") || pick("path") || pick("url") || pick("query") || pick("prompt");
  return { tool: a.name.replace(/^mcp__/, "").replace(/__/g, " › "), what };
}

function ApprovalRow({ run, a }: { run: RunInfo; a: RunApproval }) {
  const [denying, setDenying] = useState(false);
  const [reason, setReason] = useState("");
  const { tool, what } = describeApproval(a);
  return (
    <div className="space-y-2 rounded-lg border border-warn/40 bg-warn/5 p-2.5">
      <div className="flex items-start gap-2 text-xs">
        <ShieldAlert size={14} className="mt-0.5 shrink-0 text-warn" />
        <div className="min-w-0 flex-1">
          <span className="font-medium text-ink">{tool}</span>
          {what && <pre className="mt-1 max-h-24 overflow-auto whitespace-pre-wrap rounded bg-bg p-1.5 font-mono text-[11px] text-muted">{what}</pre>}
        </div>
      </div>
      {denying ? (
        <div className="flex gap-2">
          <Input
            autoFocus
            value={reason}
            onChange={(e) => setReason(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && resolveApproval(run.conversationId, a.callId, false, reason)}
            placeholder="Tell the agent why, or what to do instead (optional)"
          />
          <Button size="sm" variant="danger" onClick={() => resolveApproval(run.conversationId, a.callId, false, reason)}>
            Deny
          </Button>
          <Button size="sm" variant="ghost" onClick={() => setDenying(false)}>
            Back
          </Button>
        </div>
      ) : (
        <div className="flex gap-2">
          <Button size="sm" variant="primary" onClick={() => resolveApproval(run.conversationId, a.callId, true)}>
            Allow
          </Button>
          <Button size="sm" onClick={() => setDenying(true)}>
            Deny…
          </Button>
        </div>
      )}
    </div>
  );
}

function LiveRun({ run, now, onOpen }: { run: RunInfo; now: number; onOpen: () => void }) {
  const [note, setNote] = useState("");
  const [showResults, setShowResults] = useState(false);
  const [showNotes, setShowNotes] = useState(false);
  const idle = run.status === "idle";
  const repeating = run.intervalSecs != null;
  const send = () => {
    if (!note.trim()) return;
    sendMessage(run.conversationId, note.trim());
    setNote("");
  };
  const activity = idle && run.nextAt ? `Idle · next round in ${duration(run.nextAt - now)}` : run.activity;
  return (
    <Card className={clsx("space-y-2.5 p-3.5", run.status === "waiting" && "border-warn/50")}>
      <div className="flex items-center gap-2">
        <span className="rounded bg-raised px-1.5 py-0.5 text-[11px] text-muted">{run.agentName}</span>
        {repeating && (
          <span className="flex items-center gap-1 rounded bg-accent/10 px-1.5 py-0.5 text-[11px] text-accent">
            <Repeat size={11} /> {everyLabel(run.intervalSecs!)} · round {Math.max(run.rounds, 1)}
          </span>
        )}
        <button onClick={onOpen} className="min-w-0 flex-1 truncate text-left text-sm font-medium hover:underline" title="Open the chat">
          {run.title || "New chat"}
        </button>
        {!idle && <span className="shrink-0 text-xs text-faint">{duration(now - run.startedAt)}</span>}
      </div>
      <div className="flex items-center gap-2 text-sm">
        {run.status === "waiting" ? (
          <ShieldAlert size={14} className="shrink-0 text-warn" />
        ) : idle ? (
          <Clock size={14} className="shrink-0 text-muted" />
        ) : (
          <Loader2 size={14} className="shrink-0 animate-spin text-accent" />
        )}
        <span className={clsx("min-w-0 flex-1 truncate", run.status === "waiting" ? "text-warn" : idle ? "text-muted" : "text-ink")}>
          {activity}
        </span>
      </div>
      {!idle && (
        <div className="text-xs text-faint">
          <Stats r={{ ...run, rounds: undefined }} />
          {run.workspace && <span> · in {folderName(run.workspace)}</span>}
        </div>
      )}
      {repeating && <TaskTimes {...taskTimes(run, null, now)} />}
      {repeating && run.roundMs != null && (
        <div className={clsx("text-xs", run.behind ? "text-warn" : "text-faint")}>
          Last round took {duration(run.roundMs)}
          {run.behind
            ? `, longer than the interval (${everyLabel(run.intervalSecs!)}), so rounds now run back to back. To keep pace, turn thinking off in the chat or choose a longer interval.`
            : `, within the interval (${everyLabel(run.intervalSecs!)}).`}
        </div>
      )}
      {repeating && run.lastResult && (
        <div className="rounded-lg bg-raised/60 px-2.5 py-2">
          <div className="text-[11px] text-faint">Latest result</div>
          <div className="line-clamp-4 whitespace-pre-wrap text-xs text-ink">{plain(run.lastResult)}</div>
        </div>
      )}
      {showNotes && <Notes conversationId={run.conversationId} rounds={run.rounds} onOpen={onOpen} />}
      {showResults && <Results conversationId={run.conversationId} rounds={run.rounds} file={run.resultsFile} />}
      {run.approvals.map((a) => (
        <ApprovalRow key={a.callId} run={run} a={a} />
      ))}
      <div className="flex gap-2">
        <Input
          value={note}
          onChange={(e) => setNote(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && send()}
          placeholder={idle ? "Add an instruction for the next round" : "Add an instruction or correction; the agent reads it at its next step"}
        />
        <Button size="sm" disabled={!note.trim()} onClick={send} title="Send to the agent">
          <Send size={13} />
        </Button>
        {repeating && (
          <Button size="sm" onClick={() => setShowResults(!showResults)} title="All round results">
            <ListOrdered size={13} />
          </Button>
        )}
        {repeating && (
          <Button size="sm" onClick={() => setShowNotes(!showNotes)} title="Task notes: how the agent gets the data, and its state">
            <NotebookPen size={13} />
          </Button>
        )}
        {idle && (
          <Button size="sm" onClick={() => api.runNow(run.conversationId)} title="Run the next round now">
            <FastForward size={13} />
          </Button>
        )}
        <Button size="sm" onClick={onOpen} title="Open the chat">
          <MessageSquare size={13} />
        </Button>
        <Button size="sm" variant="danger" onClick={() => stopTurn(run.conversationId)} title={repeating ? "Stop the task" : "Stop the agent"}>
          <Square size={12} />
        </Button>
      </div>
    </Card>
  );
}

// ---------- a finished run ----------

interface Recent {
  conversationId: string;
  title: string;
  agentName: string;
  record: RunRecord;
  rounds: number;
  resultsFile: string | null;
  intervalSecs: number | null;
  busyMs: number;
  idleMs: number;
}

const STATUS = {
  done: { icon: CheckCircle2, label: "Done", className: "text-accent" },
  stopped: { icon: CircleSlash, label: "Stopped", className: "text-muted" },
  failed: { icon: XCircle, label: "Failed", className: "text-danger" },
};

function RecentRun({ r, onOpen, onRemove }: { r: Recent; onOpen: () => void; onRemove: () => Promise<void> }) {
  const [more, setMore] = useState(false);
  const [showResults, setShowResults] = useState(false);
  const [showNotes, setShowNotes] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const s = STATUS[r.record.status] ?? STATUS.done;
  const Icon = s.icon;
  const repeating = r.intervalSecs != null;
  const retry = async () => {
    setError(null);
    try {
      const conv = await api.getConversation(r.conversationId);
      const last = conv.messages.map((m) => m.role).lastIndexOf("user");
      if (last < 0) throw new Error("This chat has no message to retry.");
      rerunFrom(r.conversationId, last);
    } catch (e) {
      setError(errorText(e));
    }
  };
  const text = r.record.error ?? r.record.summary;
  return (
    <div className="space-y-1.5 border-b border-line px-1 py-3 last:border-0">
      <div className="flex items-center gap-2">
        <Icon size={15} className={clsx("shrink-0", s.className)} />
        <span className="rounded bg-raised px-1.5 py-0.5 text-[11px] text-muted">{r.agentName}</span>
        {repeating && (
          <span className="flex items-center gap-1 rounded bg-raised px-1.5 py-0.5 text-[11px] text-muted">
            <Repeat size={11} /> {r.rounds} round{r.rounds === 1 ? "" : "s"}
          </span>
        )}
        <button onClick={onOpen} className="min-w-0 flex-1 truncate text-left text-sm hover:underline">
          {r.title}
        </button>
        <span className="shrink-0 text-xs text-faint">
          {s.label} {relativeTime(r.record.endedAt)}
          {!repeating && ` · ${duration(r.record.endedAt - r.record.startedAt)}`}
        </span>
        <button
          title="Remove from Recent (the chat stays)"
          aria-label={`Remove ${r.title} from Recent`}
          onClick={() => onRemove().catch((e) => setError(errorText(e)))}
          className="shrink-0 rounded p-1 text-faint hover:bg-danger/10 hover:text-danger"
        >
          <Trash2 size={14} />
        </button>
      </div>
      {!repeating && (
        <div className="pl-6 text-xs text-faint">
          <Stats r={r.record} />
        </div>
      )}
      {repeating && r.busyMs + r.idleMs > 0 && (
        <div className="pl-6">
          <TaskTimes total={r.busyMs + r.idleMs} busy={r.busyMs} idle={r.idleMs} live={false} />
        </div>
      )}
      {text && (
        <button
          onClick={() => setMore(!more)}
          className={clsx(
            "block w-full whitespace-pre-wrap pl-6 text-left text-xs",
            r.record.error ? "text-danger" : "text-muted",
            !more && "line-clamp-2",
          )}
          title={more ? "Show less" : "Show more"}
        >
          {plain(text)}
        </button>
      )}
      {showNotes && (
        <div className="pl-6">
          <Notes conversationId={r.conversationId} rounds={r.rounds} onOpen={onOpen} />
        </div>
      )}
      {showResults && (
        <div className="pl-6">
          <Results conversationId={r.conversationId} rounds={r.rounds} file={r.resultsFile} />
        </div>
      )}
      <div className="flex gap-2 pl-6">
        <Button size="sm" variant="ghost" onClick={onOpen}>
          <MessageSquare size={13} /> Open chat
        </Button>
        {repeating && (
          <Button size="sm" variant="ghost" onClick={() => setShowResults(!showResults)}>
            <ListOrdered size={13} /> Results
          </Button>
        )}
        {repeating && (
          <Button size="sm" variant="ghost" onClick={() => setShowNotes(!showNotes)}>
            <NotebookPen size={13} /> Notes
          </Button>
        )}
        {r.record.status !== "done" && !repeating && (
          <Button size="sm" variant="ghost" onClick={retry}>
            <RotateCcw size={13} /> Retry
          </Button>
        )}
      </div>
      {error && <p className="pl-6 text-xs text-danger">{error}</p>}
    </div>
  );
}

// ---------- page ----------

export function AgentRuns({ onNavigate }: { onNavigate: (v: View) => void }) {
  const runs = useRuns();
  const { conversations, agents, refreshConversations } = useApp();
  const active = runs.filter(isActive);
  const now = useNow(active.length > 0);
  const openChat = (id: string) => onNavigate({ page: "chat", conversationId: id });
  // Takes runs off Recent: this session's list, and the last run saved with each chat.
  const remove = async (ids: string[]) => {
    await dismissRuns(ids);
    await refreshConversations();
  };

  // Finished runs: this session's, plus earlier ones recorded on conversations.
  const recent = useMemo(() => {
    const agentName = (id: string) => agents.find((a) => a.id === id)?.name ?? "Agent";
    const fromSession: Recent[] = runs
      .filter((r) => !isActive(r) && r.endedAt)
      .map((r) => ({
        conversationId: r.conversationId,
        title: r.title || "New chat",
        agentName: r.agentName,
        rounds: r.rounds,
        resultsFile: r.resultsFile,
        intervalSecs: r.intervalSecs,
        busyMs: r.busyMs,
        idleMs: r.idleMs,
        record: {
          status: r.status as RunRecord["status"],
          startedAt: r.startedAt,
          endedAt: r.endedAt ?? r.startedAt,
          steps: r.steps,
          toolCalls: r.toolCalls,
          filesChanged: r.filesChanged,
          summary: r.lastResult ?? r.summary,
          error: r.error,
        },
      }));
    const seen = new Set(runs.map((r) => r.conversationId));
    const fromDisk: Recent[] = conversations
      .filter((c) => c.lastRun && !seen.has(c.id) && !c.schedule?.active)
      .map((c) => ({
        conversationId: c.id,
        title: c.title,
        agentName: agentName(c.agentId),
        record: c.schedule?.ended ? { ...c.lastRun!, status: c.schedule.ended } : c.lastRun!,
        rounds: c.schedule?.rounds ?? 0,
        resultsFile: c.schedule?.resultsFile ?? null,
        intervalSecs: c.schedule?.intervalSecs ?? null,
        busyMs: c.schedule?.busyMs ?? 0,
        idleMs: c.schedule?.idleMs ?? 0,
      }));
    return [...fromSession, ...fromDisk].sort((a, b) => b.record.endedAt - a.record.endedAt).slice(0, 30);
  }, [runs, conversations, agents]);

  const waiting = active.filter((r) => r.status === "waiting");
  const others = active.filter((r) => r.status !== "waiting");

  return (
    <div className="mx-auto max-w-3xl space-y-6 px-8 py-6">
      <NewRun />

      {waiting.length > 0 && (
        <section className="space-y-2">
          <h2 className="text-sm font-semibold text-warn">Needs you ({waiting.length})</h2>
          {waiting.map((r) => (
            <LiveRun key={r.conversationId} run={r} now={now} onOpen={() => openChat(r.conversationId)} />
          ))}
        </section>
      )}

      <section className="space-y-2">
        <h2 className="text-sm font-semibold">Active{others.length ? ` (${others.length})` : ""}</h2>
        {others.length === 0 ? (
          <p className="text-sm text-faint">No agents are working or waiting for their next round.</p>
        ) : (
          others.map((r) => <LiveRun key={r.conversationId} run={r} now={now} onOpen={() => openChat(r.conversationId)} />)
        )}
      </section>

      <section className="space-y-1">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold">Recent</h2>
          {recent.length > 1 && (
            <button
              title="Remove every finished run from this list (the chats stay)"
              onClick={() => remove(recent.map((r) => r.conversationId))}
              className="flex items-center gap-1 rounded px-1.5 py-0.5 text-xs text-faint hover:bg-danger/10 hover:text-danger"
            >
              <Trash2 size={12} /> Clear all
            </button>
          )}
        </div>
        {recent.length === 0 ? (
          <p className="text-sm text-faint">Finished runs and their results show up here.</p>
        ) : (
          <Card className="px-3">
            {recent.map((r) => (
              <RecentRun
                key={r.conversationId}
                r={r}
                onOpen={() => openChat(r.conversationId)}
                onRemove={() => remove([r.conversationId])}
              />
            ))}
          </Card>
        )}
      </section>
    </div>
  );
}
