import clsx from "clsx";
import {
  AlertTriangle,
  Brain,
  ChevronDown,
  FastForward,
  FileDiff,
  Loader2,
  PanelRight,
  Pencil,
  Repeat,
  RotateCcw,
  Square,
  X,
} from "lucide-react";
import { everyLabel, parseEvery, span, taskTimes, useRun } from "../lib/runs";
import { SessionPanel } from "../components/chat/SessionPanel";
import { useEffect, useMemo, useRef, useState } from "react";
import type { View } from "../App";
import { ChangesPanel } from "../components/chat/ChangesPanel";
import { Composer } from "../components/chat/Composer";
import { AgentPicker, ModelPicker, ModePicker, ServicePicker, WorkspaceButton, nextMode } from "../components/chat/Pickers";
import { ToolCallCard } from "../components/chat/ToolCallCard";
import { PlanPanel } from "../components/chat/PlanPanel";
import { latestPlan, planIsStale } from "../lib/plan";
import { ChoiceButtons } from "../components/chat/ChoiceButtons";
import { parseChoices } from "../lib/choices";
import { Logo } from "../components/Logo";
import { Markdown } from "../components/Markdown";
import { Button, TextArea } from "../components/ui";
import { api, defaultAgentId, errorText, loadable, type ChatMode, type ChatService, type Conversation, type ConversationPatch, type Effort, type Message } from "../lib/api";
import { confirmLoad } from "../components/FitBadge";
import { useApp } from "../lib/app-context";
import { formatClock, formatElapsed, modelLabel } from "../lib/format";
import { StepsPanel } from "../components/chat/StepsPanel";
import { clearError, rerunFrom, resolveApproval, sendMessage, startTurn, stopTurn, useTurn, type PendingApproval } from "../lib/turns";
import type { FileAttachment } from "../lib/files";
import type { Attachment } from "../lib/images";
import { MessageFiles, PreviewFiles } from "../components/chat/MessageFiles";
import { MessageImages, PreviewImages } from "../components/chat/MessageImages";

/** What the agent is doing while no reply is showing yet, with the seconds it has taken once it's
 * more than a moment, so a long wait (the model reading a long prompt) visibly keeps going. */
function LiveStatus({ label, firstReply }: { label: string; firstReply: boolean }) {
  const [start] = useState(() => Date.now());
  const [now, setNow] = useState(start);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  const secs = Math.floor((now - start) / 1000);
  return (
    <div className="space-y-1">
      <div className="flex items-center gap-2 text-sm text-muted">
        <Logo size={16} className="animate-pulse text-accent" /> {label}
        {secs >= 3 && <span className="text-xs tabular-nums text-faint">{secs} s</span>}
      </div>
      {/* Only the chat's first reply waits for the model to read its instructions and tools;
          later ones reuse that, so a long wait then has another cause. */}
      {firstReply && label === "Thinking…" && secs >= 10 && (
        <p className="pl-6 text-xs text-faint">
          The first reply in a chat takes longer: the model reads its instructions and tools before your message.
        </p>
      )}
    </div>
  );
}

function Reasoning({ text, live }: { text: string; live?: boolean }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="text-sm">
      <button onClick={() => setOpen(!open)} className="flex items-center gap-1.5 text-muted hover:text-ink">
        <Brain size={14} className={clsx(live && "animate-pulse text-accent")} />
        {live ? "Thinking…" : "Thought process"}
        <ChevronDown size={14} className={clsx("transition-transform", open && "rotate-180")} />
      </button>
      {open && (
        <div className="mt-2 whitespace-pre-wrap border-l-2 border-line pl-3 text-[13px] leading-relaxed text-muted">{text}</div>
      )}
    </div>
  );
}

/** A repeating task's status strip: rounds, idle countdown, Run now and Stop. */
function RepeatBanner({ conv }: { conv: Conversation }) {
  const run = useRun(conv.id);
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  const s = conv.schedule;
  if (!s) return null;
  const live = run && (run.status === "running" || run.status === "waiting" || run.status === "idle");
  const rounds = Math.max(run?.rounds ?? 0, s.rounds);
  let state: string;
  if (run?.status === "idle") state = run.nextAt ? `idle, next round in ${Math.max(0, Math.round((run.nextAt - now) / 1000))}s` : "idle";
  else if (run?.status === "running") state = "working";
  else if (run?.status === "waiting") state = "waiting for your approval";
  else if (s.active) state = "starting…";
  else state = s.ended === "done" ? "task complete" : s.ended === "failed" ? "stopped after failed rounds" : "stopped";
  const times = taskTimes(live ? run : undefined, s, now);
  return (
    <div className="mx-5 mb-1 flex items-center gap-2 rounded-lg border border-accent/30 bg-accent/5 px-3 py-1.5 text-xs">
      <Repeat size={13} className="shrink-0 text-accent" />
      <span className="min-w-0 flex-1 truncate text-muted">
        Repeating task {everyLabel(s.intervalSecs)} · {rounds} round{rounds === 1 ? "" : "s"} · <span className="text-ink">{state}</span>
        {run?.roundMs != null && (
          <span className={run.behind ? "text-warn" : ""}>
            {" "}
            · last round {Math.round(run.roundMs / 1000)}s{run.behind ? ", running back to back" : ""}
          </span>
        )}
        {times.total > 0 && (
          <span title="Total time · time running rounds · time idle between rounds">
            {" "}
            · {times.live ? "running" : "ran"} <span className="tabular-nums">{span(times.total)}</span> (working {span(times.busy)}, idle{" "}
            {span(times.idle)})
          </span>
        )}
      </span>
      {run?.status === "idle" && (
        <button onClick={() => api.runNow(conv.id)} className="flex items-center gap-1 text-muted hover:text-ink" title="Run the next round now">
          <FastForward size={13} /> Run now
        </button>
      )}
      {(live || s.active) && (
        <button onClick={() => stopTurn(conv.id)} className="flex items-center gap-1 text-danger/80 hover:text-danger" title="Stop the task">
          <Square size={11} /> Stop
        </button>
      )}
    </div>
  );
}

/** One of the user's messages. Hover: edit it and run again, or run again from it. */
function UserMessage({ msg, index, conversationId, running }: { msg: Message; index: number; conversationId: string; running: boolean }) {
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(msg.content);
  const hasAttachments = !!msg.images?.length || !!msg.files?.length;
  const send = () => {
    if (!text.trim() && !hasAttachments) return;
    setEditing(false);
    rerunFrom(conversationId, index, text);
  };
  return (
    <div className="group flex flex-col items-end gap-2">
      {msg.images && msg.images.length > 0 && <MessageImages conversationId={conversationId} images={msg.images} />}
      {msg.files && msg.files.length > 0 && <MessageFiles conversationId={conversationId} files={msg.files} />}
      {editing ? (
        <div className="w-full max-w-[85%] space-y-2">
          <TextArea
            autoFocus
            rows={Math.min(10, Math.max(2, text.split("\n").length + 1))}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") setEditing(false);
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                e.preventDefault();
                send();
              }
            }}
          />
          <div className="flex items-center justify-end gap-2">
            <span className="mr-auto text-[11px] text-faint">
              The agent's work after this message is replaced. Files it changed stay changed; undo them in Changes.
            </span>
            <Button size="sm" variant="ghost" onClick={() => setEditing(false)}>
              Cancel
            </Button>
            <Button size="sm" variant="primary" disabled={!text.trim() && !hasAttachments} onClick={send}>
              Send
            </Button>
          </div>
        </div>
      ) : (
        msg.content && (
          <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl bg-raised px-4 py-2.5 text-[15px] leading-relaxed">{msg.content}</div>
        )
      )}
      {!editing && !running && (
        <div className="-mt-1 flex gap-0.5 opacity-0 transition-opacity group-hover:opacity-100">
          <button
            onClick={() => {
              setText(msg.content);
              setEditing(true);
            }}
            className="rounded p-1 text-faint hover:bg-hover hover:text-ink"
            title="Edit and send again"
          >
            <Pencil size={13} />
          </button>
          <button
            onClick={() => rerunFrom(conversationId, index)}
            className="rounded p-1 text-faint hover:bg-hover hover:text-ink"
            title="Run the agent again from this message"
          >
            <RotateCcw size={13} />
          </button>
        </div>
      )}
    </div>
  );
}

/** Below this many tokens per second a reply feels slow, so the latest one says what helps. */
const SLOW_TOKENS_PER_SECOND = 3;

const SLOW_TITLE =
  "This model writes slowly on this computer: every token reads the whole model from memory, so a big model is slow " +
  "whatever the settings. For quicker replies, set Effort to Off (the model answers without thinking first), or " +
  "use a smaller model: Models › Discover › Start here suggests ones that fit this computer. A mixture-of-experts " +
  "model like Qwen3-Coder-Next reads only a small part of itself per token, so it's many times faster.";

function AssistantBlock({
  msg,
  results,
  approvals,
  running,
  latest,
  conversationId,
  previousAt,
  turnStartedAt,
}: {
  msg: Message;
  results: Map<string, Message>;
  approvals: PendingApproval[];
  running: boolean;
  /** The chat's latest reply: a slow one gets a hint on what helps. */
  latest: boolean;
  conversationId: string;
  /** When the message before this one was saved (older replies didn't record their start). */
  previousAt?: number;
  /** For the last reply to a message: when that message was sent, for the whole answer's time. */
  turnStartedAt?: number;
}) {
  const slow = latest && msg.stats?.tokensPerSecond != null && msg.stats.tokensPerSecond < SLOW_TOKENS_PER_SECOND;
  // A service skipped on the way to this reply, or a picture drawn here instead of the cloud.
  const warnings = [
    ...(msg.warnings ?? []),
    ...(msg.toolCalls ?? []).flatMap((c) => results.get(c.id)?.warnings ?? []),
  ];
  return (
    <div className="space-y-2.5">
      {warnings.length > 0 && <Warnings items={warnings} />}
      {msg.reasoning && <Reasoning text={msg.reasoning} />}
      {msg.content && <Markdown text={msg.content} />}
      {msg.toolCalls?.map((c) => (
        <ToolCallCard
          key={c.id}
          call={c}
          result={results.get(c.id)}
          running={running}
          pendingApproval={approvals.some((a) => a.callId === c.id)}
          onResolve={(ok, reason) => resolveApproval(conversationId, c.id, ok, reason)}
          conversationId={conversationId}
        />
      ))}
      {msg.createdAt > 0 && (
        <div className="text-[11px] text-faint">
          <ReplyTiming msg={msg} previousAt={previousAt} turnStartedAt={turnStartedAt} />
          {msg.stats?.tokensPerSecond != null && !msg.toolCalls?.length && (
            <>
              {" · "}
              {modelLabel(msg.stats.model)} · {msg.stats.tokensPerSecond.toFixed(1)} tok/s
            </>
          )}
          {slow && !msg.toolCalls?.length && (
            <span className="text-warn" title={SLOW_TITLE}>
              {" "}
              · Slow on this computer: set Effort to Off, or try a smaller model (Models › Start here)
            </span>
          )}
        </div>
      )}
    </div>
  );
}

/** What went differently than chosen: services skipped or switched away from (and why), or a
 *  picture drawn on this computer. Long service messages fold open on click. */
function Warnings({ items }: { items: string[] }) {
  const [open, setOpen] = useState(false);
  const long = items.some((w) => w.length > 140);
  return (
    <div
      className={clsx("flex gap-2 rounded-lg border border-warn/30 bg-warn/5 px-2.5 py-1.5 text-xs text-muted", long && "cursor-pointer")}
      onClick={() => long && setOpen(!open)}
      title={long && !open ? "Show the services' full messages" : undefined}
    >
      <AlertTriangle size={13} className="mt-0.5 shrink-0 text-warn" />
      <ul className="min-w-0 space-y-0.5">
        {items.map((w, i) => (
          <li key={i} className={clsx(!open && "truncate")}>
            {w}
          </li>
        ))}
      </ul>
    </div>
  );
}

/**
 * For the last reply to a user message (the answer is complete): when that message was sent.
 * Undefined for other steps, and while the agent is still working on it.
 */
function answerStart(messages: Message[], i: number, stillRunning: boolean): number | undefined {
  if (stillRunning) return undefined;
  const next = messages.slice(i + 1).find((m) => m.role !== "tool");
  if (next && next.role !== "user") return undefined;
  for (let j = i - 1; j >= 0; j--) {
    if (messages[j].role === "user") return messages[j].createdAt;
  }
  return undefined;
}

/**
 * When a reply step ended and how long it took: "11:52:11 · 2 min 37 s (read 10 tokens in 0.3 s,
 * wrote 810 in 1 min 52 s)", and for the last step of an answer the whole answer's time.
 */
function ReplyTiming({ msg, previousAt, turnStartedAt }: { msg: Message; previousAt?: number; turnStartedAt?: number }) {
  const s = msg.stats;
  const started = s?.startedAt ?? previousAt;
  const parts: string[] = [];
  if (s?.promptMs != null && s.promptTokens != null) parts.push(`read ${s.promptTokens} tokens in ${formatElapsed(s.promptMs)}`);
  if (s?.genMs != null && s.completionTokens != null) parts.push(`wrote ${s.completionTokens} in ${formatElapsed(s.genMs)}`);
  const total = turnStartedAt != null ? msg.createdAt - turnStartedAt : null;
  return (
    <span title="When this step finished, how long it took, and how long the engine spent reading the prompt and writing">
      {formatClock(msg.createdAt)}
      {started != null && started <= msg.createdAt && ` · ${formatElapsed(msg.createdAt - started)}`}
      {parts.length > 0 && ` (${parts.join(", ")})`}
      {total != null && total > 0 && (
        <span className="text-muted"> · whole answer {formatElapsed(total)}</span>
      )}
    </span>
  );
}

interface ChatSettings {
  agentId: string;
  workspace: string | null;
  mode: ChatMode;
  effort: Effort;
  modelId: string | null;
  /** With cloud services on: the service to go to first (null: the main one). */
  service?: string | null;
}

export function ChatPage({
  conversationId,
  initialAgentId,
  onCreated,
  onNavigate,
  sessionOpen,
  onToggleSession,
}: {
  conversationId: string | null;
  initialAgentId?: string;
  onCreated: (id: string) => void;
  onNavigate: (v: View) => void;
  sessionOpen: boolean;
  onToggleSession: () => void;
}) {
  const { agents, engine, localModels: allModels, downloads, settings } = useApp();
  // Lone parts of split models and incomplete downloads can't be chosen.
  const localModels = allModels.filter(loadable);
  const turn = useTurn(conversationId);
  const [conv, setConv] = useState<Conversation | null>(null);
  const [draft, setDraft] = useState<ChatSettings>(() => {
    const a = agents.find((x) => x.id === (initialAgentId ?? defaultAgentId(agents, settings)));
    return { agentId: initialAgentId ?? "", workspace: null, mode: a?.autoApprove ? "auto" : "ask", effort: "default", modelId: null };
  });
  // Right-hand panel. The Session panel's open state is shared across chats (title bar button);
  // the Changes panel is per chat and covers it while open.
  const [panel, setPanel] = useState<"changes" | null>(null);
  const showSession = sessionOpen && panel !== "changes";
  const clickSession = () => {
    if (panel === "changes" && sessionOpen) setPanel(null);
    else {
      setPanel(null);
      onToggleSession();
    }
  };
  const [modelError, setModelError] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickToBottom = useRef(true);
  const autoOpenedChanges = useRef(false);
  // With cloud services on (Settings › Engine): the services a chat can go to first.
  const [services, setServices] = useState<ChatService[]>([]);
  // Asked again on a switch (the engine's status names the backup standing in) and after every
  // step, so the picker shows who's answering now, also once the main service is back.
  useEffect(() => {
    api.chatServices().then(setServices).catch(() => setServices([]));
  }, [engine?.external, engine?.modelId, settings, turn.version]);

  useEffect(() => {
    if (conversationId) api.getConversation(conversationId).then(setConv).catch(() => setConv(null));
  }, [conversationId, turn.version]);

  // Open the Changes pane the first time this chat edits a file.
  useEffect(() => {
    if (conv?.changes.length && !autoOpenedChanges.current) {
      autoOpenedChanges.current = true;
      setPanel((cur) => cur ?? "changes");
    }
  }, [conv?.changes.length]);

  const current: ChatSettings = conv
    ? { agentId: conv.agentId, workspace: conv.workspace, mode: conv.mode, effort: conv.effort, modelId: conv.modelId, service: conv.service ?? null }
    : { ...draft, agentId: draft.agentId || defaultAgentId(agents, settings) || "" };
  const agent = agents.find((a) => a.id === current.agentId) ?? agents[0];

  const results = useMemo(() => {
    const m = new Map<string, Message>();
    conv?.messages.forEach((msg) => msg.role === "tool" && msg.toolCallId && m.set(msg.toolCallId, msg));
    return m;
  }, [conv]);

  // Keep the view pinned to the newest output unless the user scrolled up.
  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight;
  }, [conv, turn.text, turn.reasoning, turn.status, turn.approvals]);

  const patch = async (p: ConversationPatch) => {
    if (conv) setConv(await api.updateConversation(conv.id, p));
    else setDraft((d) => ({ ...d, ...(p as Partial<ChatSettings>) }));
  };

  // A new chat, with the service chosen before its first message.
  const create = async () => {
    const c = await api.createConversation(current);
    return current.service ? api.updateConversation(c.id, { service: current.service }) : c;
  };

  const chooseModel = async (id: string | null) => {
    const m = id ? localModels.find((x) => x.id === id) : undefined;
    if (m && id !== engine?.modelId && !(await confirmLoad(m.name, m.size, m.moe))) return;
    await patch({ modelId: id });
    setModelError(null);
    if (id && id !== engine?.modelId) {
      api.engineLoad(id).catch((e) => setModelError(errorText(e)));
    }
  };

  const chooseAgent = async (id: string) => {
    const a = agents.find((x) => x.id === id);
    await patch(conv ? { agentId: id } : { agentId: id, mode: a?.autoApprove ? "auto" : "ask" });
  };

  // A message that says "every 15 seconds" in a chat that isn't a repeating task: ask first
  // whether to run it as one, instead of the model writing a program that loops.
  const [repeatOffer, setRepeatOffer] = useState<{ text: string; secs: number } | null>(null);
  useEffect(() => setRepeatOffer(null), [conversationId]);
  // Text an option button puts in the message box for the user to finish ("Custom design: ").
  const [startText, setStartText] = useState<{ text: string } | undefined>();

  const sendAsTask = async (text: string, secs: number) => {
    setRepeatOffer(null);
    stickToBottom.current = true;
    try {
      const id = conversationId ?? (await create()).id;
      await api.startTask(id, text, secs);
      if (conversationId) setConv(await api.getConversation(id));
      else onCreated(id);
    } catch (e) {
      setModelError(errorText(e));
    }
  };

  const send = async (text: string, images: Attachment[], files: FileAttachment[] = [], offerRepeat = true) => {
    const secs = offerRepeat && !images.length && !files.length && !conv?.schedule?.active && !turn.running ? parseEvery(text) : null;
    if (secs) {
      setRepeatOffer({ text, secs });
      return;
    }
    setRepeatOffer(null);
    stickToBottom.current = true;
    if (conversationId) {
      sendMessage(conversationId, text, images, files);
      return;
    }
    const c = await create();
    startTurn(c.id, text, images, files);
    onCreated(c.id);
  };

  // Shown while images are attached and the loaded model can't read them.
  const visionDownload = downloads.find((d) => d.status === "downloading" && d.label.toLowerCase().includes("mmproj"));
  const imageNotice =
    engine?.vision === false && engine.modelId ? (
      <div className="flex items-center gap-2 rounded-lg border border-warn/30 bg-warn/5 px-3 py-2 text-xs">
        <AlertTriangle size={14} className="shrink-0 text-warn" />
        <span className="flex-1 text-ink">
          {visionDownload
            ? `Downloading vision support… ${visionDownload.total ? Math.round((visionDownload.received / visionDownload.total) * 100) : 0}%. The model reloads when it's done.`
            : `${modelLabel(engine.modelId)} can't see images yet. It needs its vision file (mmproj) from the same Hugging Face repo.`}
        </span>
        {!visionDownload && (
          <Button
            size="sm"
            variant="primary"
            onClick={() => api.downloadVision(engine.modelId!).catch((e) => setModelError(errorText(e)))}
          >
            Download vision support
          </Button>
        )}
      </div>
    ) : null;

  const repeatNotice = repeatOffer ? (
    <div className="flex flex-wrap items-center gap-2 rounded-lg border border-accent/30 bg-accent/5 px-3 py-2 text-xs">
      <Repeat size={14} className="shrink-0 text-accent" />
      <span className="min-w-0 flex-1 text-ink">
        Your message says to do this {everyLabel(repeatOffer.secs)}. Run it as a repeating task? It then runs in rounds until you
        stop it, keeps notes between rounds, and saves each round's result.
      </span>
      <Button size="sm" variant="primary" onClick={() => sendAsTask(repeatOffer.text, repeatOffer.secs)}>
        <Repeat size={13} /> Repeat {everyLabel(repeatOffer.secs)}
      </Button>
      <Button size="sm" onClick={() => send(repeatOffer.text, [], [], false)}>
        Send once
      </Button>
      <button onClick={() => setRepeatOffer(null)} className="text-faint hover:text-ink" title="Don't send">
        <X size={14} />
      </button>
    </div>
  ) : null;

  const setupNeeded = (engine && !engine.installed) || localModels.length === 0;
  const usesWorkspace = agent?.tools.includes("files") || agent?.tools.includes("shell");

  const composer = (
    <Composer
      running={turn.running}
      disabled={setupNeeded}
      onSend={send}
      draft={startText}
      imageNotice={imageNotice}
      notice={repeatNotice}
      onStop={() => conversationId && stopTurn(conversationId)}
      onCycleMode={() => patch({ mode: nextMode(current.mode) })}
      placeholder={
        current.mode === "plan" ? "Describe what you want planned…" : agent ? `Message ${agent.name}…` : undefined
      }
      left={
        <>
          {usesWorkspace && <WorkspaceButton value={current.workspace} onChange={(w) => patch({ workspace: w })} />}
          <AgentPicker agents={agents} value={current.agentId} onChange={chooseAgent} />
          {agent && agent.tools.length > 0 && <ModePicker value={current.mode} onChange={(m) => patch({ mode: m })} />}
        </>
      }
      right={
        services.length > 0 ? (
          <ServicePicker
            services={services}
            value={current.service ?? null}
            effort={current.effort}
            // Only a different choice is saved; picking the current one does nothing at all.
            onChange={(service) => {
              if (service !== (current.service ?? null)) patch({ service });
            }}
            onEffort={(e) => patch({ effort: e })}
            onRetry={async () => {
              await api.retryServices();
              setServices(await api.chatServices());
            }}
          />
        ) : (
          <ModelPicker
            models={localModels}
            value={current.modelId}
            loadedId={engine?.modelId ?? null}
            engineStatus={engine?.status ?? "stopped"}
            effort={current.effort}
            onChange={chooseModel}
            onEffort={(e) => patch({ effort: e })}
          />
        )
      }
    />
  );

  const banners = (
    <>
      {setupNeeded && (
        <div className="flex items-center gap-3 rounded-xl border border-warn/30 bg-warn/5 px-4 py-3 text-sm">
          <AlertTriangle size={16} className="shrink-0 text-warn" />
          <span className="flex-1 text-ink">
            {engine && !engine.installed
              ? "Install the llama.cpp engine and download a model to start chatting."
              : "Download a model to start chatting."}
          </span>
          <Button size="sm" variant="primary" onClick={() => onNavigate({ page: "models" })}>
            Open Models
          </Button>
        </div>
      )}
      {modelError && (
        <div className="flex items-start gap-2 rounded-lg border border-danger/40 bg-danger/5 px-3 py-2 text-xs text-danger">
          <span className="flex-1">{modelError}</span>
          <button onClick={() => setModelError(null)}>
            <X size={13} />
          </button>
        </div>
      )}
      {engine?.status === "starting" && (
        <div className="flex items-center gap-2 px-1 text-xs text-muted">
          <Loader2 size={12} className="animate-spin" /> Loading {modelLabel(engine.modelId)}…
        </div>
      )}
    </>
  );

  // ---------- new chat ----------
  if (!conversationId) {
    return (
      <div className="flex min-h-0 flex-1">
      <div className="flex min-w-0 flex-1 flex-col items-center justify-center px-6 pb-16">
        <div className="w-full max-w-[44rem] space-y-6">
          <div className="flex flex-col items-center gap-4 text-center">
            <Logo size={56} className="text-accent" />
            <h1 className="font-serif text-[28px] font-normal tracking-tight text-ink">
              {usesWorkspace
                ? "What should we build?"
                : agent?.tools.includes("web")
                  ? "What should we research?"
                  : "What are we working on?"}
            </h1>
          </div>
          <div className="space-y-2">
            {banners}
            {composer}
          </div>
          {usesWorkspace && !current.workspace && (
            <p className="text-center text-xs text-faint">
              {agent?.name} works in a folder. Choose a workspace with the folder button.
            </p>
          )}
        </div>
      </div>
      {sessionOpen && <SessionPanel conv={null} onNavigate={onNavigate} onShowChanges={() => {}} onClose={onToggleSession} />}
      </div>
    );
  }

  // ---------- conversation ----------
  const lastAssistantIdx = conv ? conv.messages.map((m) => m.role).lastIndexOf("assistant") : -1;
  const lastUserIdx = conv ? conv.messages.map((m) => m.role).lastIndexOf("user") : -1;
  const changeCount = new Set(conv?.changes.filter((c) => !c.reverted).map((c) => c.path)).size;
  // The agent's checklist for a multi-step task. A finished plan goes away once you've moved on
  // (sent another message); an unfinished one stays, showing where the agent got to. A plan the
  // agent answered without updating ("stale") says so, and goes away like a finished one.
  const plan = conv ? latestPlan(conv.messages) : null;
  const planStale = !!plan && !turn.running && planIsStale(conv!.messages, plan);
  const showPlan =
    plan &&
    !((planStale || plan.steps.every((s) => s.status === "done")) &&
      conv!.messages.slice(plan.index + 1).some((m) => m.role === "user"));
  // The agent ended its turn asking the user to pick one of a few options: offer them as buttons.
  const lastMsg = conv?.messages[conv.messages.length - 1];
  const choices =
    !turn.running && !turn.queued.length && lastMsg?.role === "assistant" && !lastMsg.toolCalls?.length
      ? parseChoices(lastMsg.content)
      : null;

  return (
    <div className="flex min-h-0 flex-1">
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex h-12 shrink-0 items-center gap-3 px-5">
          <h2 className="min-w-0 flex-1 truncate text-sm text-muted">{conv?.title || "New chat"}</h2>
          {current.workspace && (
            <span className="hidden max-w-56 truncate font-mono text-[11px] text-faint lg:block" title={current.workspace}>
              {current.workspace}
            </span>
          )}
          <button
            onClick={clickSession}
            className={clsx(
              "flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-xs transition-colors",
              showSession ? "bg-hover text-ink" : "text-muted hover:bg-hover hover:text-ink",
            )}
            title="Context, connectors, outputs and background tasks"
          >
            <PanelRight size={15} /> Session
          </button>
          <button
            onClick={() => setPanel((cur) => (cur === "changes" ? null : "changes"))}
            className={clsx(
              "flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-xs transition-colors",
              panel === "changes" ? "bg-hover text-ink" : "text-muted hover:bg-hover hover:text-ink",
            )}
            title="Show file changes"
          >
            <FileDiff size={15} /> Changes
            {changeCount > 0 && <span className="rounded-full bg-accent/15 px-1.5 text-[11px] text-accent">{changeCount}</span>}
          </button>
        </div>
        {conv?.schedule && <RepeatBanner conv={conv} />}

        <div
          ref={scrollRef}
          onScroll={(e) => {
            const el = e.currentTarget;
            stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
          }}
          className="min-h-0 flex-1 overflow-y-auto"
        >
          <div className="mx-auto max-w-[46rem] space-y-6 px-6 pb-6 pt-2">
            {conv?.messages.map((m, i) =>
              m.role === "user" ? (
                <UserMessage key={i} msg={m} index={i} conversationId={conversationId} running={turn.running} />
              ) : m.role === "assistant" ? (
                <AssistantBlock
                  key={i}
                  msg={m}
                  results={results}
                  approvals={turn.approvals}
                  running={turn.running && i === lastAssistantIdx}
                  latest={i === lastAssistantIdx}
                  conversationId={conversationId}
                  previousAt={conv.messages[i - 1]?.createdAt}
                  turnStartedAt={answerStart(conv.messages, i, turn.running && i === lastAssistantIdx)}
                />
              ) : null,
            )}

            {choices && (
              <ChoiceButtons
                choices={choices}
                onPick={(text) => send(text, [], [], false)}
                onCustom={(label) => setStartText({ text: `${label}: ` })}
              />
            )}

            {turn.running && (turn.text || turn.reasoning || turn.status) && (
              <div className="space-y-2.5">
                {turn.reasoning && !turn.text && <Reasoning text={turn.reasoning} live />}
                {turn.text && <Markdown text={turn.text} streaming />}
                {/* Keyed by the status, so the seconds count again for each new step. */}
                {turn.status && !turn.text && (
                  <LiveStatus key={turn.status} label={turn.status} firstReply={lastAssistantIdx === -1} />
                )}
              </div>
            )}

            {turn.queued.map((q, i) => (
              <div key={`q${i}`} className="flex flex-col items-end gap-1">
                {q.images.length > 0 && <PreviewImages urls={q.images.map((a) => a.url)} />}
                {q.files.length > 0 && <PreviewFiles files={q.files} />}
                {q.text && (
                  <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl border border-dashed border-line px-4 py-2.5 text-[15px] leading-relaxed text-muted">
                    {q.text}
                  </div>
                )}
                <span className="text-[11px] text-faint">Queued: the agent will read this before its next step</span>
              </div>
            ))}

            {turn.error && (
              <div className="flex items-start gap-2 rounded-lg border border-danger/40 bg-danger/5 px-3 py-2.5 text-sm text-danger">
                <AlertTriangle size={15} className="mt-0.5 shrink-0" />
                <span className="flex-1 whitespace-pre-wrap">{turn.error}</span>
                {!turn.running && lastUserIdx >= 0 && (
                  <button
                    onClick={() => rerunFrom(conversationId, lastUserIdx)}
                    className="flex shrink-0 items-center gap-1 text-xs text-danger/80 hover:text-danger"
                    title="Run the agent again from your last message"
                  >
                    <RotateCcw size={13} /> Retry
                  </button>
                )}
                <button onClick={() => clearError(conversationId)} className="text-danger/70 hover:text-danger">
                  <X size={14} />
                </button>
              </div>
            )}
          </div>
        </div>

        <div className="mx-auto w-full max-w-[46rem] space-y-2 px-6 pb-5">
          {turn.running && conv && lastUserIdx >= 0 && (
            <StepsPanel
              turn={conv.messages.slice(lastUserIdx + 1)}
              startedAt={conv.messages[lastUserIdx].createdAt}
              running={turn.running}
              status={turn.status}
              writing={!!turn.text}
            />
          )}
          {showPlan && <PlanPanel steps={plan.steps} running={turn.running} stale={planStale} />}
          {banners}
          {composer}
        </div>
      </div>

      {panel === "changes" && conv && <ChangesPanel conv={conv} onChange={setConv} onClose={() => setPanel(null)} />}
      {showSession && conv && (
        <SessionPanel conv={conv} onNavigate={onNavigate} onShowChanges={() => setPanel("changes")} onClose={onToggleSession} />
      )}
    </div>
  );
}
