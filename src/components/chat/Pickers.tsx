import { open } from "@tauri-apps/plugin-dialog";
import clsx from "clsx";
import {
  Bot,
  Check,
  ChevronDown,
  Cloud,
  Cpu,
  FilePen,
  Folder,
  FolderX,
  HardDrive,
  ListChecks,
  ShieldQuestion,
  Zap,
  type LucideIcon,
} from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import type { Agent, ChatMode, ChatService, Effort, LocalModel } from "../../lib/api";
import { formatBytes, modelLabel } from "../../lib/format";
import { StatusDot } from "../ui";

/** A button that opens a menu above it (the composer sits at the bottom of the window). */
function Popover({
  button,
  children,
  align = "left",
  width = "w-72",
}: {
  button: (open: boolean, toggle: () => void) => ReactNode;
  children: (close: () => void) => ReactNode;
  align?: "left" | "right";
  width?: string;
}) {
  const [isOpen, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!isOpen) return;
    const onDown = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false);
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [isOpen]);
  return (
    <div ref={ref} className="relative">
      {button(isOpen, () => setOpen(!isOpen))}
      {isOpen && (
        <div
          className={clsx(
            "absolute bottom-full z-30 mb-2 overflow-hidden rounded-xl border border-line bg-raised p-1 shadow-2xl shadow-black/50",
            align === "right" ? "right-0" : "left-0",
            width,
          )}
        >
          {children(() => setOpen(false))}
        </div>
      )}
    </div>
  );
}

const chip =
  "flex h-7 min-w-0 items-center gap-1.5 rounded-lg px-2 text-xs text-muted transition-colors hover:bg-hover hover:text-ink";

function MenuItem({
  icon: Icon,
  label,
  description,
  selected,
  onClick,
  right,
}: {
  icon?: LucideIcon;
  label: ReactNode;
  description?: string;
  selected?: boolean;
  onClick: () => void;
  right?: ReactNode;
}) {
  return (
    <button onClick={onClick} className="flex w-full items-start gap-2.5 rounded-lg px-2.5 py-2 text-left hover:bg-hover">
      {Icon && <Icon size={15} className="mt-0.5 shrink-0 text-muted" />}
      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm text-ink">{label}</span>
        {description && <span className="mt-0.5 block text-xs text-muted">{description}</span>}
      </span>
      {right}
      {selected && <Check size={15} className="mt-0.5 shrink-0 text-accent" />}
    </button>
  );
}

// ---------- mode ----------

export const MODES: { id: ChatMode; label: string; description: string; icon: LucideIcon; tone: string }[] = [
  { id: "ask", label: "Ask permissions", description: "Approve each file edit, command and MCP call.", icon: ShieldQuestion, tone: "" },
  { id: "acceptEdits", label: "Accept edits", description: "File edits run on their own; commands still ask.", icon: FilePen, tone: "text-accent" },
  { id: "plan", label: "Plan mode", description: "Read-only: the agent investigates and proposes a plan.", icon: ListChecks, tone: "text-sky-400" },
  { id: "auto", label: "Auto", description: "Every tool runs without asking. Use with care.", icon: Zap, tone: "text-warn" },
];

export function nextMode(m: ChatMode): ChatMode {
  const i = MODES.findIndex((x) => x.id === m);
  return MODES[(i + 1) % MODES.length].id;
}

export function ModePicker({ value, onChange }: { value: ChatMode; onChange: (m: ChatMode) => void }) {
  const current = MODES.find((m) => m.id === value) ?? MODES[0];
  return (
    <Popover
      width="w-80"
      button={(_, toggle) => (
        <button onClick={toggle} className={clsx(chip, current.tone)} title="Permission mode (Shift+Tab to cycle)">
          <current.icon size={14} className="shrink-0" />
          <span className="truncate">{current.label}</span>
        </button>
      )}
    >
      {(close) =>
        MODES.map((m) => (
          <MenuItem
            key={m.id}
            icon={m.icon}
            label={m.label}
            description={m.description}
            selected={m.id === value}
            onClick={() => {
              onChange(m.id);
              close();
            }}
          />
        ))
      }
    </Popover>
  );
}

// ---------- model + effort ----------

const EFFORTS: { id: Effort; label: string }[] = [
  { id: "default", label: "Default" },
  { id: "off", label: "Off" },
  { id: "low", label: "Low" },
  { id: "medium", label: "Medium" },
  { id: "high", label: "High" },
];

export function ModelPicker({
  models,
  value,
  loadedId,
  engineStatus,
  effort,
  onChange,
  onEffort,
}: {
  models: LocalModel[];
  /** Model chosen for this chat; null means "use whatever is loaded / the agent's model". */
  value: string | null;
  loadedId: string | null;
  engineStatus: string;
  effort: Effort;
  onChange: (id: string | null) => void;
  onEffort: (e: Effort) => void;
}) {
  const shown = value ?? loadedId;
  const sizeOf = (id: string | null) => {
    const m = id ? models.find((x) => x.id === id) : undefined;
    return m ? formatBytes(m.size) : null;
  };
  const shownSize = sizeOf(shown);
  const loadedSize = sizeOf(loadedId);
  return (
    <Popover
      align="right"
      width="w-[22rem]"
      button={(isOpen, toggle) => (
        <button onClick={toggle} className={chip} title={shown ? `${modelLabel(shown)}${shownSize ? ` (${shownSize})` : ""}` : undefined}>
          {shown === loadedId && <StatusDot status={engineStatus} />}
          <span className="max-w-48 truncate">{shown ? modelLabel(shown) : "Choose model"}</span>
          {effort !== "default" && <span className="text-faint">· {EFFORTS.find((e) => e.id === effort)?.label}</span>}
          <ChevronDown size={13} className={clsx("shrink-0 transition-transform", isOpen && "rotate-180")} />
        </button>
      )}
    >
      {(close) => (
        <>
          <div className="px-2.5 pb-1 pt-1.5 text-[11px] font-medium text-faint">Model</div>
          <div className="max-h-64 overflow-y-auto">
            <MenuItem
              label="Loaded model"
              description={
                loadedId ? `${modelLabel(loadedId)}${loadedSize ? ` · ${loadedSize}` : ""}` : "Uses the agent's model or your default"
              }
              selected={value === null}
              onClick={() => {
                onChange(null);
                close();
              }}
            />
            {models.map((m) => (
              <MenuItem
                key={m.id}
                label={m.name}
                description={m.repo ?? undefined}
                selected={value === m.id}
                right={
                  <span className="mt-0.5 flex shrink-0 items-center gap-1.5 text-[11px] text-faint" title="Size on disk; about this much memory is needed to load it, plus room for the context">
                    <span className="tabular-nums text-muted">{formatBytes(m.size)}</span>
                    {m.quant && <span>· {m.quant}</span>}
                    {m.id === loadedId && <StatusDot status={engineStatus} />}
                  </span>
                }
                onClick={() => {
                  onChange(m.id);
                  close();
                }}
              />
            ))}
            {models.length === 0 && <p className="px-2.5 py-2 text-xs text-muted">No models downloaded yet.</p>}
          </div>
          <div className="mt-1 border-t border-line px-2.5 pb-2 pt-2.5">
            <div className="mb-1.5 flex items-center justify-between text-[11px] font-medium text-faint">
              <span>Thinking effort</span>
              <span className="font-normal">for reasoning models</span>
            </div>
            <div className="grid grid-cols-5 gap-1 rounded-lg bg-bg p-1">
              {EFFORTS.map((e) => (
                <button
                  key={e.id}
                  onClick={() => onEffort(e.id)}
                  className={clsx(
                    "rounded-md py-1 text-xs transition-colors",
                    effort === e.id ? "bg-raised text-ink shadow" : "text-muted hover:text-ink",
                  )}
                >
                  {e.label}
                </button>
              ))}
            </div>
          </div>
        </>
      )}
    </Popover>
  );
}

/** The thinking-effort row both pickers share. */
function EffortRow({ effort, onEffort }: { effort: Effort; onEffort: (e: Effort) => void }) {
  return (
    <div className="mt-1 border-t border-line px-2.5 pb-2 pt-2.5">
      <div className="mb-1.5 flex items-center justify-between text-[11px] font-medium text-faint">
        <span>Thinking effort</span>
        <span className="font-normal">for reasoning models</span>
      </div>
      <div className="grid grid-cols-5 gap-1 rounded-lg bg-bg p-1">
        {EFFORTS.map((e) => (
          <button
            key={e.id}
            onClick={() => onEffort(e.id)}
            className={clsx("rounded-md py-1 text-xs transition-colors", effort === e.id ? "bg-raised text-ink shadow" : "text-muted hover:text-ink")}
          >
            {e.label}
          </button>
        ))}
      </div>
    </div>
  );
}

/** With cloud services on: which service this chat goes to first (the main one, a backup, a
 *  program on this computer, or AlienLink's own model), any time, not only when one runs out of
 *  quota. The others stay behind it as backups. */
export function ServicePicker({
  services,
  value,
  effort,
  onChange,
  onEffort,
  onRetry,
}: {
  services: ChatService[];
  /** The chosen service's id; null = the main one first (Automatic). */
  value: string | null;
  effort: Effort;
  onChange: (id: string | null) => void;
  onEffort: (e: Effort) => void;
  /** "Try them all again now": forget every wait. */
  onRetry?: () => void;
}) {
  const anyWaiting = services.some((s) => s.waiting);
  const main = services.find((s) => s.kind === "main");
  // On Automatic, the button shows who's answering now: a backup standing in while the main
  // service is out of quota.
  const active = services.find((s) => s.active) ?? main;
  const picked = services.find((s) => s.id === value);
  // A chosen service that's out of quota for now: the one answering instead is shown.
  const pickedWaiting = picked?.waiting && active && active.id !== picked.id;
  const chosen = pickedWaiting ? active : (picked ?? active);
  const replaced = pickedWaiting ? picked : value === null ? main : undefined;
  const standingIn = !!(replaced && chosen && chosen.id !== replaced.id);
  const icon = (s: ChatService) => (s.kind === "this-computer" ? Cpu : s.kind === "program" ? HardDrive : Cloud);
  const describe = (s: ChatService) => [s.model || "model picked automatically", s.kind === "program" ? "on this computer, no key" : s.kind === "this-computer" ? "private, no key" : null].filter(Boolean).join(" · ");
  return (
    <Popover
      align="right"
      width="w-[22rem]"
      button={(isOpen, toggle) => (
        <button
          onClick={toggle}
          className={clsx(chip, standingIn && "text-warn")}
          title={
            chosen
              ? `${chosen.name}${chosen.model ? ` · ${chosen.model}` : ""}${standingIn ? ` (standing in for ${replaced!.name}, which is out of quota or busy)` : ""}`
              : undefined
          }
        >
          {chosen && (() => {
            const Icon = icon(chosen);
            return <Icon size={13} className="shrink-0" />;
          })()}
          <span className="max-w-48 truncate">{chosen ? (chosen.model ? `${chosen.name} · ${chosen.model}` : chosen.name) : "Choose a service"}</span>
          {standingIn && <span className="shrink-0 text-faint">· for {replaced!.name}</span>}
          {effort !== "default" && <span className="text-faint">· {EFFORTS.find((e) => e.id === effort)?.label}</span>}
          <ChevronDown size={13} className={clsx("shrink-0 transition-transform", isOpen && "rotate-180")} />
        </button>
      )}
    >
      {(close) => (
        <>
          <div className="px-2.5 pb-1 pt-1.5 text-[11px] font-medium text-faint">Send this chat to</div>
          <div className="max-h-72 overflow-y-auto">
            {main && (
              <MenuItem
                icon={Cloud}
                label={`Automatic: ${main.name} first`}
                description={
                  value === null && standingIn
                    ? `${main.name} is out of quota or busy: ${active!.name} is answering until it's back`
                    : "Then your backups, when it runs out of quota or is busy"
                }
                selected={value === null}
                onClick={() => {
                  onChange(null);
                  close();
                }}
              />
            )}
            {services
              .filter((s) => s.kind !== "main")
              .map((s) => (
                <MenuItem
                  key={s.id}
                  icon={icon(s)}
                  label={s.name}
                  // Waiting: why, in the service's own words, and when it's back.
                  description={s.waiting && s.note ? s.note : describe(s)}
                  selected={value === s.id}
                  right={
                    s.waiting ? (
                      <span className="mt-0.5 shrink-0 rounded bg-raised px-1.5 text-[10px] text-faint" title={s.note ?? "Out of quota, limiting requests or not running: tried again soon"}>
                        waiting
                      </span>
                    ) : s.id === chosen?.id && standingIn ? (
                      <span className="mt-0.5 shrink-0 rounded bg-warn/15 px-1.5 text-[10px] text-warn">answering now</span>
                    ) : undefined
                  }
                  onClick={() => {
                    onChange(s.id);
                    close();
                  }}
                />
              ))}
          </div>
          {anyWaiting && onRetry && (
            <button
              onClick={() => {
                onRetry();
                close();
              }}
              className="mx-2.5 mt-1 text-xs text-accent hover:underline"
              title="Forget every wait: the next message tries your services in their usual order again"
            >
              Try them all again now
            </button>
          )}
          <p className="px-2.5 pb-1 pt-1.5 text-[11px] text-faint">The others stay behind your choice as backups. Change the list in Settings › Engine.</p>
          <EffortRow effort={effort} onEffort={onEffort} />
        </>
      )}
    </Popover>
  );
}

// ---------- agent + workspace ----------

export function AgentPicker({ agents, value, onChange }: { agents: Agent[]; value: string; onChange: (id: string) => void }) {
  const current = agents.find((a) => a.id === value);
  return (
    <Popover
      button={(_, toggle) => (
        <button onClick={toggle} className={chip} title="Agent">
          <Bot size={14} className="shrink-0" />
          <span className="truncate">{current?.name ?? "Agent"}</span>
        </button>
      )}
    >
      {(close) =>
        agents.map((a) => (
          <MenuItem
            key={a.id}
            label={a.name}
            description={a.description}
            selected={a.id === value}
            onClick={() => {
              onChange(a.id);
              close();
            }}
          />
        ))
      }
    </Popover>
  );
}

export function WorkspaceButton({ value, onChange }: { value: string | null; onChange: (v: string | null) => void }) {
  return (
    <div className="flex min-w-0 items-center">
      <button
        onClick={async () => {
          const dir = await open({ directory: true, title: "Choose a workspace folder" });
          if (typeof dir === "string") onChange(dir);
        }}
        title={value ?? "Give the agent a folder to work in"}
        className={chip}
      >
        <Folder size={14} className="shrink-0" />
        <span className="max-w-40 truncate">{value ? value.split(/[\\/]/).filter(Boolean).pop() : "Workspace"}</span>
      </button>
      {value && (
        <button onClick={() => onChange(null)} title="Remove workspace" className="p-1 text-faint hover:text-ink">
          <FolderX size={13} />
        </button>
      )}
    </div>
  );
}
