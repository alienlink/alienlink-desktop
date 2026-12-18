import clsx from "clsx";
import {
  Check,
  ChevronRight,
  FilePen,
  FileText,
  FolderOpen,
  Globe,
  ImageIcon,
  ListChecks,
  Loader2,
  MapPin,
  Plug,
  AppWindow,
  Hammer,
  Search,
  ShieldAlert,
  SquareTerminal,
  X,
} from "lucide-react";
import { useState } from "react";
import type { Message, ToolCall } from "../../lib/api";
import { parsePlan, planProgress } from "../../lib/plan";
import { Button } from "../ui";
import { MessageImages } from "./MessageImages";

export function parseArgs(raw: string): Record<string, unknown> {
  try {
    const v = JSON.parse(raw || "{}");
    return v && typeof v === "object" ? v : {};
  } catch {
    return {};
  }
}

/** A URL as a person would say it: just its site, without "www.", the path or the query. */
export function siteOf(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url.length > 40 ? `${url.slice(0, 39)}…` : url;
  }
}

function quoted(text: string, max = 48): string {
  const t = text.trim().replace(/\s+/g, " ");
  return `"${t.length > max ? `${t.slice(0, max - 1)}…` : t}"`;
}

/** Tools whose steps are told as a short story (what it's doing, then how it went). */
const NARRATED = new Set(["web_search", "web_fetch", "get_location"]);

/**
 * A step in a few plain words, for the Working list and the tool card: what the agent is doing
 * and, once done, how it went ("8 results", "didn't work, moving on"), so the user can follow it
 * looking things up without reading URLs and raw results. `failed` covers pages that answered with
 * an error too (the tool itself worked, the page didn't).
 */
export function narrate(
  name: string,
  args: Record<string, unknown>,
  result: Message | undefined,
): { label: string; note: string; failed: boolean } {
  const s = (k: string) => (typeof args[k] === "string" ? (args[k] as string) : "");
  const text = result?.content ?? "";
  const failed = result ? result.toolStatus !== "ok" : false;
  switch (name) {
    case "web_search": {
      const q = quoted(s("query"));
      if (!result) return { label: `Searching for ${q}`, note: "", failed: false };
      if (failed) return { label: `Searched for ${q}`, note: "search failed, trying another way", failed: true };
      const hits = (text.match(/^\d+\. /gm) ?? []).length;
      if (!hits) return { label: `Searched for ${q}`, note: "nothing found, trying another way", failed: true };
      const from = /Wikipedia results/.test(text) ? " from Wikipedia" : "";
      return { label: `Searched for ${q}`, note: `${hits} result${hits === 1 ? "" : "s"}${from}`, failed: false };
    }
    case "web_fetch": {
      const site = siteOf(s("url"));
      if (!result) return { label: `Reading ${site}`, note: "", failed: false };
      if (failed) return { label: `Couldn't reach ${site}`, note: "moving on", failed: true };
      const code = Number(/^HTTP (\d{3})/.exec(text)?.[1] ?? 0);
      if (code >= 400) return { label: `${site} didn't work`, note: `error ${code}, moving on`, failed: true };
      return { label: `Read ${site}`, note: "got it", failed: false };
    }
    case "get_location": {
      if (!result) return { label: "Finding your location", note: "", failed: false };
      if (failed) return { label: "Couldn't find your location", note: "", failed: true };
      const place =
        /in or near (.+?)\.(?: Coordinates| Time zone| Found)/.exec(text)?.[1] ?? /Settings\): (.+?)\.\s*$/.exec(text)?.[1] ?? "";
      return { label: place ? `You're in ${place}` : "Found your location", note: "", failed: false };
    }
  }
  const { verb, detail } = describe(name, args);
  return { label: detail ? `${verb}: ${detail}` : verb, note: "", failed };
}

/** A tool call in plain words: an icon, a verb ("Search web") and what it's about. */
export function describe(name: string, args: Record<string, unknown>) {
  const s = (k: string) => (typeof args[k] === "string" ? (args[k] as string) : "");
  switch (name) {
    case "list_directory":
      return { icon: FolderOpen, verb: "List", detail: s("path") || "." };
    case "read_file":
      return { icon: FileText, verb: "Read", detail: s("path") };
    case "write_file":
      return { icon: FilePen, verb: "Write", detail: s("path") };
    case "edit_file":
      return { icon: FilePen, verb: "Edit", detail: s("path") };
    case "search_files":
      return { icon: Search, verb: "Search files", detail: s("pattern") };
    case "run_command":
      return { icon: SquareTerminal, verb: args.background ? "Run in background" : "Run", detail: s("command") };
    case "read_task_output":
      return { icon: SquareTerminal, verb: "Check task", detail: s("task_id") };
    case "stop_task":
      return { icon: SquareTerminal, verb: "Stop task", detail: s("task_id") };
    case "list_apps":
      return { icon: AppWindow, verb: "List dev apps", detail: "" };
    case "open_app":
      return { icon: AppWindow, verb: `Open ${s("app")}`, detail: s("path") };
    case "unreal":
      return { icon: Hammer, verb: `Unreal: ${s("action").replace(/_/g, " ")}`, detail: s("project") };
    case "msbuild":
      return { icon: Hammer, verb: `MSBuild${s("target") ? ` ${s("target")}` : ""}`, detail: s("path") };
    case "generate_image":
      return { icon: ImageIcon, verb: "Create picture", detail: s("prompt") };
    case "web_search":
      return { icon: Search, verb: "Search web", detail: s("query") };
    case "web_fetch":
      return { icon: Globe, verb: "Read", detail: siteOf(s("url")) };
    case "get_location":
      return { icon: MapPin, verb: "Find location", detail: "" };
    case "update_plan": {
      // The full list is pinned above the message box; here, just where it stood.
      const steps = parsePlan(JSON.stringify(args));
      const now = steps?.find((x) => x.status === "in_progress");
      return {
        icon: ListChecks,
        verb: "Plan",
        detail: steps ? `${planProgress(steps)}${now ? ` · now: ${now.step}` : ""}` : "",
      };
    }
    default: {
      const [, server, tool] = name.split("__");
      return { icon: Plug, verb: tool ?? name, detail: server ? `via ${server}` : "" };
    }
  }
}

/** Arguments that hold a script (Blender's `execute_blender_code`, GIMP's Python): long and multi-line. */
const SCRIPT_KEYS = ["code", "script", "python", "source"];
function isScript(key: string, value: unknown): value is string {
  if (typeof value !== "string") return false;
  return SCRIPT_KEYS.includes(key.toLowerCase()) ? value.includes("\n") || value.length > 120 : value.split("\n").length > 4;
}

/** A script, folded: it's there to check, not to read every time. */
function ScriptBlock({ label, code }: { label: string; code: string }) {
  const [open, setOpen] = useState(false);
  const lines = code.split("\n").length;
  return (
    <div className="rounded-md bg-bg">
      <button
        onClick={() => setOpen(!open)}
        className="flex w-full items-center gap-1.5 px-2 py-1.5 text-left text-xs text-muted hover:text-ink"
        title={open ? "Hide the script" : "Show the script"}
      >
        <ChevronRight size={12} className={clsx("shrink-0 transition-transform", open && "rotate-90")} />
        <span className="font-mono">{label}</span>
        <span className="text-faint">· {lines} {lines === 1 ? "line" : "lines"}</span>
      </button>
      {open && <pre className="max-h-72 overflow-auto border-t border-line p-2 font-mono text-xs text-ink">{code}</pre>}
    </div>
  );
}

/** A tool's arguments: scripts folded on their own, everything else as JSON. */
function ArgsView({ args, className }: { args: Record<string, unknown>; className: string }) {
  const scripts = Object.entries(args).filter(([k, v]) => isScript(k, v)) as [string, string][];
  const rest = Object.fromEntries(Object.entries(args).filter(([k, v]) => !isScript(k, v)));
  return (
    <div className="space-y-1.5">
      {(Object.keys(rest).length > 0 || scripts.length === 0) && <pre className={className}>{JSON.stringify(rest, null, 2)}</pre>}
      {scripts.map(([k, v]) => (
        <ScriptBlock key={k} label={k} code={v} />
      ))}
    </div>
  );
}

function ApprovalPreview({ name, args }: { name: string; args: Record<string, unknown> }) {
  if (name === "write_file" && typeof args.content === "string") {
    return <pre className="max-h-64 overflow-auto rounded-md bg-bg p-2.5 font-mono text-xs text-ink">{args.content}</pre>;
  }
  if (name === "edit_file") {
    return (
      <div className="space-y-1.5 font-mono text-xs">
        <pre className="max-h-40 overflow-auto rounded-md bg-danger/10 p-2.5 text-danger">{String(args.old_string ?? "")}</pre>
        <pre className="max-h-40 overflow-auto rounded-md bg-accent/10 p-2.5 text-accent">{String(args.new_string ?? "")}</pre>
      </div>
    );
  }
  if (name === "run_command") {
    return <pre className="overflow-auto rounded-md bg-bg p-2.5 font-mono text-xs text-ink">{String(args.command ?? "")}</pre>;
  }
  return <ArgsView args={args} className="max-h-48 overflow-auto rounded-md bg-bg p-2.5 font-mono text-xs text-muted" />;
}

export function ToolCallCard({
  call,
  result,
  pendingApproval,
  running,
  onResolve,
  conversationId,
}: {
  call: ToolCall;
  result: Message | undefined;
  pendingApproval: boolean;
  running: boolean;
  /** Allow or deny; a deny may say why (the agent sees the reason). */
  onResolve: (approved: boolean, reason?: string) => void;
  /** Needed to show pictures a tool made (generate_image). */
  conversationId?: string;
}) {
  const [open, setOpen] = useState(false);
  const [denying, setDenying] = useState(false);
  const [reason, setReason] = useState("");
  const args = parseArgs(call.arguments);
  const { icon: Icon, verb, detail } = describe(call.name, args);
  const story = NARRATED.has(call.name) ? narrate(call.name, args, result) : null;
  // A page that answered with an error counts as failed, though the tool itself worked.
  const status = story?.failed && result?.toolStatus === "ok" ? "error" : result?.toolStatus;
  const waiting = !result && running && !pendingApproval;

  return (
    <div
      className={clsx(
        "overflow-hidden rounded-lg border text-sm",
        pendingApproval ? "border-warn/50 bg-warn/5" : "border-line bg-panel",
      )}
    >
      <button onClick={() => setOpen(!open)} className="flex w-full items-center gap-2 px-3 py-2 text-left hover:bg-hover/50">
        <ChevronRight size={14} className={clsx("shrink-0 text-faint transition-transform", open && "rotate-90")} />
        <Icon size={15} className="shrink-0 text-muted" />
        {story ? (
          <>
            <span className="min-w-0 truncate font-medium" title={story.label}>
              {story.label}
            </span>
            <span className="min-w-0 flex-1 truncate text-xs text-faint">{story.note && `· ${story.note}`}</span>
          </>
        ) : (
          <>
            <span className="shrink-0 font-medium">{verb}</span>
            <span className="min-w-0 flex-1 truncate font-mono text-xs text-muted">{detail}</span>
          </>
        )}
        {waiting && <Loader2 size={14} className="shrink-0 animate-spin text-muted" />}
        {status === "ok" && <Check size={14} className="shrink-0 text-accent" />}
        {status === "error" && <X size={14} className="shrink-0 text-danger" />}
        {status === "denied" && <span className="shrink-0 text-xs text-faint">declined</span>}
      </button>

      {pendingApproval && (
        <div className="space-y-2.5 border-t border-warn/30 px-3 py-3">
          <div className="flex items-center gap-2 text-xs text-warn">
            <ShieldAlert size={14} /> The agent wants to run this. Allow it?
          </div>
          <ApprovalPreview name={call.name} args={args} />
          {denying ? (
            <div className="flex gap-2">
              <input
                autoFocus
                value={reason}
                onChange={(e) => setReason(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") onResolve(false, reason);
                  if (e.key === "Escape") setDenying(false);
                }}
                placeholder="Tell the agent why, or what to do instead (optional)"
                className="min-w-0 flex-1 rounded-md border border-line bg-bg px-2.5 py-1 text-sm outline-none focus:border-accent/60"
              />
              <Button size="sm" variant="danger" onClick={() => onResolve(false, reason)}>
                Deny
              </Button>
              <Button size="sm" variant="ghost" onClick={() => setDenying(false)}>
                Back
              </Button>
            </div>
          ) : (
            <div className="flex gap-2">
              <Button size="sm" variant="primary" onClick={() => onResolve(true)}>
                Allow
              </Button>
              <Button size="sm" onClick={() => setDenying(true)}>
                Deny…
              </Button>
            </div>
          )}
        </div>
      )}

      {conversationId && result?.images?.length ? (
        <div className="border-t border-line px-3 py-2.5 [&>div]:justify-start">
          <MessageImages conversationId={conversationId} images={result.images} />
        </div>
      ) : null}

      {open && (
        <div className="space-y-2 border-t border-line px-3 py-2.5">
          <div>
            <div className="mb-1 text-[11px] uppercase tracking-wide text-faint">Arguments</div>
            <ArgsView args={args} className="max-h-48 overflow-auto rounded-md bg-bg p-2 font-mono text-xs text-muted" />
          </div>
          {result && (
            <div>
              <div className="mb-1 text-[11px] uppercase tracking-wide text-faint">Result</div>
              <pre
                className={clsx(
                  "max-h-72 overflow-auto whitespace-pre-wrap rounded-md bg-bg p-2 font-mono text-xs",
                  status === "error" ? "text-danger" : "text-ink",
                )}
              >
                {result.content}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
