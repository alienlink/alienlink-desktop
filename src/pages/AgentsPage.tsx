import clsx from "clsx";
import { FileCode, Globe, Hammer, ImageIcon, Plug, Plus, SquareTerminal, Star, Trash2 } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import type { View } from "../App";
import { isActive, useRuns } from "../lib/runs";
import { AgentRuns } from "./AgentRuns";
import { Button, Card, Field, Input, PageHeader, Select, TextArea, Toggle } from "../components/ui";
import { api, defaultAgentId, errorText, loadable, type Agent, type McpServerStatus, type ToolGroup } from "../lib/api";
import { useApp } from "../lib/app-context";
import { isMac } from "../lib/platform";
import { formatBytes } from "../lib/format";

const TOOL_GROUPS: { id: ToolGroup; label: string; desc: string; icon: typeof FileCode }[] = [
  { id: "files", label: "Workspace files", desc: "List, read, search, write and edit files in the chat's workspace folder.", icon: FileCode },
  {
    id: "shell",
    label: "Shell commands",
    desc: `Run ${isMac ? "Terminal (sh)" : "PowerShell"} commands in the workspace folder.`,
    icon: SquareTerminal,
  },
  {
    id: "web",
    label: "Web",
    desc: "Search the web, fetch pages and find where the user is, so the agent looks up what it doesn't know instead of saying it can't. Needs no setup.",
    icon: Globe,
  },
  { id: "images", label: "Images", desc: "Create pictures from a description with the local image model (set it up on the Images page).", icon: ImageIcon },
  { id: "mcp", label: "MCP servers", desc: "Use tools from the MCP servers set up in Settings.", icon: Plug },
  {
    id: "apps",
    label: "Dev apps & builds",
    desc: "Open Visual Studio, VS Code and Unreal; build solutions with MSBuild; generate Unreal project files, compile and package.",
    icon: Hammer,
  },
];

const blank = (): Agent => ({
  id: "",
  name: "New agent",
  description: "",
  systemPrompt: "You are a helpful assistant.",
  // Web from the start, so a new agent can look things up (weather, news, where the user is).
  tools: ["web"],
  temperature: 0.7,
  autoApprove: false,
  modelId: null,
  mcpServers: null,
});

export function AgentsPage({ onNavigate }: { onNavigate: (v: View) => void }) {
  const [tab, setTab] = useState<"runs" | "setup">("runs");
  const runs = useRuns();
  const needYou = runs.filter((r) => r.status === "waiting").length;
  const working = runs.filter(isActive).length;
  const tabs = (
    <div className="flex rounded-lg bg-bg p-0.5 text-sm">
      {(
        [
          ["runs", working ? `Runs (${working})` : "Runs"],
          ["setup", "Set up"],
        ] as const
      ).map(([id, label]) => (
        <button
          key={id}
          onClick={() => setTab(id)}
          className={clsx("flex items-center gap-1.5 rounded-md px-3 py-1", tab === id ? "bg-raised text-ink" : "text-muted hover:text-ink")}
        >
          {label}
          {id === "runs" && needYou > 0 && <span className="h-2 w-2 rounded-full bg-warn" title={`${needYou} need you`} />}
        </button>
      ))}
    </div>
  );
  if (tab === "runs") {
    return (
      <div className="flex min-h-0 flex-1 flex-col">
        <PageHeader title="Agents" subtitle="Start agents on tasks, follow them as they work, and steer them." actions={tabs} />
        <div className="min-h-0 flex-1 overflow-y-auto">
          <AgentRuns onNavigate={onNavigate} />
        </div>
      </div>
    );
  }
  return <AgentSetup tabs={tabs} />;
}

function AgentSetup({ tabs }: { tabs: ReactNode }) {
  const { agents, localModels, refreshAgents, settings, refreshSettings } = useApp();
  const defaultId = defaultAgentId(agents, settings);
  const [selected, setSelected] = useState<string | null>(null);
  const [draft, setDraft] = useState<Agent | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    if (!draft && agents.length) {
      setSelected(agents[0].id);
      setDraft(agents[0]);
    }
  }, [agents, draft]);

  const pick = (a: Agent) => {
    setSelected(a.id);
    setDraft({ ...a });
    setError(null);
  };

  const update = (patch: Partial<Agent>) => {
    setDraft((d) => (d ? { ...d, ...patch } : d));
    setSaved(false);
  };

  const save = async () => {
    if (!draft) return;
    try {
      const a = await api.saveAgent(draft);
      await refreshAgents();
      setSelected(a.id);
      setDraft(a);
      setSaved(true);
      setError(null);
    } catch (e) {
      setError(errorText(e));
    }
  };

  // New chats start with this agent.
  const makeDefault = async (id: string) => {
    try {
      const s = await api.getSettings();
      await api.saveSettings({ ...s, defaultAgent: id });
      await refreshSettings();
    } catch (e) {
      setError(errorText(e));
    }
  };

  const remove = async () => {
    if (!draft?.id || !confirm(`Delete agent "${draft.name}"?`)) return;
    try {
      await api.deleteAgent(draft.id);
      await refreshAgents();
      setDraft(null);
    } catch (e) {
      setError(errorText(e));
    }
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <PageHeader
        title="Agents"
        subtitle="An agent is a system prompt, a set of tools and, optionally, its own model."
        actions={
          <>
            {tabs}
            <Button
              variant="primary"
              onClick={() => {
                setSelected(null);
                setDraft(blank());
              }}
            >
              <Plus size={15} /> New agent
            </Button>
          </>
        }
      />
      <div className="flex min-h-0 flex-1">
        <div className="w-64 shrink-0 space-y-1 overflow-y-auto border-r border-line p-3">
          {agents.map((a) => (
            <button
              key={a.id}
              onClick={() => pick(a)}
              className={clsx(
                "w-full rounded-lg px-3 py-2 text-left",
                selected === a.id ? "bg-hover" : "hover:bg-hover/60",
              )}
            >
              <div className="flex items-center gap-1.5 text-sm font-medium">
                <span className="min-w-0 truncate">{a.name}</span>
                {a.id === defaultId && (
                  <span title="New chats start with this agent">
                    <Star size={12} className="shrink-0 fill-accent text-accent" />
                  </span>
                )}
              </div>
              <div className="truncate text-xs text-muted">{a.description || "No description"}</div>
            </button>
          ))}
        </div>

        {draft && (
          <div className="min-h-0 flex-1 overflow-y-auto">
            <div className="mx-auto max-w-2xl space-y-5 px-8 py-6">
              <div className="grid grid-cols-2 gap-4">
                <Field label="Name">
                  <Input value={draft.name} onChange={(e) => update({ name: e.target.value })} />
                </Field>
                <Field label="Model" hint="Loaded automatically when this agent runs.">
                  <Select value={draft.modelId ?? ""} onChange={(e) => update({ modelId: e.target.value || null })}>
                    <option value="">Whatever is loaded</option>
                    {localModels.filter(loadable).map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name} · {formatBytes(m.size)}
                      </option>
                    ))}
                  </Select>
                </Field>
              </div>
              <Field label="Description">
                <Input value={draft.description} onChange={(e) => update({ description: e.target.value })} />
              </Field>
              <Field label="System prompt">
                <TextArea
                  rows={8}
                  value={draft.systemPrompt}
                  onChange={(e) => update({ systemPrompt: e.target.value })}
                  className="font-mono text-[13px]"
                />
              </Field>

              <div className="space-y-2">
                <span className="text-xs font-medium text-muted">Tools</span>
                <div className="grid grid-cols-2 gap-2">
                  {TOOL_GROUPS.map(({ id, label, desc, icon: Icon }) => {
                    const on = draft.tools.includes(id);
                    return (
                      <button
                        key={id}
                        onClick={() => update({ tools: on ? draft.tools.filter((t) => t !== id) : [...draft.tools, id] })}
                        className={clsx(
                          "rounded-xl border p-3 text-left transition-colors",
                          on ? "border-accent/50 bg-accent/5" : "border-line bg-panel hover:bg-hover",
                        )}
                      >
                        <div className="flex items-center gap-2 text-sm font-medium">
                          <Icon size={15} className={on ? "text-accent" : "text-muted"} /> {label}
                        </div>
                        <div className="mt-1 text-xs text-muted">{desc}</div>
                      </button>
                    );
                  })}
                </div>
                <p className="text-xs text-faint">
                  Tool use needs a model trained for function calling (Qwen3, Llama 3.1+, Mistral, gpt-oss, Gemma 3…).
                </p>
              </div>

              {draft.tools.includes("mcp") && (
                <ConnectorPicker value={draft.mcpServers ?? null} onChange={(mcpServers) => update({ mcpServers })} />
              )}

              <div className="grid grid-cols-2 gap-4">
                <Field label={`Temperature: ${draft.temperature.toFixed(2)}`}>
                  <input
                    type="range"
                    min={0}
                    max={1.5}
                    step={0.05}
                    value={draft.temperature}
                    onChange={(e) => update({ temperature: Number(e.target.value) })}
                    className="w-full accent-[var(--color-accent)]"
                  />
                </Field>
                <Card className="p-3">
                  <Toggle
                    checked={draft.autoApprove}
                    onChange={(v) => update({ autoApprove: v })}
                    label="Start chats in Auto mode"
                  />
                  <p className="mt-1.5 text-xs text-faint">
                    On: new chats with this agent run every tool without asking. Off: they start in Ask permissions. You
                    can change the mode per chat in the message box (Shift+Tab).
                  </p>
                </Card>
              </div>

              {error && <p className="text-sm text-danger">{error}</p>}
              <div className="flex items-center gap-2 border-t border-line pt-5">
                <Button variant="primary" onClick={save}>
                  Save agent
                </Button>
                {saved && <span className="text-sm text-accent">Saved</span>}
                <div className="flex-1" />
                {draft.id &&
                  (draft.id === defaultId ? (
                    <span className="flex items-center gap-1 text-xs text-muted">
                      <Star size={13} className="fill-accent text-accent" /> New chats start with this agent
                    </span>
                  ) : (
                    <Button onClick={() => makeDefault(draft.id)} title="Start new chats with this agent">
                      <Star size={14} /> Use for new chats
                    </Button>
                  ))}
                {draft.id && (
                  <Button variant="danger" onClick={remove}>
                    <Trash2 size={14} /> Delete
                  </Button>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

/**
 * Which connectors an agent uses. Every tool of every connector it gets goes with each message,
 * so a small model's context only fits a few: show what each one costs.
 */
function ConnectorPicker({ value, onChange }: { value: string[] | null; onChange: (v: string[] | null) => void }) {
  const { settings } = useApp();
  const [status, setStatus] = useState<McpServerStatus[]>([]);
  useEffect(() => {
    api.mcpStatus().then(setStatus).catch(() => {});
  }, []);
  const servers = settings?.mcpServers.filter((s) => s.enabled) ?? [];
  // About 3 characters a token, like the backend's estimate.
  const cost = (name: string) => {
    const tools = status.find((s) => s.name === name)?.tools ?? [];
    const chars = tools.reduce((n, t) => n + t.description.length + JSON.stringify(t.inputSchema ?? {}).length, 0);
    return { tools: tools.length, tokens: Math.round(chars / 3) };
  };
  // null: every connector, including ones added later. A list (even an empty one) is exactly those.
  const all = value === null;
  const picked = (name: string) => all || value.includes(name);
  const toggle = (name: string) => {
    const now = all ? servers.map((s) => s.name) : value;
    onChange(now.includes(name) ? now.filter((n) => n !== name) : [...now, name]);
  };
  const total = servers.filter((s) => picked(s.name)).reduce((n, s) => n + cost(s.name).tokens, 0);

  if (servers.length === 0) return null;
  return (
    <div className="space-y-2">
      <span className="text-xs font-medium text-muted">Connectors</span>
      <div className="flex flex-wrap gap-2">
        {servers.map((s) => {
          const c = cost(s.name);
          const on = picked(s.name);
          return (
            <button
              key={s.name}
              onClick={() => toggle(s.name)}
              className={clsx(
                "flex items-center gap-1.5 rounded-full border px-3 py-1 text-[13px] transition-colors",
                on ? "border-accent/50 bg-accent/5 text-ink" : "border-line bg-panel text-muted hover:bg-hover",
              )}
            >
              <Plug size={13} className={on ? "text-accent" : "text-faint"} />
              {s.name}
              {c.tools > 0 && <span className="text-xs text-faint">· {c.tools} tools · ~{(c.tokens / 1000).toFixed(1)}k tokens</span>}
            </button>
          );
        })}
      </div>
      <p className="text-xs text-faint">
        {all ? "Uses every connector, including ones you add later. " : value.length === 0 ? "No connector picked: this agent gets no connector tools. " : ""}
        The tools of each picked connector go with every message: about {(total / 1000).toFixed(1)}k tokens of the model's
        context. Pick only what this agent needs.
      </p>
    </div>
  );
}
