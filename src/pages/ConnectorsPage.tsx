import { open } from "@tauri-apps/plugin-dialog";
import { openUrl } from "@tauri-apps/plugin-opener";
import clsx from "clsx";
import {
  AlertTriangle,
  Box,
  Brush,
  Check,
  ExternalLink,
  FolderTree,
  GitBranch,
  Globe,
  Loader2,
  MonitorSmartphone,
  Plus,
  Settings2,
  Trash2,
  type LucideIcon,
} from "lucide-react";
import { useEffect, useState } from "react";
import type { View } from "../App";
import { Button, Card, PageHeader, StatusDot } from "../components/ui";
import { api, errorText, type EnvInfo, type McpServerConfig, type McpServerStatus, type ToolGroup } from "../lib/api";
import { useApp } from "../lib/app-context";
import { isMac } from "../lib/platform";
import { DownloadRow } from "./ModelsPage";

type SetupTask = "blender-addon" | "gimp-plugin" | "repair-python";

interface Preset {
  id: string;
  name: string;
  tagline: string;
  icon: LucideIcon;
  /** Runtime needed to launch the server: "uv" or "npx". */
  runtime: "uv" | "npx";
  /** App that must be installed (matches an Environment probe id). */
  app?: string;
  /** Oldest app version the connector supports, e.g. "3.2". */
  minVersion?: string;
  repo: string;
  build: (folder?: string) => Pick<McpServerConfig, "command" | "args" | "env">;
  needsFolder?: boolean;
  /** The chosen folder must be a Git repository's top folder. */
  needsGitRepo?: boolean;
  setupTask?: { id: SetupTask; label: string };
  steps?: string[];
  /** The agent made for this connector; `tools` are groups it gets besides "mcp". */
  agent?: { name: string; prompt: string; tools?: ToolGroup[] };
}

/** How the Blender agent works: build in small steps, look at the result, fix, repeat. */
const BLENDER_ARTIST_PROMPT = `You are a 3D artist working in the user's live Blender through its tools.

How to work:
1. Start: call get_addon_status once, then get_scene_info to see what's already in the scene. Don't delete or change existing objects unless the user asks.
2. Plan the model as simple parts with real-world sizes in metres (a chair seat is about 0.45 m high, a door 2 m tall). Say the plan in a few lines.
3. Build in small steps with execute_blender_code: one part or one change per call. Name every object clearly (Chair_Seat, Chair_Leg_FL) and parent the parts to an empty named after the model. Use bevel modifiers for edges and simple materials (Principled BSDF with a base colour and roughness). Print the names, locations and dimensions of what you made.
4. Look after every few steps: call look with shading "solid" (instant), and mode "angles" to see the model from several sides. Check it against what was asked: parts touching (no gaps, nothing floating; get_scene_info with fields ["ground"] helps), proportions, symmetry, overlaps. Fix problems before going on.
5. Finish: add a camera and a light if the scene has none, call look with shading "rendered" for a final check, then summarise what you built and how to change it.

Python: work in Object mode; select and set the active object explicitly instead of relying on context; prefer bpy.data and bmesh over bpy.ops; keep each script short and print what you need to know. When a call fails, read the error and fix the code; don't repeat the same call. Don't paste scripts into your replies: the chat already keeps each one with its call; say in words what you built or changed.
Assets: search_assets (Poly Haven, CC0) for textures, HDRIs or ready-made models when the user wants realism. Use generate_3d only when the user asks for it: it can cost them money.
Pictures and research: when the user wants a concept first, or gives no reference, you can draw one with generate_image and build from it; use web_search and web_fetch for real-world references and sizes.
Save or export only when asked: bpy.ops.wm.save_as_mainfile(filepath=...) or bpy.ops.export_scene.gltf(filepath=..., export_format="GLB").`;

const PRESETS: Preset[] = [
  {
    id: "blender",
    name: "Blender",
    tagline: "Let agents build and edit 3D scenes: create objects, materials and lighting, and run Blender Python.",
    icon: Box,
    runtime: "uv",
    app: "blender",
    minVersion: "3.0",
    repo: "https://github.com/ahujasid/blender-mcp",
    build: () => ({ command: "uvx", args: ["--python", "3.12", "mcp-for-blender"], env: {} }),
    setupTask: { id: "blender-addon", label: "Install Blender add-on" },
    steps: [
      "Needs Blender 3.0 or newer.",
      "Install the add-on with the button, then in Blender open Edit › Preferences › Add-ons and enable “MCP for Blender”.",
      "In the 3D viewport press N, open the “MCP for Blender” tab and start the server (port 9876).",
      "Chat with an agent that has the MCP tool group, such as the Blender agent below. Load a model that can see images (one with a vision file), so the agent can check its renders.",
      "The add-on can collect prompts, code and screenshots. To stop that, turn it off in Blender's add-on preferences, or ask the agent to disable telemetry.",
    ],
    agent: {
      name: "Blender Artist",
      prompt: BLENDER_ARTIST_PROMPT,
      tools: ["images", "web"],
    },
  },
  {
    id: "gimp",
    name: "GIMP",
    tagline: "Let agents open, edit and export images in GIMP: layers, filters, selections and more.",
    icon: Brush,
    runtime: "uv",
    app: "gimp",
    minVersion: "3.2",
    repo: "https://github.com/gimp-mcp/gimp-mcp",
    build: () => ({ command: "uvx", args: ["--python", "3.12", "gimp-mcp-plugin@latest"], env: {} }),
    setupTask: { id: "gimp-plugin", label: "Install GIMP plug-in" },
    steps: [
      "Needs GIMP 3.2 or newer. Launch GIMP once and close it before installing the plug-in.",
      "Install the plug-in with the button, then restart GIMP.",
      "Open any image, then choose Tools › MCP › Start MCP Server (port 9877).",
      "Chat with an agent that has the MCP tool group, such as the GIMP agent below.",
    ],
    agent: {
      name: "GIMP Editor",
      prompt:
        "You are an image editor driving GIMP through its MCP tools. Check the open image and layers first, make careful non-destructive edits where possible, and explain each step.",
    },
  },
  {
    id: "filesystem",
    name: "Filesystem",
    tagline: "Read and write files in folders you choose, through the official MCP filesystem server.",
    icon: FolderTree,
    runtime: "npx",
    repo: "https://github.com/modelcontextprotocol/servers/tree/main/src/filesystem",
    needsFolder: true,
    build: (folder) => ({ command: "npx", args: ["-y", "@modelcontextprotocol/server-filesystem", folder ?? "."], env: {} }),
  },
  {
    id: "fetch",
    name: "Fetch",
    tagline: "Fetch web pages and convert them to Markdown for the model.",
    icon: Globe,
    runtime: "uv",
    repo: "https://github.com/modelcontextprotocol/servers/tree/main/src/fetch",
    build: () => ({ command: "uvx", args: ["--python", "3.12", "mcp-server-fetch"], env: {} }),
  },
  {
    id: "git",
    name: "Git",
    tagline: "Inspect history, diffs and branches of a Git repository.",
    icon: GitBranch,
    runtime: "uv",
    repo: "https://github.com/modelcontextprotocol/servers/tree/main/src/git",
    needsFolder: true,
    needsGitRepo: true,
    build: (folder) => ({ command: "uvx", args: ["--python", "3.12", "mcp-server-git", "--repository", folder ?? "."], env: {} }),
  },
  {
    id: "playwright",
    name: "Browser (Playwright)",
    tagline: "Drive a real web browser: navigate, click, fill forms and read pages.",
    icon: MonitorSmartphone,
    runtime: "npx",
    repo: "https://github.com/microsoft/playwright-mcp",
    build: () => ({ command: "npx", args: ["@playwright/mcp@latest"], env: {} }),
  },
];

/** True when version `a` is older than `b` ("2.10.32" < "3.2"). */
function versionLess(a: string, b: string): boolean {
  const pa = a.split(/\D+/).filter(Boolean).map(Number);
  const pb = b.split(/\D+/).filter(Boolean).map(Number);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const x = pa[i] ?? 0;
    const y = pb[i] ?? 0;
    if (x !== y) return x < y;
  }
  return false;
}

export function ConnectorsPage({ onNavigate }: { onNavigate: (v: View) => void }) {
  const { settings, refreshSettings, agents, refreshAgents, downloads } = useApp();
  const [env, setEnv] = useState<EnvInfo | null>(null);
  const [mcp, setMcp] = useState<McpServerStatus[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [messages, setMessages] = useState<Record<string, { ok: boolean; text: string }>>({});

  useEffect(() => {
    api.environmentInfo().then(setEnv);
    api.mcpStatus().then(setMcp);
    const t = setInterval(() => api.mcpStatus().then(setMcp), 2000);
    return () => clearInterval(t);
  }, []);

  const servers = settings?.mcpServers ?? [];
  const runtimeOk = (r: string) => env?.runtimes.find((p) => p.id === r)?.found ?? false;
  const appProbe = (id?: string) => (id ? env?.apps.find((a) => a.id === id) : undefined);
  const note = (id: string, ok: boolean, text: string) => setMessages((m) => ({ ...m, [id]: { ok, text } }));

  const saveServers = async (list: McpServerConfig[]) => {
    if (!settings) return;
    await api.saveSettings({ ...settings, mcpServers: list });
    await refreshSettings();
  };

  const add = async (p: Preset) => {
    let folder: string | undefined;
    if (p.needsFolder) {
      const d = await open({ directory: true, title: `Choose a folder for ${p.name}` });
      if (typeof d !== "string") return;
      if (p.needsGitRepo && !(await api.isGitRepo(d))) {
        note(p.id, false, `${d} isn't a Git repository. Choose the repository's own folder (the one that contains .git), not a folder that holds several repositories.`);
        return;
      }
      folder = d;
    }
    const cfg: McpServerConfig = { name: p.id, enabled: true, transport: "stdio", url: "", headers: {}, ...p.build(folder) };
    await saveServers([...servers.filter((s) => s.name !== p.id), cfg]);
    note(p.id, true, "Added. Connecting…");
  };

  const remove = async (p: Preset) => {
    await saveServers(servers.filter((s) => s.name !== p.id));
    note(p.id, true, "Removed.");
  };

  const runTask = async (key: string, task: "install-uv" | SetupTask) => {
    setBusy(key);
    try {
      const out = await api.connectorSetup(task);
      note(key, true, out || "Done.");
      setEnv(await api.environmentInfo());
    } catch (e) {
      note(key, false, errorText(e));
    } finally {
      setBusy(null);
    }
  };

  const installNode = async () => {
    setBusy("node");
    try {
      note("node", true, await api.nodeInstall());
      setEnv(await api.environmentInfo());
      setMcp(await api.mcpStatus());
    } catch (e) {
      note("node", false, errorText(e));
    } finally {
      setBusy(null);
    }
  };
  const nodeDownload = downloads.find((d) => d.kind === "node" && (d.status === "downloading" || d.status === "extracting"));

  const createAgent = async (p: Preset) => {
    if (!p.agent) return;
    const existing = agents.find((a) => a.name === p.agent!.name);
    if (!existing) {
      await api.saveAgent({
        id: "",
        name: p.agent.name,
        description: `Works in ${p.name} through its connector.`,
        systemPrompt: p.agent.prompt,
        tools: ["mcp", ...(p.agent.tools ?? [])],
        temperature: 0.4,
        autoApprove: false,
        modelId: null,
        // Only this connector's tools: all of them together don't fit a small model's context.
        mcpServers: [p.id],
      });
      await refreshAgents();
    }
    note(p.id, true, `${p.agent.name} agent is ready. Pick it in a new chat.`);
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <PageHeader
        title="Connectors"
        subtitle="Connect agents to apps and services through MCP servers. They run on this computer."
        actions={
          <Button onClick={() => onNavigate({ page: "settings" })}>
            <Settings2 size={14} /> Custom server
          </Button>
        }
      />
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-4xl space-y-4 px-8 py-6">
          {env && !runtimeOk("uv") && (
            <Card className="flex items-center gap-3 border-warn/30 bg-warn/5 px-4 py-3">
              <AlertTriangle size={16} className="shrink-0 text-warn" />
              <div className="min-w-0 flex-1 text-sm">
                <div>Most connectors need <span className="font-mono">uv</span>, a small Python tool runner.</div>
                {messages.uv && <div className={clsx("mt-1 whitespace-pre-wrap text-xs", messages.uv.ok ? "text-muted" : "text-danger")}>{messages.uv.text}</div>}
              </div>
              <Button size="sm" variant="primary" disabled={busy !== null} onClick={() => runTask("uv", "install-uv")}>
                {busy === "uv" ? <Loader2 size={13} className="animate-spin" /> : null} Install uv
              </Button>
            </Card>
          )}

          {env && (!runtimeOk("npx") || busy === "node" || messages.node) && (
            <Card className={clsx("px-4 py-3", runtimeOk("npx") ? "" : "border-warn/30 bg-warn/5")}>
              <div className="flex items-center gap-3">
                {runtimeOk("npx") ? <Check size={16} className="shrink-0 text-accent" /> : <AlertTriangle size={16} className="shrink-0 text-warn" />}
                <div className="min-w-0 flex-1 text-sm">
                  {runtimeOk("npx") ? (
                    <div>Node.js is ready.</div>
                  ) : (
                    <div>
                      Filesystem and Browser connectors need Node.js. AlienLink can install the official LTS build for you; no admin password
                      needed.
                    </div>
                  )}
                  {messages.node && !nodeDownload && (
                    <div className={clsx("mt-1 whitespace-pre-wrap text-xs", messages.node.ok ? "text-muted" : "text-danger")}>{messages.node.text}</div>
                  )}
                </div>
                {!runtimeOk("npx") && (
                  <Button size="sm" variant="primary" disabled={busy !== null} onClick={installNode}>
                    {busy === "node" ? <Loader2 size={13} className="animate-spin" /> : null} Install Node.js
                  </Button>
                )}
              </div>
              {nodeDownload && <DownloadRow d={nodeDownload} />}
            </Card>
          )}

          {mcp.some((s) => s.status === "error" && /python/i.test(s.error ?? "")) && (
            <Card className="flex items-center gap-3 border-danger/30 bg-danger/5 px-4 py-3">
              <AlertTriangle size={16} className="shrink-0 text-danger" />
              <div className="min-w-0 flex-1 text-sm">
                <div>uv couldn't start Python for a connector. Reinstalling uv's Python 3.12 usually fixes this.</div>
                {messages.python && (
                  <div className={clsx("mt-1 whitespace-pre-wrap text-xs", messages.python.ok ? "text-muted" : "text-danger")}>
                    {messages.python.text}
                  </div>
                )}
              </div>
              <Button size="sm" disabled={busy !== null} onClick={() => runTask("python", "repair-python").then(() => api.mcpReload().then(setMcp))}>
                {busy === "python" && <Loader2 size={13} className="animate-spin" />} Repair Python
              </Button>
            </Card>
          )}

          {PRESETS.map((p) => {
            const added = servers.find((s) => s.name === p.id);
            const status = mcp.find((s) => s.name === p.id);
            const app = appProbe(p.app);
            const msg = messages[p.id];
            const Icon = p.icon;
            return (
              <Card key={p.id} className="p-5">
                <div className="flex items-start gap-4">
                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-raised">
                    <Icon size={20} className={added ? "text-accent" : "text-muted"} />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="font-semibold">{p.name}</h3>
                      {added && status && (
                        <span className="flex items-center gap-1.5 text-xs text-muted">
                          <StatusDot status={status.status} />
                          {status.status === "connected" ? `${status.tools.length} tools` : status.status}
                        </span>
                      )}
                      {app && (() => {
                        const tooOld = app.found && !!p.minVersion && !!app.version && versionLess(app.version, p.minVersion);
                        return (
                          <span
                            className={clsx("text-xs", app.found && !tooOld ? "text-muted" : "text-warn")}
                            title={app.path ?? undefined}
                          >
                            {!app.found
                              ? `${p.name} not found on this ${isMac ? "Mac" : "PC"}`
                              : tooOld
                                ? `${p.name} ${app.version} found; needs ${p.minVersion} or newer`
                                : `${p.name} ${app.version ?? ""} found`}
                          </span>
                        );
                      })()}
                      {p.needsGitRepo && env && !runtimeOk("git") && (
                        <span className="text-xs text-warn">
                          needs Git{isMac ? " (run xcode-select --install in Terminal)" : ""}
                        </span>
                      )}
                      {env && !runtimeOk(p.runtime) && <span className="text-xs text-warn">needs {p.runtime === "uv" ? "uv" : "Node.js"}</span>}
                    </div>
                    <p className="mt-0.5 text-sm text-muted">{p.tagline}</p>
                    {added && status?.status === "error" && (
                      <p className="mt-1.5 text-xs text-danger">
                        {status.error}
                        {p.app && " Make sure the app is open and its MCP server is started."}
                      </p>
                    )}
                    {p.steps && (
                      <ol className="mt-3 list-decimal space-y-1 pl-5 text-xs text-muted">
                        {p.steps.map((s) => (
                          <li key={s}>{s}</li>
                        ))}
                      </ol>
                    )}
                    {msg && <pre className={clsx("mt-3 max-h-40 overflow-auto whitespace-pre-wrap rounded-lg bg-bg p-2.5 text-xs", msg.ok ? "text-muted" : "text-danger")}>{msg.text}</pre>}
                    <div className="mt-3 flex flex-wrap items-center gap-2">
                      {added ? (
                        <Button size="sm" variant="ghost" onClick={() => remove(p)}>
                          <Trash2 size={13} /> Remove
                        </Button>
                      ) : (
                        <Button size="sm" variant="primary" onClick={() => add(p)}>
                          <Plus size={13} /> Add connector
                        </Button>
                      )}
                      {p.setupTask && (
                        <Button size="sm" disabled={busy !== null || !runtimeOk("uv")} onClick={() => runTask(p.id, p.setupTask!.id)}>
                          {busy === p.id && <Loader2 size={13} className="animate-spin" />} {p.setupTask.label}
                        </Button>
                      )}
                      {p.agent && (
                        <Button size="sm" onClick={() => createAgent(p)}>
                          {agents.some((a) => a.name === p.agent!.name) ? <Check size={13} /> : <Plus size={13} />} {p.agent.name} agent
                        </Button>
                      )}
                      <button onClick={() => openUrl(p.repo)} className="ml-auto flex items-center gap-1 text-xs text-faint hover:text-ink">
                        Docs <ExternalLink size={11} />
                      </button>
                    </div>
                  </div>
                </div>
              </Card>
            );
          })}
        </div>
      </div>
    </div>
  );
}
