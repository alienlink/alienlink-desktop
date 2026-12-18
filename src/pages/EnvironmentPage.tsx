import clsx from "clsx";
import { Check, Cpu, Hammer, HardDrive, Loader2, MemoryStick, Monitor, Package, Plug, RefreshCw, Server, X } from "lucide-react";
import { useCallback, useEffect, useState, type ReactNode } from "react";
import { Button, Card, PageHeader, Progress, StatusDot } from "../components/ui";
import { api, type EnvInfo, type McpServerStatus, type Probe } from "../lib/api";
import { useApp } from "../lib/app-context";
import { formatBytes, modelLabel } from "../lib/format";

function Section({ icon: Icon, title, children, actions }: { icon: typeof Cpu; title: string; children: ReactNode; actions?: ReactNode }) {
  return (
    <Card className="p-5">
      <div className="mb-4 flex items-center gap-2">
        <Icon size={16} className="text-muted" />
        <h2 className="text-sm font-semibold">{title}</h2>
        <div className="flex-1" />
        {actions}
      </div>
      {children}
    </Card>
  );
}

function Row({ label, children, mono }: { label: string; children: ReactNode; mono?: boolean }) {
  return (
    <div className="flex items-baseline gap-4 py-1.5 text-sm">
      <span className="w-36 shrink-0 text-muted">{label}</span>
      <span className={clsx("min-w-0 flex-1 break-all text-ink", mono && "font-mono text-xs")}>{children}</span>
    </div>
  );
}

function ProbeRow({ p }: { p: Probe }) {
  return (
    <div className="flex items-center gap-3 py-1.5 text-sm">
      {p.found ? <Check size={15} className="shrink-0 text-accent" /> : <X size={15} className="shrink-0 text-faint" />}
      <span className="w-28 shrink-0">{p.name}</span>
      <span className={clsx("w-44 shrink-0 truncate text-xs", p.found ? "text-muted" : "text-faint")}>
        {p.found ? (p.version ?? "installed") : (p.version ?? "not found")}
      </span>
      <span className="min-w-0 flex-1 truncate font-mono text-[11px] text-faint" title={p.path ?? undefined}>
        {p.path}
      </span>
    </div>
  );
}

export function EnvironmentPage() {
  const { engine, settings } = useApp();
  const [info, setInfo] = useState<EnvInfo | null>(null);
  const [mcp, setMcp] = useState<McpServerStatus[]>([]);
  const [loading, setLoading] = useState(false);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const [i, m] = await Promise.all([api.environmentInfo(), api.mcpStatus()]);
      setInfo(i);
      setMcp(m);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const ramUsed = info ? info.ramTotal - info.ramAvailable : 0;

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <PageHeader
        title="Environment"
        subtitle="Everything AlienLink knows about this machine, its engine, and the tools it can reach."
        actions={
          <Button onClick={refresh} disabled={loading}>
            <RefreshCw size={14} className={loading ? "animate-spin" : ""} /> Refresh
          </Button>
        }
      />
      <div className="min-h-0 flex-1 overflow-y-auto">
        {!info ? (
          <div className="flex justify-center py-16 text-muted">
            <Loader2 className="animate-spin" />
          </div>
        ) : (
          <div className="mx-auto grid max-w-5xl grid-cols-1 gap-4 px-8 py-6 xl:grid-cols-2">
            <Section icon={Monitor} title="System">
              <Row label="Operating system">{info.os}</Row>
              <Row label="Architecture">{info.arch}</Row>
              <Row label="Computer name">{info.hostname || "unknown"}</Row>
              <Row label="CPU">{info.cpu || "unknown"}</Row>
              <Row label="Cores / threads">
                {info.cores} / {info.threads}
              </Row>
              <Row label="AlienLink">v{info.appVersion}</Row>
            </Section>

            <Section icon={MemoryStick} title="Memory & GPU">
              <div className="space-y-1.5 pb-3">
                <div className="flex justify-between text-sm">
                  <span className="text-muted">System RAM</span>
                  <span>
                    {formatBytes(ramUsed)} / {formatBytes(info.ramTotal)}
                  </span>
                </div>
                <Progress value={info.ramTotal ? ramUsed / info.ramTotal : 0} />
              </div>
              {info.gpus.length === 0 && <p className="text-sm text-muted">No GPU detected.</p>}
              {info.gpus.map((g, i) => (
                <div key={i} className="space-y-1.5 border-t border-line py-3">
                  <div className="flex justify-between text-sm">
                    <span className="font-medium">{g.name}</span>
                    {g.vramTotalMb != null && (
                      <span>
                        {formatBytes((g.vramUsedMb ?? 0) * 1048576)} / {formatBytes(g.vramTotalMb * 1048576)} VRAM
                      </span>
                    )}
                  </div>
                  {g.vramTotalMb != null && <Progress value={(g.vramUsedMb ?? 0) / g.vramTotalMb} />}
                  <div className="flex gap-4 text-xs text-muted">
                    {g.driver && <span>Driver {g.driver}</span>}
                    {info.cudaVersion && <span>CUDA {info.cudaVersion}</span>}
                    {g.utilization != null && <span>{g.utilization}% busy</span>}
                    {g.temperature != null && <span>{g.temperature}°C</span>}
                  </div>
                </div>
              ))}
            </Section>

            <Section icon={Server} title="Inference engine">
              <Row label="llama.cpp">
                {engine?.installed ? `${engine.installed.version} (${engine.installed.backend})` : "not installed"}
              </Row>
              <Row label="Status">
                <span className="inline-flex items-center gap-2">
                  <StatusDot status={engine?.status ?? "stopped"} /> {engine?.status ?? "unknown"}
                </span>
              </Row>
              <Row label="Loaded model">{engine?.modelId ? modelLabel(engine.modelId) : "none"}</Row>
              <Row label="Endpoint" mono>
                {engine?.port ? `http://127.0.0.1:${engine.port}/v1` : "not running"}
              </Row>
              <Row label="Default model">{settings?.defaultModel ? modelLabel(settings.defaultModel) : "none"}</Row>
              <Row label="Context window">
                {engine?.nCtx
                  ? `${engine.nCtx.toLocaleString()} tokens (loaded)`
                  : settings?.ctxSize === 0
                    ? "Auto (largest that fits)"
                    : `${settings?.ctxSize.toLocaleString()} tokens (setting)`}
              </Row>
              <Row label="GPU layers">{settings?.gpuLayers === -1 ? "auto (as many as fit)" : settings?.gpuLayers}</Row>
              {engine?.error && <p className="mt-2 text-xs text-danger">{engine.error}</p>}
            </Section>

            <Section icon={HardDrive} title="Storage">
              {info.storage.map((s) => (
                <div key={s.label} className="py-2">
                  <div className="flex justify-between text-sm">
                    <span>{s.label}</span>
                    <span className="text-muted">
                      {formatBytes(s.usedBytes)}
                      {s.diskFree != null && ` · ${formatBytes(s.diskFree)} free on disk`}
                    </span>
                  </div>
                  <div className="truncate font-mono text-[11px] text-faint" title={s.path}>
                    {s.path}
                  </div>
                </div>
              ))}
            </Section>

            <Section icon={Hammer} title="Developer apps">
              <p className="mb-2 text-xs text-faint">
                Agents with the "Dev apps &amp; builds" tools can open these, build with MSBuild, and generate, compile and
                package Unreal projects.
              </p>
              {info.devApps.length === 0 && <p className="text-sm text-muted">No Visual Studio, VS Code or Unreal Engine found.</p>}
              {info.devApps.map((a) => (
                <div key={a.id} className="border-t border-line py-2 first-of-type:border-t-0">
                  <div className="flex items-center gap-2 text-sm">
                    {a.exe ? <Check size={15} className="shrink-0 text-accent" /> : <X size={15} className="shrink-0 text-warn" />}
                    <span className="flex-1 truncate">{a.name}</span>
                    {a.version && <span className="text-xs text-muted">{a.version}</span>}
                  </div>
                  <div className="ml-6 truncate font-mono text-[11px] text-faint" title={a.path}>
                    {a.id} · {a.path}
                  </div>
                  {!a.exe && <div className="ml-6 text-[11px] text-warn">Editor not built yet; builds still work.</div>}
                  {Object.keys(a.tools).length > 0 && (
                    <div className="ml-6 mt-0.5 text-[11px] text-faint">{Object.keys(a.tools).join(" · ")}</div>
                  )}
                </div>
              ))}
            </Section>

            <Section icon={Package} title="Runtimes">
              <p className="mb-2 text-xs text-faint">Connectors (MCP servers) are launched with uv or Node.js.</p>
              {info.runtimes.map((p) => (
                <ProbeRow key={p.id} p={p} />
              ))}
            </Section>

            <Section icon={Plug} title="Apps & MCP servers">
              {info.apps.map((p) => (
                <ProbeRow key={p.id} p={p} />
              ))}
              <div className="mt-3 border-t border-line pt-3">
                {mcp.length === 0 && <p className="text-sm text-muted">No MCP servers set up. Add one on the Connectors page.</p>}
                {mcp.map((s) => (
                  <div key={s.name} className="flex items-center gap-3 py-1.5 text-sm">
                    <StatusDot status={s.status} />
                    <span className="w-32 shrink-0 truncate">{s.name}</span>
                    <span className="min-w-0 flex-1 truncate text-xs text-muted">
                      {s.status === "connected" ? `${s.tools.length} tools` : (s.error ?? s.status)}
                    </span>
                  </div>
                ))}
              </div>
            </Section>
          </div>
        )}
      </div>
    </div>
  );
}
