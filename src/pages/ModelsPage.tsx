import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open } from "@tauri-apps/plugin-dialog";
import { openUrl } from "@tauri-apps/plugin-opener";
import clsx from "clsx";
import {
  ArrowLeft,
  BadgeCheck,
  Ban,
  Download,
  Eye,
  FileType,
  FolderOpen,
  Heart,
  Loader2,
  MessageSquareText,
  Play,
  Puzzle,
  RefreshCw,
  Search,
  Shield,
  ShieldCheck,
  ShieldOff,
  Square,
  Star,
  Terminal,
  Trash2,
  X,
  Zap,
} from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Button, Card, Input, PageHeader, Progress, Select, StatusDot } from "../components/ui";
import {
  api,
  errorText,
  isAddon,
  isLocalAddon,
  isRunnable,
  loadable,
  NO_ARCH,
  unsupportedLabel,
  unsupportedText,
  type DownloadProgress,
  type FitInfo,
  type HfModel,
  type HfVariant,
  type LocalModel,
  type Moe,
  type SmallestBuild,
} from "../lib/api";
import { useApp } from "../lib/app-context";
import { formatBytes, formatCount, formatDuration, formatSpeed, modelLabel, relativeTime } from "../lib/format";
import { publisherOf, trustedPublisher } from "../lib/publishers";
import { modelStyle } from "../lib/modelStyle";
import { CODING_SUGGESTIONS, STARTER_SUGGESTIONS, SUGGESTIONS_REVIEWED, chooseBuild, type Suggestion } from "../lib/suggestions";
import { isMac } from "../lib/platform";
import { FitBadge, confirmLoad, memoryFit, useFitInfo } from "../components/FitBadge";
import { AssessPanel, abilitiesFor, useHardware, useLocalModels, useRepoAbilities } from "../components/DownloadCheck";
import { assess } from "../lib/assess";
import { CHAT_TASKS, TaskChip, TaskPicker, TasksIcon, taskInfo } from "../components/TaskFilter";

function EngineLogs() {
  const [lines, setLines] = useState<string[]>([]);
  const ref = useRef<HTMLPreElement>(null);
  useEffect(() => {
    api.engineLogs().then(setLines);
    const un = listen<string>("engine-log", (e) => setLines((l) => [...l.slice(-399), e.payload]));
    return () => {
      un.then((f) => f());
    };
  }, []);
  useEffect(() => {
    if (ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [lines]);
  return (
    <pre ref={ref} className="mt-3 h-56 overflow-auto rounded-lg bg-bg p-3 font-mono text-[11px] leading-relaxed text-muted">
      {lines.length ? lines.join("\n") : "No output yet."}
    </pre>
  );
}

/** "1.2 GB / 4.6 GB · 12.3 MB/s · 5 min left": speed and time left once the speed is known. */
function progressText(d: DownloadProgress): string {
  const parts = [`${formatBytes(d.received)} / ${formatBytes(d.total)}`];
  if (d.bytesPerSec != null) {
    parts.push(formatSpeed(d.bytesPerSec));
    if (d.bytesPerSec > 0 && d.total && d.total > d.received) {
      parts.push(`${formatDuration((d.total - d.received) / d.bytesPerSec)} left`);
    }
  }
  return parts.join(" · ");
}

export function DownloadRow({ d }: { d: DownloadProgress }) {
  const frac = d.total ? d.received / d.total : null;
  return (
    <div className="space-y-1.5 py-2.5">
      <div className="flex items-center gap-2 text-sm">
        <span className="min-w-0 flex-1 truncate">{d.label}</span>
        <span className="shrink-0 text-xs text-muted">
          {d.status === "downloading" && progressText(d)}
          {d.status === "extracting" && "Extracting…"}
          {d.status === "done" &&
            (d.verified ? (
              <span className="flex items-center gap-1 text-accent" title={VERIFIED_TITLE}>
                <BadgeCheck size={12} /> Done · verified
              </span>
            ) : (
              "Done"
            ))}
          {d.status === "cancelled" && "Cancelled"}
          {d.status === "error" && <span className="text-danger">Failed</span>}
        </span>
        {d.status === "error" && d.kind === "model" && (
          <Button size="sm" onClick={() => api.retryDownload(d.id)} title="Continue from where it stopped">
            <RefreshCw size={12} /> Try again
          </Button>
        )}
        {(d.status === "downloading" || d.status === "error" || d.status === "cancelled") &&
          (d.kind === "model" || d.kind === "import") && (
          <button
            title={
              d.status === "downloading" && d.kind === "import"
                ? "Cancel (the original file stays where it is)"
                : d.status === "downloading"
                ? "Cancel (keeps the partial file, so downloading it again resumes)"
                : d.status === "error"
                  ? "Dismiss (it won't continue on the next start)"
                  : "Dismiss"
            }
            onClick={() => (d.status === "downloading" ? api.cancelDownload(d.id) : api.clearDownloads())}
            className="text-faint hover:text-ink"
          >
            <X size={14} />
          </button>
        )}
      </div>
      {(d.status === "downloading" || d.status === "extracting") && (
        <Progress value={d.status === "extracting" ? null : frac} />
      )}
      {d.error && (
        // While downloading, the note is a retry after a dropped connection, not a failure.
        <p className={clsx("text-xs", d.status === "downloading" ? "text-warn" : "text-danger")}>{d.error}</p>
      )}
    </div>
  );
}

function EngineCard() {
  const { engine, downloads, settings } = useApp();
  const [backend, setBackend] = useState("auto");
  const [detected, setDetected] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showLogs, setShowLogs] = useState(false);

  const installedBackend = engine?.installed?.backend;
  useEffect(() => {
    api.engineDetectBackend().then(setDetected);
  }, []);
  // The list shows the engine that's installed (after an install too), not "Auto": "Auto (vulkan)"
  // with SYCL installed read as if Vulkan were running.
  useEffect(() => {
    // Macs list only Metal, under "auto".
    if (installedBackend && !isMac) setBackend(installedBackend);
    else if (settings) setBackend(settings.engineBackend || "auto");
  }, [installedBackend, settings?.engineBackend]);

  const install = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.engineInstall(backend);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };

  const active = downloads.find((d) => d.kind === "engine" && (d.status === "downloading" || d.status === "extracting"));
  const installed = engine?.installed;

  // Chats go to another engine (Settings › Engine): say which, and whether it answers.
  if (engine?.external) {
    return (
      <Card className="p-5">
        <div className="flex items-center gap-2">
          <h2 className="font-semibold">Inference engine</h2>
          <span className="rounded-md bg-raised px-1.5 py-0.5 font-mono text-[11px] text-muted">
            {/^https?:\/\//.test(engine.external) ? "external" : "cloud"} · {engine.external}
          </span>
        </div>
        <div className="mt-1.5 flex items-center gap-2 text-sm text-muted">
          <StatusDot status={engine.status} />
          {engine.status === "ready" && (
            <>
              Chats go to <span className="text-ink">{modelLabel(engine.modelId)}</span>{" "}
              {/^https?:\/\//.test(engine.external) ? "on the external engine." : `at ${engine.external}, over the internet.`}
            </>
          )}
          {engine.status === "stopped" && "Not checked yet: the next chat connects to it."}
          {engine.status === "error" && <span className="text-danger">{engine.error}</span>}
        </div>
        {/^https?:\/\//.test(engine.external) ? (
          <p className="mt-2 text-xs text-faint">
            AlienLink's own llama.cpp is stopped while this is on (the two would share this computer's memory), so the models
            below can't be loaded here. Change it in Settings › Engine.
          </p>
        ) : (
          <p className="mt-2 text-xs text-faint">
            {engine.localModel ? (
              <>
                Also loaded on this computer:{" "}
                <span className="text-ink">{modelLabel(engine.localModel)}</span>
                {engine.localStatus === "starting" ? " (loading…)" : ""}. Chats set to{" "}
              </>
            ) : (
              <>A cloud service uses no memory here, so you can still load a model below. Chats set to </>
            )}
            <span className="text-muted">This computer</span> in the message box use it; the others go to the cloud.
          </p>
        )}
      </Card>
    );
  }

  return (
    <Card className="p-5">
      <div className="flex items-start gap-4">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <h2 className="font-semibold">Inference engine</h2>
            {installed && (
              <span className="rounded-md bg-raised px-1.5 py-0.5 font-mono text-[11px] text-muted">
                llama.cpp {installed.version} · {installed.backend}
              </span>
            )}
          </div>
          {installed ? (
            <div className="mt-1.5 flex items-center gap-2 text-sm text-muted">
              <StatusDot status={engine.status} />
              {engine.status === "ready" && (
                <>
                  Serving <span className="text-ink">{modelLabel(engine.modelId)}</span> on port {engine.port}
                </>
              )}
              {engine.status === "starting" && <>Loading {modelLabel(engine.modelId)}…</>}
              {engine.status === "stopped" && "Idle. Load a model from your library below."}
              {engine.status === "error" && <span className="text-danger">{engine.error}</span>}
            </div>
          ) : (
            <p className="mt-1 text-sm text-muted">
              AlienLink runs models with llama.cpp. Install it once; it's downloaded from the official GitHub releases.
              {detected && (
                <>
                  {" "}
                  Detected best backend: <span className="text-ink">{detected.toUpperCase()}</span>.
                </>
              )}
            </p>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {installed && engine.status !== "stopped" && (
            <Button size="sm" onClick={() => api.engineStop()}>
              <Square size={12} /> Stop
            </Button>
          )}
          {installed && (
            <Button size="sm" variant="ghost" onClick={() => setShowLogs(!showLogs)}>
              <Terminal size={14} /> Logs
            </Button>
          )}
        </div>
      </div>

      {active ? (
        <div className="mt-3">
          <DownloadRow d={active} />
        </div>
      ) : (
        <div className="mt-4 flex items-end gap-2">
          <div className="w-72">
            <Select value={backend} onChange={(e) => setBackend(e.target.value)}>
              {isMac ? (
                <option value="auto">Metal (Apple GPU)</option>
              ) : (
                <>
                  <option value="auto">Auto: best for this PC{detected ? ` (${detected})` : ""}</option>
                  <option value="cuda">NVIDIA CUDA</option>
                  <option value="vulkan">Vulkan (any GPU)</option>
                  <option value="sycl">Intel SYCL (experimental)</option>
                  <option value="cpu">CPU only</option>
                </>
              )}
            </Select>
          </div>
          <Button variant={installed ? "secondary" : "primary"} disabled={busy} onClick={install}>
            {busy ? <Loader2 size={14} className="animate-spin" /> : installed ? <RefreshCw size={14} /> : <Download size={14} />}
            {installed ? "Update / reinstall" : "Install engine"}
          </Button>
        </div>
      )}
      {installed && detected === "cuda" && installed.backend !== "cuda" && !active && (
        <p className="mt-2 text-xs text-warn">
          This PC has an NVIDIA GPU, but the {installed.backend.toUpperCase()} engine is installed. Choose Auto (cuda) and
          click Update / reinstall: CUDA is usually much faster on NVIDIA cards.
        </p>
      )}
      {(backend === "sycl" || installed?.backend === "sycl") && !active && (
        <p className="mt-2 text-xs text-warn">
          {installed?.backend === "sycl" ? "The Intel SYCL engine is installed. " : ""}
          SYCL is experimental here: loading a 31 GB model with it froze an Intel Core Ultra laptop (twice), where the
          Vulkan engine runs the same model fine. Try it with a small model first; choose Vulkan and Update / reinstall to
          go back.
        </p>
      )}
      {error && <p className="mt-2 text-sm text-danger">{error}</p>}
      {showLogs && <EngineLogs />}
    </Card>
  );
}

/** How many parts a split model's file name promises ("…-00001-of-00006.gguf" → 6). */
const partCount = (file: string) => Number(/-\d{5}-of-(\d{5})\.gguf$/.exec(file)?.[1] ?? 1);

const DRAFTER_LABEL = "Speculative drafter · add-on, not a model";
const DRAFTER_TITLE =
  "Guesses a few tokens ahead so the model it was made for replies faster (often 1.5–2×). It can't run on its own: " +
  "AlienLink loads it automatically with a model from the same repo.";

const VISION_LABEL = "Vision file · add-on, not a model";
const VISION_TITLE = "Lets a model from the same repo read images. It can't run on its own.";

/** A file the installed llama.cpp can't run: its architecture isn't one the engine knows. */
function UnsupportedTag({ arch }: { arch: string }) {
  return (
    <Tag tone="danger" title={unsupportedText(arch)}>
      <Ban size={11} /> {unsupportedLabel(arch)}
    </Tag>
  );
}

const VERIFIED_TITLE = "Checked when it was downloaded: it matches the SHA-256 checksum its publisher lists, so it's complete and unaltered.";

function VerifiedTag() {
  return (
    <Tag tone="accent" title={VERIFIED_TITLE}>
      <BadgeCheck size={11} /> Verified
    </Tag>
  );
}

/** "Trusted" when the repo comes from a publisher on AlienLink's trusted list; nothing otherwise. */
function TrustedTag({ repo }: { repo: string }) {
  const who = trustedPublisher(repo);
  if (!who) return null;
  return (
    <Tag tone="accent" title={`Trusted publisher: ${publisherOf(repo)} is ${who}.`}>
      <ShieldCheck size={11} /> Trusted
    </Tag>
  );
}

/** How the model will answer: "Safety-tuned" (an ordinary chat model), "Uncensored", "Fewer
 *  refusals" or "Base model" (see `lib/modelStyle.ts`). Nothing for models that don't chat. */
function StyleTag({ name }: { name: string }) {
  const style = modelStyle(name);
  if (!style) return null;
  const Icon =
    style.kind === "uncensored" ? ShieldOff : style.kind === "base" ? FileType : style.kind === "safety-tuned" ? Shield : MessageSquareText;
  return (
    <Tag tone={style.kind === "uncensored" ? "warn" : "muted"} title={style.title}>
      <Icon size={11} /> {style.label}
    </Tag>
  );
}

/** The same, as a sentence under a model's name on its page. */
function StyleNote({ name }: { name: string }) {
  const style = modelStyle(name);
  if (!style) return null;
  return <p className={clsx("text-xs", style.kind === "uncensored" ? "text-warn" : "text-faint")}>{style.note}</p>;
}

function Tag({ tone = "muted", title, children }: { tone?: "muted" | "accent" | "danger" | "warn"; title?: string; children: ReactNode }) {
  return (
    <span
      title={title}
      className={clsx(
        "flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[11px]",
        tone === "muted" && "bg-raised text-muted",
        tone === "accent" && "bg-accent/10 text-accent",
        tone === "danger" && "bg-danger/10 text-danger",
        tone === "warn" && "bg-warn/10 text-warn",
      )}
    >
      {children}
    </span>
  );
}

function Section({ title, hint, children }: { title: string; hint?: string; children: ReactNode }) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline gap-2 px-1">
        <h4 className="text-xs font-semibold uppercase tracking-wide text-muted">{title}</h4>
        {hint && <span className="text-[11px] text-faint">{hint}</span>}
      </div>
      {children}
    </div>
  );
}

function Library({ onOpenRepo, onAdd }: { onOpenRepo: (repo: string) => void; onAdd: () => void }) {
  const { localModels, engine, settings, refreshModels, refreshSettings } = useApp();
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<string | null>(null);

  if (localModels.length === 0) {
    return (
      <div className="space-y-4">
        <Card className="px-5 py-4 text-sm text-muted">
          No models yet. Start with one of these, picked for this {isMac ? "Mac" : "PC"}, or browse more in the Discover
          tab. Already have a GGUF model file?{" "}
          <button onClick={onAdd} className="text-accent hover:underline">
            Add it from this {isMac ? "Mac" : "PC"}
          </button>
          .
        </Card>
        <StartHere />
      </div>
    );
  }

  const models = localModels.filter((m) => !isLocalAddon(m));
  const addons = localModels.filter(isLocalAddon);
  const usableIn = (repo: string | null) => localModels.filter((m) => repo && m.repo === repo && loadable(m));

  /** Downloads the parts of a split model that aren't on disk (files already there are skipped). */
  const completeModel = async (m: LocalModel) => {
    const repo = m.repo!;
    const file = m.id.slice(repo.length + 1);
    try {
      const build = (await api.hfFiles(repo)).find((v) => v.files.includes(file));
      if (!build || build.missing.length > 0) {
        onOpenRepo(repo);
        return;
      }
      await api.downloadModel(repo, build);
    } catch (e) {
      setError(errorText(e));
    }
  };

  const remove = async (m: LocalModel) => {
    if (
      !confirm(
        `Delete ${m.name} forever?\n\nIts files (${formatBytes(m.size)}) are deleted from disk now, not moved to the ${
          isMac ? "Trash" : "Recycle Bin"
        }, so the space is free at once. You can download it again later.`,
      )
    )
      return;
    try {
      await api.deleteLocalModel(m.id);
    } catch (e) {
      setError(errorText(e));
    }
    refreshModels();
    refreshSettings();
  };

  const deleteButton = (m: LocalModel) => (
    <button
      title={`Delete forever: its files are deleted from disk, not moved to the ${isMac ? "Trash" : "Recycle Bin"}`}
      onClick={() => remove(m)}
      className="p-1.5 text-faint hover:text-danger"
    >
      <Trash2 size={15} />
    </button>
  );

  return (
    <div className="space-y-5">
      {error && <p className="text-sm text-danger">{error}</p>}
      {models.length > 0 && (
        <Section title="Models">
          {models.map((m) => {
            // With a cloud service, the model loaded on this computer next to it.
            const isLoaded = engine?.external
              ? engine.localModel === m.id
              : engine?.modelId === m.id && engine.status !== "stopped";
            const isDefault = settings?.defaultModel === m.id;
            const canLoad = loadable(m);
            return (
              <Card key={m.id} className="flex items-center gap-3 px-4 py-3">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="truncate font-medium">{m.name}</span>
                    {m.quant && <span className="rounded bg-raised px-1.5 py-0.5 font-mono text-[11px] text-muted">{m.quant}</span>}
                    {m.verified && <VerifiedTag />}
                    <StyleTag name={m.id} />
                    {canLoad ? (
                      <FitBadge size={m.size} fitCtx={m.fitCtx} moe={m.moe} />
                    ) : m.unsupported ? (
                      <UnsupportedTag arch={m.unsupported} />
                    ) : (
                      <Tag tone="danger" title="Some parts of this split model aren't downloaded, so it can't load yet.">
                        Incomplete · part {m.missing.join(", ")} of {partCount(m.id)} missing
                      </Tag>
                    )}
                    {canLoad && m.speculative && (
                      <Tag tone="accent" title="A speculative drafter from the same repo loads with this model, so it replies faster.">
                        <Zap size={11} /> drafter
                      </Tag>
                    )}
                    {canLoad && m.mtp && !m.speculative && (
                      <Tag
                        tone={settings?.mtp ? "accent" : "muted"}
                        title={
                          settings?.mtp
                            ? "Has built-in multi-token prediction: it guesses its next few words and checks them at once, so it replies faster. Settings › Engine turns this off."
                            : "Has built-in multi-token prediction, which is off in Settings › Engine. Turn it on there for faster replies."
                        }
                      >
                        <Zap size={11} /> MTP{settings?.mtp ? "" : " (off)"}
                      </Tag>
                    )}
                    {canLoad &&
                      (m.vision ? (
                        <Tag tone="accent" title="Can read images">
                          <Eye size={11} /> vision
                        </Tag>
                      ) : (
                        m.repo && (
                          <button
                            onClick={() => api.downloadVision(m.id).catch((e) => setError(errorText(e)))}
                            className="rounded px-1.5 py-0.5 text-[11px] text-faint hover:bg-hover hover:text-ink"
                            title="Download this model's vision file (mmproj) so it can read images"
                          >
                            + vision
                          </button>
                        )
                      ))}
                    {isLoaded && <StatusDot status={engine!.status} />}
                  </div>
                  <div className="mt-0.5 truncate text-xs text-faint">
                    {m.repo ?? "local file"} · {formatBytes(m.size)}
                  </div>
                </div>
                {(canLoad || isDefault) && (
                  <button
                    title={isDefault ? "Default model" : "Make default"}
                    onClick={async () => {
                      await api.setDefaultModel(isDefault ? null : m.id);
                      refreshSettings();
                    }}
                    className={clsx("p-1.5", isDefault ? "text-warn" : "text-faint hover:text-ink")}
                  >
                    <Star size={15} fill={isDefault ? "currentColor" : "none"} />
                  </button>
                )}
                {canLoad ? (
                  <Button
                    size="sm"
                    variant={isLoaded ? "secondary" : "primary"}
                    disabled={loading !== null || (isLoaded && engine?.status === "ready")}
                    onClick={async () => {
                      if (!(await confirmLoad(m.name, m.size, m.moe))) return;
                      setError(null);
                      setLoading(m.id);
                      try {
                        await api.engineLoad(m.id);
                      } catch (e) {
                        setError(errorText(e));
                      } finally {
                        setLoading(null);
                      }
                    }}
                  >
                    {loading === m.id ? <Loader2 size={13} className="animate-spin" /> : <Play size={13} />}
                    {isLoaded && engine?.status === "ready" ? "Loaded" : "Load"}
                  </Button>
                ) : (
                  m.repo &&
                  !m.unsupported && (
                    <Button size="sm" variant="primary" onClick={() => completeModel(m)}>
                      <Download size={13} /> Download missing parts
                    </Button>
                  )
                )}
                {deleteButton(m)}
              </Card>
            );
          })}
        </Section>
      )}
      {addons.length > 0 && (
        <Section title="Add-ons, parts and other files" hint="Not models on their own.">
          {addons.map((m) => {
            const usedWith = usableIn(m.repo);
            return (
              <Card key={m.id} className="flex items-center gap-3 px-4 py-3">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="truncate font-medium">{m.name}</span>
                    {m.drafter ? (
                      <Tag title={DRAFTER_TITLE}>
                        <Zap size={11} /> {DRAFTER_LABEL}
                      </Tag>
                    ) : m.projector ? (
                      <Tag title={VISION_TITLE}>
                        <Eye size={11} /> {VISION_LABEL}
                      </Tag>
                    ) : (
                      m.part && (
                        <Tag title="One part of a split model. It loads together with the rest of that model, from its first part.">
                          <Puzzle size={11} /> Part {m.part.part} of {m.part.count} · not a model on its own
                        </Tag>
                      )
                    )}
                    {m.unsupported && <UnsupportedTag arch={m.unsupported} />}
                  </div>
                  <div className="mt-0.5 truncate text-xs text-faint">
                    {m.repo ?? "local file"} · {formatBytes(m.size)}
                    {m.drafter && !m.unsupported && usedWith.length > 0 && ` · used with ${usedWith.map((u) => u.name).join(", ")}`}
                    {m.unsupported
                      ? m.unsupported === NO_ARCH
                        ? " · used by another tool, not loaded on its own"
                        : " · made for another engine, or a newer llama.cpp"
                      : usedWith.length === 0 && " · needs its model, which isn't downloaded"}
                  </div>
                </div>
                {usedWith.length === 0 && m.repo && !m.unsupported && (
                  <Button size="sm" variant="primary" onClick={() => onOpenRepo(m.repo!)}>
                    <Download size={13} /> Get the model
                  </Button>
                )}
                {deleteButton(m)}
              </Card>
            );
          })}
        </Section>
      )}
    </div>
  );
}

/** A yes/no preference kept in this browser's storage (works without it, just not remembered). */
function useStoredFlag(key: string, initial: boolean): [boolean, (v: boolean) => void] {
  const [value, setValue] = useState(() => {
    try {
      const v = localStorage.getItem(key);
      return v === null ? initial : v === "1";
    } catch {
      return initial;
    }
  });
  const set = (v: boolean) => {
    setValue(v);
    try {
      localStorage.setItem(key, v ? "1" : "0");
    } catch {
      // Not remembered; fine.
    }
  };
  return [value, set];
}

/** The build to download with an add-on: the biggest that fits the GPU well, else the smallest. */
function pickBuild(builds: HfVariant[], info: FitInfo | null): HfVariant | null {
  const bySize = [...builds].sort((a, b) => a.size - b.size);
  const good = info ? bySize.filter((v) => memoryFit(v.size, info, v.moe)?.fit === "good") : [];
  return good[good.length - 1] ?? bySize[0] ?? null;
}

function RepoFiles({
  repo,
  onBack,
  onlyRuns,
  setOnlyRuns,
}: {
  repo: string;
  onBack: () => void;
  onlyRuns: boolean;
  setOnlyRuns: (v: boolean) => void;
}) {
  const { downloads, localModels } = useApp();
  const info = useFitInfo();
  const [variants, setVariants] = useState<HfVariant[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  // The build whose pre-download check is open.
  const [checking, setChecking] = useState<string | null>(null);
  const hw = useHardware();
  const abilities = useRepoAbilities([repo]);

  const load = () =>
    api
      .hfFiles(repo)
      .then(setVariants)
      .catch((e) => setError(errorText(e)));
  useEffect(() => {
    load();
  }, [repo]);
  // Refresh "downloaded" flags when a download for this repo completes.
  const doneCount = downloads.filter((d) => d.status === "done" && d.label.startsWith(repo)).length;
  useEffect(() => {
    if (doneCount) load();
  }, [doneCount]);
  const local = useLocalModels(doneCount);
  // Bytes still to come from downloads in progress: they'll take disk space too.
  const pending = downloads
    .filter((d) => d.status === "downloading")
    .reduce((sum, d) => sum + Math.max(0, (d.total ?? 0) - d.received), 0);

  const builds = variants?.filter(isRunnable) ?? [];
  const addons = variants?.filter(isAddon) ?? [];
  const broken = variants?.filter((v) => !isRunnable(v) && !isAddon(v)) ?? [];
  const haveModel = localModels.some((m) => m.repo === repo && loadable(m)) || builds.some((b) => b.downloaded);

  // "Only show what runs here": builds that fit memory (a slower partial fit still runs), and
  // add-ons only while there's a model here to use them with.
  const fitsHere = (v: HfVariant) => !info || memoryFit(v.size, info, v.moe)?.fit !== "big";
  const shownBuilds = onlyRuns ? builds.filter(fitsHere) : builds;
  const shown = {
    builds: shownBuilds,
    addons: onlyRuns && !haveModel && shownBuilds.length === 0 ? [] : addons,
    broken: onlyRuns ? [] : broken,
  };
  const hidden = (variants?.length ?? 0) - shown.builds.length - shown.addons.length - shown.broken.length;

  const start = (v: HfVariant) => api.downloadModel(repo, v).catch((e) => setError(errorText(e)));

  const download = (v: HfVariant) => {
    if (isAddon(v) && !haveModel) {
      // An add-on alone does nothing: bring a model from this repo along.
      const build = pickBuild(builds, info);
      const what = v.drafter ? "a speculative drafter" : "a vision file";
      if (!build) {
        if (confirm(`${v.name} is ${what}, which only works with a model from this repo, and this repo has no complete model. Download it anyway?`))
          start(v);
        return;
      }
      const fit = info && memoryFit(build.size, info, build.moe);
      const ok = confirm(
        `${v.name} is ${what}: an add-on that only works with a model from this repo, and you don't have one yet.\n\n` +
          `Download it together with ${build.name} (${formatBytes(build.size)})?` +
          (fit?.fit === "big" ? `\n\nNote: ${fit.title}` : "") +
          `\n\nTo use a different build, cancel and download that build first.`,
      );
      if (ok) start({ ...build, files: [...build.files, ...v.files], sizes: [...build.sizes, ...v.sizes] });
      return;
    }
    if (!isAddon(v) && !isRunnable(v)) {
      const why = v.unsupported
        ? v.unsupported === NO_ARCH
          ? "it isn't a model (a patch or data file for another tool)"
          : `your llama.cpp engine doesn't know its architecture (${v.unsupported}); it may be made for another program`
        : v.part
          ? "it's only one part of a split model"
          : "parts of it are missing from this repo";
      if (!confirm(`${v.name} can't run as it is: ${why}. Download it anyway?`)) return;
    }
    start(v);
  };

  const row = (v: HfVariant) => {
    const active = downloads.find((d) => d.status === "downloading" && d.label === `${repo} / ${v.files[0].split("/").pop()}`);
    const shared = v.files.length > 1 ? v.files.find((f) => !/-\d{5}-of-\d{5}\.gguf$/.test(f)) : undefined;
    // Builds that run on their own get a check (quant, memory, disk space) before downloading.
    const check = hw && isRunnable(v) ? assess({ repo, ...v }, hw, local, pending, null, abilities[repo]) : null;
    const card = (
      <Card key={v.name} className="flex items-center gap-3 px-4 py-2.5">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <span className="truncate text-sm">{v.name}</span>
            {v.quant && <span className="rounded bg-raised px-1.5 py-0.5 font-mono text-[11px] text-muted">{v.quant}</span>}
            {v.drafter ? (
              <Tag title={DRAFTER_TITLE}>
                <Zap size={11} /> {DRAFTER_LABEL}
              </Tag>
            ) : v.isProjector ? (
              <Tag title={VISION_TITLE}>
                <Eye size={11} /> {VISION_LABEL}
              </Tag>
            ) : v.unsupported ? null : v.part ? (
              <Tag title="One part of a split model that no build in this repo is complete with, so it can't run.">
                <Puzzle size={11} /> Part {v.part.part} of {v.part.count} · not a model on its own
              </Tag>
            ) : v.missing.length > 0 ? (
              <Tag tone="danger">
                Incomplete · part {v.missing.join(", ")} of {partCount(v.files[0])} not in this repo
              </Tag>
            ) : (
              <FitBadge size={v.size} moe={v.moe} />
            )}
            {v.unsupported && <UnsupportedTag arch={v.unsupported} />}
            {v.files.length > 1 && <span className="text-[11px] text-faint">{v.files.length} parts</span>}
          </div>
          {shared && (
            <div className="mt-0.5 text-[11px] text-faint">
              Includes a part shared by every build ({shared}); it's downloaded once.
            </div>
          )}
          {active && (
            <div className="mt-1.5">
              <Progress value={active.total ? active.received / active.total : null} />
            </div>
          )}
        </div>
        <span className="w-20 shrink-0 text-right text-xs text-muted">{formatBytes(v.size)}</span>
        {v.downloaded ? (
          <span className="w-28 shrink-0 text-right text-xs text-accent">Downloaded</span>
        ) : active ? (
          <Button size="sm" className="w-28" onClick={() => api.cancelDownload(active.id)}>
            Cancel
          </Button>
        ) : (
          <Button
            size="sm"
            variant={isRunnable(v) && checking !== v.name ? "primary" : "secondary"}
            className="w-28"
            title={check ? "See what to expect on this computer before downloading" : undefined}
            onClick={() => (check ? setChecking(checking === v.name ? null : v.name) : download(v))}
          >
            <Download size={13} /> Download
          </Button>
        )}
      </Card>
    );
    if (!check || checking !== v.name || v.downloaded || active) return card;
    return (
      <div key={v.name} className="space-y-2">
        {card}
        <AssessPanel
          a={check}
          size={formatBytes(v.size)}
          readingHeader={false}
          abilities={abilitiesFor(abilities, repo)}
          onDownload={() => {
            setChecking(null);
            download(v);
          }}
          onCancel={() => setChecking(null)}
        />
      </div>
    );
  };

  return (
    <div className="space-y-3">
      <button onClick={onBack} className="flex items-center gap-1.5 text-sm text-muted hover:text-ink">
        <ArrowLeft size={14} /> Back to results
      </button>
      <div className="flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-2">
          <h3 className="truncate font-semibold">{repo}</h3>
          <TrustedTag repo={repo} />
          <StyleTag name={repo} />
        </div>
        <a
          className="text-xs text-accent hover:underline"
          href="#"
          onClick={(e) => {
            e.preventDefault();
            openUrl(`https://huggingface.co/${repo}`);
          }}
        >
          Open on Hugging Face
        </a>
      </div>
      {!trustedPublisher(repo) && (
        <p className="text-xs text-faint">
          {publisherOf(repo)} isn't on AlienLink's list of trusted publishers. Anyone can upload to Hugging Face, so
          check who made this build before you download it.
        </p>
      )}
      <StyleNote name={repo} />
      {error && <p className="text-sm text-danger">{error}</p>}
      {!variants && !error && <Loader2 className="animate-spin text-muted" size={18} />}
      {variants?.length === 0 && <p className="text-sm text-muted">No GGUF files in this repo.</p>}
      {variants && variants.length > 0 && (
        <label className="flex w-fit cursor-pointer items-center gap-2 text-sm text-muted">
          <input
            type="checkbox"
            checked={onlyRuns}
            onChange={(e) => setOnlyRuns(e.target.checked)}
            className="size-4 accent-[var(--color-accent)]"
          />
          Only show what runs on this {isMac ? "Mac" : "PC"}
          {onlyRuns && hidden > 0 && <span className="text-xs text-faint">· {hidden} hidden</span>}
        </label>
      )}
      {onlyRuns && variants && variants.length > 0 && shown.builds.length === 0 && (
        <Card className="px-4 py-3 text-sm text-muted">
          Nothing in this repo runs on this {isMac ? "Mac" : "PC"}: every build is bigger than its memory, incomplete, or
          made for another engine. Uncheck the box above to see them anyway.
        </Card>
      )}
      <div className="space-y-5">
        {shown.builds.length > 0 && <Section title="Models">{shown.builds.map(row)}</Section>}
        {shown.addons.length > 0 && (
          <Section title="Add-ons" hint="Used with a model from this repo; downloaded with one if you don't have it yet.">
            {shown.addons.map(row)}
          </Section>
        )}
        {shown.broken.length > 0 && (
          <Section title="Can't run" hint="Parts whose other parts aren't in this repo, and files your llama.cpp engine can't run.">
            {shown.broken.map(row)}
          </Section>
        )}
      </div>
    </div>
  );
}

/** Smallest runnable build per repo (null for none), fetched once per session. */
const smallestCache = new Map<string, Promise<SmallestBuild | null>>();

function smallestBuild(m: Pick<HfModel, "id" | "params">): Promise<SmallestBuild | null> {
  let p = smallestCache.get(m.id);
  if (!p) {
    p = api.hfSmallestBuild(m.id, m.params);
    // Not cached when it fails, so it's tried again next time.
    p.catch(() => smallestCache.delete(m.id));
    smallestCache.set(m.id, p);
  }
  return p;
}

/** "27B", "1.5B", "748B" */
const formatParams = (n: number) => {
  const b = n / 1e9;
  return b >= 10 ? `${Math.round(b)}B` : `${Number(b.toFixed(1))}B`;
};

interface StartPick {
  label: string;
  s: Suggestion;
  v: HfVariant;
}

/** The first suggestion in `list` with a build that fits this computer, and that build. Only each
 *  repo's file list is read (one request), not every build's header. Files too small to hold the
 *  whole model even at 1.4 bits per weight (drafters, vision encoders) are left out by size. */
async function firstFit(list: Suggestion[], info: FitInfo): Promise<{ s: Suggestion; v: HfVariant } | null> {
  const fit = (b: { size: number; moe?: Moe | null }) => {
    const f = memoryFit(b.size, info, b.moe)?.fit;
    // Without a known GPU, anything within the RAM left for models "fits"; a build near that limit
    // leaves no room for the conversation, so it only counts as tight.
    if (f === undefined && !info.gpuBudget && !info.vramTotal && b.size > info.ramTotal * 0.7 * 0.85) return "tight";
    return f;
  };
  for (const s of list) {
    try {
      const floor = (s.params * 1.4) / 8;
      const builds = (await api.hfFiles(s.repo, true)).filter((v) => isRunnable(v) && v.size >= floor);
      const v = chooseBuild(builds, fit);
      if (v) return { s, v };
    } catch {
      // Unreachable or unreadable: try the next one.
    }
  }
  return null;
}

let startPicksCache: Promise<StartPick[]> | null = null;

/** A quick first model, and the best coding model that fits. Worked out once per session. */
function startPicks(info: FitInfo): Promise<StartPick[]> {
  startPicksCache ??= Promise.all([firstFit(STARTER_SUGGESTIONS, info), firstFit(CODING_SUGGESTIONS, info)]).then(
    ([quick, coding]) => [
      ...(quick ? [{ label: "Quick start", ...quick }] : []),
      ...(coding ? [{ label: `Best for coding on this ${isMac ? "Mac" : "PC"}`, ...coding }] : []),
    ],
  );
  startPicksCache.catch(() => (startPicksCache = null));
  return startPicksCache;
}

/** For someone who doesn't know where to begin: a small model to try in minutes and the best coding
 *  model that fits this computer, each with a build already picked. Download shows the usual check
 *  of what to expect first. */
function StartHere() {
  const info = useFitInfo();
  const hw = useHardware();
  const { downloads } = useApp();
  const local = useLocalModels(downloads.filter((d) => d.status === "done").length);
  const [picks, setPicks] = useState<StartPick[] | null>(null);
  const abilities = useRepoAbilities(picks?.map((p) => p.s.repo) ?? []);
  const [checking, setChecking] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const machine = isMac ? "Mac" : "PC";

  useEffect(() => {
    if (!info) return;
    let cancelled = false;
    startPicks(info)
      .then((p) => !cancelled && setPicks(p))
      .catch((e) => !cancelled && setError(errorText(e)));
    return () => {
      cancelled = true;
    };
  }, [info]);

  const pending = downloads
    .filter((d) => d.status === "downloading")
    .reduce((sum, d) => sum + Math.max(0, (d.total ?? 0) - d.received), 0);

  if (!picks) {
    return error ? null : (
      <Card className="flex items-center gap-2 px-4 py-3 text-sm text-muted">
        <Loader2 size={14} className="animate-spin" /> Finding a good first model for this {machine}…
      </Card>
    );
  }
  if (picks.length === 0) {
    return (
      <Card className="px-4 py-3 text-sm text-muted">
        None of the suggested models fit this {machine}'s memory. Search below for a smaller model (for example one
        with 3B parameters or fewer) and pick a file marked as fitting.
      </Card>
    );
  }

  return (
    <Section title="Start here" hint={`Not sure what to download? Picked for this ${machine}, with a build already chosen.`}>
      {picks.map(({ label, s, v }) => {
        const key = `${s.repo}/${v.files[0]}`;
        const done = v.downloaded || local.some((m) => m.id === key);
        const active = downloads.find((d) => d.status === "downloading" && d.label === `${s.repo} / ${v.files[0].split("/").pop()}`);
        const check = hw ? assess({ repo: s.repo, ...v }, hw, local, pending, null, abilities[s.repo]) : null;
        const download = () => api.downloadModel(s.repo, v).catch((e) => setError(errorText(e)));
        return (
          <div key={key} className="space-y-2">
            <Card className="flex items-center gap-3 border-accent/30 px-4 py-3">
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <Tag tone="accent">
                    {label === "Quick start" ? <Zap size={11} /> : <Terminal size={11} />} {label}
                  </Tag>
                  <span className="truncate text-sm font-medium">{s.name}</span>
                  {v.quant && <span className="rounded bg-raised px-1.5 py-0.5 font-mono text-[11px] text-muted">{v.quant}</span>}
                  <TrustedTag repo={s.repo} />
                  <StyleTag name={s.repo} />
                  <FitBadge size={v.size} moe={v.moe} />
                </div>
                <p className="mt-0.5 text-xs text-muted">{s.why}</p>
                <div className="mt-0.5 text-xs text-faint">
                  {s.repo} · {formatBytes(v.size)} download · {s.license}
                </div>
                {active && (
                  <div className="mt-1.5">
                    <Progress value={active.total ? active.received / active.total : null} />
                  </div>
                )}
              </div>
              {done ? (
                <span className="flex w-28 shrink-0 items-center justify-end gap-1 text-xs text-accent">
                  <BadgeCheck size={12} /> Downloaded
                </span>
              ) : active ? (
                <span className="w-28 shrink-0 text-right text-xs text-muted">Downloading…</span>
              ) : (
                <Button
                  size="sm"
                  variant={checking === key ? "secondary" : "primary"}
                  className="w-28"
                  title={check ? "See what to expect on this computer before downloading" : undefined}
                  onClick={() => (check ? setChecking(checking === key ? null : key) : download())}
                >
                  <Download size={13} /> Download
                </Button>
              )}
            </Card>
            {check && checking === key && !done && !active && (
              <AssessPanel
                a={check}
                size={formatBytes(v.size)}
                readingHeader={false}
                abilities={abilitiesFor(abilities, s.repo)}
                onDownload={() => {
                  setChecking(null);
                  download();
                }}
                onCancel={() => setChecking(null)}
              />
            )}
          </div>
        );
      })}
      {error && <p className="px-1 text-xs text-danger">{error}</p>}
    </Section>
  );
}

/** Discover's curated picks for agentic coding (see suggestions.ts), with whether each fits this
 * computer, worked out from its smallest build like any search result. */
function Suggested({ onOpen, onlyRuns }: { onOpen: (repo: string) => void; onlyRuns: boolean }) {
  const info = useFitInfo();
  // Smallest build per repo: null when it has none, missing while not known (yet).
  const [builds, setBuilds] = useState<Record<string, SmallestBuild | null>>({});
  useEffect(() => {
    let cancelled = false;
    for (const s of CODING_SUGGESTIONS) {
      smallestBuild({ id: s.repo, params: s.params })
        .then((b) => !cancelled && setBuilds((all) => ({ ...all, [s.repo]: b })))
        .catch(() => {});
    }
    return () => {
      cancelled = true;
    };
  }, []);

  const tooBig = (repo: string) => {
    const b = builds[repo];
    return b === null || (!!b && !!info && memoryFit(b.size, info, b.moe)?.fit === "big");
  };
  const shown = CODING_SUGGESTIONS.filter((s) => !onlyRuns || !tooBig(s.repo));
  const hidden = CODING_SUGGESTIONS.length - shown.length;

  return (
    <Section
      title="Suggested for coding"
      hint={`Open models that come closest to Claude for agentic coding (reviewed ${SUGGESTIONS_REVIEWED}). None fully matches it yet.`}
    >
      {shown.map((s) => {
        const build = builds[s.repo];
        return (
          <button
            key={s.repo}
            onClick={() => onOpen(s.repo)}
            className="flex w-full items-center gap-3 rounded-xl border border-line bg-panel px-4 py-3 text-left hover:bg-hover"
          >
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-2">
                <span className="truncate text-sm font-medium">{s.name}</span>
                <TrustedTag repo={s.repo} />
                <StyleTag name={s.repo} />
                {build ? (
                  <FitBadge size={build.size} moe={build.moe} />
                ) : build === null ? (
                  <Tag>No complete build</Tag>
                ) : (
                  <Loader2 size={12} className="animate-spin text-faint" />
                )}
              </div>
              <p className="mt-0.5 text-xs text-muted">{s.why}</p>
              <div className="mt-0.5 text-xs text-faint">
                {s.repo} · {formatParams(s.params)} params{s.active && ` (${s.active} per token)`} · {s.license}
                {build && ` · smallest build ${formatBytes(build.size)}`}
              </div>
            </div>
          </button>
        );
      })}
      {onlyRuns && hidden > 0 && (
        <p className="px-1 text-xs text-faint">
          {hidden} more {hidden === 1 ? "needs" : "need"} more memory than this {isMac ? "Mac" : "PC"} has. Uncheck "Only
          show models that run on this {isMac ? "Mac" : "PC"}" to see {hidden === 1 ? "it" : "them"}.
        </p>
      )}
    </Section>
  );
}

/** Discover's "Answers" filter: which kind of models to show (see `lib/modelStyle.ts`). */
type AnswersFilter = "any" | "safety-tuned" | "uncensored";

const ANSWERS: { id: AnswersFilter; label: string; about: string }[] = [
  { id: "any", label: "Any kind", about: "Every chat model, whatever its limits" },
  {
    id: "safety-tuned",
    label: "Safety-tuned only",
    about: "Ordinary chat models with their maker's safety training; hides uncensored, base and fewer-refusals builds",
  },
  {
    id: "uncensored",
    label: "Uncensored only",
    about:
      "Uncensored and abliterated versions of what you search for (or of anything, with an empty search). Uploaded by individuals, not the makers",
  },
];

/** A Hugging Face search for the Answers filter. "Uncensored only" adds "uncensored" and,
 *  separately, "abliterated" to the words (Hugging Face needs every word in the name), and merges
 *  both lists, most downloaded first. */
async function searchModels(q: string, task: string | null, answers: AnswersFilter): Promise<HfModel[]> {
  if (answers !== "uncensored") return api.hfSearch(q, task);
  const words = q.replace(/\b(uncensored|abliterated)\b/gi, " ").trim();
  const withWord = (w: string) => (words ? `${words} ${w}` : w);
  const lists = await Promise.all([api.hfSearch(withWord("uncensored"), task), api.hfSearch(withWord("abliterated"), task)]);
  const byId = new Map<string, HfModel>();
  for (const m of lists.flat()) if (!byId.has(m.id)) byId.set(m.id, m);
  return [...byId.values()].sort((a, b) => (b.downloads ?? 0) - (a.downloads ?? 0));
}

/** Whether a search result matches the Answers filter, by its label. */
function matchesAnswers(repo: string, answers: AnswersFilter): boolean {
  return answers === "any" || modelStyle(repo)?.kind === answers;
}

/** One-click searches for well-known model families, for people who don't know what to look for. */
const POPULAR: { label: string; query: string; about: string }[] = [
  { label: "Qwen", query: "qwen", about: "Alibaba. Strong all-round, many sizes, good with tools and code" },
  { label: "DeepSeek", query: "deepseek", about: "Strong reasoning. The big ones are mixture of experts; small distilled versions run anywhere" },
  { label: "Gemma", query: "gemma", about: "Google. Good small and mid-size models; some can read images" },
  { label: "Llama", query: "llama", about: "Meta. Widely used, many fine-tuned versions" },
  { label: "Mistral", query: "mistral", about: "Mistral AI. Fast mid-size models, including Devstral for coding" },
  { label: "GPT-OSS", query: "gpt-oss", about: "OpenAI's open-weight models, mixture of experts" },
  { label: "Phi", query: "phi-4", about: "Microsoft. Small and quick, good for laptops" },
  { label: "GLM", query: "glm", about: "Zhipu AI. Strong at agent tasks and code" },
  { label: "Coding", query: "unsloth coder", about: "Models tuned for writing and fixing code" },
  {
    label: "Uncensored",
    query: "uncensored",
    about:
      "Community versions of popular models with their maker's refusals removed (uncensored, abliterated). Uploaded by individuals, not the makers, so they aren't marked Trusted: check who made one before you download it",
  },
];

function Discover({ repo, setRepo }: { repo: string | null; setRepo: (repo: string | null) => void }) {
  const info = useFitInfo();
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<HfModel[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [onlyRuns, setOnlyRuns] = useStoredFlag("models.onlyRunsHere", true);
  const [onlyTrusted, setOnlyTrusted] = useStoredFlag("models.onlyTrusted", false);
  // Which kind of answers to show (remembered between visits).
  const [answers, setAnswersState] = useState<AnswersFilter>(() => {
    try {
      const v = localStorage.getItem("models.answers");
      return ANSWERS.some((a) => a.id === v) ? (v as AnswersFilter) : "any";
    } catch {
      return "any";
    }
  });
  // Smallest build per repo: null when it has none, missing while not known (yet).
  const [smallest, setSmallest] = useState<Record<string, SmallestBuild | null>>({});
  const [task, setTask] = useState<string | null>(null);
  const [showTasks, setShowTasks] = useState(false);

  // The search the results are for: the guide (Start here, suggestions) shows before any search.
  const [searched, setSearched] = useState({ q: "", t: null as string | null });
  const search = async (q: string, t: string | null = task, a: AnswersFilter = answers) => {
    setBusy(true);
    setError(null);
    try {
      setResults(await searchModels(q, t, a));
      setSearched({ q: q.trim(), t });
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  useEffect(() => {
    search("");
  }, []);

  // Read each result's file list in the background, a few at a time, to learn its smallest build.
  useEffect(() => {
    if (!results) return;
    let cancelled = false;
    const queue = results.filter((m) => !m.unsupported && !(m.id in smallest));
    const worker = async () => {
      for (let m = queue.shift(); m && !cancelled; m = queue.shift()) {
        const id = m.id;
        try {
          const size = await smallestBuild(m);
          if (!cancelled) setSmallest((s) => ({ ...s, [id]: size }));
        } catch {
          // Unknown: shown, not hidden.
        }
      }
    };
    for (let i = 0; i < 6; i++) worker();
    return () => {
      cancelled = true;
    };
  }, [results]);

  /** True when the repo has a build that runs here, false when it doesn't, null while unknown. */
  const runsHere = (m: HfModel): boolean | null => {
    if (m.unsupported) return false;
    if (!(m.id in smallest)) return null;
    const build = smallest[m.id];
    if (build === null) return false;
    return !info || memoryFit(build.size, info, build.moe)?.fit !== "big";
  };

  if (repo)
    return <RepoFiles repo={repo} onBack={() => setRepo(null)} onlyRuns={onlyRuns} setOnlyRuns={setOnlyRuns} />;

  const ofKind = results?.filter((m) => matchesAnswers(m.id, answers)) ?? [];
  const trusted = ofKind.filter((m) => !onlyTrusted || trustedPublisher(m.id));
  const shown = trusted.filter((m) => !onlyRuns || runsHere(m) !== false);
  const hiddenByKind = (results?.length ?? 0) - ofKind.length;
  const hiddenUntrusted = ofKind.length - trusted.length;
  const hidden = trusted.length - shown.length;
  const checking = trusted.filter((m) => runsHere(m) === null).length;

  const setAnswers = (a: AnswersFilter) => {
    setAnswersState(a);
    try {
      localStorage.setItem("models.answers", a);
    } catch {
      // Not remembered; fine.
    }
    // "Uncensored only" searches differently, so run the search again for any change.
    search(query, task, a);
  };

  const pickTask = (t: string | null) => {
    setTask(t);
    setShowTasks(false);
    search(query, t);
  };

  return (
    <div className="space-y-3">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          search(query);
        }}
        className="flex gap-2"
      >
        <div className="relative flex-1">
          <Search size={15} className="pointer-events-none absolute left-3 top-2.5 text-faint" />
          <Input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search GGUF models on Hugging Face (e.g. qwen3, gemma, llama)…"
            className="pl-9"
          />
        </div>
        <Button type="button" onClick={() => setShowTasks((v) => !v)} title="Filter by task">
          <TasksIcon size={14} /> Tasks
        </Button>
        <Button type="submit" variant="primary" disabled={busy}>
          {busy ? <Loader2 size={14} className="animate-spin" /> : "Search"}
        </Button>
      </form>
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="mr-1 text-xs text-faint">Popular:</span>
        {POPULAR.map((p) => {
          const active = searched.q.toLowerCase() === p.query;
          return (
            <button
              key={p.query}
              type="button"
              title={p.about}
              disabled={busy}
              onClick={() => {
                setQuery(p.query);
                search(p.query);
              }}
              className={clsx(
                "rounded-full border px-2.5 py-0.5 text-xs transition-colors disabled:opacity-60",
                active ? "border-accent/60 bg-accent/15 text-ink" : "border-line text-muted hover:bg-hover hover:text-ink",
              )}
            >
              {p.label}
            </button>
          );
        })}
        {searched.q && (
          <button
            type="button"
            disabled={busy}
            onClick={() => {
              setQuery("");
              search("");
            }}
            className="ml-1 text-xs text-faint hover:text-ink"
            title="Back to suggestions and the most downloaded models"
          >
            Clear
          </button>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
        <label className="flex w-fit cursor-pointer items-center gap-2 text-sm text-muted">
          <input
            type="checkbox"
            checked={onlyRuns}
            onChange={(e) => setOnlyRuns(e.target.checked)}
            className="size-4 accent-[var(--color-accent)]"
          />
          Only show models that run on this {isMac ? "Mac" : "PC"}
          {onlyRuns && hidden > 0 && <span className="text-xs text-faint">· {hidden} hidden</span>}
          {checking > 0 && (
            <span className="flex items-center gap-1 text-xs text-faint">
              <Loader2 size={11} className="animate-spin" /> checking sizes of {checking}
            </span>
          )}
        </label>
        <label
          className="flex w-fit cursor-pointer items-center gap-2 text-sm text-muted"
          title="llama.cpp's own team, the model makers' official accounts and well-known quantizers"
        >
          <input
            type="checkbox"
            checked={onlyTrusted}
            onChange={(e) => setOnlyTrusted(e.target.checked)}
            className="size-4 accent-[var(--color-accent)]"
          />
          <ShieldCheck size={14} className="text-accent" /> Trusted publishers only
          {onlyTrusted && hiddenUntrusted > 0 && <span className="text-xs text-faint">· {hiddenUntrusted} hidden</span>}
        </label>
        <label
          className="flex w-fit items-center gap-2 text-sm text-muted"
          title={ANSWERS.find((a) => a.id === answers)?.about}
        >
          <Shield size={14} className={answers === "uncensored" ? "text-warn" : "text-muted"} /> Answers:
          <span className="w-44">
            <Select value={answers} disabled={busy} onChange={(e) => setAnswers(e.target.value as AnswersFilter)}>
              {ANSWERS.map((a) => (
                <option key={a.id} value={a.id} title={a.about}>
                  {a.label}
                </option>
              ))}
            </Select>
          </span>
          {answers !== "any" && hiddenByKind > 0 && <span className="text-xs text-faint">· {hiddenByKind} hidden</span>}
        </label>
      </div>
      {task && (
        <div className="flex flex-wrap items-center gap-2">
          <TaskChip id={task} onClear={() => pickTask(null)} />
          {!CHAT_TASKS.has(task) && (
            <span className="text-xs text-warn">AlienLink's chat can't run models for this task; they may still download.</span>
          )}
        </div>
      )}
      {showTasks && <TaskPicker value={task} onPick={pickTask} />}
      {error && <p className="text-sm text-danger">{error}</p>}
      {!searched.q && !searched.t && (
        <div className="space-y-5 pb-2">
          <StartHere />
          <Suggested onOpen={setRepo} onlyRuns={onlyRuns} />
          {shown.length > 0 && (
            <div className="px-1 text-xs font-semibold uppercase tracking-wide text-muted">Most downloaded on Hugging Face</div>
          )}
        </div>
      )}
      <div className="space-y-1.5">
        {shown.map((m) => {
          const build = smallest[m.id];
          return (
            <button
              key={m.id}
              onClick={() => setRepo(m.id)}
              className="flex w-full items-center gap-3 rounded-xl border border-line bg-panel px-4 py-3 text-left hover:bg-hover"
            >
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2">
                  <span className="truncate text-sm font-medium">{m.id}</span>
                  <TrustedTag repo={m.id} />
                  <StyleTag name={m.id} />
                  {m.unsupported ? (
                    <UnsupportedTag arch={m.unsupported} />
                  ) : build === null ? (
                    <Tag title="No build in this repo runs on its own: only parts, add-ons or vision files.">No complete build</Tag>
                  ) : (
                    build && <FitBadge size={build.size} moe={build.moe} />
                  )}
                </div>
                <div className="mt-0.5 text-xs text-faint">
                  {taskInfo(m.pipelineTag)?.label ?? m.pipelineTag ?? "model"}
                  {m.params ? ` · ${formatParams(m.params)} params` : ""}
                  {build && ` · smallest build ${formatBytes(build.size)}`}
                  {m.lastModified && ` · updated ${relativeTime(Date.parse(m.lastModified))}`}
                </div>
              </div>
              <span className="flex shrink-0 items-center gap-1 text-xs text-muted">
                <Download size={12} /> {formatCount(m.downloads)}
              </span>
              <span className="flex w-14 shrink-0 items-center gap-1 text-xs text-muted">
                <Heart size={12} /> {formatCount(m.likes)}
              </span>
            </button>
          );
        })}
        {results?.length === 0 && (
          <p className="text-sm text-muted">
            {task ? `No GGUF models found for ${taskInfo(task)?.label ?? task}.` : "No models found."}
          </p>
        )}
        {results && results.length > 0 && trusted.length === 0 && (
          <Card className="px-4 py-3 text-sm text-muted">
            None of these results come from a trusted publisher. Add one to the search (e.g. "unsloth qwen" or
            "bartowski gemma"), or uncheck "Trusted publishers only" to see them anyway.
          </Card>
        )}
        {trusted.length > 0 && shown.length === 0 && checking === 0 && (
          <Card className="px-4 py-3 text-sm text-muted">
            None of these models run on this {isMac ? "Mac" : "PC"}: they're bigger than its memory or made for
            another engine. Try a smaller model (e.g. one with 30B parameters or fewer), or uncheck "Only show models
            that run on this {isMac ? "Mac" : "PC"}" to see them anyway.
          </Card>
        )}
      </div>
    </div>
  );
}

export function ModelsPage() {
  const { downloads } = useApp();
  const [tab, setTab] = useState<"library" | "discover">("library");
  const [repo, setRepo] = useState<string | null>(null);
  const modelDownloads = downloads.filter((d) => (d.kind === "model" || d.kind === "import") && d.status !== "done");
  const here = isMac ? "Mac" : "PC";

  // Model files from this computer: picked, or dragged onto the page.
  const [importProblems, setImportProblems] = useState<string[]>([]);
  const [dragging, setDragging] = useState(false);
  const addFiles = async (paths: string[]) => {
    setImportProblems([]);
    try {
      const r = await api.importModels(paths);
      setImportProblems(r.problems);
      if (r.started.length > 0) setTab("library");
    } catch (e) {
      setImportProblems([errorText(e)]);
    }
  };
  const pickFiles = async () => {
    const picked = await open({
      multiple: true,
      title: "Add a model from this computer",
      filters: [
        { name: "GGUF models", extensions: ["gguf"] },
        { name: "All files", extensions: ["*"] },
      ],
    });
    if (picked) addFiles(Array.isArray(picked) ? picked : [picked]);
  };
  // Files dragged onto the window arrive as paths through Tauri, not as browser drop events.
  const addFilesRef = useRef(addFiles);
  addFilesRef.current = addFiles;
  useEffect(() => {
    const un = getCurrentWebview().onDragDropEvent((e) => {
      const p = e.payload;
      if (p.type === "enter" || p.type === "over") setDragging(true);
      else if (p.type === "leave") setDragging(false);
      else if (p.type === "drop") {
        setDragging(false);
        if (p.paths.length > 0) addFilesRef.current(p.paths);
      }
    });
    return () => {
      un.then((f) => f());
    };
  }, []);

  return (
    <div className="relative flex min-h-0 flex-1 flex-col">
      {dragging && (
        <div className="pointer-events-none absolute inset-3 z-20 flex items-center justify-center rounded-xl border-2 border-dashed border-accent bg-bg/85">
          <div className="text-center">
            <FolderOpen size={28} className="mx-auto mb-2 text-accent" />
            <p className="text-sm font-medium">Drop GGUF model files to add them to My models</p>
            <p className="mt-1 text-xs text-muted">Same drive: added at once, no extra space. Other drives: copied.</p>
          </div>
        </div>
      )}
      <PageHeader
        title="Models"
        subtitle="Run open models locally with llama.cpp. Download GGUF files from Hugging Face, or add ones you already have."
      />
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-4xl space-y-6 px-8 py-6">
          <EngineCard />

          {modelDownloads.length > 0 && (
            <Card className="px-5 py-2">
              <div className="divide-y divide-line">
                {modelDownloads.map((d) => (
                  <DownloadRow key={d.id} d={d} />
                ))}
              </div>
            </Card>
          )}

          <div>
            <div className="mb-4 flex gap-1 border-b border-line">
              {(["library", "discover"] as const).map((t) => (
                <button
                  key={t}
                  onClick={() => setTab(t)}
                  className={clsx(
                    "-mb-px border-b-2 px-3 py-2 text-sm capitalize",
                    tab === t ? "border-accent text-ink" : "border-transparent text-muted hover:text-ink",
                  )}
                >
                  {t === "library" ? "My models" : "Discover"}
                </button>
              ))}
              <div className="flex-1" />
              <Button
                size="sm"
                className="mb-1.5"
                onClick={pickFiles}
                title={`Add GGUF model files you already have on this ${here} (or drag them onto this page). Same drive: added at once with no extra disk space; other drives: copied.`}
              >
                <FolderOpen size={13} /> Add from this {here}
              </Button>
            </div>
            {importProblems.length > 0 && (
              <Card className="mb-4 flex items-start gap-3 px-4 py-3">
                <div className="min-w-0 flex-1 space-y-1 text-sm text-danger">
                  {importProblems.map((p, i) => (
                    <p key={i}>{p}</p>
                  ))}
                </div>
                <button title="Dismiss" onClick={() => setImportProblems([])} className="text-faint hover:text-ink">
                  <X size={14} />
                </button>
              </Card>
            )}
            {tab === "library" ? (
              <Library
                onAdd={pickFiles}
                onOpenRepo={(r) => {
                  setRepo(r);
                  setTab("discover");
                }}
              />
            ) : (
              <Discover repo={repo} setRepo={setRepo} />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
