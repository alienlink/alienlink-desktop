import { open } from "@tauri-apps/plugin-dialog";
import { openUrl, revealItemInDir } from "@tauri-apps/plugin-opener";
import clsx from "clsx";
import { ChevronDown, Cloud, ExternalLink, FolderOpen, KeyRound, Loader2, Plus, RefreshCw, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Button, Card, Field, Input, PageHeader, Select, StatusDot, TextArea, Toggle } from "../components/ui";
import { api, errorText, type CloudBackup, type CloudProvider, type McpServerConfig, type McpServerStatus, type SearchProvider, type Settings } from "../lib/api";
import { useApp } from "../lib/app-context";
import { formatBytes, modelLabel } from "../lib/format";
import { setFitInfo, useFitInfo } from "../components/FitBadge";
import { EngineTuning, ExtraArgsField, FastestSettingsCard, ReplyStyleCard } from "../components/EngineOptions";
import { isMac } from "../lib/platform";

const SEARCH_PROVIDERS: Record<SearchProvider, { label: string; hint: string; keyUrl?: string }> = {
  duckduckgo: {
    label: "Free: DuckDuckGo, then Wikipedia (no key)",
    hint: "Needs no setup. DuckDuckGo sometimes blocks apps that search often; then agents get Wikipedia results. For live data (stock prices, exchange rates, crypto, weather) agents use free public data feeds directly, without searching.",
  },
  serper: {
    label: "Google (via Serper)",
    hint: "Google's own results through Serper's search API, with free starting credit. Needs an API key from your Serper account. (Google no longer offers its own search API to new users.)",
    keyUrl: "https://serper.dev/",
  },
  brave: {
    label: "Brave Search API",
    hint: "Reliable, with a free monthly allowance. Needs an API key from your Brave Search API account.",
    keyUrl: "https://api-dashboard.search.brave.com/",
  },
  tavily: {
    label: "Tavily",
    hint: "A search API made for AI agents, with a free monthly allowance. Needs an API key from your Tavily account.",
    keyUrl: "https://app.tavily.com/",
  },
  searxng: {
    label: "SearXNG (your own instance)",
    hint: "A search engine you host yourself; no key or limits. Its JSON output must be turned on (search.formats in settings.yml).",
  },
};

/** Which service agents' web_search uses, with a test before saving. */
function WebSearchSettings({ draft, set }: { draft: Settings; set: (patch: Partial<Settings>) => void }) {
  const [test, setTest] = useState<{ busy?: boolean; ok?: boolean; text?: string }>({});
  const provider: SearchProvider = draft.searchProvider in SEARCH_PROVIDERS ? draft.searchProvider : "duckduckgo";
  const info = SEARCH_PROVIDERS[provider];
  const needsKey = provider === "serper" || provider === "brave" || provider === "tavily";
  const missing = needsKey ? !draft.searchApiKey?.trim() : provider === "searxng" ? !draft.searxngUrl?.trim() : false;
  const run = async () => {
    setTest({ busy: true });
    try {
      const text = await api.testWebSearch(provider, draft.searchApiKey, draft.searxngUrl);
      const first = text.split("\n").slice(0, 2).join(" · ");
      setTest({ ok: !text.startsWith("No results"), text: first });
    } catch (e) {
      setTest({ ok: false, text: errorText(e) });
    }
  };
  return (
    <Field label="Web search" hint={info.hint}>
      <div className="space-y-2">
        <Select
          value={provider}
          onChange={(e) => {
            set({ searchProvider: e.target.value as SearchProvider });
            setTest({});
          }}
        >
          {(Object.keys(SEARCH_PROVIDERS) as SearchProvider[]).map((p) => (
            <option key={p} value={p}>
              {SEARCH_PROVIDERS[p].label}
            </option>
          ))}
        </Select>
        {needsKey && (
          <div className="flex items-center gap-2">
            <Input
              type="password"
              value={draft.searchApiKey ?? ""}
              onChange={(e) => {
                set({ searchApiKey: e.target.value || null });
                setTest({});
              }}
              placeholder="API key"
            />
            {info.keyUrl && (
              <button className="shrink-0 text-xs text-accent hover:underline" onClick={() => openUrl(info.keyUrl!)}>
                Get a key
              </button>
            )}
          </div>
        )}
        {provider === "searxng" && (
          <Input
            value={draft.searxngUrl ?? ""}
            onChange={(e) => {
              set({ searxngUrl: e.target.value || null });
              setTest({});
            }}
            placeholder="http://localhost:8888"
          />
        )}
        <div className="flex items-center gap-2">
          <Button size="sm" disabled={test.busy || missing} onClick={run}>
            {test.busy && <Loader2 size={13} className="animate-spin" />} Test search
          </Button>
          {missing && (
            <span className="text-xs text-faint">
              {needsKey ? "Add the key. Until then, agents use the free search." : "Add the address. Until then, agents use the free search."}
            </span>
          )}
          {!test.busy && test.text && (
            <span className={clsx("min-w-0 flex-1 truncate text-xs", test.ok ? "text-accent" : "text-danger")} title={test.text}>
              {test.ok ? "Works: " : ""}
              {test.text}
            </span>
          )}
        </div>
        {needsKey && <p className="text-xs text-faint">The key is stored in settings.json on this computer.</p>}
      </div>
    </Field>
  );
}

/** Where the user is. Optional: when it's empty, agents find it themselves with get_location. */
/** Which image model agents use when they don't choose one themselves. */
function AgentImageModelSettings({ draft, set }: { draft: Settings; set: (patch: Partial<Settings>) => void }) {
  const [bundles, setBundles] = useState<{ id: string; name: string; installed: boolean }[] | null>(null);
  useEffect(() => {
    api
      .imagesStatus()
      .then((s) => setBundles(s.bundles))
      .catch(() => setBundles([]));
  }, []);
  if (!bundles || bundles.length === 0) return null;
  const chosen = draft.agentImageModel ?? "";
  return (
    <Field
      label="Image model for agents"
      hint="Used when an agent makes a picture without picking a model itself. Automatic: Z-Image for pictures, and a model that writes words well (ERNIE Image Turbo, else Qwen-Image) when the picture should contain quoted text. Agents can also choose any downloaded model per picture."
    >
      <Select value={chosen} onChange={(e) => set({ agentImageModel: e.target.value || null })}>
        <option value="">Automatic</option>
        {bundles.map((b) => (
          <option key={b.id} value={b.id} disabled={!b.installed && b.id !== chosen}>
            {b.name}
            {b.installed ? "" : " (not downloaded)"}
          </option>
        ))}
      </Select>
    </Field>
  );
}

function LocationSettings({ draft, set }: { draft: Settings; set: (patch: Partial<Settings>) => void }) {
  const [detect, setDetect] = useState<{ busy?: boolean; error?: string }>({});
  const run = async () => {
    setDetect({ busy: true });
    try {
      set({ location: await api.detectLocation() });
      setDetect({});
    } catch (e) {
      setDetect({ error: errorText(e) });
    }
  };
  return (
    <Field
      label="Your location"
      hint={`Optional. Agents find where you are by themselves when they need it (weather, nearby places, local time): from ${
        isMac ? "Location Services (macOS asks you once)" : "Windows Location (Settings › Privacy & security › Location)"
      } when it's on, otherwise from your internet connection, accurate to about the city (a VPN or company network shows its own location). Type a place here to use it instead.`}
    >
      <div className="space-y-2">
        <div className="flex items-center gap-2">
          <Input
            value={draft.location ?? ""}
            onChange={(e) => set({ location: e.target.value })}
            placeholder="Found automatically"
          />
          <Button size="sm" disabled={detect.busy} onClick={run}>
            {detect.busy && <Loader2 size={13} className="animate-spin" />} Detect
          </Button>
        </div>
        {detect.error && <p className="text-xs text-danger">{detect.error}</p>}
      </div>
    </Field>
  );
}

/** Other engines AlienLink can send chats to, with where they listen by default. */
const ENGINE_PRESETS: { id: string; label: string; url: string; model: string; hint: string }[] = [
  {
    id: "strata",
    label: "Strata",
    url: "http://127.0.0.1:8080",
    model: "strata",
    hint: "Start Strata first (its app, or `strata serve`). It runs a few big mixture-of-experts models (Qwen4-35B-A3B, Qwen3.8-Flash-Next and others) fast on NVIDIA and AMD graphics cards and Apple Silicon.",
  },
  {
    id: "lmstudio",
    label: "LM Studio",
    url: "http://127.0.0.1:1234",
    model: "",
    hint: "In LM Studio, load a model and start the local server (Developer tab). Then Test connection to pick the model.",
  },
  {
    id: "ollama",
    label: "Ollama",
    url: "http://127.0.0.1:11434",
    model: "",
    hint: "Ollama runs in the background once installed. Test connection lists the models you've pulled.",
  },
  { id: "custom", label: "Other", url: "", model: "", hint: "Any program with an OpenAI-compatible API (/v1/chat/completions)." },
];

/** Programs on this computer that can be backups, with no key (as `cloud::LOCAL_PROGRAMS`). */
const LOCAL_PROGRAMS: { id: string; name: string; url: string }[] = [
  { id: "ollama", name: "Ollama", url: "http://127.0.0.1:11434" },
  { id: "lmstudio", name: "LM Studio", url: "http://127.0.0.1:1234" },
  { id: "local", name: "Other program on this computer", url: "" },
];

/** Whether text is an API key rather than a model name (as `cloud::looks_like_key`). */
function looksLikeKey(s: string): boolean {
  const t = s.trim();
  const prefixed = ["sk-", "sk_", "AIza", "gsk_", "xai-", "pplx-"].some((p) => t.startsWith(p)) && t.length >= 24;
  return prefixed || (t.length >= 40 && !/[./: ]/.test(t));
}

/** A model dropdown filled with what a cloud service (`provider`) or a program at `url` offers,
 *  loaded as soon as it can be reached (`ready`: a key is saved), with ↻ to load again. The chosen
 *  model always stays listed. When the list can't be loaded, a text box takes its place. An
 *  empty choice is filled with the suggested model. */
function ModelPicker({
  provider,
  url = "",
  apiKey = null,
  ready = true,
  value,
  onChange,
  placeholder = "Model",
  onKeyPasted,
}: {
  provider?: string;
  url?: string;
  apiKey?: string | null;
  ready?: boolean;
  value: string;
  onChange: (model: string) => void;
  placeholder?: string;
  /** A cloud service's key typed into this box: saved as its key instead (it's never a model). */
  onKeyPasted?: (key: string) => Promise<void>;
}) {
  const [list, setList] = useState<{ busy?: boolean; models?: string[]; error?: string }>({});
  const [keyNote, setKeyNote] = useState<string | null>(null);
  // A key typed or pasted here is never kept as a model name (it would be sent to the service as one).
  const typed = (text: string) => {
    if (!looksLikeKey(text)) {
      setKeyNote(null);
      onChange(text);
      return;
    }
    onChange("");
    if (onKeyPasted) {
      onKeyPasted(text.trim())
        .then(() => setKeyNote("That was an API key: saved it as this service's key, not as the model."))
        .catch((err) => setKeyNote(errorText(err)));
    } else {
      setKeyNote("That looks like an API key, not a model name: it wasn't kept.");
    }
  };
  const [tick, setTick] = useState(0);
  const latestValue = useRef(value);
  latestValue.current = value;
  useEffect(() => {
    if (!ready || (!provider && !url.trim())) {
      setList({});
      return;
    }
    let live = true;
    setList((l) => ({ ...l, busy: true, error: undefined }));
    // A moment's pause, so typing an address doesn't ask at every key.
    const t = setTimeout(() => {
      api
        .testExternalEngine(url, apiKey, provider)
        .then(({ models, suggested }) => {
          if (!live) return;
          setList({ models });
          if (!latestValue.current.trim() && suggested) onChange(suggested);
        })
        .catch((err) => live && setList({ error: errorText(err) }));
    }, 400);
    return () => {
      live = false;
      clearTimeout(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [provider, url, apiKey, ready, tick]);

  const reload = (
    <Button size="sm" variant="ghost" disabled={list.busy || !ready} onClick={() => setTick((n) => n + 1)} title="Load the list again">
      {list.busy ? <Loader2 size={13} className="animate-spin" /> : <RefreshCw size={13} />}
    </Button>
  );
  if (!list.models) {
    return (
      <div className="min-w-0 flex-1 space-y-1">
        <div className="flex items-center gap-1">
          <Input
            value={value}
            onChange={(ev) => typed(ev.target.value)}
            placeholder={list.busy ? "Loading models…" : placeholder}
            title={list.error ?? (ready ? undefined : "Save a key to list its models")}
            autoComplete="off"
          />
          {reload}
        </div>
        {keyNote && <p className="text-xs text-warn">{keyNote}</p>}
      </div>
    );
  }
  const options = value && !list.models.includes(value) ? [value, ...list.models] : list.models;
  return (
    <div className="flex min-w-0 flex-1 items-center gap-1">
      <Select value={value} onChange={(ev) => onChange(ev.target.value)} title={`${list.models.length} models`}>
        {!value && <option value="">Choose a model…</option>}
        {options.map((m) => (
          <option key={m} value={m}>
            {m}
            {m === value && !list.models!.includes(m) ? " (not in its list)" : ""}
          </option>
        ))}
      </Select>
      {reload}
    </div>
  );
}

/** Settings › Engine › External engine: chats go to Strata, LM Studio, Ollama or another
 *  OpenAI-compatible server, or to a cloud AI service (ChatGPT, Claude, Gemini, …), instead of
 *  AlienLink's own llama.cpp. */
function ExternalEngineCard({ draft, set }: { draft: Settings; set: (patch: Partial<Settings>) => void }) {
  const e = draft.externalEngine;
  const setE = (patch: Partial<Settings["externalEngine"]>) => set({ externalEngine: { ...e, ...patch } });
  const [test, setTest] = useState<{ busy?: boolean; ok?: boolean; text?: string; models?: string[] }>({});
  // Cloud AI services, with whether a key is saved for each.
  const [clouds, setClouds] = useState<CloudProvider[]>([]);
  const loadClouds = () => api.cloudProviders().then(setClouds).catch(() => {});
  useEffect(() => {
    loadClouds();
  }, []);
  const cloud = clouds.find((c) => c.id === e.provider) ?? null;
  const base = e.url.trim().replace(/\/+$/, "").replace(/\/v1$/, "");
  const preset = ENGINE_PRESETS.find((p) => p.url && p.url === base) ?? ENGINE_PRESETS[ENGINE_PRESETS.length - 1];
  const run = async () => {
    setTest({ busy: true });
    try {
      const { models, suggested } = await api.testExternalEngine(e.url, e.apiKey, e.provider);
      setTest({
        ok: true,
        models,
        text: models.length ? `Works: ${models.length === 1 ? "1 model" : `${models.length} models`} (${models.slice(0, 3).join(", ")}${models.length > 3 ? ", …" : ""})` : "Works, but it lists no models",
      });
      // Never left empty: its default, or the newest full-size model it lists.
      if (!e.model.trim() && suggested) setE({ model: suggested });
    } catch (err) {
      setTest({ ok: false, text: errorText(err) });
    }
  };
  // A cloud service with a key saved and no model yet: fill one in as soon as it's picked.
  return (
    <Card className="space-y-3 p-3">
      <div>
        <Toggle
          checked={e.enabled}
          onChange={(v) => setE({ enabled: v, url: e.url || ENGINE_PRESETS[0].url, model: e.url ? e.model : ENGINE_PRESETS[0].model })}
          label="Use another engine or a cloud AI service instead of AlienLink's llama.cpp"
        />
        <p className="mt-1.5 text-xs text-faint">
          Chats go to another program on this computer (Strata, LM Studio, Ollama) or to a cloud service (ChatGPT, Claude,
          Gemini and others). A program here you start yourself: AlienLink only connects to it. While this is on, AlienLink stops
          its own llama.cpp, and the settings below this card don't apply. Pictures still use the Images page's engine. Applies
          when you save.
        </p>
      </div>
      {e.enabled && (
        <div className="space-y-3 border-t border-line pt-3">
          <div className="grid grid-cols-2 gap-3">
            <Field
              label="Engine"
              hint={cloud ? `Chats go to ${cloud.name} over the internet, with your API key.` : preset.hint}
            >
              <Select
                value={cloud ? `cloud:${cloud.id}` : preset.id}
                onChange={(ev) => {
                  const v = ev.target.value;
                  if (v.startsWith("cloud:")) {
                    const c = clouds.find((x) => x.id === v.slice(6))!;
                    setE({ provider: c.id, model: c.defaultModel ?? "", ctxSize: 0 });
                  } else {
                    const p = ENGINE_PRESETS.find((x) => x.id === v)!;
                    setE({ provider: "", url: p.url || e.url, model: p.model });
                  }
                  setTest({});
                }}
              >
                <optgroup label="On this computer">
                  {ENGINE_PRESETS.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </optgroup>
                {clouds.length > 0 && (
                  <optgroup label="Cloud AI services">
                    {clouds.map((c) => (
                      <option key={c.id} value={`cloud:${c.id}`}>
                        {c.name}
                      </option>
                    ))}
                  </optgroup>
                )}
              </Select>
            </Field>
            {cloud ? (
              <CloudKeyField provider={cloud} onChanged={() => {
                loadClouds();
                setTest({});
              }} />
            ) : (
            <Field label="Address">
              <Input
                value={e.url}
                onChange={(ev) => {
                  setE({ url: ev.target.value });
                  setTest({});
                }}
                placeholder="http://127.0.0.1:8080"
              />
            </Field>
            )}
            <Field
              label="Model"
              hint={
                cloud
                  ? "Filled in for you: the service's default or its newest full-size model. Test connection lists the others."
                  : "The name requests carry. Empty: the first one the engine lists."
              }
            >
              <ModelPicker
                provider={cloud?.id}
                url={cloud ? "" : e.url}
                apiKey={cloud ? null : e.apiKey}
                ready={cloud ? cloud.hasKey : !!e.url.trim()}
                value={e.model}
                onChange={(model) => setE({ model })}
                placeholder={cloud?.defaultModel ?? (cloud ? "Save a key to list its models" : "Model name")}
                onKeyPasted={
                  cloud && !cloud.needsAccount
                    ? async (key) => {
                        await api.cloudSetKey(cloud.id, key);
                        loadClouds();
                      }
                    : undefined
                }
              />
            </Field>
            {!cloud && (
              <>
                <Field label="Context size" hint="Tokens the engine holds; 0 asks the engine (else 32,768). Set it to what you started the engine with.">
                  <Input
                    type="number"
                    min={0}
                    step={1024}
                    value={e.ctxSize}
                    onChange={(ev) => setE({ ctxSize: Math.max(0, Number(ev.target.value) || 0) })}
                  />
                </Field>
                <Field label="API key" hint="Most local engines need none.">
                  <Input
                    type="password"
                    value={e.apiKey ?? ""}
                    onChange={(ev) => {
                      setE({ apiKey: ev.target.value || null });
                      setTest({});
                    }}
                    placeholder="Optional"
                  />
                </Field>
              </>
            )}
          </div>
          {cloud && (
            <BackupServices
              main={cloud}
              clouds={clouds}
              backups={e.backups ?? []}
              onChange={(backups) => setE({ backups })}
              onKeyChanged={loadClouds}
              localBackup={e.localBackup ?? false}
              onLocalBackup={(localBackup) => setE({ localBackup })}
            />
          )}
          {cloud && (
            <div className="space-y-2 rounded-lg border border-line p-2.5">
              <Toggle
                checked={!e.localImages}
                onChange={(cloud) => setE({ localImages: !cloud })}
                label="Draw pictures with the cloud service"
              />
              <p className="text-xs text-faint">
                On by default with a cloud service: agents' pictures are drawn in seconds by Cloudflare (FLUX, free daily
                allowance, square only), ChatGPT (gpt-image), Google Gemini (Imagen) or xAI (Grok), whichever of your services can
                draw, starting with the one the chat uses. Claude, Groq, DeepSeek, Mistral and OpenRouter can't draw. Each picture
                counts against that service's quota or costs money (Gemini's image models need a billed account). Turn this off to keep pictures on this computer. Changing or enlarging a picture,
                and the Images page, always use this computer.
              </p>
              {!e.localImages && (
                <Toggle
                  checked={!e.cloudImagesOnly}
                  onChange={(local) => setE({ cloudImagesOnly: !local })}
                  label="When every cloud service is out of quota, draw on this computer"
                />
              )}
            </div>
          )}
          {cloud && (
            <p className="flex gap-2 rounded-lg border border-warn/30 bg-warn/5 p-2 text-xs text-muted">
              <Cloud size={14} className="mt-0.5 shrink-0 text-warn" />
              <span>
                While this is on, your messages, attached files and pictures, and what agents' tools find (file contents, command
                output, web pages) are sent to {cloud.name} and handled under its terms. It charges your account per use. Pictures
                you make on the Images page stay on this computer.
              </span>
            </p>
          )}
          <div className="flex items-center gap-2">
            <Button size="sm" disabled={test.busy || (cloud ? !cloud.hasKey : !e.url.trim())} onClick={run}>
              {test.busy && <Loader2 size={13} className="animate-spin" />} Test connection
            </Button>
            {!test.busy && test.text && (
              <span className={clsx("min-w-0 flex-1 truncate text-xs", test.ok ? "text-accent" : "text-danger")} title={test.text}>
                {test.text}
              </span>
            )}
          </div>
        </div>
      )}
    </Card>
  );
}

/** Backup cloud services, tried in this order when the main one runs out of quota, rate-limits
 *  or is overloaded. Each has its own model and key; one without a key is skipped. */
function BackupServices({
  main,
  clouds,
  backups,
  onChange,
  onKeyChanged,
  localBackup = false,
  onLocalBackup = () => {},
}: {
  main: CloudProvider;
  clouds: CloudProvider[];
  backups: CloudBackup[];
  onChange: (b: CloudBackup[]) => void;
  onKeyChanged: () => void;
  localBackup?: boolean;
  onLocalBackup?: (on: boolean) => void;
}) {
  const [keyFor, setKeyFor] = useState<string | null>(null);
  const used = new Set([main.id, ...backups.map((b) => b.provider)]);
  const unused = clouds.filter((c) => !used.has(c.id));
  const unusedPrograms = LOCAL_PROGRAMS.filter((p) => !used.has(p.id));
  const update = (i: number, patch: Partial<CloudBackup>) => onChange(backups.map((b, j) => (j === i ? { ...b, ...patch } : b)));
  // The list as it is now, for suggestions that arrive a moment later.
  const latest = useRef(backups);
  latest.current = backups;
  // A new backup starts with its service's default model; its dropdown fills one in otherwise.
  const add = (provider: string, defaultModel: string | null) => onChange([...backups, { provider, model: defaultModel ?? "", url: "" }]);
  const move = (i: number, by: number) => {
    const next = [...backups];
    const [b] = next.splice(i, 1);
    next.splice(i + by, 0, b);
    onChange(next);
  };
  return (
    <div className="space-y-2 rounded-lg border border-line p-2.5">
      <div>
        <p className="text-sm font-medium">Backup services</p>
        <p className="text-xs text-faint">
          When {main.name} runs out of quota, rate-limits you or is overloaded, the chat moves to the first backup that can take
          it (a cloud service, or Ollama or LM Studio on this computer, which need no key), and comes back once {main.name} is
          ready again. The conversation goes along: each one gets the whole chat.
        </p>
      </div>
      {backups.map((b, i) => {
        const c = clouds.find((x) => x.id === b.provider);
        const program = LOCAL_PROGRAMS.find((p) => p.id === b.provider);
        return (
          <div key={`${b.provider}-${i}`} className="space-y-1.5 rounded-md bg-raised/40 p-2">
            <div className="flex items-center gap-1.5">
              <span className="w-5 text-center text-xs text-faint">{i + 1}.</span>
              <Select
                value={b.provider}
                onChange={(ev) => {
                  const id = ev.target.value;
                  const next = clouds.find((x) => x.id === id);
                  update(i, { provider: id, model: next?.defaultModel ?? "", url: "" });
                }}
                className="w-auto"
              >
                <optgroup label="Cloud AI services">
                  {clouds
                    .filter((x) => x.id === b.provider || !used.has(x.id))
                    .map((x) => (
                      <option key={x.id} value={x.id}>
                        {x.name}
                      </option>
                    ))}
                </optgroup>
                <optgroup label="On this computer (no key)">
                  {LOCAL_PROGRAMS.filter((p) => p.id === b.provider || !used.has(p.id)).map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </optgroup>
              </Select>
              {program && (
                <Input
                  value={b.url ?? ""}
                  onChange={(ev) => update(i, { url: ev.target.value })}
                  placeholder={program.url || "http://127.0.0.1:8080"}
                  title="Where it listens"
                  className="w-44"
                />
              )}
              <ModelPicker
                provider={program ? undefined : b.provider}
                url={program ? b.url || program.url : ""}
                ready={program ? !!(b.url || program.url) : !!c?.hasKey}
                value={b.model}
                // From the list as it is now: a suggestion can arrive a moment later.
                onChange={(model) => onChange(latest.current.map((x, j) => (j === i ? { ...x, model } : x)))}
                placeholder={c?.defaultModel ?? (program ? "Model name" : "Save a key to list its models")}
                onKeyPasted={
                  program || c?.needsAccount
                    ? undefined
                    : async (key) => {
                        await api.cloudSetKey(b.provider, key);
                        onKeyChanged();
                      }
                }
              />
              <Button size="sm" variant="ghost" disabled={i === 0} onClick={() => move(i, -1)} title="Try earlier">
                ↑
              </Button>
              <Button size="sm" variant="ghost" disabled={i === backups.length - 1} onClick={() => move(i, 1)} title="Try later">
                ↓
              </Button>
              <Button size="sm" variant="ghost" onClick={() => onChange(backups.filter((_, j) => j !== i))} title="Remove this backup">
                <Trash2 size={13} />
              </Button>
            </div>
            <div className="flex items-center gap-2 pl-6 text-xs">
              {program ? (
                <span className="text-faint">No key needed. Start {program.id === "local" ? "it" : program.name} yourself; skipped while it isn't running.</span>
              ) : (
                <>
                  {c?.hasKey ? (
                    <span className="text-accent">Key saved</span>
                  ) : (
                    <span className="text-warn">No key saved: skipped until you add one</span>
                  )}
                  <button className="text-accent hover:underline" onClick={() => setKeyFor(keyFor === b.provider ? null : b.provider)}>
                    {c?.hasKey ? "Change key" : "Add key"}
                  </button>
                </>
              )}
            </div>
            {keyFor === b.provider && c && (
              <div className="pl-6">
                <CloudKeyField
                  provider={c}
                  onChanged={() => {
                    // With the key saved, its dropdown loads the models it offers.
                    setKeyFor(null);
                    onKeyChanged();
                  }}
                />
              </div>
            )}
          </div>
        );
      })}
      <div className="flex flex-wrap gap-2">
        {unused.length > 0 && (
          <Button
            size="sm"
            onClick={() => {
              const next = unused.find((c) => c.hasKey) ?? unused[0];
              add(next.id, next.defaultModel);
            }}
          >
            <Plus size={13} /> Add a cloud service
          </Button>
        )}
        {unusedPrograms.length > 0 && (
          <Button size="sm" onClick={() => add(unusedPrograms[0].id, null)} title="Ollama, LM Studio or another program here: no key, no quota">
            <Plus size={13} /> Add Ollama or LM Studio
          </Button>
        )}
      </div>
      <div className="border-t border-line pt-2">
        <Toggle
          checked={localBackup}
          onChange={onLocalBackup}
          label="Last of all, the model on this computer (no key, no quota)"
        />
        <p className="mt-1 text-xs text-faint">
          When every service above is out of quota or busy, AlienLink loads its own model (the one you used last) and the chat
          goes on here, privately. Loading takes a moment and uses memory; it stays loaded until a cloud service can answer
          again. Its context is smaller, so older messages may be shortened.
        </p>
      </div>
    </div>
  );
}

/** A cloud service's API key: saved straight into the system's credential store (Windows
 *  Credential Manager / macOS Keychain), never into the settings file, and never shown again. */
function CloudKeyField({ provider, onChanged }: { provider: CloudProvider; onChanged: () => void }) {
  const [key, setKey] = useState("");
  // Cloudflare: its address includes the account ID, saved with the token as "ID:token".
  const [account, setAccount] = useState("");
  const [state, setState] = useState<{ busy?: boolean; error?: string }>({});
  const store = isMac ? "the macOS Keychain" : "Windows Credential Manager";
  const ready = !!key.trim() && (!provider.needsAccount || !!account.trim());
  const save = async (value: string) => {
    setState({ busy: true });
    try {
      await api.cloudSetKey(provider.id, provider.needsAccount && value ? `${account.trim()}:${value.trim()}` : value);
      setKey("");
      setAccount("");
      setState({});
      onChanged();
    } catch (err) {
      setState({ error: errorText(err) });
    }
  };
  return (
    <Field
      label="API key"
      hint={provider.hasKey ? `Saved in ${store}. Type a new one to replace it.` : `Kept in ${store}, not in AlienLink's files.`}
    >
      <div className="space-y-1.5">
        <div className="flex items-center gap-1.5">
          {provider.needsAccount && (
            <Input
              value={account}
              onChange={(ev) => setAccount(ev.target.value)}
              placeholder={provider.hasKey ? "Account ID (saved)" : "Account ID"}
              title="On the Cloudflare dashboard: Workers AI › Use REST API, or the Account ID on your account's home page"
              autoComplete="off"
              className="w-48"
            />
          )}
          <Input
            type="password"
            value={key}
            onChange={(ev) => setKey(ev.target.value)}
            placeholder={provider.hasKey ? "•••••••• saved" : provider.needsAccount ? "Paste your API token" : "Paste your key"}
            autoComplete="off"
          />
          <Button size="sm" disabled={state.busy || !ready} onClick={() => save(key)}>
            {state.busy ? <Loader2 size={13} className="animate-spin" /> : <KeyRound size={13} />} Save
          </Button>
          {provider.hasKey && (
            <Button size="sm" variant="ghost" disabled={state.busy} onClick={() => save("")} title="Remove the saved key">
              <Trash2 size={13} />
            </Button>
          )}
        </div>
        <button
          onClick={() => openUrl(provider.keysUrl).catch(() => {})}
          className="flex items-center gap-1 text-xs text-accent hover:underline"
        >
          <ExternalLink size={11} /> Get a {provider.name} {provider.needsAccount ? "API token" : "key"}
        </button>
        {provider.needsAccount && (
          <p className="text-xs text-faint">
            Free account, no card: create a token with the “Workers AI” template, and copy your Account ID from Workers AI ›
            Use REST API. Free each day: 10,000 “neurons”, about 150 pictures or a few dozen agent steps; it resets at
            midnight UTC.
          </p>
        )}
        {state.error && <p className="text-xs text-danger">{state.error}</p>}
      </div>
    </Field>
  );
}

/** Macs only: how much memory the GPU may use, and a button to raise it (until restart). */
function GpuMemoryCard() {
  const info = useFitInfo();
  const { refreshModels } = useApp();
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<{ ok: boolean; text: string } | null>(null);
  if (!info?.gpuBudget || !info.gpuDefault) return null;

  const change = async (mb: number) => {
    setBusy(true);
    setNote(null);
    try {
      const next = await api.gpuLimitSet(mb);
      setFitInfo(next);
      refreshModels();
      setNote({
        ok: true,
        text: mb
          ? `The GPU can now use ${formatBytes(next.gpuBudget)}. A loaded model is reloaded to use it.`
          : "Back to the macOS default.",
      });
    } catch (e) {
      setNote({ ok: false, text: errorText(e) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card className="p-3">
      <div className="flex items-center gap-3">
        <div className="min-w-0 flex-1 text-sm">
          GPU memory: <span className="text-ink">{formatBytes(info.gpuBudget)}</span> of {formatBytes(info.ramTotal)}
          {info.gpuRaised ? " (raised until the Mac restarts)" : " (macOS default)"}
        </div>
        {info.gpuRaised ? (
          <Button size="sm" disabled={busy} onClick={() => change(0)}>
            {busy && <Loader2 size={13} className="animate-spin" />} Back to default
          </Button>
        ) : (
          info.gpuSuggested && (
            <Button size="sm" variant="primary" disabled={busy} onClick={() => change(Math.floor(info.gpuSuggested! / 1048576))}>
              {busy && <Loader2 size={13} className="animate-spin" />} Raise to {formatBytes(info.gpuSuggested)}
            </Button>
          )
        )}
      </div>
      <p className="mt-1.5 text-xs text-faint">
        macOS lets the GPU use only part of the Mac's memory. Raising it fits bigger models or longer contexts and leaves{" "}
        {formatBytes(info.ramTotal - (info.gpuSuggested ?? info.gpuBudget))} for macOS and your apps. It asks for your
        password and lasts until the Mac restarts.
      </p>
      {note && <p className={clsx("mt-1.5 text-xs", note.ok ? "text-accent" : "text-danger")}>{note.text}</p>}
    </Card>
  );
}

const linesToMap = (s: string) =>
  Object.fromEntries(
    s
      .split("\n")
      .map((l) => l.trim())
      .filter(Boolean)
      .map((l) => {
        const i = l.search(/[=:]/);
        return i < 0 ? [l, ""] : [l.slice(0, i).trim(), l.slice(i + 1).trim()];
      }),
  );
const mapToLines = (m: Record<string, string>, sep: string) =>
  Object.entries(m)
    .map(([k, v]) => `${k}${sep}${v}`)
    .join("\n");

function McpServerEditor({
  server,
  status,
  onChange,
  onRemove,
}: {
  server: McpServerConfig;
  status: McpServerStatus | undefined;
  onChange: (s: McpServerConfig) => void;
  onRemove: () => void;
}) {
  const [open, setOpen] = useState(!server.name);
  const set = (patch: Partial<McpServerConfig>) => onChange({ ...server, ...patch });

  return (
    <Card className="overflow-hidden">
      <div className="flex items-center gap-3 px-4 py-3">
        <StatusDot status={server.enabled ? (status?.status ?? "stopped") : "disabled"} />
        <button onClick={() => setOpen(!open)} className="flex min-w-0 flex-1 items-center gap-2 text-left">
          <span className="truncate text-sm font-medium">{server.name || "Unnamed server"}</span>
          <span className="truncate text-xs text-faint">
            {status?.status === "connected" && `${status.tools.length} tools`}
            {status?.status === "error" && <span className="text-danger">{status.error}</span>}
            {status?.status === "connecting" && "connecting…"}
          </span>
          <ChevronDown size={14} className={`ml-auto shrink-0 text-faint transition-transform ${open ? "rotate-180" : ""}`} />
        </button>
        <Toggle checked={server.enabled} onChange={(v) => set({ enabled: v })} />
        <button onClick={onRemove} className="text-faint hover:text-danger" title="Remove server">
          <Trash2 size={15} />
        </button>
      </div>
      {open && (
        <div className="space-y-3 border-t border-line px-4 py-4">
          <div className="grid grid-cols-2 gap-3">
            <Field label="Name">
              <Input value={server.name} onChange={(e) => set({ name: e.target.value })} placeholder="filesystem" />
            </Field>
            <Field label="Transport">
              <Select value={server.transport} onChange={(e) => set({ transport: e.target.value as "stdio" | "http" })}>
                <option value="stdio">Local command (stdio)</option>
                <option value="http">Remote URL (streamable HTTP)</option>
              </Select>
            </Field>
          </div>
          {server.transport === "stdio" ? (
            <>
              <Field label="Command">
                <Input value={server.command} onChange={(e) => set({ command: e.target.value })} placeholder="npx" />
              </Field>
              <Field label="Arguments" hint="One per line.">
                <TextArea
                  rows={3}
                  className="font-mono text-xs"
                  value={server.args.join("\n")}
                  onChange={(e) => set({ args: e.target.value.split("\n") })}
                  onBlur={() => set({ args: server.args.map((a) => a.trim()).filter(Boolean) })}
                  placeholder={`-y\n@modelcontextprotocol/server-filesystem\n${isMac ? "/Users/me/Documents" : "C:\\Users\\me\\Documents"}`}
                />
              </Field>
              <Field label="Environment" hint="KEY=value, one per line.">
                <TextArea
                  rows={2}
                  className="font-mono text-xs"
                  defaultValue={mapToLines(server.env, "=")}
                  onBlur={(e) => set({ env: linesToMap(e.target.value) })}
                />
              </Field>
            </>
          ) : (
            <>
              <Field label="URL">
                <Input value={server.url} onChange={(e) => set({ url: e.target.value })} placeholder="https://example.com/mcp" />
              </Field>
              <Field label="Headers" hint="Name: value, one per line (for example Authorization: Bearer …).">
                <TextArea
                  rows={2}
                  className="font-mono text-xs"
                  defaultValue={mapToLines(server.headers, ": ")}
                  onBlur={(e) => set({ headers: linesToMap(e.target.value) })}
                />
              </Field>
            </>
          )}
          {status?.status === "connected" && status.tools.length > 0 && (
            <div className="text-xs text-muted">
              <span className="text-faint">Tools:</span> {status.tools.map((t) => t.name).join(", ")}
            </div>
          )}
        </div>
      )}
    </Card>
  );
}

export function SettingsPage() {
  const { settings, refreshSettings } = useApp();
  const [draft, setDraft] = useState<Settings | null>(null);
  const [mcp, setMcp] = useState<McpServerStatus[]>([]);
  const [dataDir, setDataDir] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);
  const [reloading, setReloading] = useState(false);

  useEffect(() => {
    if (settings && !draft) setDraft(structuredClone(settings));
  }, [settings, draft]);
  useEffect(() => {
    api.dataDir().then(setDataDir);
    api.mcpStatus().then(setMcp);
    const t = setInterval(() => api.mcpStatus().then(setMcp), 2000);
    return () => clearInterval(t);
  }, []);

  if (!draft) return null;
  const set = (patch: Partial<Settings>) => {
    setDraft({ ...draft, ...patch });
    setSaved(false);
  };

  const save = async () => {
    try {
      await api.saveSettings(draft);
      await refreshSettings();
      setSaved(true);
      setError(null);
    } catch (e) {
      setError(errorText(e));
    }
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <PageHeader
        title="Settings"
        actions={
          <>
            {saved && <span className="text-sm text-accent">Saved</span>}
            <Button variant="primary" onClick={save}>
              Save settings
            </Button>
          </>
        }
      />
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-3xl space-y-8 px-8 py-6">
          {error && <p className="text-sm text-danger">{error}</p>}

          <section className="space-y-4">
            <h2 className="font-semibold">Engine</h2>
            <p className="-mt-2 text-xs text-faint">Changes apply the next time a model is loaded.</p>
            <ExternalEngineCard draft={draft} set={set} />
            <Card className="p-3">
              <Toggle
                checked={draft.autoLoadModel}
                onChange={(v) => set({ autoLoadModel: v })}
                label="Load the last used model when AlienLink starts"
              />
              <p className="mt-1.5 text-xs text-faint">
                {draft.defaultModel
                  ? `Starts loading the model you used last (the first time: ${modelLabel(draft.defaultModel)}, the default) right away, so your first message doesn't wait. It uses GPU memory while the app is open. If AlienLink didn't close normally last time (a crash or freeze), nothing is loaded by itself.`
                  : "No default model yet. Star a model on the Models page to make it the default."}
              </p>
            </Card>
            <GpuMemoryCard />
            <FastestSettingsCard
              onApplied={(s) => {
                // The test saved new engine settings: show them, keeping other unsaved edits.
                setDraft((d) => (d ? { ...d, gpuLayers: s.gpuLayers, threads: s.threads, promptBatch: s.promptBatch } : d));
                refreshSettings();
              }}
            />
            <Card className="p-3">
              <Toggle
                checked={draft.kvCacheQ8}
                onChange={(v) => set({ kvCacheQ8: v })}
                label="Compact context memory (8-bit)"
              />
              <p className="mt-1.5 text-xs text-faint">
                Stores the conversation's working memory in half the space, so about twice as much context fits, with very
                little effect on answers. Turn it off only if a model behaves oddly with it.
              </p>
            </Card>
            <Card className="p-3">
              <Toggle
                checked={draft.mtp}
                onChange={(v) => set({ mtp: v })}
                label="Faster replies with built-in prediction (MTP)"
              />
              <p className="mt-1.5 text-xs text-faint">
                Some models (marked MTP in My models) can guess their next few words and check them all at once, so they
                write faster with the same answers. Uses a little more memory. If a model fails to load with it, AlienLink
                loads it without. Turn it off if replies look wrong or get slower.
              </p>
            </Card>
            <div className="grid grid-cols-2 gap-4">
              <Field label="Backend for installs">
                <Select value={draft.engineBackend} onChange={(e) => set({ engineBackend: e.target.value })}>
                  {isMac ? (
                    <option value="auto">Metal (Apple GPU)</option>
                  ) : (
                    <>
                      <option value="auto">Auto-detect</option>
                      <option value="cuda">NVIDIA CUDA</option>
                      <option value="vulkan">Vulkan</option>
                      <option value="sycl">Intel SYCL (experimental)</option>
                      <option value="cpu">CPU only</option>
                    </>
                  )}
                </Select>
              </Field>
              <Field
                label="Context size (tokens)"
                hint={isMac ? "Larger contexts use more memory, which the GPU shares with the Mac." : "Larger contexts use more VRAM."}
              >
                <Select value={draft.ctxSize} onChange={(e) => set({ ctxSize: Number(e.target.value) })}>
                  <option value={0}>Auto (largest that fits, up to 32,768)</option>
                  {[4096, 8192, 16384, 32768, 65536, 131072].map((n) => (
                    <option key={n} value={n}>
                      {n.toLocaleString()}
                    </option>
                  ))}
                </Select>
              </Field>
              <Field label="GPU layers" hint="-1 is automatic: as many as fit on the GPU, the rest in RAM.">

                <Input type="number" value={draft.gpuLayers} onChange={(e) => set({ gpuLayers: Number(e.target.value) })} />
              </Field>
              <Field label="CPU threads" hint="Empty lets llama.cpp decide.">
                <Input
                  type="number"
                  value={draft.threads ?? ""}
                  onChange={(e) => set({ threads: e.target.value ? Number(e.target.value) : null })}
                />
              </Field>
              <EngineTuning draft={draft} set={set} />
            </div>
            <ExtraArgsField draft={draft} set={set} />
          </section>

          <section className="space-y-4">
            <h2 className="font-semibold">Replies</h2>
            <p className="-mt-2 text-xs text-faint">
              How the model picks its words: temperature, top-p and the rest, sent with every message.
            </p>
            <ReplyStyleCard draft={draft} set={set} />
          </section>

          <section className="space-y-4">
            <h2 className="font-semibold">Models & storage</h2>
            <Field label="Models folder" hint="Leave empty to keep models in the app's data folder.">
              <div className="flex gap-2">
                <Input
                  value={draft.modelsDir ?? ""}
                  placeholder={`${dataDir}${isMac ? "/" : "\\"}models`}
                  onChange={(e) => set({ modelsDir: e.target.value || null })}
                />
                <Button
                  onClick={async () => {
                    const d = await open({ directory: true });
                    if (typeof d === "string") set({ modelsDir: d });
                  }}
                >
                  <FolderOpen size={14} /> Browse
                </Button>
              </div>
            </Field>
            <Field label="Hugging Face token" hint="Only needed for gated models such as Llama or Gemma. Stored in settings.json on this computer.">
              <Input
                type="password"
                value={draft.hfToken ?? ""}
                onChange={(e) => set({ hfToken: e.target.value || null })}
                placeholder="hf_…"
              />
            </Field>
            <div className="flex items-center gap-2 text-xs text-faint">
              App data: <span className="font-mono">{dataDir}</span>
              <button className="text-accent hover:underline" onClick={() => revealItemInDir(dataDir)}>
                Show
              </button>
            </div>
          </section>

          <section className="space-y-4">
            <h2 className="font-semibold">Agents</h2>
            <Field label="Max steps per message" hint="How many model calls an agent may make for one message before stopping.">
              <Input
                type="number"
                min={1}
                max={200}
                value={draft.maxAgentSteps}
                onChange={(e) => set({ maxAgentSteps: Number(e.target.value) })}
                className="w-32"
              />
            </Field>
            <WebSearchSettings draft={draft} set={set} />
            <LocationSettings draft={draft} set={set} />
            <AgentImageModelSettings draft={draft} set={set} />
          </section>

          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="font-semibold">MCP servers</h2>
                <p className="text-xs text-faint">Agents with the MCP tool group can use these. Save to apply.</p>
              </div>
              <div className="flex gap-2">
                <Button
                  size="sm"
                  disabled={reloading}
                  onClick={async () => {
                    setReloading(true);
                    setMcp(await api.mcpReload());
                    setReloading(false);
                  }}
                >
                  <RefreshCw size={13} className={reloading ? "animate-spin" : ""} /> Reconnect
                </Button>
                <Button
                  size="sm"
                  onClick={() =>
                    set({
                      mcpServers: [
                        ...draft.mcpServers,
                        { name: "", enabled: true, transport: "stdio", command: "", args: [], env: {}, url: "", headers: {} },
                      ],
                    })
                  }
                >
                  <Plus size={13} /> Add server
                </Button>
              </div>
            </div>
            {draft.mcpServers.length === 0 && (
              <Card className="p-5 text-sm text-muted">
                No MCP servers yet. Example: command <span className="font-mono text-ink">npx</span> with arguments{" "}
                <span className="font-mono text-ink">-y @modelcontextprotocol/server-filesystem C:\path</span>.
              </Card>
            )}
            {draft.mcpServers.map((s, i) => (
              <McpServerEditor
                key={i}
                server={s}
                status={mcp.find((m) => m.name === s.name)}
                onChange={(ns) => set({ mcpServers: draft.mcpServers.map((x, j) => (j === i ? ns : x)) })}
                onRemove={() => set({ mcpServers: draft.mcpServers.filter((_, j) => j !== i) })}
              />
            ))}
          </section>
        </div>
      </div>
    </div>
  );
}
