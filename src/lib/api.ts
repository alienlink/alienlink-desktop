import { Channel, invoke } from "@tauri-apps/api/core";

// ---------- types (mirror the Rust structs) ----------

export interface McpServerConfig {
  name: string;
  enabled: boolean;
  transport: "stdio" | "http";
  command: string;
  args: string[];
  env: Record<string, string>;
  url: string;
  headers: Record<string, string>;
}

export type SearchProvider = "duckduckgo" | "serper" | "brave" | "tavily" | "searxng";

/** Which sampling values go with each request (Settings › Replies). */
export type ReplyStyle = "agent" | "model" | "precise" | "balanced" | "creative" | "custom";

export interface SamplingSettings {
  preset: ReplyStyle;
  /** The values below are used by "custom". */
  temperature: number;
  topP: number;
  /** 0 = off. */
  topK: number;
  minP: number;
  /** 1.0 = off. */
  repeatPenalty: number;
  /** 0.0 = off. */
  presencePenalty: number;
}

/** Sampling values a model's maker recommends, from the model file (only those it has). */
export interface RecommendedSampling {
  temperature: number | null;
  topP: number | null;
  topK: number | null;
  minP: number | null;
  repeatPenalty: number | null;
}

/** One way of running the model in "Find the fastest settings", and how fast it was. */
export interface TuneRun {
  label: string;
  gpu: boolean;
  threads: number | null;
  /** Tokens per second reading a prompt. */
  readTps: number | null;
  /** Tokens per second writing. */
  writeTps: number | null;
  chosen: boolean;
}

/** Where "Find the fastest settings" stands (also the `tune-progress` event). */
export interface TuneStatus {
  running: boolean;
  step: string;
  model: string | null;
  /** How the model was tested, e.g. "with MTP". */
  with: string | null;
  runs: TuneRun[];
  /** What was changed in Settings, when it finished. */
  applied: string | null;
  error: string | null;
}

/** A note on one of the extra llama-server arguments. */
export interface ArgNote {
  arg: string;
  /** "error": llama-server won't start with it. "warn": it replaces a setting, or does nothing. */
  level: "error" | "warn";
  message: string;
}

export interface Settings {
  engineBackend: string;
  gpuLayers: number;
  ctxSize: number;
  threads: number | null;
  extraArgs: string;
  modelsDir: string | null;
  hfToken: string | null;
  defaultModel: string | null;
  /** Load the default model when the app starts. */
  autoLoadModel: boolean;
  /** Store the context as 8-bit: half the memory, about twice the context. */
  kvCacheQ8: boolean;
  /** Use a model's built-in multi-token prediction (MTP) layers, when it has them, for faster replies. */
  mtp: boolean;
  /** Flash attention for llama-server (`-fa`). */
  flashAttn: "auto" | "on" | "off";
  /** Tokens of a prompt read per GPU pass (`-ub`); 0 = llama.cpp's default (512). */
  promptBatch: number;
  /** Reply style: the sampling values sent with every request. */
  sampling: SamplingSettings;
  maxAgentSteps: number;
  /** What agents' web_search uses. */
  searchProvider: SearchProvider;
  /** API key for Serper, Brave Search or Tavily. */
  searchApiKey: string | null;
  /** Address of a SearXNG instance. */
  searxngUrl: string | null;
  /** Where the user is, as they typed it. Empty: agents find it themselves (get_location). */
  location: string;
  mcpServers: McpServerConfig[];
  /** Internal: which one-time agent upgrades have run. Kept as-is when saving. */
  agentsVersion: number;
  /** Agent new chats start with; the first agent when unset or deleted. */
  defaultAgent: string | null;
  /** Another local engine (Strata, LM Studio, Ollama…) used instead of AlienLink's own llama.cpp. */
  externalEngine: ExternalEngineSettings;
  /** Image model agents use when they don't pick one (a bundle id); null: automatic. */
  agentImageModel?: string | null;
}

/** The agent a new chat starts with: the one chosen on the Agents page, else the first. */
export function defaultAgentId(agents: Agent[], settings: Settings | null): string | undefined {
  const chosen = settings?.defaultAgent;
  return (chosen && agents.some((a) => a.id === chosen) ? chosen : agents[0]?.id) ?? undefined;
}

export interface InstallInfo {
  version: string;
  backend: string;
  assets: string[];
}

export interface EngineStatus {
  installed: InstallInfo | null;
  status: "stopped" | "starting" | "ready" | "error";
  modelId: string | null;
  port: number | null;
  error: string | null;
  /** Context window of the loaded model, in tokens. */
  nCtx: number | null;
  /** Whether the loaded model accepts images (null when unknown or nothing is loaded). */
  vision: boolean | null;
  /** The external engine's address when one is used instead of AlienLink's own llama.cpp. */
  external: string | null;
  /** With a cloud service: the model loaded on this computer too, and its state. */
  localModel?: string | null;
  localStatus?: string | null;
}

/** Another local engine chats go to instead of AlienLink's own llama.cpp. */
export interface ExternalEngineSettings {
  enabled: boolean;
  /** e.g. "http://127.0.0.1:8080" (a trailing "/v1" is fine). */
  url: string;
  /** Most local servers need none. */
  apiKey: string | null;
  /** The model name requests carry; empty: the first one the server lists. */
  model: string;
  /** Context window in tokens; 0 = ask the server, else 32768. */
  ctxSize: number;
  /** A cloud AI service ("openai", "anthropic", "gemini", …) instead of `url`; "" for a program
   *  on this computer. Its API key is in the system's credential store (cloudSetKey). */
  provider?: string;
  /** Cloud services tried in order when the main one runs out of quota, rate-limits or is busy. */
  backups?: CloudBackup[];
  /** When every cloud service is out of quota or busy, AlienLink's own model answers. */
  localBackup?: boolean;
  /** Keep agents' pictures on this computer even when chats use a cloud service (by default a
   *  cloud service that can draw draws them: ChatGPT, Gemini, xAI). */
  localImages?: boolean;
  /** When no cloud service can draw, say so instead of drawing on this computer. */
  cloudImagesOnly?: boolean;
}

/** A backup: a cloud service, or a program on this computer ("ollama", "lmstudio", "local"),
 *  and its model ("" = picked when it's used). */
export interface CloudBackup {
  provider: string;
  model: string;
  /** A program's address; "" = its usual one. */
  url?: string;
}

/** A cloud AI service chats can go to (Settings › Engine). */
export interface CloudProvider {
  id: string;
  name: string;
  /** Where to create an API key. */
  keysUrl: string;
  /** Used when no model is chosen (Claude: claude-opus-5-5); null: pick one. */
  defaultModel: string | null;
  /** An API key is saved for it. */
  hasKey: boolean;
  /** Its address includes your account ID (Cloudflare): asked for next to the key. */
  needsAccount?: boolean;
  /** It can draw pictures. */
  draws?: boolean;
}

/** An image ready to send: base64 data (no data: prefix) plus its MIME type. */
export interface ImageInput {
  mime: string;
  data: string;
}

/** An image stored with a chat message. */
export interface ImageRef {
  file: string;
  mime: string;
}

/** A text file ready to send: its name and its text. */
export interface FileInput {
  name: string;
  text: string;
}

/** A text file (JSON, CSV, code, logs, …) stored with a chat message. */
export interface FileRef {
  /** Name inside the chat's attachments folder. */
  file: string;
  /** The name the user's file had. */
  name: string;
  /** Size of its text in bytes. */
  size: number;
}

export interface DownloadProgress {
  id: string;
  /** "import": a model being added from this computer (copied, shown like a download). */
  kind: "model" | "engine" | "node" | "images" | "import";
  label: string;
  received: number;
  total: number | null;
  /** Download speed over the last few seconds, in bytes per second; null until it's known. */
  bytesPerSec: number | null;
  status: "downloading" | "extracting" | "done" | "error" | "cancelled";
  error: string | null;
  /** Every file of the download matches the SHA-256 its publisher lists. */
  verified?: boolean;
}

/** What adding model files from this computer started, and why any of them couldn't be added. */
export interface ImportResult {
  /** Progress ids (kind "import"), one per model being added. */
  started: string[];
  /** A sentence for each picked file that wasn't added. */
  problems: string[];
}

export interface HfModel {
  id: string;
  downloads: number;
  likes: number;
  lastModified: string | null;
  pipelineTag: string | null;
  /** Architecture of its GGUF files, as Hugging Face reports it. */
  arch: string | null;
  /** Parameter count, as Hugging Face reports it. */
  params: number | null;
  /** `arch`, when the installed llama.cpp doesn't know it. */
  unsupported: string | null;
}

export interface HfVariant {
  name: string;
  quant: string | null;
  files: string[];
  /** Size of each file in `files`. */
  sizes: number[];
  size: number;
  isProjector: boolean;
  downloaded: boolean;
  /** Parts of this split model (1-based) the repo doesn't have, so it can't run. */
  missing: number[];
  /** This file is one part of a split model, not a model on its own. */
  part: SplitInfo | null;
  /** A speculative-decoding drafter: an add-on that speeds up the model it was made for. */
  drafter: boolean;
  /** Its architecture, when the installed llama.cpp doesn't know it. */
  unsupported: string | null;
  /** Mixture of experts, from the header of its first file. */
  moe: Moe | null;
}

/** How a mixture-of-experts model uses its experts (from its header). */
export interface Moe {
  /** Experts per layer. */
  experts: number;
  /** Experts each token uses (besides any shared expert). */
  used: number;
}

/** What a Hugging Face repo's model can do, read from the GGUF summary Hugging Face keeps. */
export interface RepoAbilities {
  /** Hugging Face read a GGUF header in this repo; without it nothing else is known. */
  known: boolean;
  architecture: string | null;
  /** The architecture, when the installed llama.cpp doesn't know it. */
  unsupported: string | null;
  /** The longest context the model was trained for, in tokens. */
  contextLength: number | null;
  /** Has a chat template: it can hold a conversation. */
  chat: boolean;
  /** Its chat template takes tools: agents can use it. */
  tools: boolean;
  /** Its chat template has a thinking part. */
  thinking: boolean;
  /** The repo has a vision file (mmproj): the model can read images. */
  vision: boolean;
  /** Languages its model card lists. */
  languages: string[];
}

/** The smallest build of a Hugging Face repo that runs on its own. */
export interface SmallestBuild {
  size: number;
  moe: Moe | null;
}

/** Where a GGUF file sits in a split model, from its header. */
export interface SplitInfo {
  /** 1-based. */
  part: number;
  count: number;
}

export interface LocalModel {
  id: string;
  name: string;
  repo: string | null;
  quant: string | null;
  size: number;
  /** Its vision projector is downloaded, so it can read images. */
  vision: boolean;
  path: string;
  /** Largest context that fits next to this model in GPU memory (Macs). */
  fitCtx: number | null;
  /** Parts of this split model (1-based) that aren't on disk, so it can't load. */
  missing: number[];
  /** One part of a split model; it loads with that model's first part, not on its own. */
  part: SplitInfo | null;
  /** A speculative-decoding drafter: an add-on for a bigger model, not a model on its own. */
  drafter: boolean;
  /** A vision encoder whose file name doesn't say so: an add-on, not a model on its own. */
  projector: boolean;
  /** Its architecture, when the installed llama.cpp doesn't know it. */
  unsupported: string | null;
  /** Mixture of experts: a model bigger than memory can still run from the SSD. */
  moe: Moe | null;
  /** A drafter from the same repo is downloaded, so this model loads with it and replies faster. */
  speculative: boolean;
  /** Every file matched the SHA-256 its publisher lists when it was downloaded. */
  verified?: boolean;
  /** Has built-in multi-token prediction layers (faster replies when Settings › Engine allows it). */
  mtp?: boolean;
  /** Sampling values its maker recommends, from the model file. */
  sampling?: RecommendedSampling | null;
}

/** An add-on, a lone part, or a file that is no model at all (a patch): not loaded on its own. */
export const isLocalAddon = (m: LocalModel) => !!m.part || m.drafter || m.projector || m.unsupported === NO_ARCH;

/** Models that can be loaded: not an add-on or a lone part, nothing missing, and an architecture
 *  the engine knows. */
export const loadable = (m: LocalModel) => !isLocalAddon(m) && m.missing.length === 0 && !m.unsupported;

/** An add-on in a Hugging Face repo that this engine can use: a vision projector or a drafter. */
export const isAddon = (v: HfVariant) => (v.isProjector || v.drafter) && !v.unsupported;

/** A build in a Hugging Face repo that runs on its own once downloaded. */
export const isRunnable = (v: HfVariant) =>
  !v.isProjector && !v.drafter && !v.part && v.missing.length === 0 && !v.unsupported;

/** `unsupported` for a GGUF file that names no architecture at all: a patch or data file. */
export const NO_ARCH = "(none)";

/** Short label for a file the installed engine can't run. */
export const unsupportedLabel = (arch: string) =>
  arch === NO_ARCH ? "Not a model · patch or data file" : `Not for this engine · ${arch}`;

/** Why a file can't run with the installed engine, for a tooltip. */
export const unsupportedText = (arch: string) =>
  arch === NO_ARCH
    ? "This GGUF file isn't a model llama.cpp can load: it names no architecture, or holds only a few of a " +
      "model's weights. Files like this are usually patches or data that another tool applies to a model; the " +
      "Hugging Face page says how they're used."
    : `Your llama.cpp engine doesn't know this file's architecture (${arch}). A newer engine may support it ` +
      `(Models page, Inference engine). Some GGUF files are made for other programs and never run in llama.cpp; ` +
      `the Hugging Face page says which.`;

export interface FitInfo {
  /** Memory the GPU may use for models, in bytes; known on Macs. Includes a raised limit. */
  gpuBudget: number | null;
  /** What macOS gives the GPU by default. */
  gpuDefault: number | null;
  /** The limit was raised (until the Mac restarts). */
  gpuRaised: boolean;
  /** What AlienLink offers to raise it to, in bytes; null when not possible or not useful. */
  gpuSuggested: number | null;
  ramTotal: number;
  /** GPU and system share memory (Apple silicon). */
  unified: boolean;
  /** Dedicated GPU memory in bytes (NVIDIA), when known. */
  vramTotal: number | null;
}

export interface ToolCall {
  id: string;
  name: string;
  arguments: string;
}

export interface Stats {
  model: string | null;
  promptTokens: number | null;
  completionTokens: number | null;
  tokensPerSecond: number | null;
  /** When this step started (ms since 1970); the message's createdAt is when it ended. */
  startedAt?: number | null;
  /** How long the engine read the prompt's new tokens (promptTokens), in ms. */
  promptMs?: number | null;
  /** How long it wrote the reply (thinking included), in ms. */
  genMs?: number | null;
}

export interface Message {
  role: "user" | "assistant" | "tool";
  content: string;
  reasoning?: string;
  toolCalls?: ToolCall[];
  toolCallId?: string;
  name?: string;
  toolStatus?: "ok" | "error" | "denied";
  stats?: Stats;
  images?: ImageRef[];
  files?: FileRef[];
  /** Shown with the message, never sent to a model: a service skipped or switched away from and
   *  why, or a picture drawn on this computer instead of the cloud. */
  warnings?: string[];
  createdAt: number;
}

export type ChatMode = "ask" | "acceptEdits" | "plan" | "auto";
export type Effort = "default" | "off" | "low" | "medium" | "high";

export interface FileChange {
  id: string;
  path: string;
  before: string | null;
  after: string;
  toolCallId: string;
  createdAt: number;
  reverted: boolean;
}

export interface Conversation {
  id: string;
  title: string;
  agentId: string;
  workspace: string | null;
  mode: ChatMode;
  effort: Effort;
  modelId: string | null;
  /** With cloud services on: the service this chat goes to first (ChatService id); null = the main one. */
  service?: string | null;
  createdAt: number;
  updatedAt: number;
  messages: Message[];
  changes: FileChange[];
  context: ContextStats | null;
  /** Standing instructions for this chat, added to the agent's own. */
  instructions: string;
  lastRun?: RunRecord | null;
  /** Set for a repeating task. */
  schedule?: Schedule | null;
  /** Each round's result of a repeating task, oldest first. */
  results?: RoundResult[];
  /** A repeating task's working memory (written by the agent, editable by the user). */
  notes?: string;
}

export interface Schedule {
  intervalSecs: number;
  active: boolean;
  rounds: number;
  ended: "stopped" | "done" | "failed" | null;
  resultsFile: string | null;
  /** When the task was started (0 if unknown). */
  startedAt?: number;
  /** Total time spent running rounds (ms). */
  busyMs?: number;
  /** Total time spent idle between rounds (ms). */
  idleMs?: number;
}

export interface RoundResult {
  round: number;
  at: number;
  text: string;
  failed: boolean;
}

/** How an agent run ended (kept on the conversation). */
export interface RunRecord {
  status: "done" | "stopped" | "failed";
  startedAt: number;
  endedAt: number;
  steps: number;
  toolCalls: number;
  filesChanged: number;
  summary: string | null;
  error: string | null;
}

export interface RunApproval {
  callId: string;
  name: string;
  arguments: string;
}

/** An agent run of this session, live (from the backend's run registry). */
export interface RunInfo {
  conversationId: string;
  agentId: string;
  agentName: string;
  title: string;
  workspace: string | null;
  /** "idle": a repeating task between rounds. */
  status: "running" | "waiting" | "idle" | "done" | "stopped" | "failed";
  /** What the agent is doing now, e.g. "Editing src/main.rs". */
  activity: string;
  /** Repeating tasks: seconds between rounds. */
  intervalSecs: number | null;
  rounds: number;
  /** When the next round starts (while idle), ms. */
  nextAt: number | null;
  /** The latest round's result, shortened. */
  lastResult: string | null;
  resultsFile: string | null;
  /** How long the last round took, ms. */
  roundMs: number | null;
  /** Rounds take the whole interval or longer, so they run back to back. */
  behind: boolean;
  /** Repeating tasks: when the task was started. */
  taskStartedAt: number | null;
  /** Repeating tasks: time spent running rounds, not counting the current one (ms). */
  busyMs: number;
  /** Repeating tasks: time spent idle between rounds, not counting the current wait (ms). */
  idleMs: number;
  /** Repeating tasks: when the current wait between rounds began. */
  idleSince: number | null;
  startedAt: number;
  endedAt: number | null;
  steps: number;
  toolCalls: number;
  filesChanged: number;
  approvals: RunApproval[];
  queued: number;
  summary: string | null;
  error: string | null;
}

/** Token use of a chat's latest request, split by part. */
export interface ContextStats {
  nCtx: number;
  systemPrompt: number;
  tools: number;
  mcpTools: number;
  messages: number;
  /** Prompt size came from llama-server (true) or an estimate (false). */
  exact: boolean;
  trimmed: boolean;
  updatedAt: number;
}

export interface TaskInfo {
  id: string;
  conversationId: string;
  command: string;
  startedAt: number;
  endedAt: number | null;
  status: "running" | "done" | "failed" | "stopped";
  exitCode: number | null;
  outputBytes: number;
}

export interface ConversationPatch {
  title?: string;
  agentId?: string;
  workspace?: string | null;
  mode?: ChatMode;
  effort?: Effort;
  modelId?: string | null;
  /** The service this chat goes to first; null = the main one. */
  service?: string | null;
  instructions?: string;
  notes?: string;
}

/** A service a chat can go to first, with cloud services on (the message box's service picker). */
export interface ChatService {
  /** What Conversation.service holds for it. */
  id: string;
  name: string;
  /** Its model; "" = picked when it's used. */
  model: string;
  kind: "main" | "cloud" | "program" | "this-computer";
  /** Chats on Automatic go here right now (a backup standing in while the main one is out of quota). */
  active: boolean;
  /** Left out for now (out of quota, limiting requests, or not running). */
  waiting: boolean;
  /** Why, in the service's own words, and when it's tried again ("… · back at 16:30"). */
  note?: string | null;
}

export interface Gpu {
  name: string;
  vramTotalMb: number | null;
  vramUsedMb: number | null;
  driver: string | null;
  utilization: number | null;
  temperature: number | null;
}

export interface Probe {
  id: string;
  name: string;
  found: boolean;
  version: string | null;
  path: string | null;
}

export interface StorageInfo {
  label: string;
  path: string;
  usedBytes: number;
  diskFree: number | null;
  diskTotal: number | null;
}

export interface EnvInfo {
  appVersion: string;
  os: string;
  arch: string;
  hostname: string;
  cpu: string;
  cores: number;
  threads: number;
  ramTotal: number;
  ramAvailable: number;
  gpus: Gpu[];
  cudaVersion: string | null;
  storage: StorageInfo[];
  runtimes: Probe[];
  apps: Probe[];
  devApps: DevApp[];
}

export interface ConversationSummary {
  id: string;
  title: string;
  agentId: string;
  updatedAt: number;
  workspace: string | null;
  lastRun: RunRecord | null;
  schedule: Schedule | null;
}

export type ToolGroup = "files" | "shell" | "web" | "mcp" | "apps" | "images";

// ---------- image generation ----------

export interface ImageEngineInfo {
  version: string;
  asset: string;
}

export interface ImageBundle {
  id: string;
  name: string;
  description: string;
  size: number;
  installed: boolean;
  /** Suits this computer's memory. */
  recommended: boolean;
  /** Uses guidance (cfg above 1), so "Leave out" (the negative prompt) has an effect. Fast
   *  distilled models (Turbo, Klein) don't. */
  guidance?: boolean;
  /** Writes short words inside the scene when they're quoted in the description (ERNIE, Qwen-Image,
   *  Z-Image); others (FLUX.2 Klein) garble them, so Exact text is the way there. */
  sceneText?: boolean;
}

export interface ImagesStatus {
  /** Why image generation can't run here, or null. */
  unsupported: string | null;
  engine: ImageEngineInfo | null;
  running: boolean;
  bundles: ImageBundle[];
  galleryDir: string;
}

export interface GenRequest {
  prompt: string;
  negativePrompt?: string;
  /** The size the model draws at (about one megapixel). */
  width?: number;
  height?: number;
  /** A bigger final size (2K, 4K): drawn at width×height, enlarged, then a detail pass at full size. */
  targetWidth?: number;
  targetHeight?: number;
  steps?: number;
  seed?: number;
  model?: string;
  /** Exact words written on the finished picture with a real font. */
  text?: TextOverlay;
  /** Change a gallery picture (its id) instead of starting from scratch… */
  fromImage?: string;
  /** …or a picture from the computer, as a data URL. */
  initImage?: string;
  /** How much to redraw, 0.05–1: low keeps the picture and adds detail, high redraws freely. */
  strength?: number;
  /** Only change where this PNG data URL is white (painted over the picture). */
  mask?: string;
  /** Make the picture being changed bigger: its new long side. Redrawn there, adding detail. */
  longSide?: number;
}

/** Exact text written on a picture after it's made (always spelled right, any language). */
export interface TextOverlay {
  text: string;
  /** "top" | "center" | "bottom" */
  position: string;
  /** "small" | "medium" | "large" | "huge" */
  size: string;
  /** "white" | "black" | "yellow" | … | "#rrggbb" */
  color: string;
  /** "outline" | "band" | "plain" */
  style: string;
}

export type GenEvent =
  | { type: "status"; message: string }
  | {
      type: "progress";
      /** "conditioning", "sampling", "vae_decode", "encoding"… */
      stage: string;
      completed: number | null;
      total: number | null;
      elapsedMs: number;
      /** Latest preview frame as a data URL. */
      preview: string | null;
    };

export interface GalleryImage {
  id: string;
  path: string;
  prompt: string;
  negativePrompt: string;
  width: number;
  height: number;
  seed: number;
  steps: number | null;
  model: string;
  createdAt: number;
  elapsedMs: number;
  /** The text written on it, if any. */
  text?: TextOverlay | null;
  /** A change of another picture: its gallery id, or "file" for one from the computer. */
  changedFrom?: string | null;
}

/** A developer app agents can open and build with (Visual Studio, VS Code, Unreal Engine). */
export interface DevApp {
  id: string;
  name: string;
  kind: "ide" | "editor" | "engine";
  version: string | null;
  path: string;
  exe: string | null;
  tools: Record<string, string>;
}

export interface Agent {
  id: string;
  name: string;
  description: string;
  systemPrompt: string;
  tools: ToolGroup[];
  temperature: number;
  autoApprove: boolean;
  modelId: string | null;
  /** Connectors (MCP server names) this agent uses with the "mcp" group; null = all of them. */
  mcpServers: string[] | null;
}

export interface McpTool {
  exposedName: string;
  name: string;
  description: string;
  /** JSON Schema of the tool's arguments. */
  inputSchema?: unknown;
}

export interface McpServerStatus {
  name: string;
  status: "connecting" | "connected" | "error" | "disabled";
  error: string | null;
  tools: McpTool[];
}

export type AgentEvent =
  | { type: "status"; message: string }
  | { type: "sync" }
  | { type: "textDelta"; text: string }
  | { type: "reasoningDelta"; text: string }
  | { type: "toolApproval"; callId: string; name: string; arguments: string }
  | { type: "injected"; count: number }
  | { type: "done" }
  | { type: "error"; message: string }
  /** The run is over and the chat is idle (always last). */
  | { type: "finished" };

// ---------- commands ----------

export const api = {
  getSettings: () => invoke<Settings>("get_settings"),
  saveSettings: (settings: Settings) => invoke<void>("save_settings", { settings }),
  /** Runs a test search with a provider setup that may not be saved yet; returns the results text. */
  testWebSearch: (provider: SearchProvider, apiKey: string | null, searxngUrl: string | null) =>
    invoke<string>("test_web_search", { provider, apiKey, searxngUrl }),
  /** Where this computer is, from its internet address: "City, Region, Country". */
  detectLocation: () => invoke<string>("detect_location"),
  /** Checks an external engine before it's saved; returns the models it serves. */
  /** Test connection: the models it offers, and one to fill in when none is chosen. */
  testExternalEngine: (url: string, apiKey: string | null, provider?: string) =>
    invoke<{ models: string[]; suggested: string | null }>("test_external_engine", { url, apiKey, provider: provider || null }),
  cloudProviders: () => invoke<CloudProvider[]>("cloud_providers"),
  /** Services chats can go to with cloud services on; empty when none is set up. */
  chatServices: () => invoke<ChatService[]>("chat_services"),
  /** Forgets every service's wait (out of quota, not running), so the next message tries them in order again. */
  retryServices: () => invoke<void>("retry_services"),
  /** Saves a cloud service's API key in the system's credential store; "" removes it. */
  cloudSetKey: (provider: string, key: string) => invoke<void>("cloud_set_key", { provider, key }),
  dataDir: () => invoke<string>("data_dir"),

  engineStatus: () => invoke<EngineStatus>("engine_status"),
  engineLogs: () => invoke<string[]>("engine_logs"),
  engineDetectBackend: () => invoke<string>("engine_detect_backend"),
  engineInstall: (backend: string) => invoke<InstallInfo>("engine_install", { backend }),
  engineLoad: (modelId: string) => invoke<void>("engine_load", { modelId }),
  /** Notes on extra llama-server arguments: options the installed engine doesn't know, ones that replace a setting. */
  checkEngineArgs: (args: string) => invoke<ArgNote[]>("check_engine_args", { args }),
  /** Measures the default model each way it can run on this computer and keeps the fastest. */
  tuneStart: () => invoke<void>("tune_start"),
  tuneStatus: () => invoke<TuneStatus>("tune_status"),
  tuneCancel: () => invoke<void>("tune_cancel"),
  engineStop: () => invoke<void>("engine_stop"),
  /** Downloads a model's vision projector (mmproj); the model reloads with it automatically. */
  downloadVision: (modelId: string) => invoke<string>("download_vision", { modelId }),
  readAttachment: (conversationId: string, file: string) => invoke<string>("read_attachment", { conversationId, file }),
  readImageFile: (path: string) => invoke<ImageInput>("read_image_file", { path }),
  /** A stored text file attachment's text. */
  readFileAttachment: (conversationId: string, file: string) =>
    invoke<string>("read_file_attachment", { conversationId, file }),
  /** A picked or dropped file read as text; fails for binary files. */
  readTextFile: (path: string) => invoke<FileInput>("read_text_file", { path }),

  imagesStatus: () => invoke<ImagesStatus>("images_status"),
  imagesInstall: () => invoke<ImageEngineInfo>("images_install"),
  imagesDownloadModel: (id: string) => invoke<void>("images_download_model", { id }),
  /** Deletes an image model's files for good (not to the Recycle Bin); returns the bytes freed. */
  imagesDeleteModel: (id: string) => invoke<number>("images_delete_model", { id }),
  imagesGenerate: (request: GenRequest, onEvent: (e: GenEvent) => void) => {
    const channel = new Channel<GenEvent>();
    channel.onmessage = onEvent;
    return invoke<GalleryImage>("images_generate", { request, onEvent: channel });
  },
  imagesCancel: () => invoke<void>("images_cancel"),
  imagesGallery: () => invoke<GalleryImage[]>("images_gallery"),
  /** A gallery picture as a data URL. */
  imagesRead: (id: string) => invoke<string>("images_read", { id }),
  imagesDelete: (id: string) => invoke<void>("images_delete", { id }),
  imagesLogs: () => invoke<string[]>("images_logs"),

  /** `task`: a Hugging Face pipeline tag (e.g. "text-generation"), or null for all tasks. */
  hfSearch: (query: string, task: string | null = null) => invoke<HfModel[]>("hf_search", { query, task }),
  /** `light`: from the file list only, without reading each build's header (much faster). */
  hfFiles: (repo: string, light = false) => invoke<HfVariant[]>("hf_files", { repo, light }),
  /** Bytes of the repo's smallest build that runs on its own; null when it has none. */
  hfRepoAbilities: (repo: string) => invoke<RepoAbilities>("hf_repo_abilities", { repo }),
  hfSmallestBuild: (repo: string, params: number | null) =>
    invoke<SmallestBuild | null>("hf_smallest_build", { repo, params }),
  downloadModel: (repo: string, variant: HfVariant) =>
    invoke<string>("download_model", {
      repo,
      files: variant.files,
      sizes: variant.sizes,
    }),
  listDownloads: () => invoke<DownloadProgress[]>("list_downloads"),
  cancelDownload: (id: string) => invoke<void>("cancel_download", { id }),
  clearDownloads: () => invoke<void>("clear_downloads"),
  retryDownload: (id: string) => invoke<void>("retry_download", { id }),
  /** Adds GGUF files from this computer to the library: linked on the same drive, copied otherwise. */
  importModels: (paths: string[]) => invoke<ImportResult>("import_models", { paths }),
  listLocalModels: () => invoke<LocalModel[]>("list_local_models"),
  deleteLocalModel: (id: string) => invoke<void>("delete_local_model", { id }),
  setDefaultModel: (id: string | null) => invoke<void>("set_default_model", { id }),

  listConversations: () => invoke<ConversationSummary[]>("list_conversations"),
  getConversation: (id: string) => invoke<Conversation>("get_conversation", { id }),
  createConversation: (opts: {
    agentId: string;
    workspace: string | null;
    mode: ChatMode;
    effort: Effort;
    modelId: string | null;
  }) => invoke<Conversation>("create_conversation", opts),
  updateConversation: (id: string, patch: ConversationPatch) =>
    invoke<Conversation>("update_conversation", { id, patch }),
  revertChange: (conversationId: string, changeId: string) =>
    invoke<Conversation>("revert_change", { conversationId, changeId }),

  listTasks: (conversationId: string | null) => invoke<TaskInfo[]>("list_tasks", { conversationId }),
  taskOutput: (id: string) => invoke<string>("task_output", { id }),
  stopTask: (id: string) => invoke<void>("stop_task", { id }),

  environmentInfo: () => invoke<EnvInfo>("environment_info"),
  connectorSetup: (task: "install-uv" | "repair-python" | "blender-addon" | "gimp-plugin") =>
    invoke<string>("connector_setup", { task }),
  nodeInstall: () => invoke<string>("node_install"),
  fitInfo: () => invoke<FitInfo>("fit_info"),
  /** Raises the Mac's GPU memory limit to `mb` megabytes, or resets it with 0. Asks for the password. */
  gpuLimitSet: (mb: number) => invoke<FitInfo>("gpu_limit_set", { mb }),
  isGitRepo: (path: string) => invoke<boolean>("is_git_repo", { path }),
  deleteConversation: (id: string) => invoke<void>("delete_conversation", { id }),
  /** Starts the agent in the background; progress arrives as app-wide `agent-event` events. */
  sendMessage: (conversationId: string, text: string, images: ImageInput[], files: FileInput[] = []) =>
    invoke<void>("send_message", { conversationId, text, images, files }),
  /** Runs the agent again from user message `index`, after editing it when `text` is given. */
  rerunFrom: (conversationId: string, index: number, text?: string) =>
    invoke<void>("rerun_from", { conversationId, index, text: text ?? null }),
  listRuns: () => invoke<RunInfo[]>("list_runs"),
  /** Removes finished runs from the Recent list (the chats stay). Returns the ones removed. */
  dismissRuns: (conversationIds: string[]) => invoke<string[]>("dismiss_runs", { conversationIds }),
  /** Starts an agent on a task: once (no interval), or every `intervalSecs` until stopped. */
  startTask: (conversationId: string, text: string, intervalSecs: number | null) =>
    invoke<void>("start_task", { conversationId, text, intervalSecs }),
  /** A repeating task: start the next round now. */
  runNow: (conversationId: string) => invoke<void>("run_now", { conversationId }),
  taskResults: (conversationId: string) => invoke<RoundResult[]>("task_results", { conversationId }),
  projectInstructionFiles: (workspace: string) => invoke<string[]>("project_instruction_files", { workspace }),
  /** Adds a message to a running turn. Resolves false if no turn is running. */
  queueMessage: (conversationId: string, text: string, images: ImageInput[], files: FileInput[] = []) =>
    invoke<boolean>("queue_message", { conversationId, text, images, files }),
  cancelTurn: (conversationId: string) => invoke<void>("cancel_turn", { conversationId }),
  runningTurns: () => invoke<string[]>("running_turns"),
  resolveApproval: (callId: string, approved: boolean, reason?: string) =>
    invoke<void>("resolve_approval", { callId, approved, reason: reason ?? null }),

  listAgents: () => invoke<Agent[]>("list_agents"),
  saveAgent: (agent: Agent) => invoke<Agent>("save_agent", { agent }),
  deleteAgent: (id: string) => invoke<void>("delete_agent", { id }),

  mcpStatus: () => invoke<McpServerStatus[]>("mcp_status"),
  mcpReload: () => invoke<McpServerStatus[]>("mcp_reload"),
};

export function errorText(e: unknown): string {
  return typeof e === "string" ? e : e instanceof Error ? e.message : JSON.stringify(e);
}
