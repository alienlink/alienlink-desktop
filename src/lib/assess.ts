// Checks a model file before it's downloaded: will it fit this computer, how fast and how good
// will it be, and is there room on disk. Each point says briefly why, so nobody downloads 20 GB
// to find out it doesn't load.

import { fitOf } from "../components/FitBadge";
import type { EnvInfo, FitInfo, LocalModel, RepoAbilities } from "./api";
import { formatBytes } from "./format";
import { isBaseModel, modelStyle } from "./modelStyle";

export type Level = "ok" | "info" | "caution" | "warn" | "block";

export interface Point {
  level: Level;
  /** Short heading, e.g. "Memory". */
  topic: string;
  /** One-line finding, e.g. "Fits in the GPU's 24 GB". */
  text: string;
  /** Why it matters, in a sentence. */
  why?: string;
}

export interface Assessment {
  level: Level;
  verdict: string;
  points: Point[];
}

/** What the computer has, gathered once per page. Any part may be unknown. */
export interface Hardware {
  fit: FitInfo | null;
  /** Largest dedicated GPU memory (NVIDIA etc.), bytes. Not set on Macs: they share RAM. */
  vram: number | null;
  gpuName: string | null;
  ramTotal: number | null;
  /** Free space on the disk that holds the models folder, bytes. */
  diskFree: number | null;
}

export interface FileToCheck {
  repo: string;
  name: string;
  quant: string | null;
  size: number;
  isProjector: boolean;
  /** Repo paths; several for a split model. */
  files?: string[];
}

const GB = 1024 ** 3;
const RANK: Record<Level, number> = { ok: 0, info: 0, caution: 1, warn: 2, block: 3 };

export const VERDICT: Record<Exclude<Level, "info">, string> = {
  ok: "Good pick",
  caution: "Works, with trade-offs",
  warn: "Not recommended here",
  block: "Won't work here",
};

export function hardwareFrom(fit: FitInfo | null, env: EnvInfo | null): Hardware {
  const vramMb = Math.max(0, ...(env?.gpus ?? []).map((g) => g.vramTotalMb ?? 0));
  const gpu = (env?.gpus ?? []).find((g) => (g.vramTotalMb ?? 0) === vramMb) ?? env?.gpus?.[0];
  const models = env?.storage.find((s) => s.label === "Models");
  return {
    fit,
    vram: fit?.unified || !vramMb ? null : vramMb * 1024 * 1024,
    gpuName: gpu?.name ?? null,
    ramTotal: fit?.ramTotal || env?.ramTotal || null,
    diskFree: models?.diskFree ?? null,
  };
}

/** Billions of parameters from a name like "Qwen3-30B-A3B" → {total: 30, active: 3}. */
export function paramsOf(text: string): { total: number | null; active: number | null } {
  const active = text.match(/(?:^|[-_ .])A(\d+(?:\.\d+)?)B(?![a-z])/i);
  const all = [...text.matchAll(/(?:^|[-_ .x])(\d+(?:\.\d+)?)B(?![a-z])/gi)].map((m) => parseFloat(m[1]));
  const experts = text.match(/(\d+)x(\d+(?:\.\d+)?)B/i);
  const total = experts ? parseInt(experts[1]) * parseFloat(experts[2]) : all.length ? Math.max(...all) : null;
  return { total, active: active ? parseFloat(active[1]) : null };
}

function quantPoint(quant: string | null): Point | null {
  if (!quant) return null;
  const q = quant.toUpperCase();
  const quality = "Quality";
  if (/^(I?Q1|IQ2|Q2)/.test(q))
    return { level: "warn", topic: quality, text: `${quant}: very low precision`, why: "Squeezed hard to save space: noticeably worse answers and more broken tool calls. Pick Q4 or higher if it fits." };
  if (/^I?Q3/.test(q))
    return { level: "caution", topic: quality, text: `${quant}: low precision`, why: "Some loss in answer quality. Q4_K_M is usually the best balance." };
  if (/^I?Q4|^MXFP4/.test(q)) return { level: "ok", topic: quality, text: `${quant}: good balance of size and quality` };
  if (/^Q[56]/.test(q)) return { level: "ok", topic: quality, text: `${quant}: close to full quality`, why: "A little larger and slower than Q4." };
  if (/^Q8/.test(q)) return { level: "info", topic: quality, text: `${quant}: nearly lossless`, why: "About twice the size of Q4 for a small gain: slower replies." };
  if (/^(F16|BF16|F32)/.test(q))
    return { level: "caution", topic: quality, text: `${quant}: not compressed`, why: "Very large and slow for almost no gain over Q8. Meant for converting, not for running." };
  return null;
}

function kindPoint(f: FileToCheck): Point | null {
  const text = `${f.repo} ${f.name}`;
  if (f.isProjector)
    return { level: "info", topic: "Type", text: "Vision add-on (mmproj)", why: "Lets its main model read images. It does nothing on its own: download the model too." };
  if (/embed|rerank/i.test(text))
    return { level: "warn", topic: "Type", text: "Embedding or reranking model", why: "Turns text into numbers for search. It can't chat or run tasks." };
  if (isBaseModel(text))
    return { level: "warn", topic: "Type", text: "Base model, not tuned for chat", why: "It continues text instead of following instructions, and can't call tools." };
  // Only names that always mean a drafter. "MTP" or "Eagle" also appear in full chat models'
  // names; the header check catches real drafters whatever they're called.
  if (/(^|[-_ /])(draft|dflash|dspark)([-_ .]|$)/i.test(text))
    return { level: "block", topic: "Type", text: "Draft model (speculative decoding helper)", why: "A small add-on that makes its main model answer faster. It can't run on its own: download the main model instead." };
  return null;
}

/** How it answers, when that differs from an ordinary chat model: uncensored or fewer refusals
 *  (a base model is already a Type point). Information, not a problem with this computer. */
function stylePoint(f: FileToCheck): Point | null {
  if (f.isProjector) return null;
  const style = modelStyle(`${f.repo} ${f.name}`);
  if (!style || style.kind === "base") return null;
  return { level: "info", topic: "Answers", text: style.label, why: style.title };
}

function sizePoint(f: FileToCheck): Point | null {
  if (f.isProjector) return null;
  const { total, active } = paramsOf(`${f.repo} ${f.name}`);
  if (active && total && active < total)
    return { level: "info", topic: "Speed", text: `Mixture of experts: ${active}B of ${total}B active`, why: "Only part of the model runs for each word, so it answers faster than its size suggests." };
  if (total == null) return null;
  if (total <= 2)
    return { level: "caution", topic: "Smarts", text: `Tiny model (${total}B)`, why: "Very fast, but weak at reasoning, tool use and long tasks. Fine for quick chat." };
  if (total <= 5)
    return { level: "caution", topic: "Smarts", text: `Small model (${total}B)`, why: "Quick, but tends to drift or repeat itself on long, multi-step agent tasks." };
  if (total >= 14) return { level: "ok", topic: "Smarts", text: `Large model (${total}B)`, why: "Better at reasoning and tools, slower than small ones." };
  return null;
}

function memoryPoint(f: FileToCheck, hw: Hardware): Point | null {
  if (f.isProjector || f.size <= 0) return null;
  const size = f.size;
  const topic = "Memory";
  // Macs: the GPU shares RAM, and macOS lets it use only part of it.
  const budget = hw.fit?.gpuBudget;
  if (budget) {
    const fit = fitOf(size, budget);
    const of = `${formatBytes(size)} of the ${formatBytes(budget)} the GPU may use`;
    if (fit === "good") return { level: "ok", topic, text: `Fits well: ${of}`, why: "Leaves room for long context and fast replies." };
    if (fit === "tight")
      return { level: "caution", topic, text: `Tight: ${of}`, why: "Little room left for context: shorter conversations, slower replies, other apps may slow down." };
    if (size <= budget)
      return { level: "warn", topic, text: `Barely fits: ${of}`, why: "It may load, but with a tiny context and heavy swapping. Pick a smaller quant or model." };
    return { level: "block", topic, text: `Too big: needs ${formatBytes(size)}, the GPU may use ${formatBytes(budget)}`, why: "It won't load, or macOS will swap until everything freezes." };
  }
  // PCs with a graphics card: what doesn't fit in its memory runs on the CPU, much slower.
  if (hw.vram) {
    const gpu = hw.gpuName ? `the ${hw.gpuName}'s ${formatBytes(hw.vram)}` : `the GPU's ${formatBytes(hw.vram)}`;
    if (size <= hw.vram * 0.55) return { level: "ok", topic, text: `Fits in ${gpu}`, why: "Runs fully on the GPU with room for long context." };
    if (size <= hw.vram * 0.85)
      return { level: "caution", topic, text: `Fits in ${gpu}, little room to spare`, why: "Runs on the GPU, but with a shorter context." };
    const ram = hw.ramTotal ?? 0;
    if (size <= hw.vram + ram * 0.6)
      return {
        level: "warn",
        topic,
        text: `Bigger than ${gpu}`,
        why: `About ${Math.round(((size - hw.vram * 0.85) / size) * 100)}% of it would run on the CPU from system RAM, typically 3-10x slower.`,
      };
    // llama.cpp memory-maps the file and reads what doesn't fit from the SSD as it goes.
    return {
      level: "warn",
      topic,
      text: `${formatBytes(size)}: more than GPU and RAM together, runs from the SSD`,
      why: "Usable only for mixture-of-experts models (like DeepSeek V4), and slow: expect a few words per second at best. Keep the models folder on a fast SSD.",
    };
  }
  // No GPU we know of: everything runs from RAM on the CPU.
  if (hw.ramTotal) {
    if (size <= hw.ramTotal * 0.35)
      return { level: "caution", topic, text: `Runs on the CPU (${formatBytes(size)} of ${formatBytes(hw.ramTotal)} RAM)`, why: "No GPU found: it works, but replies are slow." };
    if (size <= hw.ramTotal * 0.7)
      return { level: "warn", topic, text: `Large for CPU: ${formatBytes(size)} of ${formatBytes(hw.ramTotal)} RAM`, why: "Slow replies, and other apps get little memory." };
    return { level: "block", topic, text: `Too big for ${formatBytes(hw.ramTotal)} of RAM`, why: "It won't load on this computer." };
  }
  return null;
}

function diskPoint(f: FileToCheck, hw: Hardware, pending: number): Point | null {
  if (hw.diskFree == null) return null;
  const free = hw.diskFree - pending;
  const after = free - f.size;
  const queued = pending > 0 ? ` (after ${formatBytes(pending)} already downloading)` : "";
  if (after < 0)
    return { level: "block", topic: "Disk", text: `Not enough space: needs ${formatBytes(f.size)}, ${formatBytes(Math.max(0, free))} free${queued}`, why: "The download would fail part-way. Delete a model or free up space first." };
  if (after < 10 * GB)
    return { level: "caution", topic: "Disk", text: `Leaves only ${formatBytes(after)} free${queued}`, why: "A nearly full disk slows the computer and can make other apps fail." };
  return { level: "ok", topic: "Disk", text: `${formatBytes(after)} free after download` };
}

/** A split model whose download lacks some parts: the repo keeps them as a shared file. */
function partsPoint(f: FileToCheck): Point | null {
  const files = f.files ?? [];
  const m = files[0]?.match(/-\d{5}-of-(\d{5})\.gguf$/i);
  const total = m ? parseInt(m[1]) : 0;
  if (!total || files.length >= total) return null;
  const have = new Set(files.map((p) => parseInt(p.match(/-(\d{5})-of-/)?.[1] ?? "0")));
  const missing = Array.from({ length: total }, (_, i) => i + 1).filter((i) => !have.has(i));
  return {
    level: "caution",
    topic: "Parts",
    text: `${files.length} of ${total} parts: part ${missing.join(", ")} is a separate shared file`,
    why: "Some repos store a part shared by every build once, under its own name. Download that file from this repo too; AlienLink joins it to this build when loading.",
  };
}

function alreadyPoint(f: FileToCheck, local: LocalModel[]): Point | null {
  if (f.isProjector) return null;
  const same = local.filter((m) => m.repo === f.repo);
  if (!same.length) return null;
  const which = same.map((m) => m.quant ?? m.name).join(", ");
  return { level: "info", topic: "Have", text: `You already have ${which} of this model`, why: "Another quant of the same model: only worth it for a size or quality change." };
}

/** Everything worth knowing before downloading `f`, worst first. `pending`: bytes still
 *  downloading. `header`: why the file can't run on its own, read from its GGUF header online.
 *  `abilities`: what the repo's model can do, from Hugging Face. */
export function assess(
  f: FileToCheck,
  hw: Hardware,
  local: LocalModel[] = [],
  pending = 0,
  header?: string | null,
  abilities?: RepoAbilities | null,
): Assessment {
  // The file's own header beats guessing from its name.
  const kind: Point | null = header
    ? { level: "block", topic: "Type", text: "Can't run on its own", why: header }
    : abilities?.known && !abilities.chat
      ? {
          level: "warn",
          topic: "Type",
          text: "Not a chat model (no chat template)",
          why: "A base, embedding or other model made for something else: it won't hold a conversation in chat.",
        }
      : kindPoint(f);
  const points = [memoryPoint(f, hw), diskPoint(f, hw, pending), kind, stylePoint(f), partsPoint(f), sizePoint(f), quantPoint(f.quant), alreadyPoint(f, local)].filter(
    (p): p is Point => !!p,
  );
  points.sort((a, b) => RANK[b.level] - RANK[a.level]);
  const worst = points.reduce<Exclude<Level, "info">>((w, p) => (RANK[p.level] > RANK[w] ? (p.level as Exclude<Level, "info">) : w), "ok");
  return { level: worst, verdict: VERDICT[worst], points };
}

/** One line of "What it can do": yes (true), no (false), or just a fact (null). */
export interface Ability {
  label: string;
  has: boolean | null;
  text: string;
}

/** What a model can do in AlienLink, for the list shown before downloading. */
export function abilityList(a: RepoAbilities): Ability[] {
  if (!a.known) {
    return [{ label: "Unknown", has: null, text: "Hugging Face hasn't read this repo's GGUF files, so its abilities aren't known." }];
  }
  const list: Ability[] = [
    a.unsupported
      ? { label: "Engine", has: false, text: `Your llama.cpp doesn't know its type (${a.unsupported})` }
      : { label: "Engine", has: true, text: `Runs in llama.cpp${a.architecture ? ` (${a.architecture})` : ""}` },
    a.chat
      ? { label: "Chat", has: true, text: "Holds a conversation" }
      : { label: "Chat", has: false, text: "No chat template: not made for chatting" },
    a.tools
      ? { label: "Tools", has: true, text: "Calls tools: agents (Coder, Researcher) can work with it" }
      : { label: "Tools", has: false, text: "No tool calling: chat only, agents can't use their tools" },
    a.thinking
      ? { label: "Thinking", has: true, text: "Can think before answering" }
      : { label: "Thinking", has: false, text: "Answers directly, no thinking step" },
    a.vision
      ? { label: "Images", has: true, text: "Reads images (with the vision file from this repo)" }
      : { label: "Images", has: false, text: "Text only" },
  ];
  if (a.contextLength) {
    const k = a.contextLength >= 1024 ? `${Math.round(a.contextLength / 1024)}K` : String(a.contextLength);
    list.push({ label: "Context", has: null, text: `Up to ${k} tokens (AlienLink uses what fits in memory)` });
  }
  if (a.languages.length) {
    const shown = a.languages.slice(0, 8).join(", ");
    list.push({ label: "Languages", has: null, text: a.languages.length > 8 ? `${shown} and ${a.languages.length - 8} more` : shown });
  }
  return list;
}
