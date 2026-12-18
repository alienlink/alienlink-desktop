import clsx from "clsx";
import { useEffect, useState } from "react";
import { api, type FitInfo, type Moe } from "../lib/api";
import { formatBytes } from "../lib/format";

let cached: Promise<FitInfo> | null = null;
const listeners = new Set<(info: FitInfo) => void>();

/** How much memory the GPU may use on this computer (known on Macs). Fetched once, shared. */
export function useFitInfo(): FitInfo | null {
  const [info, setInfo] = useState<FitInfo | null>(null);
  useEffect(() => {
    cached ??= api.fitInfo();
    cached.then(setInfo).catch(() => {});
    listeners.add(setInfo);
    return () => {
      listeners.delete(setInfo);
    };
  }, []);
  return info;
}

/** Shares new info (after the GPU limit changed) with every label on screen. */
export function setFitInfo(info: FitInfo) {
  cached = Promise.resolve(info);
  listeners.forEach((l) => l(info));
}

/** "stream": bigger than memory, but a mixture of experts that reads little per token, so it runs
 *  from the SSD (slowly). */
type Fit = "good" | "tight" | "stream" | "big";

/** Fits well when the model leaves at least ~45% of the GPU's share for context and working
 *  buffers. Above ~80% it barely runs: short context, slow replies, and macOS starts swapping. */
export function fitOf(size: number, budget: number): Fit {
  if (size <= budget * 0.55) return "good";
  if (size <= budget * 0.8) return "tight";
  return "big";
}

const LABEL: Record<Fit, string> = {
  good: "Fits well",
  tight: "Tight · slower",
  stream: "Streams from SSD · slow",
  big: "Too big for this Mac",
};

interface Verdict {
  fit: Fit;
  label: string;
  title: string;
}

/** Roughly how much of a mixture of experts each token reads: the experts it uses, plus one for the
 *  shared expert and the layers every token goes through. An upper bound for most models. */
const activeBytes = (size: number, moe: Moe) => (size / moe.experts) * Math.min(moe.used + 1, moe.experts);

/** A model bigger than memory that can still run from the SSD: a mixture of experts whose tokens
 *  each read at most ~15% of the RAM (DeepSeek V4.1 at IQ1_M: about 4 GB of 215 GB). */
function streamVerdict(size: number, info: FitInfo, moe: Moe | null | undefined): Verdict | null {
  if (!moe || !info.ramTotal || activeBytes(size, moe) > info.ramTotal * 0.15) return null;
  return {
    fit: "stream",
    label: LABEL.stream,
    title:
      `This model (${formatBytes(size)}) is bigger than this computer's memory, but it's a mixture of experts: ` +
      `each token uses ${moe.used} of its ${moe.experts} experts, about ${formatBytes(activeBytes(size, moe))}. ` +
      `It runs from the SSD, keeping the experts it uses most in RAM. Expect a few tokens per second at best, a wait ` +
      `before replies to long prompts, and most of the RAM in use while it runs.`,
  };
}

/** How a model of `size` bytes fits this computer's memory. Null when there's nothing useful to say.
 *  `moe` (from the model's header) lets a mixture of experts bigger than memory run from the SSD. */
export function memoryFit(size: number, info: FitInfo, moe?: Moe | null): Verdict | null {
  if (size <= 0) return null;
  const model = formatBytes(size);
  const ram = formatBytes(info.ramTotal);
  if (info.gpuBudget) {
    const fit = fitOf(size, info.gpuBudget);
    if (fit === "big") {
      const stream = streamVerdict(size, info, moe);
      if (stream) return stream;
    }
    return {
      fit,
      label: LABEL[fit],
      title:
        `This Mac lets the GPU use about ${formatBytes(info.gpuBudget)} of its ${ram} memory. ` +
        `This model takes ${model} of that. Models that use most of it run slowly, leave little room for ` +
        `context, and make macOS swap.`,
    };
  }
  // Windows and Linux leave some RAM to the system and other apps.
  const ramForModels = info.ramTotal * 0.7;
  if (info.vramTotal) {
    const vram = formatBytes(info.vramTotal);
    // llama.cpp puts as many layers as fit on the GPU (keeping some spare for context) and runs
    // the rest from RAM.
    const gpu = info.vramTotal * 0.85;
    if (size <= gpu) {
      return { fit: "good", label: "Fits the GPU", title: `This model (${model}) fits in the GPU's ${vram} with room for context.` };
    }
    if (size <= gpu + ramForModels) {
      return {
        fit: "tight",
        label: "Partly in RAM · slower",
        title:
          `This model (${model}) doesn't fit in the GPU's ${vram}. The layers that don't fit run from RAM ` +
          `(${ram}), which makes replies several times slower.`,
      };
    }
    return (
      streamVerdict(size, info, moe) ?? {
        fit: "big",
        label: "Bigger than memory",
        title:
          `This model (${model}) is bigger than the GPU (${vram}) and RAM (${ram}) together. It would be read ` +
          `from disk while it runs: very slow, often under a token per second.`,
      }
    );
  }
  if (info.ramTotal && size > ramForModels) {
    return (
      streamVerdict(size, info, moe) ?? {
        fit: "big",
        label: "Bigger than RAM",
        title: `This model (${model}) is bigger than what this computer's ${ram} of RAM leaves for models. It may not load, or run very slowly.`,
      }
    );
  }
  return null;
}

/** Asks before loading a model that doesn't fit in memory or runs from the SSD. True to go ahead. */
export async function confirmLoad(name: string, size: number, moe?: Moe | null): Promise<boolean> {
  cached ??= api.fitInfo();
  const info = await cached.catch(() => null);
  const v = info && memoryFit(size, info, moe);
  if (v?.fit === "stream") return confirm(`${name}: ${v.title}\n\nLoad it?`);
  if (v?.fit !== "big") return true;
  return confirm(`${name}: ${v.title}\n\nLoad it anyway?`);
}

/** Memory fit label ("Fits the GPU", "Partly in RAM · slower", "Fits well", …), with the context
 *  that fits when known. */
export function FitBadge({ size, fitCtx, moe }: { size: number; fitCtx?: number | null; moe?: Moe | null }) {
  const info = useFitInfo();
  const verdict = info && memoryFit(size, info, moe);
  if (!verdict) return null;
  const { fit, title } = verdict;
  return (
    <span
      title={title}
      className={clsx(
        "shrink-0 rounded px-1.5 py-0.5 text-[11px]",
        fit === "good" && "bg-accent/10 text-accent",
        (fit === "tight" || fit === "stream") && "bg-warn/10 text-warn",
        fit === "big" && "bg-danger/10 text-danger",
      )}
    >
      {verdict.label}
      {fitCtx && fit !== "big" && fit !== "stream" ? ` · ${Math.round(fitCtx / 1024)}k context` : ""}
    </span>
  );
}
