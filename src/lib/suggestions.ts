// Models Discover suggests for agentic coding, from a review of open models in December 2026. No
// open model fully matches Claude for agentic coding yet; these come closest, each for a different
// reason. Each points at a GGUF build from a trusted publisher (see publishers.ts). Parameter counts
// and licenses are as Hugging Face lists them. Whether a model fits this computer isn't stored here:
// Discover works it out from the repo's smallest complete build, like for any search result.
//
// Left out: Kimi K3.1 Pro and DeepSeek V4 Pro, which had no GGUF build from a trusted publisher.
// Review this list when new models come out.

export interface Suggestion {
  /** The Hugging Face repo with its GGUF builds. */
  repo: string;
  name: string;
  /** What it's best at, in one line. */
  why: string;
  /** Total parameters. */
  params: number;
  /** For a mixture of experts: the parameters used for each token, e.g. "3B". */
  active?: string;
  license: string;
}

export const SUGGESTIONS_REVIEWED = "December 2026";

/** Small, official models to try the app with in minutes, biggest first: Start here offers the
 *  first one that fits. Fine for chat, too small for serious coding. */
export const STARTER_SUGGESTIONS: Suggestion[] = [
  {
    repo: "Qwen/Qwen3-8B-GGUF",
    name: "Qwen3 8B",
    why: "A small general model to try AlienLink with: a short download, quick replies, fine for chat. Too small for serious coding.",
    params: 8.2e9,
    license: "Apache 2.0",
  },
  {
    repo: "Qwen/Qwen3-4B-GGUF",
    name: "Qwen3 4B",
    why: "A very small general model for computers with little memory: a short download and quick replies.",
    params: 4.0e9,
    license: "Apache 2.0",
  },
];

/** Quantizations to recommend, best balance first. Q4_K_M is the usual choice: about a quarter of
 *  the full size with little quality lost. Bigger ones only when no Q4 build exists; 3-bit ones when
 *  nothing bigger fits. 1- and 2-bit builds and full-size ones aren't recommended. */
const QUANT_ORDER = [
  "Q4_K_M", "Q4_K_XL", "Q4_K_S", "IQ4_XS", "IQ4_NL", "Q4_0",
  "Q5_K_M", "Q5_K_XL", "Q5_K_S", "Q6_K", "Q6_K_XL", "Q8_0", "Q8_K_XL",
  "Q3_K_XL", "Q3_K_M", "IQ3_M", "IQ3_XXS", "Q3_K_S",
];

/** How well a recommended quantization balances size and quality (lower is better), or null for
 *  one that shouldn't be recommended. "UD-Q4_K_XL" counts as "Q4_K_XL". */
export function quantRank(quant: string | null): number | null {
  const q = (quant ?? "").toUpperCase().replace(/^UD-/, "");
  const i = QUANT_ORDER.indexOf(q);
  return i < 0 ? null : i;
}

/** The build to recommend among `builds` (each runs on its own): one that fits this computer, with
 *  the best-balanced quantization. `fit` says how a build fits ("good", "tight") or that it doesn't
 *  ("big", "stream"); undefined means nothing stands against it. Builds that fit well beat tight ones. */
export function chooseBuild<T extends { quant: string | null; size: number }>(
  builds: T[],
  fit: (b: T) => string | undefined,
): T | null {
  const ok = builds.filter((b) => quantRank(b.quant) !== null && (fit(b) === undefined || fit(b) === "good" || fit(b) === "tight"));
  const tightness = (b: T) => (fit(b) === "tight" ? 1 : 0);
  ok.sort((a, b) => tightness(a) - tightness(b) || quantRank(a.quant)! - quantRank(b.quant)! || a.size - b.size);
  return ok[0] ?? null;
}

/** Ones that can run on a well-equipped PC first, then the ones that need a server. */
export const CODING_SUGGESTIONS: Suggestion[] = [
  {
    // unsloth's builds rather than Qwen's own: Qwen's start at Q4_K_M (45 GB), which doesn't fit a
    // 64 GB PC; unsloth's include 4-bit builds around 36-42 GB.
    repo: "unsloth/Qwen3-Coder-Next-GGUF",
    name: "Qwen3-Coder-Next",
    why: "Best for running on your own machine: a coding agent model that uses only about 3B of its 80B parameters per token, so it stays quick without a big GPU.",
    params: 79.7e9,
    active: "3B",
    license: "Apache 2.0",
  },
  {
    repo: "unsloth/Qwen3.8-27B-GGUF",
    name: "Qwen3.8-27B",
    why: "A smaller dense model that's strong at coding for its size, for machines that can't hold Qwen3-Coder-Next.",
    params: 27.3e9,
    license: "Apache 2.0",
  },
  {
    repo: "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
    name: "DeepSeek V4.1 Flash",
    why: "Best value among the large open coding models, under the MIT license. Needs a server-class machine.",
    params: 748.5e9,
    license: "MIT",
  },
  {
    repo: "unsloth/GLM-5.3-GGUF",
    name: "GLM-5.3",
    why: "Dependable for long agentic coding sessions, and works well inside coding tools such as Claude Code. Needs a server-class machine.",
    params: 753.9e9,
    license: "Z.ai's own license",
  },
  {
    repo: "unsloth/Kimi-K3-GGUF",
    name: "Kimi K3",
    why: "Closest open model to Claude for agentic coding in late-2026 rankings. At 2.8T parameters it needs a server.",
    params: 2779.5e9,
    license: "Moonshot's own license",
  },
];
