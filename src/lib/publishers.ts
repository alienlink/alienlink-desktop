// Hugging Face accounts whose models AlienLink marks as coming from a trusted publisher. Anyone can
// upload to Hugging Face, so who published a model is the main thing that says whether to trust it.
// Names must match exactly (Hugging Face account names are unique), so a look-alike account such as
// "unsloth-ai" or "Qwen-Official" isn't trusted.

export const TRUSTED_PUBLISHERS: Record<string, string> = {
  // llama.cpp's own team, which also publishes reference GGUF builds.
  "ggml-org": "llama.cpp's own team",

  // Model makers' official accounts.
  Qwen: "Alibaba's Qwen team, the model's maker",
  google: "Google, the model's maker",
  microsoft: "Microsoft, the model's maker",
  mistralai: "Mistral AI, the model's maker",
  "meta-llama": "Meta, the model's maker",
  "deepseek-ai": "DeepSeek, the model's maker",
  nvidia: "NVIDIA, the model's maker",
  openai: "OpenAI, the model's maker",
  "ibm-granite": "IBM, the model's maker",
  HuggingFaceTB: "Hugging Face's own models team",
  allenai: "the Allen Institute for AI, the model's maker",

  // Well-known quantizers: they convert other makers' models to GGUF.
  unsloth: "Unsloth, a well-known quantizer",
  bartowski: "bartowski, a well-known quantizer",
  "lmstudio-community": "LM Studio's community builds",
};

/** The account that published a repo ("unsloth" for "unsloth/Qwen3-8B-GGUF"). */
export function publisherOf(repo: string): string {
  return repo.split("/")[0];
}

/** Who a trusted publisher is, or null when the repo's publisher isn't on the list. */
export function trustedPublisher(repo: string): string | null {
  const owner = publisherOf(repo);
  return Object.prototype.hasOwnProperty.call(TRUSTED_PUBLISHERS, owner) ? TRUSTED_PUBLISHERS[owner] : null;
}
