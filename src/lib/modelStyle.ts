// How a model will answer, read from its repo and file name, so the Models page can say what you'll
// get before you download it, next to the Trusted badge (which says who published it). Most chat
// models carry their maker's safety training and refuse some requests ("Safety-tuned"); the other
// labels mark the exceptions.
// Names only: a repo can't be inspected for how it was trained, so the label is a strong hint, not
// a guarantee. Kept free of other imports so it can be checked with plain Node.

export type StyleKind = "uncensored" | "fewer-refusals" | "base" | "safety-tuned";

export interface ModelStyle {
  kind: StyleKind;
  /** Badge text. */
  label: string;
  /** Badge tooltip. */
  title: string;
  /** A sentence for the model's page and the check before download. */
  note: string;
}

/** Community versions with the maker's refusals taken out: "abliterated" (the refusal direction
 *  removed from the weights), "uncensored"/"decensored" fine-tunes, and the Dolphin series. */
const UNCENSORED = /abliterat|uncensor|decensor|unfilter|unalign|no[-_ ]?refus|refusal[-_ ]?(?:free|remov)|heretic|(^|[-_ /.])dolphin/i;

/** Fine-tunes made to follow the system prompt with few built-in refusals (Nous Research's Hermes). */
const FEWER_REFUSALS = /(^|[-_ /.])hermes/i;

/** Models before chat training: "-Base", or Gemma's "-pt" (pretrained). Not when the name also
 *  says it's tuned for chat. */
const BASE = /(^|[-_ /])(base|pt)([-_ .]|$)/i;
const CHAT_TUNED = /instruct|chat|(^|[-_ /])it([-_ .]|$)/i;

export function isBaseModel(name: string): boolean {
  return BASE.test(name) && !CHAT_TUNED.test(name);
}

/** Not chat models at all (search embeddings, rerankers, speculative-decoding drafters): no label. */
const NOT_CHAT = /embed|rerank|(^|[-_ /])(draft|dflash|dspark)([-_ .]|$)/i;

/** What kind of answers to expect from a model, from its repo and/or file name. Ordinary chat
 *  models are "Safety-tuned"; null only for models that don't chat (embeddings, drafters). */
export function modelStyle(name: string): ModelStyle | null {
  if (UNCENSORED.test(name)) {
    return {
      kind: "uncensored",
      label: "Uncensored",
      title:
        "Its maker's refusals were removed by whoever uploaded it (abliterated or retrained), so it answers requests the original model would refuse. Usually a little weaker than the original, and it can be confidently wrong. What you do with it is still up to you, and some workplaces don't allow such models.",
      note: "Uncensored: the original model's refusals were removed by the uploader, so it answers almost anything. Usually a little less capable than the original.",
    };
  }
  if (isBaseModel(name)) {
    return {
      kind: "base",
      label: "Base model",
      title:
        "Not trained for chat: it continues text instead of answering, and can't use tools, so it won't work as an assistant or agent. Pick a build with Instruct, -it or Chat in its name.",
      note: "Base model: it continues text instead of following instructions, and can't use tools.",
    };
  }
  if (FEWER_REFUSALS.test(name)) {
    return {
      kind: "fewer-refusals",
      label: "Fewer refusals",
      title:
        "Trained to follow your instructions and system prompt with few built-in refusals, unlike most chat models, which refuse some topics their maker chose.",
      note: "Fewer refusals: made to follow your instructions and system prompt rather than a long list of built-in limits.",
    };
  }
  if (NOT_CHAT.test(name)) return null;
  return {
    kind: "safety-tuned",
    label: "Safety-tuned",
    title:
      "An ordinary chat model with its maker's safety training: it refuses some requests, such as illegal activities, hate speech, explicit content or self-harm, and is careful with medical, legal and financial advice. Those limits are part of the model itself; AlienLink adds none.",
    note: "Safety-tuned: it has its maker's safety training and refuses some topics. The limits are part of the model, not set by AlienLink.",
  };
}
