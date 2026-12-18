/** One choice the agent offered in its reply. */
export interface Choice {
  /** Short name for the button ("Industrial horror"). */
  label: string;
  /** What it means, if the agent said ("mutated creature in a sci-fi lab"). */
  detail: string;
  /** What pressing it sends. */
  text: string;
  /** "Custom design — describe your own": the user has to type it, so it only opens the message box. */
  custom: boolean;
}

const ITEM = /^\s*(?:\d{1,2}[.)]|[-*•])\s+(.+)$/;
// Words that make a list a set of options rather than a list of facts or steps.
const ASKS = /\b(prefer|choose|pick|which|select|options?|one of (?:these|them)|would you like|do you want|like to|direction|go with)\b/i;
const CUSTOM = /\b(custom|your own|something else|other idea|anything else|describe)\b/i;

function plain(md: string): string {
  return md
    .replace(/\*\*(.+?)\*\*|__(.+?)__/g, "$1$2")
    .replace(/(^|\W)[*_](.+?)[*_](?=\W|$)/g, "$1$2")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

function toChoice(item: string): Choice {
  const text = plain(item);
  // "**Name** — what it is" / "**Name**: what it is": the bold part is the name.
  const bold = item.match(/^\*\*(.+?)\*\*\s*(?:[—–:-]\s*)?(.*)$/);
  let label: string;
  let detail: string;
  if (bold) {
    label = plain(bold[1]).replace(/[:.]$/, "");
    detail = plain(bold[2]);
  } else {
    const [head, ...rest] = text.split(/\s[—–]\s|:\s/);
    label = rest.length && head.length <= 48 ? head : text;
    detail = rest.length && head.length <= 48 ? rest.join(" — ") : "";
  }
  return { label, detail, text, custom: CUSTOM.test(label) };
}

/**
 * The options the agent asked the user to pick from at the end of its reply: a list of 2–8 short
 * items that is introduced or followed by a question ("do you prefer:", "Which one?"). Null when
 * the reply doesn't end with a question like that (a list of features, steps or findings).
 */
export function parseChoices(reply: string): Choice[] | null {
  const lines = reply.replace(/\r/g, "").split("\n");
  // The last list in the reply, allowing blank lines between items.
  let end = -1;
  for (let i = lines.length - 1; i >= 0; i--) {
    if (ITEM.test(lines[i])) {
      end = i;
      break;
    }
  }
  if (end < 0) return null;
  let start = end;
  for (let i = end - 1; i >= 0; i--) {
    if (ITEM.test(lines[i])) start = i;
    else if (lines[i].trim() === "" && i > 0 && ITEM.test(lines[i - 1])) continue;
    else if (/^\s{2,}\S/.test(lines[i])) return null; // an item that runs over several lines: not a quick pick
    else break;
  }
  const items = lines.slice(start, end + 1).filter((l) => l.trim() !== "");
  if (items.length < 2 || items.length > 8 || items.some((l) => /^\s{2,}/.test(l))) return null;

  const after = lines.slice(end + 1).join("\n").trim();
  if (after.length > 300 || /```/.test(after)) return null;
  const before = lines
    .slice(0, start)
    .map((l) => l.trim())
    .filter(Boolean)
    .pop() ?? "";
  const asksBefore = /[?:]$/.test(before) && (before.endsWith("?") || ASKS.test(before));
  const asksAfter = after.includes("?") && ASKS.test(after);
  if (!(asksBefore && (after === "" || after.includes("?"))) && !asksAfter) return null;

  const choices = items.map((l) => toChoice(l.match(ITEM)![1]));
  if (choices.some((c) => c.text.length > 200 || !c.label)) return null;
  return choices;
}
