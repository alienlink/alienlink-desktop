import { PenLine } from "lucide-react";
import type { Choice } from "../../lib/choices";

/**
 * The options the agent offered at the end of its reply, as buttons: pressing one answers with it.
 * A "describe your own" option starts a message instead, for the user to finish.
 */
export function ChoiceButtons({ choices, onPick, onCustom }: { choices: Choice[]; onPick: (text: string) => void; onCustom: (label: string) => void }) {
  return (
    <div className="flex flex-wrap gap-2">
      {choices.map((c, i) => (
        <button
          key={i}
          onClick={() => (c.custom ? onCustom(c.label) : onPick(c.text))}
          title={c.custom ? "Write your own" : c.text}
          className="flex max-w-full items-center gap-1.5 rounded-full border border-line bg-panel px-3 py-1.5 text-left text-[13px] text-ink transition-colors hover:border-accent/60 hover:bg-accent/10"
        >
          {c.custom && <PenLine size={13} className="shrink-0 text-muted" />}
          <span className="truncate font-medium">{c.label}</span>
          {c.detail && !c.custom && <span className="hidden min-w-0 truncate text-muted sm:inline">· {c.detail}</span>}
        </button>
      ))}
    </div>
  );
}
