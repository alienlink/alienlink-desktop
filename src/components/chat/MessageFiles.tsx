import clsx from "clsx";
import { FileText, X } from "lucide-react";
import { useEffect, useState } from "react";
import { api, type FileRef } from "../../lib/api";
import { formatBytes } from "../../lib/format";

/** How much of a file the preview shows; the model gets the whole file (as much as fits). */
const PREVIEW_CHARS = 100_000;

// Stored files are read once per session and reused.
const cache = new Map<string, Promise<string>>();

function load(conversationId: string, file: string): Promise<string> {
  const key = `${conversationId}/${file}`;
  if (!cache.has(key)) cache.set(key, api.readFileAttachment(conversationId, file));
  return cache.get(key)!;
}

/** A file's name and size. With `onRemove`, a remove button shows on hover. */
export function FileChip({
  name,
  size,
  active,
  onClick,
  onRemove,
}: {
  name: string;
  size: number;
  active?: boolean;
  onClick?: () => void;
  onRemove?: () => void;
}) {
  return (
    <div className="group relative">
      <button
        type="button"
        onClick={onClick}
        disabled={!onClick}
        title={onClick ? (active ? "Hide the file" : "Show the file") : name}
        className={clsx(
          "flex max-w-64 items-center gap-2 rounded-xl border bg-raised px-3 py-2 text-left",
          active ? "border-accent/60" : "border-line",
          onClick && "hover:bg-hover",
        )}
      >
        <FileText size={18} className="shrink-0 text-muted" />
        <span className="min-w-0">
          <span className="block truncate text-sm text-ink">{name}</span>
          <span className="block text-[11px] text-faint">{formatBytes(size)}</span>
        </span>
      </button>
      {onRemove && (
        <button
          type="button"
          onClick={onRemove}
          title="Remove"
          className="absolute -right-1.5 -top-1.5 flex h-5 w-5 items-center justify-center rounded-full border border-line bg-panel text-muted opacity-0 transition-opacity hover:text-ink group-hover:opacity-100"
        >
          <X size={11} />
        </button>
      )}
    </div>
  );
}

/** Text files attached to a stored chat message. Click one to read it. */
export function MessageFiles({ conversationId, files }: { conversationId: string; files: FileRef[] }) {
  const [open, setOpen] = useState<string | null>(null);
  const [text, setText] = useState<string | null>(null);
  useEffect(() => {
    if (!open) return;
    let live = true;
    setText(null);
    load(conversationId, open)
      .then((t) => live && setText(t))
      .catch(() => live && setText("This file couldn't be loaded."));
    return () => {
      live = false;
    };
  }, [conversationId, open]);
  return (
    <div className="flex w-full max-w-[85%] flex-col items-end gap-2">
      <div className="flex flex-wrap justify-end gap-2">
        {files.map((f) => (
          <FileChip
            key={f.file}
            name={f.name}
            size={f.size}
            active={open === f.file}
            onClick={() => setOpen((cur) => (cur === f.file ? null : f.file))}
          />
        ))}
      </div>
      {open && (
        <pre className="max-h-80 w-full overflow-auto whitespace-pre-wrap break-words rounded-xl border border-line bg-panel p-3 font-mono text-xs leading-relaxed text-ink">
          {text === null
            ? "Loading…"
            : text.length > PREVIEW_CHARS
              ? `${text.slice(0, PREVIEW_CHARS)}\n\n[… the rest isn't shown here]`
              : text}
        </pre>
      )}
    </div>
  );
}

/** Files of a message that isn't stored yet (queued while the agent works). */
export function PreviewFiles({ files }: { files: { id: string; name: string; size: number }[] }) {
  return (
    <div className="flex flex-wrap justify-end gap-2">
      {files.map((f) => (
        <FileChip key={f.id} name={f.name} size={f.size} />
      ))}
    </div>
  );
}
