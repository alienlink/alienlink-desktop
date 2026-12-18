import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open } from "@tauri-apps/plugin-dialog";
import clsx from "clsx";
import { ArrowUp, Paperclip, Square, X } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { api, errorText } from "../../lib/api";
import { TEXT_EXTENSIONS, fromBlob as fileFromBlob, fromPath as fileFromPath, type FileAttachment } from "../../lib/files";
import { IMAGE_EXTENSIONS, fromBlob, fromInput, isImagePath, type Attachment } from "../../lib/images";
import { FileChip } from "./MessageFiles";

const MAX_ATTACHMENTS = 8;
const MAX_FILES = 10;

export function Composer({
  running,
  disabled,
  placeholder,
  onSend,
  onStop,
  onCycleMode,
  left,
  right,
  imageNotice,
  notice,
  draft,
}: {
  running: boolean;
  disabled?: boolean;
  placeholder?: string;
  onSend: (text: string, images: Attachment[], files: FileAttachment[]) => void;
  onStop: () => void;
  onCycleMode?: () => void;
  left?: ReactNode;
  right?: ReactNode;
  /** Shown above the thumbnails while images are attached (e.g. "this model can't see images"). */
  imageNotice?: ReactNode;
  /** Always shown above the text box when set (e.g. "run this as a repeating task?"). */
  notice?: ReactNode;
  /** Text to start a message with ("Custom design: "), put in the box and focused. A new object each time. */
  draft?: { text: string };
}) {
  const [text, setText] = useState("");
  const [images, setImages] = useState<Attachment[]>([]);
  const [files, setFiles] = useState<FileAttachment[]>([]);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 280)}px`;
  }, [text]);

  useEffect(() => ref.current?.focus(), []);

  useEffect(() => {
    if (!draft) return;
    setText(draft.text);
    requestAnimationFrame(() => {
      const el = ref.current;
      if (!el) return;
      el.focus();
      el.setSelectionRange(draft.text.length, draft.text.length);
    });
  }, [draft]);

  const add = async (make: Promise<Attachment>[]) => {
    setError(null);
    const results = await Promise.allSettled(make);
    const ok = results.flatMap((r) => (r.status === "fulfilled" ? [r.value] : []));
    const failed = results.find((r): r is PromiseRejectedResult => r.status === "rejected");
    if (failed) setError(errorText(failed.reason));
    setImages((cur) => {
      const next = [...cur, ...ok];
      if (next.length > MAX_ATTACHMENTS) setError(`Up to ${MAX_ATTACHMENTS} images per message.`);
      return next.slice(0, MAX_ATTACHMENTS);
    });
    ref.current?.focus();
  };

  const addFiles = async (make: Promise<FileAttachment>[]) => {
    setError(null);
    const results = await Promise.allSettled(make);
    const ok = results.flatMap((r) => (r.status === "fulfilled" ? [r.value] : []));
    const failed = results.find((r): r is PromiseRejectedResult => r.status === "rejected");
    if (failed) setError(errorText(failed.reason));
    setFiles((cur) => {
      const next = [...cur, ...ok];
      if (next.length > MAX_FILES) setError(`Up to ${MAX_FILES} files per message.`);
      return next.slice(0, MAX_FILES);
    });
    ref.current?.focus();
  };

  // Images go to the model as pictures; anything else is read as text (JSON, CSV, code, logs…).
  const addPaths = (paths: string[]) => {
    const imagePaths = paths.filter(isImagePath);
    const otherPaths = paths.filter((p) => !isImagePath(p));
    if (imagePaths.length) add(imagePaths.map((p) => api.readImageFile(p).then(fromInput)));
    if (otherPaths.length) addFiles(otherPaths.map(fileFromPath));
  };

  // Files dragged onto the window arrive as paths through Tauri, not as browser drop events.
  const addPathsRef = useRef(addPaths);
  addPathsRef.current = addPaths;
  useEffect(() => {
    const un = getCurrentWebview().onDragDropEvent((e) => {
      const p = e.payload;
      if (p.type === "enter" || p.type === "over") setDragging(true);
      else if (p.type === "leave") setDragging(false);
      else if (p.type === "drop") {
        setDragging(false);
        addPathsRef.current(p.paths);
      }
    });
    return () => {
      un.then((f) => f());
    };
  }, []);

  const pick = async () => {
    const picked = await open({
      multiple: true,
      title: "Attach images or files",
      filters: [
        { name: "Images and text files", extensions: [...IMAGE_EXTENSIONS, ...TEXT_EXTENSIONS] },
        { name: "All files", extensions: ["*"] },
      ],
    });
    if (picked) addPaths(Array.isArray(picked) ? picked : [picked]);
  };

  // Sending while the agent works adds the message to the running turn instead of blocking.
  const canSend = (text.trim() || images.length > 0 || files.length > 0) && !disabled;
  const send = () => {
    if (!canSend) return;
    onSend(text.trim(), images, files);
    setText("");
    setImages([]);
    setFiles([]);
    setError(null);
  };

  return (
    <div
      className={clsx(
        "rounded-2xl border bg-raised shadow-lg shadow-black/25 transition-colors",
        dragging ? "border-accent/70 bg-accent/5" : "border-line focus-within:border-faint/60",
      )}
    >
      {dragging && <div className="px-4 pt-3 text-xs text-accent">Drop images or files to attach them</div>}
      {notice && <div className="px-3 pt-3">{notice}</div>}
      {(images.length > 0 || files.length > 0) && (
        <div className="space-y-2 px-3 pt-3">
          {images.length > 0 && imageNotice}
          <div className="flex flex-wrap items-center gap-2">
            {files.map((f) => (
              <FileChip key={f.id} name={f.name} size={f.size} onRemove={() => setFiles((cur) => cur.filter((x) => x.id !== f.id))} />
            ))}
            {images.map((img) => (
              <div key={img.id} className="group relative">
                <img src={img.url} alt="" className="h-16 w-16 rounded-lg border border-line object-cover" />
                <button
                  onClick={() => setImages((cur) => cur.filter((x) => x.id !== img.id))}
                  title="Remove"
                  className="absolute -right-1.5 -top-1.5 flex h-5 w-5 items-center justify-center rounded-full border border-line bg-panel text-muted opacity-0 transition-opacity hover:text-ink group-hover:opacity-100"
                >
                  <X size={11} />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
      {error && <div className="px-4 pt-2 text-xs text-danger">{error}</div>}
      <textarea
        ref={ref}
        rows={1}
        value={text}
        onChange={(e) => setText(e.target.value)}
        onPaste={(e) => {
          const pasted = [...e.clipboardData.items]
            .filter((i) => i.kind === "file")
            .map((i) => i.getAsFile())
            .filter((f): f is File => !!f);
          if (!pasted.length) return;
          // Keep normal text pasting when the clipboard also has text (e.g. copied from a document).
          if (!e.clipboardData.getData("text/plain")) e.preventDefault();
          const pastedImages = pasted.filter((f) => f.type.startsWith("image/"));
          const others = pasted.filter((f) => !f.type.startsWith("image/"));
          if (pastedImages.length) add(pastedImages.map(fromBlob));
          if (others.length) addFiles(others.map(fileFromBlob));
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            send();
          } else if (e.key === "Tab" && e.shiftKey && onCycleMode) {
            e.preventDefault();
            onCycleMode();
          }
        }}
        placeholder={running ? "Add to the task while it runs…" : (placeholder ?? "Message AlienLink…")}
        className="block max-h-[280px] w-full resize-none bg-transparent px-4 pb-2 pt-3.5 text-[15px] leading-relaxed text-ink placeholder:text-faint outline-none"
      />
      <div className="flex items-center gap-1 px-2.5 pb-2.5">
        <div className="flex min-w-0 flex-1 items-center gap-0.5">
          <button
            onClick={pick}
            title="Attach images or files: JSON, CSV, text, code, logs… (or paste / drop them)"
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg text-muted hover:bg-hover hover:text-ink"
          >
            <Paperclip size={16} />
          </button>
          {left}
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          {right}
          {running && !canSend ? (
            <button
              onClick={onStop}
              title="Stop"
              className="flex h-8 w-8 items-center justify-center rounded-lg bg-ink text-bg hover:opacity-90"
            >
              <Square size={12} fill="currentColor" />
            </button>
          ) : (
            <button
              onClick={send}
              disabled={!canSend}
              title={running ? "Add to the running task (Enter)" : "Send (Enter)"}
              className="flex h-8 w-8 items-center justify-center rounded-lg bg-accent text-accent-ink hover:bg-accent-strong disabled:bg-line disabled:text-faint"
            >
              <ArrowUp size={17} strokeWidth={2.5} />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
