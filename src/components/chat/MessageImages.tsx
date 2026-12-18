import { X } from "lucide-react";
import { useEffect, useState } from "react";
import { api, type ImageRef } from "../../lib/api";

// Stored images are read once per session and reused.
const cache = new Map<string, Promise<string>>();

function load(conversationId: string, file: string): Promise<string> {
  const key = `${conversationId}/${file}`;
  if (!cache.has(key)) cache.set(key, api.readAttachment(conversationId, file));
  return cache.get(key)!;
}

/** Full-size view of an image; click or Esc closes it. */
export function Lightbox({ url, onClose }: { url: string; onClose: () => void }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);
  return (
    <div onClick={onClose} className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-8">
      <img src={url} alt="" className="max-h-full max-w-full rounded-lg shadow-2xl" />
      <button className="absolute right-4 top-4 rounded-full bg-panel p-2 text-muted hover:text-ink" title="Close (Esc)">
        <X size={18} />
      </button>
    </div>
  );
}

function Thumb({ url, onOpen }: { url: string | null; onOpen: () => void }) {
  return url ? (
    <button onClick={onOpen} className="overflow-hidden rounded-xl border border-line" title="View full size">
      <img src={url} alt="" className="max-h-56 max-w-64 object-contain" />
    </button>
  ) : (
    <div className="h-32 w-40 animate-pulse rounded-xl bg-raised" />
  );
}

/** Images attached to a stored chat message. */
export function MessageImages({ conversationId, images }: { conversationId: string; images: ImageRef[] }) {
  const [urls, setUrls] = useState<(string | null)[]>(() => images.map(() => null));
  const [open, setOpen] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    images.forEach((img, i) =>
      load(conversationId, img.file)
        .then((u) => live && setUrls((cur) => cur.map((x, j) => (j === i ? u : x))))
        .catch(() => {}),
    );
    return () => {
      live = false;
    };
  }, [conversationId, images]);
  return (
    <>
      <div className="flex flex-wrap justify-end gap-2">
        {urls.map((u, i) => (
          <Thumb key={i} url={u} onOpen={() => u && setOpen(u)} />
        ))}
      </div>
      {open && <Lightbox url={open} onClose={() => setOpen(null)} />}
    </>
  );
}

/** Previews for images that aren't stored yet (queued messages). */
export function PreviewImages({ urls }: { urls: string[] }) {
  const [open, setOpen] = useState<string | null>(null);
  return (
    <>
      <div className="flex flex-wrap justify-end gap-2">
        {urls.map((u, i) => (
          <Thumb key={i} url={u} onOpen={() => setOpen(u)} />
        ))}
      </div>
      {open && <Lightbox url={open} onClose={() => setOpen(null)} />}
    </>
  );
}
