import { revealItemInDir } from "@tauri-apps/plugin-opener";
import clsx from "clsx";
import { Check, Download, FolderOpen, ImageIcon, ImagePlus, Loader2, Maximize2, RotateCcw, Sparkles, Square, Trash2, Wand2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { Lightbox } from "../components/chat/MessageImages";
import {
  BIGGER_DETAIL,
  BiggerPanel,
  biggerOptions,
  CHANGE_AMOUNTS,
  ChangePanel,
  exportMask,
  readPictureFile,
  type ChangeSource,
} from "../components/images/ChangePicture";
import { useFitInfo } from "../components/FitBadge";
import { Button, Card, Input, PageHeader, Progress, Select, TextArea } from "../components/ui";
import { api, errorText, type GalleryImage, type ImagesStatus } from "../lib/api";
import { forgetImageResult, onImageFinished, startImage, stopImage, useDraft, useImageJob } from "../lib/imageJob";
import { useApp } from "../lib/app-context";
import { formatBytes, formatElapsed } from "../lib/format";
import { isMac, shortcut } from "../lib/platform";
import { DownloadRow } from "./ModelsPage";

/** The size the model draws each shape at: about one megapixel. Keep in step with `base_size` in
 *  images.rs. */
const SHAPES = [
  { id: "square", label: "Square", w: 1024, h: 1024 },
  { id: "portrait", label: "Portrait", w: 832, h: 1216 },
  { id: "landscape", label: "Landscape", w: 1216, h: 832 },
  { id: "wide", label: "Wide 16:9", w: 1280, h: 720 },
  { id: "ultrawide", label: "Ultra-wide 21:9", w: 1536, h: 640 },
];

/** Final sizes: Quick and Standard are drawn as they are; 2K and 4K are enlarged with a detail pass. */
const SIZES = [
  { id: "draft", label: "Draft", long: 0, about: "Half of the model's own size: about 4× faster than Standard, for trying ideas." },
  { id: "quick", label: "Quick", long: 0, about: "Three quarters of the model's own size: about twice as fast as Standard." },
  { id: "standard", label: "Standard", long: 0, about: "The model's own size, about one megapixel." },
  { id: "2k", label: "2K", long: 2560, about: "Long side 2560 pixels. Several times slower than Standard." },
  { id: "4k", label: "4K", long: 3840, about: "Long side 3840 pixels (3840×2160 for Wide). Many times slower than Standard." },
];

/** The final size of a shape at a size, sides multiples of 16; null for Standard. Keep in step
 *  with `target_size` in images.rs. */
function targetSize(w: number, h: number, sizeId: string): { w: number; h: number } | null {
  const long = SIZES.find((s) => s.id === sizeId)?.long ?? 0;
  if (!long) return null;
  const scale = long / Math.max(w, h);
  const side = (x: number) => Math.round((x * scale) / 16) * 16;
  return { w: side(w), h: side(h) };
}

/** The size a shape is drawn at: half of each side for Draft, three quarters for Quick, else the
 *  shape's own size. Keep in step with `draw_size` in images.rs. */
function drawSize(w: number, h: number, sizeId: string): { w: number; h: number } {
  const factor = sizeId === "draft" ? 0.5 : sizeId === "quick" ? 0.75 : 1;
  if (factor === 1) return { w, h };
  const side = (x: number) => Math.round((x * factor) / 16) * 16;
  return { w: side(w), h: side(h) };
}

// Gallery pictures are read once per session and reused.
const urlCache = new Map<string, Promise<string>>();
function loadUrl(id: string) {
  if (!urlCache.has(id)) urlCache.set(id, api.imagesRead(id));
  return urlCache.get(id)!;
}

function useImageUrl(id: string | null) {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    setUrl(null);
    if (id) loadUrl(id).then((u) => live && setUrl(u)).catch(() => {});
    return () => {
      live = false;
    };
  }, [id]);
  return url;
}

// ---------- setup ----------

function Setup({ status, onChanged }: { status: ImagesStatus; onChanged: () => void }) {
  const { downloads } = useApp();
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const active = downloads.find((d) => d.kind === "images" && (d.status === "downloading" || d.status === "extracting"));

  const run = async (key: string, f: () => Promise<unknown>) => {
    setBusy(key);
    setError(null);
    try {
      await f();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
      onChanged();
    }
  };

  return (
    <Card className="space-y-4 p-5">
      <div>
        <h2 className="font-semibold">Set up image generation</h2>
        <p className="mt-1 text-sm text-muted">
          AlienLink makes pictures with stable-diffusion.cpp, on this computer{isMac ? " using the Mac's GPU" : ""}. It needs the
          image engine and one image model, each downloaded once.
        </p>
      </div>

      <div className="flex items-center gap-3">
        <span className={clsx("flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs", status.engine ? "bg-accent/15 text-accent" : "bg-raised text-muted")}>
          {status.engine ? <Check size={13} /> : "1"}
        </span>
        <div className="min-w-0 flex-1 text-sm">
          Image engine
          {status.engine && <span className="ml-2 font-mono text-[11px] text-faint">{status.engine.version}</span>}
        </div>
        {!status.engine && (
          <Button size="sm" variant="primary" disabled={busy !== null || !!active} onClick={() => run("engine", api.imagesInstall)}>
            {busy === "engine" ? <Loader2 size={13} className="animate-spin" /> : <Download size={13} />} Install
          </Button>
        )}
      </div>

      <div className="flex items-start gap-3">
        <span
          className={clsx(
            "mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs",
            status.bundles.some((b) => b.installed) ? "bg-accent/15 text-accent" : "bg-raised text-muted",
          )}
        >
          {status.bundles.some((b) => b.installed) ? <Check size={13} /> : "2"}
        </span>
        <div className="min-w-0 flex-1 space-y-2">
          <div className="text-sm">Image model</div>
          {status.bundles.map((b) => (
            <div key={b.id} className={clsx("flex items-center gap-3 rounded-lg border px-3 py-2.5", b.recommended ? "border-accent/40" : "border-line")}>
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2 text-sm">
                  {b.name}
                  {b.recommended && <span className="rounded bg-accent/10 px-1.5 py-0.5 text-[11px] text-accent">Best for this computer</span>}
                </div>
                <div className="mt-0.5 text-xs text-faint">
                  {b.description} {formatBytes(b.size)} download.
                </div>
              </div>
              {b.installed ? (
                <span className="text-xs text-accent">Downloaded</span>
              ) : (
                <Button
                  size="sm"
                  variant={b.recommended ? "primary" : "secondary"}
                  disabled={busy !== null || !!active}
                  onClick={() => run(b.id, () => api.imagesDownloadModel(b.id))}
                >
                  {busy === b.id ? <Loader2 size={13} className="animate-spin" /> : <Download size={13} />} Download
                </Button>
              )}
            </div>
          ))}
        </div>
      </div>

      {active && <DownloadRow d={active} />}
      {error && <p className="whitespace-pre-wrap text-sm text-danger">{error}</p>}
    </Card>
  );
}

/** Every image model, once one is set up: download the others, or delete one for good. */
function MoreModels({ status, onChanged }: { status: ImagesStatus; onChanged: () => void }) {
  const { downloads } = useApp();
  const missing = status.bundles.filter((b) => !b.installed);
  // Open from the start while there are models to add, so they're seen.
  const [open, setOpen] = useState(missing.length > 0);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const active = downloads.find((d) => d.kind === "images" && (d.status === "downloading" || d.status === "extracting"));
  const job = useImageJob();
  const run = async (id: string, f: () => Promise<void>) => {
    setBusy(id);
    setError(null);
    setNote(null);
    try {
      await f();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
      onChanged();
    }
  };
  const remove = (b: ImagesStatus["bundles"][number]) => {
    if (
      !confirm(
        `Delete ${b.name} forever?\n\nIts files (up to ${formatBytes(b.size)}) are deleted from disk now, not moved to the ${
          isMac ? "Trash" : "Recycle Bin"
        }, so the space is free at once. Files another downloaded image model also uses are kept. You can download it again later.`,
      )
    )
      return;
    run(b.id, async () => {
      const freed = await api.imagesDeleteModel(b.id);
      setNote(`${b.name} deleted for good: ${formatBytes(freed)} freed.`);
    });
  };
  return (
    <div id="more-image-models">
      <Card className="space-y-3 p-4">
        <button onClick={() => setOpen(!open)} className="flex w-full items-center justify-between text-left text-sm">
          <span className="font-medium">Image models</span>
          <span className="text-xs text-faint">
            {open ? "Hide" : missing.length ? `${missing.length} more available` : `${status.bundles.length} downloaded`}
          </span>
        </button>
        {(open || active) && (
          <div className="space-y-2">
            {status.bundles.map((b) => (
              <div key={b.id} className="flex items-center gap-3 rounded-lg border border-line px-3 py-2.5">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 text-sm">
                    {b.name}
                    {b.installed && <span className="rounded bg-accent/10 px-1.5 py-0.5 text-[11px] text-accent">Downloaded</span>}
                  </div>
                  <div className="mt-0.5 text-xs text-faint">
                    {b.description} {formatBytes(b.size)}
                    {b.installed ? " on disk." : " download."}
                  </div>
                </div>
                {b.installed ? (
                  <Button
                    size="sm"
                    variant="ghost"
                    disabled={busy !== null || job.running}
                    title={job.running ? "Wait until the picture being made is done" : "Delete its files from disk for good, not to the Recycle Bin"}
                    onClick={() => remove(b)}
                  >
                    {busy === b.id ? <Loader2 size={13} className="animate-spin" /> : <Trash2 size={13} />} Delete forever
                  </Button>
                ) : (
                  <Button
                    size="sm"
                    disabled={busy !== null || !!active}
                    onClick={() =>
                      run(b.id, async () => {
                        await api.imagesDownloadModel(b.id);
                      })
                    }
                  >
                    {busy === b.id ? <Loader2 size={13} className="animate-spin" /> : <Download size={13} />} Download
                  </Button>
                )}
              </div>
            ))}
            {active && <DownloadRow d={active} />}
            {note && <p className="text-sm text-accent">{note}</p>}
            {error && <p className="whitespace-pre-wrap text-sm text-danger">{error}</p>}
          </div>
        )}
      </Card>
    </div>
  );
}

/** A form field with a short label above it (and an optional hint after the label). */
function Labeled({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <label className="block min-w-0 space-y-1">
      <span className="flex items-baseline gap-1.5 text-xs font-medium text-muted">
        {label}
        {hint && <span className="truncate font-normal text-faint">· {hint}</span>}
      </span>
      {children}
    </label>
  );
}

const TEXT_POSITIONS = [
  { id: "top", label: "Top" },
  { id: "center", label: "Middle" },
  { id: "bottom", label: "Bottom" },
];
const TEXT_SIZES = [
  { id: "small", label: "Small text" },
  { id: "medium", label: "Medium text" },
  { id: "large", label: "Large text" },
  { id: "huge", label: "Huge text" },
];
const TEXT_COLORS = ["white", "black", "yellow", "red", "orange", "blue", "green"];
const TEXT_STYLES = [
  { id: "outline", label: "Outlined", about: "A contrasting edge: readable on any picture" },
  { id: "band", label: "On a band", about: "A dark strip behind the text" },
  { id: "plain", label: "Plain", about: "Just the letters" },
];

// ---------- gallery ----------

function GalleryTile({
  img,
  onOpen,
  onReuse,
  onChange,
  onBigger,
  onDelete,
}: {
  img: GalleryImage;
  onOpen: (url: string) => void;
  onReuse: () => void;
  onChange: () => void;
  onBigger: () => void;
  onDelete: () => void;
}) {
  const url = useImageUrl(img.id);
  return (
    <div className="group relative overflow-hidden rounded-lg border border-line bg-raised">
      <button className="block aspect-square w-full" onClick={() => url && onOpen(url)} title={img.prompt}>
        {url ? <img src={url} alt={img.prompt} className="h-full w-full object-cover" /> : <div className="h-full w-full animate-pulse" />}
      </button>
      <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/80 to-transparent p-2 opacity-0 transition-opacity group-hover:opacity-100">
        <p className="line-clamp-2 text-[11px] text-white/90">{img.prompt}</p>
        <div className="pointer-events-auto mt-1.5 flex gap-1">
          <button onClick={onReuse} className="rounded bg-black/50 p-1 text-white/80 hover:text-white" title="Use this description and seed again">
            <RotateCcw size={13} />
          </button>
          <button onClick={onChange} className="rounded bg-black/50 p-1 text-white/80 hover:text-white" title="Change this picture: add detail or change part of it">
            <Wand2 size={13} />
          </button>
          {Math.max(img.width, img.height) < 3840 && (
            <button onClick={onBigger} className="rounded bg-black/50 p-1 text-white/80 hover:text-white" title="Make bigger: redrawn at a bigger size with new detail">
              <Maximize2 size={13} />
            </button>
          )}
          <button
            onClick={() => revealItemInDir(img.path).catch(() => {})}
            className="rounded bg-black/50 p-1 text-white/80 hover:text-white"
            title={isMac ? "Show in Finder" : "Show in folder"}
          >
            <FolderOpen size={13} />
          </button>
          <button onClick={onDelete} className="ml-auto rounded bg-black/50 p-1 text-white/80 hover:text-danger" title="Delete">
            <Trash2 size={13} />
          </button>
        </div>
      </div>
    </div>
  );
}

// ---------- page ----------

export function ImagesPage() {
  const { downloads } = useApp();
  const fit = useFitInfo();
  const [status, setStatus] = useState<ImagesStatus | null>(null);
  const [gallery, setGallery] = useState<GalleryImage[]>([]);
  // The form keeps what you typed when you open another page and come back (lib/imageJob.ts).
  const [prompt, setPrompt] = useDraft("prompt", "");
  const [negative, setNegative] = useDraft("negative", "");
  const [shape, setShape] = useDraft("shape", "square");
  // Quick by default: a 1024×1024 picture takes minutes on an integrated GPU.
  const [size, setSize] = useDraft("size", "quick");
  // Exact text written on the finished picture with a real font.
  const [text, setText] = useDraft("text", "");
  const [textPosition, setTextPosition] = useDraft("textPosition", "bottom");
  const [textSize, setTextSize] = useDraft("textSize", "medium");
  const [textColor, setTextColor] = useDraft("textColor", "white");
  const [textStyle, setTextStyle] = useDraft("textStyle", "outline");
  const [seed, setSeed] = useDraft("seed", "");
  // Changing a picture instead of making a new one: which, how much, and the painted part.
  const [change, setChange] = useDraft<ChangeSource | null>("change", null);
  const [amount, setAmount] = useDraft("changeAmount", "small");
  // What to change, kept apart from the description (which stays as it was): a change sends both.
  const [changes, setChanges] = useDraft("changes", "");
  const changedPrompt = [prompt.trim(), changes.trim()].filter(Boolean).join(", ");
  // "Make bigger" instead of changing: the new long side and how much new detail.
  const [changeMode, setChangeMode] = useDraft<"change" | "bigger">("changeMode", "change");
  const [longSide, setLongSide] = useDraft("longSide", 0);
  const [detail, setDetail] = useDraft("biggerDetail", "detail");
  const bigger = !!change && changeMode === "bigger";
  const biggerChoices = change ? biggerOptions(change.width, change.height) : [];
  const maskRef = useRef<HTMLCanvasElement | null>(null);
  const fileInput = useRef<HTMLInputElement | null>(null);
  // "More options" (exact text, seed, leave out): off keeps the form short; remembered between visits.
  const [more, setMoreState] = useState(() => {
    try {
      return localStorage.getItem("images.moreOptions") === "1";
    } catch {
      return false;
    }
  });
  const setMore = (v: boolean) => {
    setMoreState(v);
    try {
      localStorage.setItem("images.moreOptions", v ? "1" : "0");
    } catch {
      // Not remembered; fine.
    }
  };
  // The image model, remembered between visits (as long as it's still downloaded).
  const [model, setModelState] = useState<string>(() => {
    try {
      return localStorage.getItem("images.model") ?? "";
    } catch {
      return "";
    }
  });
  const setModel = (id: string) => {
    setModelState(id);
    try {
      localStorage.setItem("images.model", id);
    } catch {
      // Not remembered; fine.
    }
  };
  // The picture being made lives outside this page (lib/imageJob.ts), so leaving the page and
  // coming back shows its progress, preview and result instead of an empty form.
  const job = useImageJob();
  const { running, progress, preview, result } = job;
  const [pageError, setError] = useState<string | null>(null);
  const error = pageError ?? job.error;
  // A clock for the live timer, ticking once a second while a picture is made.
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!running) return;
    setNow(Date.now());
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [running]);
  const [lightbox, setLightbox] = useState<string | null>(null);
  const resultUrl = useImageUrl(result?.id ?? null);

  const refresh = useCallback(() => {
    api.imagesStatus().then(setStatus).catch(() => {});
    api.imagesGallery().then(setGallery).catch(() => {});
  }, []);
  useEffect(refresh, [refresh]);
  // Refresh when an engine or model download finishes.
  const doneCount = downloads.filter((d) => d.kind === "images" && d.status === "done").length;
  useEffect(() => {
    if (doneCount) refresh();
  }, [doneCount, refresh]);

  const installed = status?.bundles.filter((b) => b.installed) ?? [];
  const ready = !!status?.engine && installed.length > 0;
  // Models without guidance (the fast Turbo/Klein ones) get it turned on for "Leave out", which
  // doubles the time per step; the field's hint says so.
  const chosen = status?.bundles.find((b) => b.id === model);
  const guidance = !!chosen?.guidance;
  // Quoted words inside the scene only for models that can write them; others get pointed to Exact text.
  const sceneText = chosen?.sceneText !== false;
  // Shown under the model picker, so changing the model shows what changed.
  const abilities = [
    sceneText ? 'writes short quoted words in the scene ("OPEN")' : "can't write words in the scene: use Exact text",
    guidance ? "Leave out works at full speed" : "Leave out makes it about twice as slow",
    "Exact text and Seed work with every model",
  ].join(" · ");
  useEffect(() => {
    // Nothing chosen yet, or the remembered one was deleted: the one that suits this computer.
    if (installed.length && !installed.some((b) => b.id === model)) {
      setModelState((installed.find((b) => b.recommended) ?? installed[0]).id);
    }
  }, [installed, model]);

  const generate = async () => {
    if (running) return;
    if (change) {
      if (!changedPrompt) return;
      setError(null);
      // Drawn at the picture's own size (at most one megapixel), so no shape or size. The
      // description plus the changes; making it bigger keeps the description as it is.
      await startImage({
        prompt: bigger ? prompt.trim() || changedPrompt : changedPrompt,
        negativePrompt: more ? negative.trim() || undefined : undefined,
        seed: more && seed.trim() ? Number(seed) : undefined,
        model: model || undefined,
        text: more && text.trim() ? { text: text.trim(), position: textPosition, size: textSize, color: textColor, style: textStyle } : undefined,
        fromImage: change.kind === "gallery" ? change.id : undefined,
        initImage: change.kind === "file" ? change.url : undefined,
        ...(bigger
          ? { longSide, strength: (BIGGER_DETAIL.find((d) => d.id === detail) ?? BIGGER_DETAIL[1]).strength }
          : {
              strength: (CHANGE_AMOUNTS.find((a) => a.id === amount) ?? CHANGE_AMOUNTS[1]).strength,
              mask: exportMask(maskRef.current) ?? undefined,
            }),
      });
      return;
    }
    if (!prompt.trim()) return;
    const s = SHAPES.find((x) => x.id === shape) ?? SHAPES[0];
    const drawn = drawSize(s.w, s.h, size);
    const target = targetSize(s.w, s.h, size);
    setError(null);
    // Runs in the shared store: it carries on, with its progress, if you open another page.
    await startImage({
      prompt,
      // Hidden options don't change the picture: only sent while More options shows them.
      negativePrompt: more ? negative.trim() || undefined : undefined,
      width: drawn.w,
      height: drawn.h,
      targetWidth: target?.w,
      targetHeight: target?.h,
      seed: more && seed.trim() ? Number(seed) : undefined,
      model: model || undefined,
      text: more && text.trim() ? { text: text.trim(), position: textPosition, size: textSize, color: textColor, style: textStyle } : undefined,
    });
  };

  // A finished picture joins the gallery, also when it finished while this page was closed (then
  // the gallery read on opening has it already).
  useEffect(
    () =>
      onImageFinished((img) => {
        setGallery((g) => [img, ...g.filter((x) => x.id !== img.id)]);
        api.imagesStatus().then(setStatus).catch(() => {});
      }),
    [],
  );

  // Change a gallery picture: it shows at the top of the form with its description, which you
  // edit to say how it should look. Its Exact text is kept (and written on again).
  const startChange = async (img: GalleryImage, mode: "change" | "bigger" = "change") => {
    try {
      const url = await loadUrl(img.id);
      setChange({ kind: "gallery", id: img.id, url, width: img.width, height: img.height });
      setChangeMode(mode);
      // Bigger: the next size up to start with.
      if (mode === "bigger") setLongSide(biggerOptions(img.width, img.height)[0]?.long ?? 0);
      setPrompt(img.prompt);
      setChanges("");
      setNegative(img.negativePrompt);
      setText(img.text?.text ?? "");
      if (img.text) {
        setTextPosition(img.text.position || "bottom");
        setTextSize(img.text.size || "medium");
        setTextColor(img.text.color || "white");
        setTextStyle(img.text.style || "outline");
        setMore(true);
      }
      setError(null);
      document.getElementById("image-prompt")?.scrollIntoView({ behavior: "smooth", block: "center" });
    } catch (e) {
      setError(errorText(e));
    }
  };

  // A picture from the computer to change.
  const openFile = async (file: File) => {
    try {
      const { url, width, height } = await readPictureFile(file);
      setChange({ kind: "file", url, width, height, name: file.name });
      setChangeMode("change");
      setPrompt("");
      setChanges("");
      setText("");
      setError(null);
      document.getElementById("image-prompt")?.focus();
    } catch (e) {
      setError(errorText(e));
    }
  };

  const reuse = (img: GalleryImage) => {
    setChange(null);
    setPrompt(img.prompt);
    setNegative(img.negativePrompt);
    setSeed(String(img.seed));
    // Its seed (and any text) only take part while More options is on.
    setMore(true);
    setText(img.text?.text ?? "");
    if (img.text) {
      setTextPosition(img.text.position || "bottom");
      setTextSize(img.text.size || "medium");
      setTextColor(img.text.color || "white");
      setTextStyle(img.text.style || "outline");
    }
    // Its shape and size, from its final dimensions (a 4K wide picture is 3840×2160).
    for (const s of SHAPES) {
      const sz = SIZES.find((z) => {
        const t = targetSize(s.w, s.h, z.id) ?? drawSize(s.w, s.h, z.id);
        return t.w === img.width && t.h === img.height;
      });
      if (sz) {
        setShape(s.id);
        setSize(sz.id);
        break;
      }
    }
    document.getElementById("image-prompt")?.focus();
  };

  const remove = async (img: GalleryImage) => {
    if (!confirm("Delete this picture from the gallery and the disk?")) return;
    try {
      await api.imagesDelete(img.id);
      urlCache.delete(img.id);
      setGallery((g) => g.filter((x) => x.id !== img.id));
      forgetImageResult(img.id);
      if (change?.kind === "gallery" && change.id === img.id) setChange(null);
    } catch (e) {
      setError(errorText(e));
    }
  };

  const shown = preview ?? (running ? null : resultUrl);

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <PageHeader title="Images" subtitle="Create pictures from a description. Everything runs on this computer." />
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-5xl space-y-6 px-8 py-6">
          {!status && <Loader2 className="animate-spin text-muted" />}
          {status?.unsupported && <Card className="p-5 text-sm text-muted">{status.unsupported}</Card>}
          {status && !status.unsupported && !ready && <Setup status={status} onChanged={refresh} />}

          {status && !status.unsupported && ready && (
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
              <Card className="space-y-3 p-4">
                {change && bigger ? (
                  <BiggerPanel
                    source={change}
                    longSide={longSide}
                    onLongSide={setLongSide}
                    detail={detail}
                    onDetail={setDetail}
                    onCancel={() => setChange(null)}
                  />
                ) : change ? (
                  <ChangePanel source={change} amount={amount} onAmount={setAmount} maskRef={maskRef} onCancel={() => setChange(null)} />
                ) : (
                  <button
                    onClick={() => fileInput.current?.click()}
                    className="flex items-center gap-1.5 text-xs text-faint hover:text-ink"
                    title="Start from a picture on this computer (PNG, JPEG or WebP) and change it"
                  >
                    <ImagePlus size={13} /> Change a picture from this computer…
                  </button>
                )}
                <input
                  ref={fileInput}
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    e.target.value = "";
                    if (f) openFile(f);
                  }}
                />
                <Labeled
                  label="Description"
                  hint={bigger ? "keep it as it is for the same picture" : change ? "the picture as it is; changes go below" : "what to draw"}
                >
                  <TextArea
                    id="image-prompt"
                    rows={2}
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                        e.preventDefault();
                        generate();
                      }
                    }}
                    placeholder={
                      change
                        ? "What the picture shows, e.g. a quiet street at night. Put what should be different in Changes below."
                        : sceneText
                        ? 'Subject, setting, style, lighting, e.g. a cozy cabin in a snowy forest at dusk, cinematic photo. Words inside the scene go in quotes: a sign that reads "OPEN". Titles and captions: Exact text (More options).'
                        : "Subject, setting, style, lighting, e.g. a cozy cabin in a snowy forest at dusk, cinematic photo. This model can't write words in the picture: for any text, use Exact text (More options)."
                    }
                  />
                </Labeled>
                {/* What should be different, apart from the description (which stays as it was).
                    Shown while changing a picture; Change picture sends description + changes. */}
                {change && !bigger && (
                  <Labeled label="Changes" hint="added to the description when you click Change picture">
                    <Input
                      value={changes}
                      onChange={(e) => setChanges(e.target.value)}
                      onKeyDown={(e) => {
                        // One line: Enter (or Ctrl+Enter) changes the picture.
                        if (e.key === "Enter") {
                          e.preventDefault();
                          generate();
                        }
                      }}
                      placeholder="What should be different, as it should look: with blue stripes, orange sunset sky"
                      title="Describe how it should look (with blue stripes), not an instruction (add blue stripes). Leave empty with Add detail for a sharper, more detailed picture."
                    />
                  </Labeled>
                )}
                <label className="flex w-fit cursor-pointer items-center gap-2 text-xs text-muted">
                  <input
                    type="checkbox"
                    checked={more}
                    onChange={(e) => setMore(e.target.checked)}
                    className="size-3.5 accent-[var(--color-accent)]"
                  />
                  More options: leave out, exact text and seed
                </label>
                {/* Leave out and Seed on one line: both short. */}
                {more && (
                  <div className="grid grid-cols-[minmax(0,2fr)_minmax(0,1fr)] gap-2">
                    <Labeled label="Leave out" hint={guidance ? "optional" : "optional · about 2× slower"}>
                      <Input
                        value={negative}
                        onChange={(e) => setNegative(e.target.value)}
                        placeholder="blurry, text, watermark"
                        title={
                          guidance
                            ? "Things the picture shouldn't have"
                            : "Things the picture shouldn't have. This model normally ignores it, so AlienLink turns on guidance, which makes it about twice as slow."
                        }
                      />
                    </Labeled>
                    <Labeled label="Seed" hint="optional">
                      <Input
                        value={seed}
                        onChange={(e) => setSeed(e.target.value.replace(/[^0-9]/g, ""))}
                        placeholder="Random"
                        title="The same seed and description make the same picture"
                      />
                    </Labeled>
                  </div>
                )}
                {more && (
                <div className="space-y-2">
                  <Labeled
                    label="Exact text"
                    hint="optional: added after drawing, any model, always spelled right"
                  >
                    <Input
                      value={text}
                      onChange={(e) => setText(e.target.value)}
                      placeholder="A title or caption, in any language"
                      title="Written on the finished picture with a real font. The image model is asked to leave room for it and draw no text of its own."
                    />
                  </Labeled>
                  {text.trim() && (
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                      <Labeled label="Position">
                        <Select value={textPosition} onChange={(e) => setTextPosition(e.target.value)} title="Where the text goes">
                          {TEXT_POSITIONS.map((p) => (
                            <option key={p.id} value={p.id}>
                              {p.label}
                            </option>
                          ))}
                        </Select>
                      </Labeled>
                      <Labeled label="Text size">
                        <Select value={textSize} onChange={(e) => setTextSize(e.target.value)} title="Text size">
                          {TEXT_SIZES.map((s) => (
                            <option key={s.id} value={s.id}>
                              {s.label}
                            </option>
                          ))}
                        </Select>
                      </Labeled>
                      <Labeled label="Colour">
                        <Select value={textColor} onChange={(e) => setTextColor(e.target.value)} title="Text colour">
                          {TEXT_COLORS.map((c) => (
                            <option key={c} value={c}>
                              {c[0].toUpperCase() + c.slice(1)}
                            </option>
                          ))}
                        </Select>
                      </Labeled>
                      <Labeled label="Style">
                        <Select value={textStyle} onChange={(e) => setTextStyle(e.target.value)} title={TEXT_STYLES.find((s) => s.id === textStyle)?.about}>
                          {TEXT_STYLES.map((s) => (
                            <option key={s.id} value={s.id} title={s.about}>
                              {s.label}
                            </option>
                          ))}
                        </Select>
                      </Labeled>
                    </div>
                  )}
                </div>
                )}
                {/* Shape and size on one line, then the image model on its own line (full width, so
                    its name isn't cut off). */}
                <div className="space-y-2">
                {/* A change keeps the picture's own size, so no shape or size then. */}
                <div className={clsx("grid grid-cols-2 gap-2", change && "hidden")}>
                  <Labeled label="Shape">
                    <Select value={shape} onChange={(e) => setShape(e.target.value)} title="Shape">
                      {SHAPES.map((s) => (
                        <option key={s.id} value={s.id}>
                          {s.label}
                        </option>
                      ))}
                    </Select>
                  </Labeled>
                  <Labeled label="Size" hint="in pixels">
                    <Select
                      value={size}
                      onChange={(e) => setSize(e.target.value)}
                      title={SIZES.find((z) => z.id === size)?.about}
                    >
                      {SIZES.map((z) => {
                        const s = SHAPES.find((x) => x.id === shape) ?? SHAPES[0];
                        const t = targetSize(s.w, s.h, z.id) ?? drawSize(s.w, s.h, z.id);
                        return (
                          <option key={z.id} value={z.id} title={z.about}>
                            {z.label} · {t.w}×{t.h}
                          </option>
                        );
                      })}
                    </Select>
                  </Labeled>
                </div>
                  {/* Always shown, with the models not downloaded yet listed too: picking one jumps to
                      its download (and description, e.g. Qwen-Image's non-commercial license). */}
                  <Labeled label="Image model">
                  <Select
                    value={model}
                    onChange={(e) => {
                      if (e.target.value.startsWith("get:")) {
                        document.getElementById("more-image-models")?.scrollIntoView({ behavior: "smooth", block: "center" });
                        return;
                      }
                      setModel(e.target.value);
                    }}
                    title="Image model"
                  >
                    {installed.map((b) => (
                      <option key={b.id} value={b.id}>
                        {b.name}
                      </option>
                    ))}
                    {(status?.bundles ?? []).some((b) => !b.installed) && (
                      <optgroup label="Not downloaded yet">
                        {(status?.bundles ?? [])
                          .filter((b) => !b.installed)
                          .map((b) => (
                            <option key={b.id} value={`get:${b.id}`}>
                              {b.name}: download…
                            </option>
                          ))}
                      </optgroup>
                    )}
                  </Select>
                  {chosen && <p className="mt-1 text-xs text-muted">This model: {abilities}.</p>}
                  </Labeled>
                </div>
                <div className="flex items-center gap-2">
                  {running ? (
                    <Button onClick={() => stopImage()} disabled={job.stopping}>
                      <Square size={12} /> {job.stopping ? "Stopping…" : "Stop"}
                    </Button>
                  ) : (
                    <Button
                      variant="primary"
                      disabled={!(change ? changedPrompt : prompt.trim()) || (bigger && !biggerChoices.some((o) => o.long === longSide))}
                      onClick={generate}
                    >
                      {bigger ? <Maximize2 size={14} /> : change ? <Wand2 size={14} /> : <Sparkles size={14} />}{" "}
                      {bigger ? "Make bigger" : change ? "Change picture" : "Generate"}
                    </Button>
                  )}
                  <span className="text-xs text-faint">{shortcut("Ctrl+Enter")}</span>
                </div>
                {progress && (
                  <div className="space-y-1.5">
                    <div className="flex justify-between text-xs text-muted">
                      <span>{progress.label}</span>
                      {job.startedAt && (
                        <span className="shrink-0 tabular-nums" title="Time since you clicked Generate">
                          {formatElapsed(Math.max(0, now - job.startedAt))}
                        </span>
                      )}
                    </div>
                    <Progress value={progress.value} />
                  </div>
                )}
                {error && <p className="whitespace-pre-wrap text-sm text-danger">{error}</p>}
                {model === "qwen-image-21-turbo" && (
                  <p className="text-xs text-warn">
                    Qwen-Image 2.1 is under the Qwen Research License: non-commercial use only (research and evaluation).
                    Pictures for work or sale need a commercial license from Alibaba's Qwen team; Z-Image has no such limit.
                  </p>
                )}
                {!change && (size === "2k" || size === "4k") && (
                  <p className="text-xs text-faint">
                    {SIZES.find((z) => z.id === size)?.label}: drawn at the model's own size, then enlarged with a second pass
                    that adds detail at full size. It takes many times longer than Standard, and the chat model is unloaded
                    while it works, since a big picture needs its memory.
                  </p>
                )}
                {fit?.gpuBudget != null && (
                  <p className="text-xs text-faint">
                    The image model and the chat model share the GPU's memory. If both don't fit, the chat model is unloaded
                    while you make pictures and reloads with your next message.
                  </p>
                )}
              </Card>

              <Card className="flex aspect-square items-center justify-center overflow-hidden p-0">
                {shown ? (
                  <button className="h-full w-full" onClick={() => setLightbox(shown)} title="View full size">
                    <img src={shown} alt={result?.prompt ?? "preview"} className={clsx("h-full w-full object-contain", preview && "opacity-90")} />
                  </button>
                ) : running ? (
                  <Loader2 size={22} className="animate-spin text-muted" />
                ) : (
                  <div className="flex flex-col items-center gap-2 text-sm text-faint">
                    <ImageIcon size={28} />
                    Your picture appears here.
                  </div>
                )}
              </Card>
            </div>
          )}

          {status && !status.unsupported && ready && <MoreModels status={status} onChanged={refresh} />}

          {result && !running && (
            <p className="-mt-3 text-xs text-faint">
              {result.width}×{result.height} · seed {result.seed} · {result.model} ·{" "}
              {job.tookMs != null ? (
                <span title={`Drawing took ${formatElapsed(result.elapsedMs)}; the rest was loading the model and finishing`}>
                  took {formatElapsed(job.tookMs)}
                </span>
              ) : (
                <>drawn in {formatElapsed(result.elapsedMs)}</>
              )}
              {" · "}
              <button onClick={() => startChange(result)} className="inline-flex items-center gap-1 text-accent hover:underline" title="Add detail, or change part of it">
                <Wand2 size={11} /> Change this picture
              </button>
              {Math.max(result.width, result.height) < 3840 && (
                <>
                  {" · "}
                  <button
                    onClick={() => startChange(result, "bigger")}
                    className="inline-flex items-center gap-1 text-accent hover:underline"
                    title="Redrawn at a bigger size with new detail, not just stretched"
                  >
                    <Maximize2 size={11} /> Make bigger
                  </button>
                </>
              )}
            </p>
          )}

          {ready && gallery.length > 0 && (
            <section className="space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold">Gallery</h2>
                {status && (
                  <button
                    onClick={() => revealItemInDir(gallery[0].path).catch(() => {})}
                    className="flex items-center gap-1 text-xs text-faint hover:text-ink"
                  >
                    <FolderOpen size={12} /> {isMac ? "Show in Finder" : "Show folder"}
                  </button>
                )}
              </div>
              <div className="grid grid-cols-3 gap-2 sm:grid-cols-4 lg:grid-cols-6">
                {gallery.map((img) => (
                  <GalleryTile
                    key={img.id}
                    img={img}
                    onOpen={setLightbox}
                    onReuse={() => reuse(img)}
                    onChange={() => startChange(img)}
                    onBigger={() => startChange(img, "bigger")}
                    onDelete={() => remove(img)}
                  />
                ))}
              </div>
            </section>
          )}
        </div>
      </div>
      {lightbox && <Lightbox url={lightbox} onClose={() => setLightbox(null)} />}
    </div>
  );
}
