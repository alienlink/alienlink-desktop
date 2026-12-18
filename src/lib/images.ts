// Turning pasted, dropped and picked images into attachments the backend can store.
import type { ImageInput } from "./api";

/** An image waiting in the message box. `url` is a data: URL for the preview. */
export interface Attachment extends ImageInput {
  id: string;
  url: string;
}

/** Longest side sent to the model; larger images are scaled down. */
const MAX_SIDE = 2048;
/** Images under this size and within MAX_SIDE are sent unchanged. */
const KEEP_BYTES = 3 * 1024 * 1024;
const SUPPORTED = ["image/png", "image/jpeg", "image/webp", "image/gif", "image/bmp"];

export const IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "webp", "gif", "bmp"];

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("couldn't read the image"));
    img.src = url;
  });
}

function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result as string);
    r.onerror = () => reject(r.error);
    r.readAsDataURL(blob);
  });
}

/** Scales an image down to MAX_SIDE if needed and makes sure it's in a supported format. */
async function normalize(mime: string, data: string): Promise<Attachment> {
  const url = `data:${mime};base64,${data}`;
  const img = await loadImage(url);
  const longest = Math.max(img.naturalWidth, img.naturalHeight);
  const bytes = (data.length * 3) / 4;
  if (SUPPORTED.includes(mime) && longest <= MAX_SIDE && bytes <= KEEP_BYTES) {
    return { id: crypto.randomUUID(), mime, data, url };
  }
  const scale = Math.min(1, MAX_SIDE / longest);
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(img.naturalWidth * scale);
  canvas.height = Math.round(img.naturalHeight * scale);
  canvas.getContext("2d")!.drawImage(img, 0, 0, canvas.width, canvas.height);
  // PNG keeps transparency (screenshots, diagrams); photos become JPEG to stay small.
  const outMime = mime === "image/png" ? "image/png" : "image/jpeg";
  const outUrl = canvas.toDataURL(outMime, 0.9);
  return { id: crypto.randomUUID(), mime: outMime, data: outUrl.split(",")[1], url: outUrl };
}

export async function fromBlob(blob: Blob): Promise<Attachment> {
  const url = await blobToDataUrl(blob);
  const [head, data] = url.split(",");
  const mime = head.slice(5, head.indexOf(";")) || blob.type;
  return normalize(mime, data);
}

export function fromInput(input: ImageInput): Promise<Attachment> {
  return normalize(input.mime, input.data);
}

export function isImagePath(path: string): boolean {
  const ext = path.split(".").pop()?.toLowerCase() ?? "";
  return IMAGE_EXTENSIONS.includes(ext);
}
