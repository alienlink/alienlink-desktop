// Text files (JSON, CSV, code, logs, …) attached to a message: picked, dropped or pasted.
import { api, type FileInput } from "./api";

/** A text file waiting in the message box. */
export interface FileAttachment extends FileInput {
  id: string;
  /** Size of its text in bytes. */
  size: number;
}

/** Largest text file that can be attached (the model sees as much as fits its context). */
const MAX_BYTES = 20 * 1024 * 1024;

/** Offered first in the file picker; any other text file can be picked under "All files". */
export const TEXT_EXTENSIONS = [
  "txt", "md", "markdown", "json", "jsonl", "csv", "tsv", "xml", "yaml", "yml", "toml", "ini", "cfg", "conf",
  "log", "env", "html", "htm", "css", "scss", "js", "mjs", "cjs", "ts", "tsx", "jsx", "py", "rs", "go", "java",
  "kt", "c", "h", "cpp", "hpp", "cc", "cs", "rb", "php", "swift", "sh", "bash", "ps1", "bat", "cmd", "sql",
  "lua", "r", "dart", "vue", "svelte", "gradle", "properties", "srt", "vtt", "tex", "rst", "diff", "patch",
];

const make = (input: FileInput): FileAttachment => ({
  ...input,
  id: crypto.randomUUID(),
  size: new TextEncoder().encode(input.text).length,
});

/** A file at `path` (picked or dropped), read as text by the backend. */
export async function fromPath(path: string): Promise<FileAttachment> {
  return make(await api.readTextFile(path));
}

/** A pasted file, read as text here. Binary files are refused. */
export async function fromBlob(file: File): Promise<FileAttachment> {
  if (file.size > MAX_BYTES) throw new Error(`${file.name} is larger than 20 MB`);
  const head = new Uint8Array(await file.slice(0, 64 * 1024).arrayBuffer());
  if (head.includes(0)) {
    throw new Error(`${file.name} isn't a text file. Images, JSON, CSV, code, logs and other text files can be attached.`);
  }
  return make({ name: file.name || "pasted.txt", text: await file.text() });
}
