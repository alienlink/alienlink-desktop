import clsx from "clsx";
import { AlertTriangle, Ban, Check, CheckCircle2, Download, Info, Loader2, X, XCircle } from "lucide-react";
import { useEffect, useState } from "react";
import { api, type EnvInfo, type LocalModel, type RepoAbilities } from "../lib/api";
import { abilityList, hardwareFrom, type Ability, type Assessment, type Hardware, type Level } from "../lib/assess";
import { useFitInfo } from "./FitBadge";
import { Button } from "./ui";

let envCache: Promise<EnvInfo> | null = null;

/** GPU memory, RAM and free disk space, looked up once per app session (disk space on each mount). */
export function useHardware(): Hardware | null {
  const fit = useFitInfo();
  const [env, setEnv] = useState<EnvInfo | null>(null);
  useEffect(() => {
    // Refresh on each visit so free disk space is current; the first result is shared meanwhile.
    const fresh = api.environmentInfo();
    (envCache ?? fresh).then(setEnv).catch(() => {});
    fresh.then(setEnv).catch(() => {});
    envCache = fresh;
  }, []);
  if (!fit && !env) return null;
  return hardwareFrom(fit, env);
}

const abilitiesCache = new Map<string, Promise<RepoAbilities | null>>();

/** What each repo's model can do (chat, tools, thinking, vision, context), read from Hugging Face
 *  once per app session. A repo is missing while it's being read, and null when it couldn't be. */
export function useRepoAbilities(repos: string[]): Record<string, RepoAbilities | null> {
  const [found, setFound] = useState<Record<string, RepoAbilities | null>>({});
  const key = repos.join("\n");
  useEffect(() => {
    let live = true;
    for (const repo of repos) {
      let p = abilitiesCache.get(repo);
      if (!p) {
        p = api.hfRepoAbilities(repo).catch(() => {
          abilitiesCache.delete(repo); // tried again next time
          return null;
        });
        abilitiesCache.set(repo, p);
      }
      p.then((a) => live && setFound((f) => ({ ...f, [repo]: a })));
    }
    return () => {
      live = false;
    };
  }, [key]);
  return found;
}

/** The "What it can do" list for a repo: undefined while it's read, null when it couldn't be. */
export function abilitiesFor(found: Record<string, RepoAbilities | null>, repo: string): Ability[] | null | undefined {
  if (!(repo in found)) return undefined;
  const a = found[repo];
  return a ? abilityList(a) : null;
}

export function useLocalModels(refresh: unknown): LocalModel[] {
  const [local, setLocal] = useState<LocalModel[]>([]);
  useEffect(() => {
    api.listLocalModels().then(setLocal).catch(() => {});
  }, [refresh]);
  return local;
}

const TONE: Record<Level, string> = {
  ok: "text-accent",
  info: "text-muted",
  caution: "text-warn",
  warn: "text-warn",
  block: "text-danger",
};

const BADGE: Record<Level, string> = {
  ok: "bg-accent/10 text-accent",
  info: "bg-raised text-muted",
  caution: "bg-warn/10 text-warn",
  warn: "bg-warn/15 text-warn",
  block: "bg-danger/10 text-danger",
};

function LevelIcon({ level, size = 13 }: { level: Level; size?: number }) {
  const cls = clsx("mt-px shrink-0", TONE[level]);
  if (level === "ok") return <CheckCircle2 size={size} className={cls} />;
  if (level === "info") return <Info size={size} className={cls} />;
  if (level === "block") return <XCircle size={size} className={cls} />;
  return <AlertTriangle size={size} className={cls} />;
}

/** "Good pick" / "Works, with trade-offs" / "Not recommended here" / "Won't work here". */
export function AssessBadge({ a }: { a: Assessment }) {
  const top = a.points.find((p) => p.level === a.level) ?? a.points[0];
  return (
    <span
      title={a.points.map((p) => `${p.topic}: ${p.text}`).join("\n")}
      className={clsx("flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[11px]", BADGE[a.level])}
    >
      {a.level !== "ok" && <LevelIcon level={a.level} size={11} />}
      {a.verdict}
      {top && a.level !== "ok" && <span className="opacity-80">· {top.topic.toLowerCase()}</span>}
    </span>
  );
}

/** Shown when Download is clicked: what to expect, and why, before any bytes are fetched. */
export function AssessPanel({
  a,
  size,
  readingHeader,
  abilities,
  onDownload,
  onCancel,
}: {
  a: Assessment;
  size: string;
  /** The file's header is still being read from Hugging Face. */
  readingHeader?: boolean;
  /** What the model can do; undefined while it's being read, null when it couldn't be. */
  abilities?: Ability[] | null;
  onDownload: () => void;
  onCancel: () => void;
}) {
  const noRoom = a.points.some((p) => p.topic === "Disk" && p.level === "block");
  return (
    <div
      className={clsx(
        "mt-2.5 rounded-lg border px-3 py-2.5",
        a.level === "block" ? "border-danger/40 bg-danger/5" : a.level === "warn" ? "border-warn/40 bg-warn/5" : "border-line bg-bg/40",
      )}
    >
      <div className="mb-2 flex items-center gap-2 text-sm font-medium">
        <LevelIcon level={a.level} size={15} />
        {a.verdict}
        <span className="text-xs font-normal text-faint">before you download {size}</span>
      </div>
      <ul className="space-y-1.5">
        {a.points.map((p, i) => (
          <li key={i} className="flex gap-2 text-xs leading-relaxed">
            <LevelIcon level={p.level} />
            <div className="min-w-0">
              <span className="text-faint">{p.topic}: </span>
              <span className="text-ink">{p.text}</span>
              {p.why && <div className="text-muted">{p.why}</div>}
            </div>
          </li>
        ))}
        {readingHeader && (
          <li className="flex gap-2 text-xs text-muted">
            <Loader2 size={13} className="mt-px shrink-0 animate-spin" />
            Reading the file's header to check it's a model that runs on its own…
          </li>
        )}
        {a.points.length === 0 && !readingHeader && <li className="text-xs text-muted">Nothing to check for this file.</li>}
      </ul>
      <div className="mt-3 border-t border-line pt-2.5">
        <div className="mb-1.5 text-xs font-medium text-muted">What it can do</div>
        {abilities === undefined ? (
          <div className="flex items-center gap-2 text-xs text-muted">
            <Loader2 size={13} className="animate-spin" /> Reading the model's details from Hugging Face…
          </div>
        ) : abilities === null ? (
          <div className="text-xs text-muted">Couldn't read the model's details from Hugging Face.</div>
        ) : (
          <ul className="grid gap-x-6 gap-y-1 sm:grid-cols-2">
            {abilities.map((b) => (
              <li key={b.label} className="flex gap-2 text-xs leading-relaxed">
                {b.has === true ? (
                  <Check size={13} className="mt-0.5 shrink-0 text-accent" />
                ) : b.has === false ? (
                  <X size={13} className="mt-0.5 shrink-0 text-faint" />
                ) : (
                  <Info size={13} className="mt-0.5 shrink-0 text-faint" />
                )}
                <div className="min-w-0">
                  <span className="text-faint">{b.label}: </span>
                  <span className={b.has === false ? "text-muted" : "text-ink"}>{b.text}</span>
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>
      <div className="mt-3 flex justify-end gap-2">
        <Button size="sm" variant="ghost" onClick={onCancel}>
          Cancel
        </Button>
        <Button
          size="sm"
          variant={a.level === "block" || a.level === "warn" ? "danger" : "primary"}
          disabled={noRoom}
          title={noRoom ? "Not enough disk space" : undefined}
          onClick={onDownload}
        >
          {noRoom ? <Ban size={13} /> : <Download size={13} />}
          {a.level === "block" || a.level === "warn" ? "Download anyway" : "Download"}
        </Button>
      </div>
    </div>
  );
}
