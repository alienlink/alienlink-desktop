import clsx from "clsx";
import { diffLines } from "diff";
import { ChevronRight, FileDiff, FilePlus2, RotateCcw, X } from "lucide-react";
import { useMemo, useState } from "react";
import { api, errorText, type Conversation, type FileChange } from "../../lib/api";
import { Button } from "../ui";

interface FileSummary {
  path: string;
  changes: FileChange[];
  before: string | null;
  after: string;
  created: boolean;
  reverted: boolean;
  added: number;
  removed: number;
}

function summarize(changes: FileChange[]): FileSummary[] {
  const byPath = new Map<string, FileChange[]>();
  for (const c of changes) byPath.set(c.path, [...(byPath.get(c.path) ?? []), c]);
  return [...byPath.entries()].map(([path, list]) => {
    const active = list.filter((c) => !c.reverted);
    const before = list[0].before;
    const after = active.length ? active[active.length - 1].after : (before ?? "");
    let added = 0;
    let removed = 0;
    for (const p of diffLines(before ?? "", after)) {
      if (p.added) added += p.count ?? 0;
      if (p.removed) removed += p.count ?? 0;
    }
    return { path, changes: list, before, after, created: before === null, reverted: active.length === 0, added, removed };
  });
}

type Row = { kind: "add" | "del" | "ctx" | "gap"; text: string; oldNo?: number; newNo?: number };

function buildRows(before: string, after: string, context = 3): Row[] {
  const rows: Row[] = [];
  let o = 1;
  let n = 1;
  const parts = diffLines(before, after);
  parts.forEach((p, i) => {
    const lines = p.value.replace(/\n$/, "").split("\n");
    if (p.added) lines.forEach((t) => rows.push({ kind: "add", text: t, newNo: n++ }));
    else if (p.removed) lines.forEach((t) => rows.push({ kind: "del", text: t, oldNo: o++ }));
    else {
      const first = i === 0;
      const last = i === parts.length - 1;
      const keepHead = first ? 0 : context;
      const keepTail = last ? 0 : context;
      if (lines.length > keepHead + keepTail + 2) {
        lines.slice(0, keepHead).forEach((t) => rows.push({ kind: "ctx", text: t, oldNo: o++, newNo: n++ }));
        const skipped = lines.length - keepHead - keepTail;
        rows.push({ kind: "gap", text: `${skipped} unchanged lines` });
        o += skipped;
        n += skipped;
        lines.slice(lines.length - keepTail).forEach((t) => rows.push({ kind: "ctx", text: t, oldNo: o++, newNo: n++ }));
      } else {
        lines.forEach((t) => rows.push({ kind: "ctx", text: t, oldNo: o++, newNo: n++ }));
      }
    }
  });
  return rows;
}

function DiffView({ before, after }: { before: string; after: string }) {
  const rows = useMemo(() => buildRows(before, after), [before, after]);
  return (
    <div className="overflow-x-auto bg-bg font-mono text-[12px] leading-[1.55]">
      <table className="w-full border-collapse">
        <tbody>
          {rows.map((r, i) =>
            r.kind === "gap" ? (
              <tr key={i}>
                <td colSpan={3} className="bg-panel px-3 py-0.5 text-[11px] text-faint">
                  ⋯ {r.text}
                </td>
              </tr>
            ) : (
              <tr
                key={i}
                className={clsx(r.kind === "add" && "bg-accent/10", r.kind === "del" && "bg-danger/10")}
              >
                <td className="w-10 select-none pr-2 text-right align-top text-faint">{r.oldNo ?? ""}</td>
                <td className="w-10 select-none pr-2 text-right align-top text-faint">{r.newNo ?? ""}</td>
                <td
                  className={clsx(
                    "whitespace-pre pr-4",
                    r.kind === "add" && "text-accent",
                    r.kind === "del" && "text-danger",
                    r.kind === "ctx" && "text-muted",
                  )}
                >
                  <span className="mr-2 select-none">{r.kind === "add" ? "+" : r.kind === "del" ? "-" : " "}</span>
                  {r.text}
                </td>
              </tr>
            ),
          )}
        </tbody>
      </table>
    </div>
  );
}

export function ChangesPanel({
  conv,
  onChange,
  onClose,
}: {
  conv: Conversation;
  onChange: (c: Conversation) => void;
  onClose: () => void;
}) {
  const files = useMemo(() => summarize(conv.changes), [conv.changes]);
  const [openPath, setOpenPath] = useState<string | null>(files[0]?.path ?? null);
  const [error, setError] = useState<string | null>(null);
  const totals = files.reduce((a, f) => ({ add: a.add + (f.reverted ? 0 : f.added), del: a.del + (f.reverted ? 0 : f.removed) }), { add: 0, del: 0 });

  const revertFile = async (f: FileSummary) => {
    if (!confirm(`Revert all changes to ${f.path}?${f.created ? " The file will be deleted." : ""}`)) return;
    setError(null);
    try {
      let latest = conv;
      for (const c of [...f.changes].reverse().filter((c) => !c.reverted)) {
        latest = await api.revertChange(conv.id, c.id);
      }
      onChange(latest);
    } catch (e) {
      setError(errorText(e));
    }
  };

  return (
    <aside className="flex w-[46%] min-w-[380px] max-w-[720px] shrink-0 flex-col border-l border-line bg-panel">
      <div className="flex h-12 shrink-0 items-center gap-2 border-b border-line px-4">
        <FileDiff size={16} className="text-muted" />
        <span className="text-sm font-medium">Changes</span>
        {files.length > 0 && (
          <span className="text-xs text-faint">
            {files.length} file{files.length === 1 ? "" : "s"} · <span className="text-accent">+{totals.add}</span>{" "}
            <span className="text-danger">-{totals.del}</span>
          </span>
        )}
        <div className="flex-1" />
        <button onClick={onClose} className="rounded-md p-1 text-faint hover:bg-hover hover:text-ink" title="Close">
          <X size={15} />
        </button>
      </div>

      {error && <p className="border-b border-line px-4 py-2 text-xs text-danger">{error}</p>}

      <div className="min-h-0 flex-1 overflow-y-auto">
        {files.length === 0 && (
          <div className="px-6 py-10 text-center text-sm text-muted">
            No file changes yet. When an agent writes or edits files in the workspace, they show up here with a diff.
          </div>
        )}
        {files.map((f) => {
          const isOpen = openPath === f.path;
          return (
            <div key={f.path} className="border-b border-line">
              <div className="flex items-center gap-2 px-3 py-2 hover:bg-hover/40">
                <button onClick={() => setOpenPath(isOpen ? null : f.path)} className="flex min-w-0 flex-1 items-center gap-2 text-left">
                  <ChevronRight size={14} className={clsx("shrink-0 text-faint transition-transform", isOpen && "rotate-90")} />
                  {f.created && <FilePlus2 size={14} className="shrink-0 text-accent" />}
                  <span className={clsx("truncate font-mono text-xs", f.reverted ? "text-faint line-through" : "text-ink")}>{f.path}</span>
                  {!f.reverted && (
                    <span className="shrink-0 font-mono text-[11px]">
                      <span className="text-accent">+{f.added}</span> <span className="text-danger">-{f.removed}</span>
                    </span>
                  )}
                  {f.reverted && <span className="shrink-0 text-[11px] text-faint">reverted</span>}
                </button>
                {!f.reverted && (
                  <Button size="sm" variant="ghost" onClick={() => revertFile(f)} title="Undo the agent's changes to this file">
                    <RotateCcw size={13} /> Revert
                  </Button>
                )}
              </div>
              {isOpen && !f.reverted && <DiffView before={f.before ?? ""} after={f.after} />}
            </div>
          );
        })}
      </div>
    </aside>
  );
}
