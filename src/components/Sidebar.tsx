import clsx from "clsx";
import {
  Bot,
  Boxes,
  Gauge,
  ImageIcon,
  Plug,
  Settings,
  SquarePen,
  Trash2,
  X,
  type LucideIcon,
} from "lucide-react";
import { useEffect, useState } from "react";
import type { View } from "../App";
import { api } from "../lib/api";
import { useApp } from "../lib/app-context";
import { modelLabel, relativeTime } from "../lib/format";
import { useImageJob } from "../lib/imageJob";
import { useTurn } from "../lib/turns";
import { Logo } from "./Logo";
import { StatusDot } from "./ui";

function NavItem({
  icon: Icon,
  label,
  active,
  collapsed,
  onClick,
  accent,
  busy,
}: {
  icon: LucideIcon;
  label: string;
  active?: boolean;
  collapsed: boolean;
  onClick: () => void;
  accent?: boolean;
  /** Something is working there (e.g. a picture being made): a pulsing dot. */
  busy?: string;
}) {
  return (
    <button
      onClick={onClick}
      title={collapsed ? (busy ? `${label}: ${busy}` : label) : busy}
      className={clsx(
        "relative flex h-9 w-full items-center gap-2.5 rounded-lg text-sm transition-colors",
        collapsed ? "justify-center" : "px-2.5",
        active ? "bg-hover text-ink" : "text-muted hover:bg-hover/60 hover:text-ink",
        accent && !active && "text-ink",
      )}
    >
      <Icon size={17} className={clsx("shrink-0", accent && "text-accent")} />
      {!collapsed && <span className="truncate">{label}</span>}
      {busy && (
        <span
          className={clsx("h-1.5 w-1.5 shrink-0 animate-pulse rounded-full bg-accent", collapsed ? "absolute right-2 top-2" : "ml-auto")}
        />
      )}
    </button>
  );
}

function ConversationRow({
  id,
  title,
  updatedAt,
  active,
  onOpen,
  onDelete,
}: {
  id: string;
  title: string;
  updatedAt: number;
  active: boolean;
  onOpen: () => void;
  onDelete: () => void;
}) {
  const turn = useTurn(id);
  // Deleting can't be undone, so the first click asks; it goes back by itself after a few seconds.
  const [confirming, setConfirming] = useState(false);
  useEffect(() => {
    if (!confirming) return;
    const t = setTimeout(() => setConfirming(false), 5000);
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setConfirming(false);
    window.addEventListener("keydown", onKey);
    return () => {
      clearTimeout(t);
      window.removeEventListener("keydown", onKey);
    };
  }, [confirming]);

  if (confirming) {
    return (
      <div className="flex h-8 items-center gap-1.5 rounded-lg bg-danger/10 px-2.5 text-[13px]" onClick={(e) => e.stopPropagation()}>
        <span className="min-w-0 flex-1 truncate text-danger" title={title}>
          {turn.running ? "Stop and delete?" : "Delete chat?"}
        </span>
        <button
          autoFocus
          onClick={() => {
            setConfirming(false);
            onDelete();
          }}
          className="shrink-0 rounded-md bg-danger px-2 py-0.5 text-[11px] font-medium text-white hover:bg-danger/85"
        >
          Delete
        </button>
        <button
          title="Keep this chat"
          onClick={() => setConfirming(false)}
          className="shrink-0 rounded-md p-1 text-faint hover:bg-hover hover:text-ink"
        >
          <X size={13} />
        </button>
      </div>
    );
  }

  return (
    <div
      onClick={onOpen}
      className={clsx(
        "group flex h-8 cursor-pointer items-center gap-2 rounded-lg px-2.5 text-[13px]",
        active ? "bg-hover text-ink" : "text-muted hover:bg-hover/60 hover:text-ink",
      )}
    >
      {turn.running && <span className="h-1.5 w-1.5 shrink-0 animate-pulse rounded-full bg-accent" />}
      {turn.approvals.length > 0 && <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-warn" title="Waiting for approval" />}
      <span className="min-w-0 flex-1 truncate" title={title}>
        {title}
      </span>
      <span className="shrink-0 text-[11px] text-faint">{relativeTime(updatedAt)}</span>
      <button
        title="Delete chat"
        aria-label={`Delete chat ${title}`}
        onClick={(e) => {
          e.stopPropagation();
          setConfirming(true);
        }}
        className="shrink-0 rounded p-0.5 text-faint/60 hover:bg-danger/10 hover:text-danger focus-visible:text-danger group-hover:text-faint"
      >
        <Trash2 size={13} />
      </button>
    </div>
  );
}

export function Sidebar({
  view,
  onNavigate,
  collapsed,
}: {
  view: View;
  onNavigate: (v: View) => void;
  collapsed: boolean;
}) {
  const { conversations, refreshConversations, engine } = useApp();
  const activeId = view.page === "chat" ? view.conversationId : null;
  const imageJob = useImageJob();

  const nav: { page: Exclude<View["page"], "chat" | "settings">; label: string; icon: LucideIcon }[] = [
    { page: "models", label: "Models", icon: Boxes },
    { page: "images", label: "Images", icon: ImageIcon },
    { page: "agents", label: "Agents", icon: Bot },
    { page: "connectors", label: "Connectors", icon: Plug },
    { page: "environment", label: "Environment", icon: Gauge },
  ];

  // A cloud service is named ("Claude (Anthropic)"); a program on this computer has an address.
  const cloudName = engine?.external && !/^https?:\/\//.test(engine.external) ? engine.external : null;
  const engineText = engine?.external
    ? engine.status === "ready"
      ? `${modelLabel(engine.modelId)} · ${cloudName ? "cloud" : "external"}`
      : engine.status === "error"
        ? `${cloudName ?? "External engine"} not answering`
        : cloudName ?? "External engine"
    : !engine?.installed
    ? "Engine not installed"
    : engine.status === "ready"
      ? modelLabel(engine.modelId)
      : engine.status === "starting"
        ? `Loading ${modelLabel(engine.modelId)}…`
        : engine.status === "error"
          ? "Engine error"
          : "No model loaded";

  return (
    <aside
      className={clsx(
        "flex shrink-0 flex-col border-r border-line bg-panel transition-[width] duration-200",
        collapsed ? "w-[60px]" : "w-[260px]",
      )}
    >
      <div className={clsx("flex h-12 items-center gap-2.5", collapsed ? "justify-center" : "pl-4")}>
        <Logo size={22} className="text-accent" />
        {!collapsed && <span className="text-[15px] font-semibold tracking-tight">AlienLink</span>}
      </div>

      <div className="space-y-0.5 px-2.5">
        <NavItem
          icon={SquarePen}
          label="New chat"
          accent
          collapsed={collapsed}
          active={view.page === "chat" && view.conversationId === null}
          onClick={() => onNavigate({ page: "chat", conversationId: null })}
        />
        {nav.map(({ page, label, icon }) => (
          <NavItem
            key={page}
            icon={icon}
            label={label}
            collapsed={collapsed}
            active={view.page === page}
            onClick={() => onNavigate({ page })}
            busy={page === "images" && imageJob.running ? (imageJob.progress?.label ?? "Making a picture…") : undefined}
          />
        ))}
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-2.5 pb-2">
        {!collapsed && (
          <>
            <div className="px-2.5 pb-1.5 pt-5 text-[11px] font-medium text-faint">Recents</div>
            {conversations.length === 0 && <p className="px-2.5 py-1 text-xs text-faint">No chats yet.</p>}
            <div className="space-y-px">
              {conversations.map((c) => (
                <ConversationRow
                  key={c.id}
                  id={c.id}
                  title={c.title}
                  updatedAt={c.updatedAt}
                  active={c.id === activeId}
                  onOpen={() => onNavigate({ page: "chat", conversationId: c.id })}
                  onDelete={async () => {
                    await api.deleteConversation(c.id);
                    await refreshConversations();
                    if (c.id === activeId) onNavigate({ page: "chat", conversationId: null });
                  }}
                />
              ))}
            </div>
          </>
        )}
      </div>

      <div className="space-y-0.5 border-t border-line px-2.5 py-2">
        <button
          onClick={() => onNavigate({ page: "models" })}
          title={collapsed ? engineText : undefined}
          className={clsx(
            "flex h-9 w-full items-center gap-2.5 rounded-lg text-left text-xs text-muted hover:bg-hover/60 hover:text-ink",
            collapsed ? "justify-center" : "px-2.5",
          )}
        >
          <StatusDot status={engine?.status ?? "stopped"} />
          {!collapsed && <span className="min-w-0 flex-1 truncate">{engineText}</span>}
        </button>
        <NavItem
          icon={Settings}
          label="Settings"
          collapsed={collapsed}
          active={view.page === "settings"}
          onClick={() => onNavigate({ page: "settings" })}
        />
      </div>
    </aside>
  );
}
