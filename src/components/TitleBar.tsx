import { getCurrentWindow } from "@tauri-apps/api/window";
import clsx from "clsx";
import { ChevronLeft, ChevronRight, Code2, Menu, MessageCircle, PanelLeft, PanelRight, Telescope } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import type { View } from "../App";
import { isMac, shortcut } from "../lib/platform";

const win = getCurrentWindow();

function IconButton({ title, onClick, disabled, children }: { title: string; onClick: () => void; disabled?: boolean; children: ReactNode }) {
  return (
    <button
      title={title}
      onClick={onClick}
      disabled={disabled}
      className="flex h-8 w-8 items-center justify-center rounded-lg text-muted transition-colors hover:bg-hover hover:text-ink disabled:pointer-events-none disabled:opacity-35"
    >
      {children}
    </button>
  );
}

function AppMenu({ onNavigate, onToggleSidebar }: { onNavigate: (v: View) => void; onToggleSidebar: () => void }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false);
    window.addEventListener("mousedown", close);
    return () => window.removeEventListener("mousedown", close);
  }, [open]);

  const items: ({ label: string; hint?: string; run: () => void } | null)[] = [
    { label: "New chat", hint: "Ctrl+N", run: () => onNavigate({ page: "chat", conversationId: null }) },
    { label: "New code session", run: () => onNavigate({ page: "chat", conversationId: null, agentId: "coder" }) },
    { label: "New research", run: () => onNavigate({ page: "chat", conversationId: null, agentId: "researcher" }) },
    null,
    { label: "Models", run: () => onNavigate({ page: "models" }) },
    { label: "Images", run: () => onNavigate({ page: "images" }) },
    { label: "Agents", run: () => onNavigate({ page: "agents" }) },
    { label: "Connectors", run: () => onNavigate({ page: "connectors" }) },
    { label: "Environment", run: () => onNavigate({ page: "environment" }) },
    { label: "Settings", run: () => onNavigate({ page: "settings" }) },
    null,
    { label: "Toggle sidebar", hint: "Ctrl+B", run: onToggleSidebar },
    { label: "Reload window", hint: "Ctrl+R", run: () => location.reload() },
    null,
    { label: "Quit AlienLink", run: () => win.close() },
  ];

  return (
    <div ref={ref} className="relative">
      <IconButton title="Menu" onClick={() => setOpen(!open)}>
        <Menu size={17} />
      </IconButton>
      {open && (
        <div className="absolute left-0 top-full z-50 mt-1 w-56 rounded-xl border border-line bg-raised p-1 shadow-2xl shadow-black/50">
          {items.map((it, i) =>
            it ? (
              <button
                key={it.label}
                onClick={() => {
                  setOpen(false);
                  it.run();
                }}
                className="flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-left text-sm text-ink hover:bg-hover"
              >
                {it.label}
                {it.hint && <span className="text-[11px] text-faint">{shortcut(it.hint)}</span>}
              </button>
            ) : (
              <div key={i} className="my-1 border-t border-line" />
            ),
          )}
        </div>
      )}
    </div>
  );
}

function WindowControls() {
  const [maximized, setMaximized] = useState(false);
  useEffect(() => {
    win.isMaximized().then(setMaximized);
    const un = win.onResized(() => win.isMaximized().then(setMaximized));
    return () => {
      un.then((f) => f());
    };
  }, []);
  const btn = "flex h-10 w-[46px] items-center justify-center text-muted transition-colors hover:text-ink";
  return (
    <div className="flex h-full">
      <button className={clsx(btn, "hover:bg-hover")} title="Minimize" onClick={() => win.minimize()}>
        <svg width="10" height="10" viewBox="0 0 10 10">
          <path d="M0 5h10" stroke="currentColor" strokeWidth="1" />
        </svg>
      </button>
      <button className={clsx(btn, "hover:bg-hover")} title={maximized ? "Restore" : "Maximize"} onClick={() => win.toggleMaximize()}>
        {maximized ? (
          <svg width="10" height="10" viewBox="0 0 10 10" fill="none" stroke="currentColor" strokeWidth="1">
            <rect x="0.5" y="2.5" width="7" height="7" />
            <path d="M2.5 2.5V0.5h7v7h-2" />
          </svg>
        ) : (
          <svg width="10" height="10" viewBox="0 0 10 10" fill="none" stroke="currentColor" strokeWidth="1">
            <rect x="0.5" y="0.5" width="9" height="9" />
          </svg>
        )}
      </button>
      <button className={clsx(btn, "hover:bg-[#c42b1c] hover:text-white")} title="Close" onClick={() => win.close()}>
        <svg width="10" height="10" viewBox="0 0 10 10" stroke="currentColor" strokeWidth="1.1">
          <path d="M0 0l10 10M10 0L0 10" />
        </svg>
      </button>
    </div>
  );
}

export type Surface = "chat" | "code" | "research";

/** Claude-desktop-style title bar: app menu, sidebar, history, Chat/Code switch and window buttons. */
export function TitleBar({
  canBack,
  canForward,
  onBack,
  onForward,
  onToggleSidebar,
  onNavigate,
  surface,
  onSurface,
  sessionOpen,
  onToggleSession,
}: {
  canBack: boolean;
  canForward: boolean;
  onBack: () => void;
  onForward: () => void;
  onToggleSidebar: () => void;
  onNavigate: (v: View) => void;
  surface: Surface | null;
  onSurface: (s: Surface) => void;
  /** Session panel state on chat pages; null elsewhere (the button then opens a chat with it). */
  sessionOpen: boolean | null;
  onToggleSession: () => void;
}) {
  return (
    <header data-tauri-drag-region className="flex h-10 shrink-0 select-none items-center border-b border-line bg-panel">
      {/* On macOS the native red/yellow/green buttons sit at the left, so leave room for them. */}
      <div data-tauri-drag-region className={clsx("flex items-center gap-0.5", isMac ? "pl-[78px]" : "pl-2")}>
        <AppMenu onNavigate={onNavigate} onToggleSidebar={onToggleSidebar} />
        <IconButton title={`Toggle sidebar (${shortcut("Ctrl+B")})`} onClick={onToggleSidebar}>
          <PanelLeft size={17} />
        </IconButton>
        <IconButton title={`Back (${isMac ? "⌘[" : "Alt+Left"})`} onClick={onBack} disabled={!canBack}>
          <ChevronLeft size={18} />
        </IconButton>
        <IconButton title={`Forward (${isMac ? "⌘]" : "Alt+Right"})`} onClick={onForward} disabled={!canForward}>
          <ChevronRight size={18} />
        </IconButton>
      </div>

      <div data-tauri-drag-region className="h-full flex-1" />

      <button
        title="Session: context, connectors, outputs, background tasks"
        onClick={onToggleSession}
        className={clsx(
          "mr-1.5 flex h-8 w-8 items-center justify-center rounded-lg transition-colors",
          sessionOpen ? "bg-raised text-ink" : "text-muted hover:bg-hover hover:text-ink",
        )}
      >
        <PanelRight size={17} />
      </button>
      <div className={clsx("flex items-center rounded-lg bg-bg p-0.5", isMac ? "mr-3" : "mr-2")}>
        {(
          [
            { id: "chat", icon: MessageCircle, label: "Chat" },
            { id: "code", icon: Code2, label: "Code" },
            { id: "research", icon: Telescope, label: "Research" },
          ] as const
        ).map(({ id, icon: Icon, label }) => (
          <button
            key={id}
            title={label}
            onClick={() => onSurface(id)}
            className={clsx(
              "flex h-7 w-9 items-center justify-center rounded-md transition-colors",
              surface === id ? "bg-raised text-ink shadow" : "text-muted hover:text-ink",
            )}
          >
            <Icon size={16} />
          </button>
        ))}
      </div>
      {!isMac && <WindowControls />}
    </header>
  );
}
