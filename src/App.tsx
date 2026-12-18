import { useCallback, useEffect, useState } from "react";
import { Sidebar } from "./components/Sidebar";
import { TitleBar, type Surface } from "./components/TitleBar";
import { useApp } from "./lib/app-context";
import { defaultAgentId } from "./lib/api";
import { AgentsPage } from "./pages/AgentsPage";
import { ChatPage } from "./pages/ChatPage";
import { ConnectorsPage } from "./pages/ConnectorsPage";
import { EnvironmentPage } from "./pages/EnvironmentPage";
import { ImagesPage } from "./pages/ImagesPage";
import { ModelsPage } from "./pages/ModelsPage";
import { SettingsPage } from "./pages/SettingsPage";

export type View =
  | { page: "chat"; conversationId: string | null; agentId?: string }
  | { page: "models" }
  | { page: "images" }
  | { page: "agents" }
  | { page: "connectors" }
  | { page: "environment" }
  | { page: "settings" };

const SURFACE_AGENT: Record<Surface, string> = { chat: "assistant", code: "coder", research: "researcher" };

function readFlag(key: string): boolean {
  try {
    return localStorage.getItem(key) === "1";
  } catch {
    return false;
  }
}

export default function App() {
  const { conversations, agents, settings } = useApp();
  const [history, setHistory] = useState<{ stack: View[]; index: number }>({
    stack: [{ page: "chat", conversationId: null }],
    index: 0,
  });
  const view = history.stack[history.index];
  const [collapsed, setCollapsed] = useState(() => readFlag("sidebarCollapsed"));
  // The Session panel (context, connectors, outputs, background tasks) stays open across chats.
  const [sessionOpen, setSessionOpen] = useState(() => readFlag("sessionOpen"));
  const toggleSession = useCallback(() => setSessionOpen((o) => !o), []);

  const navigate = useCallback((v: View) => {
    setHistory((h) => {
      const cur = h.stack[h.index];
      if (JSON.stringify(cur) === JSON.stringify(v)) return h;
      const stack = [...h.stack.slice(0, h.index + 1), v].slice(-100);
      return { stack, index: stack.length - 1 };
    });
  }, []);
  // A brand-new chat getting its id replaces the "new chat" entry rather than adding one.
  const replace = useCallback((v: View) => {
    setHistory((h) => ({ stack: h.stack.map((x, i) => (i === h.index ? v : x)), index: h.index }));
  }, []);
  const back = useCallback(() => setHistory((h) => ({ ...h, index: Math.max(0, h.index - 1) })), []);
  const forward = useCallback(
    () => setHistory((h) => ({ ...h, index: Math.min(h.stack.length - 1, h.index + 1) })),
    [],
  );

  useEffect(() => {
    try {
      localStorage.setItem("sidebarCollapsed", collapsed ? "1" : "0");
      localStorage.setItem("sessionOpen", sessionOpen ? "1" : "0");
    } catch {
      /* storage unavailable: the preference just won't persist */
    }
  }, [collapsed, sessionOpen]);

  // Keyboard: Ctrl+B sidebar, Ctrl+N new chat, Alt+Left/Right history. Mouse back/forward buttons too.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const k = e.key.toLowerCase();
      if ((e.ctrlKey || e.metaKey) && k === "b") {
        e.preventDefault();
        setCollapsed((c) => !c);
      } else if ((e.ctrlKey || e.metaKey) && k === "n") {
        e.preventDefault();
        navigate({ page: "chat", conversationId: null });
      } else if ((e.altKey && e.key === "ArrowLeft") || (e.metaKey && e.key === "[")) {
        e.preventDefault();
        back();
      } else if ((e.altKey && e.key === "ArrowRight") || (e.metaKey && e.key === "]")) {
        e.preventDefault();
        forward();
      }
    };
    const onMouse = (e: MouseEvent) => {
      if (e.button === 3) back();
      if (e.button === 4) forward();
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("mouseup", onMouse);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("mouseup", onMouse);
    };
  }, [navigate, back, forward]);

  // Which part of the Chat / Code / Research switch an agent belongs to, judged by its tools.
  const surfaceOf = (id: string | undefined): Surface => {
    // The built-in agents have their own place (the Assistant can search the web too, but it's Chat).
    const builtIn = (Object.keys(SURFACE_AGENT) as Surface[]).find((s) => SURFACE_AGENT[s] === id);
    if (builtIn) return builtIn;
    const a = agents.find((x) => x.id === id);
    if (a && (a.tools.includes("files") || a.tools.includes("shell"))) return "code";
    if (a && a.tools.includes("web")) return "research";
    return "chat";
  };
  let surface: Surface | null = null;
  if (view.page === "chat") {
    const agentId = view.conversationId
      ? conversations.find((c) => c.id === view.conversationId)?.agentId
      : (view.agentId ?? defaultAgentId(agents, settings));
    surface = surfaceOf(agentId);
  }

  const chooseSurface = (s: Surface) => {
    const wanted = SURFACE_AGENT[s];
    const agentId = agents.some((a) => a.id === wanted) ? wanted : agents.find((a) => surfaceOf(a.id) === s)?.id;
    navigate({ page: "chat", conversationId: null, agentId });
  };

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <TitleBar
        canBack={history.index > 0}
        canForward={history.index < history.stack.length - 1}
        onBack={back}
        onForward={forward}
        onToggleSidebar={() => setCollapsed((c) => !c)}
        onNavigate={navigate}
        surface={surface}
        onSurface={chooseSurface}
        sessionOpen={view.page === "chat" ? sessionOpen : null}
        onToggleSession={() => {
          if (view.page !== "chat") navigate({ page: "chat", conversationId: null });
          setSessionOpen(view.page === "chat" ? !sessionOpen : true);
        }}
      />
      <div className="flex min-h-0 flex-1">
        <Sidebar view={view} onNavigate={navigate} collapsed={collapsed} />
        <main className="flex min-w-0 flex-1 flex-col">
          {view.page === "chat" && (
            <ChatPage
              key={view.conversationId ?? `new-${view.agentId ?? ""}`}
              conversationId={view.conversationId}
              initialAgentId={view.agentId}
              onCreated={(id) => replace({ page: "chat", conversationId: id })}
              onNavigate={navigate}
              sessionOpen={sessionOpen}
              onToggleSession={toggleSession}
            />
          )}
          {view.page === "models" && <ModelsPage />}
          {view.page === "images" && <ImagesPage />}
          {view.page === "agents" && <AgentsPage onNavigate={navigate} />}
          {view.page === "connectors" && <ConnectorsPage onNavigate={navigate} />}
          {view.page === "environment" && <EnvironmentPage />}
          {view.page === "settings" && <SettingsPage />}
        </main>
      </div>
    </div>
  );
}
