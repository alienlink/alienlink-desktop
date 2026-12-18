import { listen } from "@tauri-apps/api/event";
import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import {
  api,
  type Agent,
  type ConversationSummary,
  type DownloadProgress,
  type EngineStatus,
  type LocalModel,
  type Settings,
} from "./api";
import { useGlobalTurnVersion } from "./turns";

interface AppData {
  engine: EngineStatus | null;
  agents: Agent[];
  conversations: ConversationSummary[];
  localModels: LocalModel[];
  downloads: DownloadProgress[];
  settings: Settings | null;
  refreshAgents: () => Promise<void>;
  refreshConversations: () => Promise<void>;
  refreshModels: () => Promise<void>;
  refreshSettings: () => Promise<void>;
  refreshEngine: () => Promise<void>;
}

const Ctx = createContext<AppData | null>(null);

export function AppProvider({ children }: { children: ReactNode }) {
  const [engine, setEngine] = useState<EngineStatus | null>(null);
  const [agents, setAgents] = useState<Agent[]>([]);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [localModels, setLocalModels] = useState<LocalModel[]>([]);
  const [downloads, setDownloads] = useState<Record<string, DownloadProgress>>({});
  const [settings, setSettings] = useState<Settings | null>(null);
  const turnVersion = useGlobalTurnVersion();

  const refreshAgents = useCallback(async () => setAgents(await api.listAgents()), []);
  const refreshConversations = useCallback(async () => setConversations(await api.listConversations()), []);
  const refreshModels = useCallback(async () => setLocalModels(await api.listLocalModels()), []);
  const refreshSettings = useCallback(async () => setSettings(await api.getSettings()), []);
  const refreshEngine = useCallback(async () => setEngine(await api.engineStatus()), []);

  useEffect(() => {
    refreshAgents();
    refreshConversations();
    refreshModels();
    refreshSettings();
    refreshEngine();
    api.listDownloads().then((list) => setDownloads(Object.fromEntries(list.map((d) => [d.id, d]))));

    const unlisten = [
      listen<EngineStatus>("engine-status", (e) => setEngine(e.payload)),
      listen<DownloadProgress>("download-progress", (e) => {
        setDownloads((d) => ({ ...d, [e.payload.id]: e.payload }));
        if (e.payload.status === "done") {
          refreshModels();
          refreshSettings();
          refreshEngine();
        }
      }),
    ];
    // The engine can die on its own; poll occasionally so the UI notices.
    const timer = setInterval(refreshEngine, 5000);
    return () => {
      unlisten.forEach((p) => p.then((f) => f()));
      clearInterval(timer);
    };
  }, [refreshAgents, refreshConversations, refreshModels, refreshSettings, refreshEngine]);

  useEffect(() => {
    refreshConversations();
  }, [turnVersion, refreshConversations]);

  return (
    <Ctx.Provider
      value={{
        engine,
        agents,
        conversations,
        localModels,
        downloads: Object.values(downloads),
        settings,
        refreshAgents,
        refreshConversations,
        refreshModels,
        refreshSettings,
        refreshEngine,
      }}
    >
      {children}
    </Ctx.Provider>
  );
}

export function useApp(): AppData {
  const v = useContext(Ctx);
  if (!v) throw new Error("useApp outside AppProvider");
  return v;
}
