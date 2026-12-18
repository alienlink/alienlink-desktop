import { listen } from "@tauri-apps/api/event";
import clsx from "clsx";
import { AlertTriangle, Check, Gauge, Loader2, XCircle } from "lucide-react";
import { useEffect, useState } from "react";
import { api, errorText, type ArgNote, type ReplyStyle, type SamplingSettings, type Settings, type TuneStatus } from "../lib/api";
import { useApp } from "../lib/app-context";
import { modelLabel } from "../lib/format";
import { Button, Card, Field, Input, Select } from "./ui";

/**
 * "Find the fastest settings": measures the default model each way it can run on this computer
 * (GPU with two prompt batch sizes, CPU with a few thread counts) and keeps the fastest.
 * `onApplied` gets the saved settings, so the page shows them.
 */
export function FastestSettingsCard({ onApplied }: { onApplied: (s: Settings) => void }) {
  const { settings, engine } = useApp();
  const [status, setStatus] = useState<TuneStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.tuneStatus().then(setStatus);
    const un = listen<TuneStatus>("tune-progress", (e) => {
      setStatus(e.payload);
      if (!e.payload.running && e.payload.applied) api.getSettings().then(onApplied);
    });
    return () => {
      un.then((f) => f());
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const model = engine?.modelId ?? settings?.defaultModel ?? null;
  const running = status?.running ?? false;
  const start = async () => {
    setError(null);
    try {
      await api.tuneStart();
    } catch (e) {
      setError(errorText(e));
    }
  };
  const tps = (n: number | null) => (n == null ? "—" : `${n < 10 ? n.toFixed(2) : n.toFixed(0)} tok/s`);

  return (
    <Card className="space-y-2.5 p-3">
      <div className="flex items-center gap-3">
        <Gauge size={16} className="shrink-0 text-accent" />
        <div className="min-w-0 flex-1">
          <div className="text-sm font-medium">Find the fastest settings</div>
          <p className="text-xs text-faint">
            Loads {model ? modelLabel(model) : "your default model"} on the GPU and on the CPU (all cores, and all but two)
            with the settings chats use, MTP included, and keeps whichever handles a typical agent step fastest: reading a
            2,000-token tool result, then writing 200 tokens. Takes a few minutes per way; the model unloads meanwhile and
            loads again after.
          </p>
        </div>
        {running ? (
          <Button size="sm" onClick={() => api.tuneCancel()}>
            Stop
          </Button>
        ) : (
          <Button size="sm" variant="primary" disabled={!model} onClick={start}>
            Find them
          </Button>
        )}
      </div>
      {(running || status?.step) && status && (
        <p className="flex items-center gap-1.5 text-xs text-muted">
          {running && <Loader2 size={12} className="animate-spin" />}
          {status.step}
          {status.with && <span className="text-faint">(tested {status.with})</span>}
        </p>
      )}
      {status && status.runs.length > 0 && (
        <table className="w-full text-xs">
          <thead className="text-faint">
            <tr>
              <th className="py-1 text-left font-normal">Way of running</th>
              <th className="py-1 text-right font-normal">Reads prompts</th>
              <th className="py-1 text-right font-normal">Writes</th>
              <th className="w-6" />
            </tr>
          </thead>
          <tbody>
            {status.runs.map((r) => (
              <tr key={r.label} className={clsx("border-t border-line", r.chosen ? "text-accent" : "text-muted")}>
                <td className="py-1">{r.label}</td>
                <td className="py-1 text-right tabular-nums">{tps(r.readTps)}</td>
                <td className="py-1 text-right tabular-nums">{tps(r.writeTps)}</td>
                <td className="py-1 text-right">{r.chosen && <Check size={12} className="ml-auto" />}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {status?.applied && !running && <p className="text-xs text-accent">{status.applied}</p>}
      {(error || status?.error) && <p className="text-xs text-danger">{error ?? status?.error}</p>}
    </Card>
  );
}

type Set = (patch: Partial<Settings>) => void;

/** Reply styles. `values` (temperature, top-p, top-k, min-p) must match `preset_values` in agent.rs. */
const REPLY_STYLES: { id: ReplyStyle; label: string; hint: string; values?: [number, number, number, number] }[] = [
  {
    id: "agent",
    label: "Each agent's temperature (default)",
    hint: "Uses the temperature set for each agent on the Agents page (Coder 0.2, Researcher 0.4, Assistant 0.7). The rest is as the model recommends.",
  },
  {
    id: "model",
    label: "Model's recommended",
    hint: "What the model's maker recommends for it, stored in the model file. A model without recommendations uses the agent's temperature.",
  },
  { id: "precise", label: "Precise", hint: "Coding, facts and tool use: steady and repeatable.", values: [0.2, 0.9, 20, 0.05] },
  { id: "balanced", label: "Balanced", hint: "Everyday chat.", values: [0.7, 0.95, 40, 0.05] },
  { id: "creative", label: "Creative", hint: "Brainstorming and writing: more varied.", values: [1.0, 0.95, 64, 0.05] },
  { id: "custom", label: "Custom", hint: "Set each value yourself." },
];

/** Custom values: what each does, in plain words. */
const SAMPLING_FIELDS: {
  key: keyof Omit<SamplingSettings, "preset">;
  label: string;
  min: number;
  max: number;
  step: number;
  hint: string;
}[] = [
  { key: "temperature", label: "Temperature", min: 0, max: 2, step: 0.05, hint: "Higher is more varied, lower more predictable." },
  { key: "topP", label: "Top-p", min: 0, max: 1, step: 0.01, hint: "Picks only from the likeliest words that together make up this share. 1 is off." },
  { key: "topK", label: "Top-k", min: 0, max: 200, step: 1, hint: "Picks only from this many of the likeliest words. 0 is off." },
  { key: "minP", label: "Min-p", min: 0, max: 1, step: 0.01, hint: "Leaves out words less likely than this share of the likeliest one. 0 is off." },
  {
    key: "repeatPenalty",
    label: "Repeat penalty",
    min: 1,
    max: 2,
    step: 0.01,
    hint: "Discourages repeating the same words. 1 is off. Can hurt code, which repeats on purpose.",
  },
  {
    key: "presencePenalty",
    label: "Presence penalty",
    min: 0,
    max: 2,
    step: 0.1,
    hint: "Discourages coming back to the same words and topics. Qwen suggests up to 1.5 when a model repeats itself. 0 is off.",
  },
];

const fmt = (n: number) => String(Math.round(n * 1000) / 1000);

/** Reply style: the sampling values sent with every request. Applies to the next reply. */
export function ReplyStyleCard({ draft, set }: { draft: Settings; set: Set }) {
  const { localModels, engine } = useApp();
  const s = draft.sampling;
  const style = REPLY_STYLES.find((r) => r.id === s.preset) ?? REPLY_STYLES[0];
  const patch = (p: Partial<SamplingSettings>) => set({ sampling: { ...s, ...p } });
  // The model replies come from: the loaded one, else the default.
  const ref = localModels.find((m) => m.id === (engine?.modelId ?? draft.defaultModel));
  const rec = ref?.sampling ?? null;
  const recText = rec
    ? [
        rec.temperature != null && `temperature ${fmt(rec.temperature)}`,
        rec.topP != null && `top-p ${fmt(rec.topP)}`,
        rec.topK != null && `top-k ${rec.topK}`,
        rec.minP != null && `min-p ${fmt(rec.minP)}`,
        rec.repeatPenalty != null && `repeat penalty ${fmt(rec.repeatPenalty)}`,
      ]
        .filter(Boolean)
        .join(" · ")
    : null;
  // The temperature this style uses, to warn when it's far below what the model's maker recommends.
  const temp = style.values?.[0] ?? (s.preset === "custom" ? s.temperature : null);
  const tooCold = temp != null && rec?.temperature != null && rec.temperature >= 0.6 && temp < 0.5;

  return (
    <Card className="space-y-3 p-3">
      <Field label="Reply style" hint={style.hint}>
        <Select value={style.id} onChange={(e) => patch({ preset: e.target.value as ReplyStyle })}>
          {REPLY_STYLES.map((r) => (
            <option key={r.id} value={r.id}>
              {r.label}
              {r.values ? ` (temperature ${fmt(r.values[0])})` : ""}
            </option>
          ))}
        </Select>
      </Field>
      {style.values && (
        <p className="text-xs text-muted">
          Temperature {fmt(style.values[0])} · top-p {fmt(style.values[1])} · top-k {style.values[2]} · min-p {fmt(style.values[3])}
        </p>
      )}
      {ref && (
        <p className="text-xs text-faint">
          {recText ? `${modelLabel(ref.id)} recommends: ${recText}.` : `${modelLabel(ref.id)} doesn't recommend any values.`}
        </p>
      )}
      {tooCold && (
        <p className="flex items-start gap-1.5 text-xs text-warn">
          <AlertTriangle size={13} className="mt-px shrink-0" />
          Its maker recommends temperature {fmt(rec!.temperature!)}. Much lower values can make thinking models repeat
          themselves.
        </p>
      )}
      {s.preset === "custom" && (
        <div className="grid grid-cols-2 gap-x-5 gap-y-3 pt-1">
          {SAMPLING_FIELDS.map((f) => (
            <Field key={f.key} label={`${f.label}: ${fmt(s[f.key])}`} hint={f.hint}>
              <input
                type="range"
                min={f.min}
                max={f.max}
                step={f.step}
                value={s[f.key]}
                onChange={(e) => patch({ [f.key]: Number(e.target.value) })}
                className="w-full accent-[var(--color-accent)]"
              />
            </Field>
          ))}
        </div>
      )}
      <p className="text-xs text-faint">Used from the next reply on; the model doesn't need to reload.</p>
    </Card>
  );
}

/** Flash attention and prompt batch size, as choices instead of llama-server options. */
export function EngineTuning({ draft, set }: { draft: Settings; set: Set }) {
  return (
    <>
      <Field
        label="Flash attention"
        hint="A faster way to work through the context that uses less memory. Off also turns off Compact context memory, which needs it."
      >
        <Select value={draft.flashAttn} onChange={(e) => set({ flashAttn: e.target.value as Settings["flashAttn"] })}>
          <option value="auto">Auto (llama.cpp decides)</option>
          <option value="on">On</option>
          <option value="off">Off</option>
        </Select>
      </Field>
      <Field
        label="Prompt batch size"
        hint="How much of a prompt the GPU reads at once. Bigger can make a chat's first reply start sooner on a GPU, and uses more GPU memory."
      >
        <Select value={draft.promptBatch} onChange={(e) => set({ promptBatch: Number(e.target.value) })}>
          <option value={0}>Default (512)</option>
          <option value={1024}>1024</option>
          <option value={2048}>2048</option>
        </Select>
      </Field>
    </>
  );
}

/** Useful llama-server options, for the "Add an option" list. Checked against the installed build. */
const COMMON_OPTIONS: { args: string; label: string; hint: string }[] = [
  {
    args: "--prio 2",
    label: "Higher priority",
    hint: "The computer favours the engine over other apps, so replies slow down less while you work in them.",
  },
  {
    args: "--cache-reuse 256",
    label: "Reuse cached text",
    hint: "Keeps more of a long chat's already-read text when older messages get shortened, so replies start sooner.",
  },
  { args: "--no-warmup", label: "Skip the warm-up", hint: "Loads a model a little faster; its first reply is a little slower." },
];

/** The flag of an option ("--prio 2" → "--prio"). */
const flagOf = (args: string) => args.split(/\s+/)[0];

/** Extra llama-server arguments: pick common ones from a list, with live checks of what's typed. */
export function ExtraArgsField({ draft, set }: { draft: Settings; set: Set }) {
  const [notes, setNotes] = useState<ArgNote[]>([]);
  const [picked, setPicked] = useState("");
  const value = draft.extraArgs;
  // Checked against the installed engine shortly after typing stops.
  useEffect(() => {
    if (!value.trim()) {
      setNotes([]);
      return;
    }
    const t = setTimeout(() => {
      api.checkEngineArgs(value).then(setNotes, () => setNotes([]));
    }, 400);
    return () => clearTimeout(t);
  }, [value]);
  const present = new Set(value.split(/\s+/));
  const add = (args: string) => {
    if (!args || present.has(flagOf(args))) return;
    set({ extraArgs: `${value.trim()} ${args}`.trim() });
  };
  const option = COMMON_OPTIONS.find((o) => o.args === picked);

  return (
    <Field
      label="Other llama-server arguments"
      hint="For anything not covered above. Most people don't need any. Applies the next time a model loads."
    >
      <div className="space-y-2">
        <Select
          value={picked}
          onChange={(e) => {
            setPicked(e.target.value);
            add(e.target.value);
          }}
        >
          <option value="">Add an option…</option>
          {COMMON_OPTIONS.map((o) => (
            <option key={o.args} value={o.args} disabled={present.has(flagOf(o.args))}>
              {o.label} ({o.args})
            </option>
          ))}
        </Select>
        {option && <p className="text-xs text-faint">{option.hint}</p>}
        <Input
          className="font-mono text-xs"
          value={value}
          placeholder="e.g. --prio 2"
          onChange={(e) => {
            setPicked("");
            set({ extraArgs: e.target.value });
          }}
        />
        {notes.map((n) => (
          <p key={n.arg} className={clsx("flex items-start gap-1.5 text-xs", n.level === "error" ? "text-danger" : "text-warn")}>
            {n.level === "error" ? <XCircle size={13} className="mt-px shrink-0" /> : <AlertTriangle size={13} className="mt-px shrink-0" />}
            <span>
              <code className="font-mono">{n.arg}</code>: {n.message}
            </span>
          </p>
        ))}
      </div>
    </Field>
  );
}
