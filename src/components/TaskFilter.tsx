import clsx from "clsx";
import {
  AudioLines,
  Box,
  Boxes,
  Bot,
  Brain,
  Captions,
  ChartLine,
  Clapperboard,
  Crosshair,
  FileQuestion,
  FileSearch,
  FileText,
  Film,
  Fingerprint,
  GitCompare,
  Image,
  ImagePlus,
  Images,
  Languages,
  Layers,
  ListOrdered,
  type LucideIcon,
  MessageSquareText,
  Mic,
  Music,
  Network,
  PenLine,
  Scan,
  ScanSearch,
  Search,
  Shapes,
  SlidersHorizontal,
  Sparkles,
  Table,
  Tags,
  TextCursorInput,
  Video,
  Volume2,
  Wand2,
  Waves,
  X,
} from "lucide-react";
import { useState } from "react";

export interface HfTask {
  id: string; // Hugging Face pipeline tag
  label: string;
  icon: LucideIcon;
}

/** Hugging Face's task categories (pipeline tags), grouped as on huggingface.co/models. */
export const TASK_GROUPS: { name: string; tone: string; tasks: HfTask[] }[] = [
  {
    name: "Multimodal",
    tone: "text-orange-400",
    tasks: [
      { id: "audio-text-to-text", label: "Audio-Text-to-Text", icon: AudioLines },
      { id: "image-text-to-text", label: "Image-Text-to-Text", icon: MessageSquareText },
      { id: "image-text-to-image", label: "Image-Text-to-Image", icon: ImagePlus },
      { id: "image-text-to-video", label: "Image-Text-to-Video", icon: Clapperboard },
      { id: "visual-question-answering", label: "Visual Question Answering", icon: ScanSearch },
      { id: "document-question-answering", label: "Document Question Answering", icon: FileQuestion },
      { id: "video-text-to-text", label: "Video-Text-to-Text", icon: Captions },
      { id: "visual-document-retrieval", label: "Visual Document Retrieval", icon: FileSearch },
      { id: "any-to-any", label: "Any-to-Any", icon: Sparkles },
    ],
  },
  {
    name: "Computer Vision",
    tone: "text-sky-400",
    tasks: [
      { id: "depth-estimation", label: "Depth Estimation", icon: Layers },
      { id: "image-classification", label: "Image Classification", icon: Tags },
      { id: "object-detection", label: "Object Detection", icon: Scan },
      { id: "image-segmentation", label: "Image Segmentation", icon: Shapes },
      { id: "text-to-image", label: "Text-to-Image", icon: Wand2 },
      { id: "image-to-text", label: "Image-to-Text", icon: FileText },
      { id: "image-to-image", label: "Image-to-Image", icon: Images },
      { id: "image-to-video", label: "Image-to-Video", icon: Film },
      { id: "unconditional-image-generation", label: "Unconditional Image Generation", icon: Image },
      { id: "video-classification", label: "Video Classification", icon: Video },
      { id: "text-to-video", label: "Text-to-Video", icon: Clapperboard },
      { id: "zero-shot-image-classification", label: "Zero-Shot Image Classification", icon: Tags },
      { id: "mask-generation", label: "Mask Generation", icon: Shapes },
      { id: "zero-shot-object-detection", label: "Zero-Shot Object Detection", icon: Scan },
      { id: "text-to-3d", label: "Text-to-3D", icon: Box },
      { id: "image-to-3d", label: "Image-to-3D", icon: Boxes },
      { id: "image-feature-extraction", label: "Image Feature Extraction", icon: Fingerprint },
      { id: "keypoint-detection", label: "Keypoint Detection", icon: Crosshair },
      { id: "video-to-video", label: "Video-to-Video", icon: Film },
    ],
  },
  {
    name: "Natural Language Processing",
    tone: "text-rose-400",
    tasks: [
      { id: "text-classification", label: "Text Classification", icon: Tags },
      { id: "token-classification", label: "Token Classification", icon: TextCursorInput },
      { id: "table-question-answering", label: "Table Question Answering", icon: Table },
      { id: "question-answering", label: "Question Answering", icon: FileQuestion },
      { id: "zero-shot-classification", label: "Zero-Shot Classification", icon: Tags },
      { id: "translation", label: "Translation", icon: Languages },
      { id: "summarization", label: "Summarization", icon: FileText },
      { id: "feature-extraction", label: "Feature Extraction", icon: Fingerprint },
      { id: "text-generation", label: "Text Generation", icon: PenLine },
      { id: "fill-mask", label: "Fill-Mask", icon: TextCursorInput },
      { id: "sentence-similarity", label: "Sentence Similarity", icon: GitCompare },
      { id: "text-ranking", label: "Text Ranking", icon: ListOrdered },
    ],
  },
  {
    name: "Audio",
    tone: "text-emerald-400",
    tasks: [
      { id: "text-to-speech", label: "Text-to-Speech", icon: Volume2 },
      { id: "text-to-audio", label: "Text-to-Audio", icon: Music },
      { id: "automatic-speech-recognition", label: "Automatic Speech Recognition", icon: Mic },
      { id: "audio-to-audio", label: "Audio-to-Audio", icon: AudioLines },
      { id: "audio-classification", label: "Audio Classification", icon: Music },
      { id: "voice-activity-detection", label: "Voice Activity Detection", icon: Waves },
    ],
  },
  {
    name: "Tabular",
    tone: "text-blue-400",
    tasks: [
      { id: "tabular-classification", label: "Tabular Classification", icon: Table },
      { id: "tabular-regression", label: "Tabular Regression", icon: ChartLine },
      { id: "time-series-forecasting", label: "Time Series Forecasting", icon: ChartLine },
    ],
  },
  {
    name: "Reinforcement Learning",
    tone: "text-amber-400",
    tasks: [
      { id: "reinforcement-learning", label: "Reinforcement Learning", icon: Brain },
      { id: "robotics", label: "Robotics", icon: Bot },
    ],
  },
  {
    name: "Other",
    tone: "text-violet-400",
    tasks: [{ id: "graph-ml", label: "Graph Machine Learning", icon: Network }],
  },
];

/** Tasks whose models AlienLink's chat can load (llama.cpp text and vision chat models). */
export const CHAT_TASKS = new Set(["text-generation", "image-text-to-text"]);

export function taskInfo(id: string | null | undefined) {
  for (const g of TASK_GROUPS) {
    const t = g.tasks.find((t) => t.id === id);
    if (t) return { ...t, tone: g.tone };
  }
  return null;
}

/** The task panel: every Hugging Face task as a chip, grouped, with a name filter. */
export function TaskPicker({ value, onPick }: { value: string | null; onPick: (id: string | null) => void }) {
  const [filter, setFilter] = useState("");
  const f = filter.trim().toLowerCase();
  const groups = TASK_GROUPS.map((g) => ({ ...g, tasks: g.tasks.filter((t) => t.label.toLowerCase().includes(f)) })).filter(
    (g) => g.tasks.length > 0,
  );
  return (
    <div className="space-y-4 rounded-xl border border-line bg-panel p-4">
      <div className="relative">
        <Search size={14} className="pointer-events-none absolute left-3 top-2.5 text-faint" />
        <input
          autoFocus
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          placeholder="Filter tasks by name"
          className="w-full rounded-lg border border-line bg-bg py-2 pl-8 pr-3 text-sm outline-none placeholder:text-faint focus:border-accent"
        />
      </div>
      {groups.map((g) => (
        <div key={g.name}>
          <div className="mb-2 text-xs font-medium text-muted">{g.name}</div>
          <div className="flex flex-wrap gap-1.5">
            {g.tasks.map((t) => {
              const Icon = t.icon;
              const on = value === t.id;
              return (
                <button
                  key={t.id}
                  onClick={() => onPick(on ? null : t.id)}
                  title={CHAT_TASKS.has(t.id) ? "AlienLink's chat can run these models" : undefined}
                  className={clsx(
                    "flex items-center gap-2 rounded-lg border px-2.5 py-1.5 text-sm",
                    on ? "border-accent bg-accent/10 text-ink" : "border-line bg-raised text-ink hover:bg-hover",
                  )}
                >
                  <Icon size={14} className={g.tone} />
                  {t.label}
                  {CHAT_TASKS.has(t.id) && <span className="h-1.5 w-1.5 rounded-full bg-accent" />}
                </button>
              );
            })}
          </div>
        </div>
      ))}
      {groups.length === 0 && <p className="text-sm text-muted">No task matches "{filter}".</p>}
      <p className="flex items-center gap-1.5 text-xs text-faint">
        <span className="h-1.5 w-1.5 rounded-full bg-accent" /> AlienLink's chat can run these. Models for other tasks may
        download but won't load for chat.
      </p>
    </div>
  );
}

/** The chosen task, shown next to the search box. */
export function TaskChip({ id, onClear }: { id: string; onClear: () => void }) {
  const t = taskInfo(id);
  if (!t) return null;
  const Icon = t.icon;
  return (
    <span className="flex items-center gap-1.5 rounded-lg border border-accent/50 bg-accent/10 px-2.5 py-1 text-sm">
      <Icon size={14} className={t.tone} />
      {t.label}
      <button onClick={onClear} className="text-muted hover:text-ink" aria-label="Clear task">
        <X size={13} />
      </button>
    </span>
  );
}

export { SlidersHorizontal as TasksIcon };
