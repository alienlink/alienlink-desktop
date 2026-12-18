import { openUrl } from "@tauri-apps/plugin-opener";
import clsx from "clsx";
import { Check, ChevronRight, Copy } from "lucide-react";
import { memo, useState, type ComponentProps } from "react";
import ReactMarkdown from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";

/** Renders model output. Raw HTML is never rendered, and links open in the system browser. */
export const Markdown = memo(function Markdown({ text, streaming }: { text: string; streaming?: boolean }) {
  return (
    <div className={`md prose prose-sm max-w-none ${streaming ? "caret" : ""}`}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeHighlight]}
        components={{
          a: ({ href, children }) => (
            <a
              href={href}
              onClick={(e) => {
                e.preventDefault();
                if (href && /^https?:\/\//.test(href)) openUrl(href);
              }}
            >
              {children}
            </a>
          ),
          pre: CodeBlock,
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
});

// A hast node, as much of it as a code block needs.
type Hast = { type: string; value?: string; tagName?: string; properties?: { className?: unknown }; children?: Hast[] };

function textOf(n: Hast | undefined): string {
  if (!n) return "";
  if (n.type === "text") return n.value ?? "";
  return (n.children ?? []).map(textOf).join("");
}

/** Blocks longer than this fold to one line: a few-line command stays readable as it is. */
const FOLD_OVER = 3;

/**
 * A code block in a reply. Long ones (a whole script or page the agent wrote) fold to one line
 * with the language and length; click to read it. Copy works either way.
 */
function CodeBlock({ node, children, ...rest }: ComponentProps<"pre"> & { node?: Hast }) {
  const code = node?.children?.find((c) => c.tagName === "code");
  const text = textOf(code).replace(/\n$/, "");
  const classes = code?.properties?.className;
  const lang = (Array.isArray(classes) ? classes : [])
    .map(String)
    .find((c) => c.startsWith("language-"))
    ?.slice("language-".length);
  const lines = text ? text.split("\n").length : 0;
  const foldable = lines > FOLD_OVER;
  const [open, setOpen] = useState(false);
  const [copied, setCopied] = useState(false);

  if (!foldable) return <pre {...rest}>{children}</pre>;

  const copy = async () => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="not-prose my-3 overflow-hidden rounded-lg border border-line bg-panel">
      <div className="flex items-center">
        <button
          onClick={() => setOpen(!open)}
          className="flex min-w-0 flex-1 items-center gap-2 px-3 py-2 text-left text-xs text-muted hover:text-ink"
          title={open ? "Hide the code" : "Show the code"}
        >
          <ChevronRight size={14} className={clsx("shrink-0 transition-transform", open && "rotate-90")} />
          <span className="font-mono text-ink">{lang || "code"}</span>
          <span className="text-faint">
            · {lines} lines
          </span>
        </button>
        <button onClick={copy} className="flex items-center gap-1 px-3 py-2 text-xs text-faint hover:text-ink" title="Copy the code">
          {copied ? <Check size={13} className="text-accent" /> : <Copy size={13} />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      {open && (
        <pre {...rest} className={clsx(rest.className, "!m-0 !rounded-none !border-0 !border-t !border-line")}>
          {children}
        </pre>
      )}
    </div>
  );
}
