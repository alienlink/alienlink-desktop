/** True in the macOS build (WKWebView reports "Macintosh"). */
export const isMac = typeof navigator !== "undefined" && /Mac/i.test(navigator.userAgent);

/** Shows a shortcut the way the platform writes it: "Ctrl+N" on Windows, "⌘N" on macOS. */
export function shortcut(keys: string): string {
  return isMac ? keys.replace(/Ctrl\+/g, "⌘").replace(/Alt\+/g, "⌥").replace(/Shift\+/g, "⇧") : keys;
}
