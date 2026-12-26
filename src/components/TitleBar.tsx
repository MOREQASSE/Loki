import { useEffect, useState } from "react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { Copy, Minus, Square, X } from "lucide-react";
import LokiMark from "./LokiMark";

function tryGetWindow() {
  try {
    if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
      return getCurrentWindow();
    }
  } catch {
    /* non-Tauri browser preview */
  }
  return null;
}

/**
 * 32px custom chrome for the frameless main window.
 * Supports Tauri dragging via `data-tauri-drag-region` plus CSS
 * `-webkit-app-region: drag`. Right-hand controls explicitly opt out.
 */
export default function TitleBar() {
  const [maximized, setMaximized] = useState(false);

  useEffect(() => {
    const appWindow = tryGetWindow();
    if (!appWindow) return;
    let unlisten: (() => void) | undefined;
    void appWindow.isMaximized().then(setMaximized).catch(() => undefined);
    void appWindow
      .onResized(() => {
        void appWindow.isMaximized().then(setMaximized).catch(() => undefined);
      })
      .then((u) => {
        unlisten = u;
      })
      .catch(() => undefined);
    return () => {
      unlisten?.();
    };
  }, []);

  const run = (fn: (w: ReturnType<typeof getCurrentWindow>) => Promise<void>) => {
    const appWindow = tryGetWindow();
    if (!appWindow) return;
    void fn(appWindow).catch((e) => console.warn("[loki] window action failed", e));
  };

  return (
    <header className="titlebar" data-tauri-drag-region>
      <div className="titlebar-brand" data-tauri-drag-region>
        <LokiMark className="titlebar-mark" />
        <span className="titlebar-title" data-tauri-drag-region>
          Loki — Interview Copilot
        </span>
      </div>
      <div className="titlebar-controls">
        <button
          type="button"
          className="titlebar-btn"
          aria-label="Minimize window"
          title="Minimize"
          onClick={() => run((w) => w.minimize())}
        >
          <Minus size={13} strokeWidth={1.5} />
        </button>
        <button
          type="button"
          className="titlebar-btn"
          aria-label={maximized ? "Restore window" : "Maximize window"}
          title={maximized ? "Restore" : "Maximize"}
          onClick={() => run((w) => w.toggleMaximize())}
        >
          {maximized ? <Copy size={11} strokeWidth={1.5} /> : <Square size={10} strokeWidth={1.5} />}
        </button>
        <button
          type="button"
          className="titlebar-btn titlebar-close"
          aria-label="Close Loki"
          title="Close"
          onClick={() => run((w) => w.close())}
        >
          <X size={14} strokeWidth={1.5} />
        </button>
      </div>
    </header>
  );
}
