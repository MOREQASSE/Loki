import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { LogicalSize, getCurrentWindow } from "@tauri-apps/api/window";
import { invoke } from "@tauri-apps/api/core";
import {
  AlertTriangle, ArrowLeft, ArrowUpRight, Check, ChevronDown, ChevronUp, Copy, Languages, LoaderCircle,
  Mic, Minus, PanelRight, Pause, Play, RefreshCw, ScrollText, Sparkles, Square, Trash2, X,
} from "lucide-react";
import { api, formatTime } from "./lib/api";
import LokiMark from "./components/LokiMark";
import Markdown from "./components/Markdown";
import ModelTag, { type ModelTagIconName } from "./components/ModelTag";
import Waveform from "./components/Waveform";
import { ModeIcon } from "./components/ModeIcon";
import { SourceGlyph } from "./components/SourceGlyph";
import {
  ALL_WHISPER_MODELS, DEFAULT_LOCAL_MODELS, WHISPER_MODELS, audioSourceShort, humanizeSttDetail,
  modelOption, normalizeSttLanguage, sttLanguageLabel, sttLanguageShort,
} from "./lib/logic";
import {
  DEFAULT_MODES, DEFAULT_SHORTCUTS,
  type AppState, type AudioSource, type LanguageChangedMsg, type Mode, type OverlaySettingsMsg,
  type QaEntry, type Settings, type Shortcuts, type SttAvailabilityMsg, type SttLanguage,
  type SttStatus, type TranscriptEntry, type TranscriptLineMsg,
} from "./lib/types";

const SIZES: Record<string, { width: number; height: number }> = {
  s: { width: 420, height: 260 },
  m: { width: 540, height: 330 },
  l: { width: 640, height: 420 },
  xl: { width: 720, height: 500 },
  full: { width: 960, height: 640 },
};
const COLLAPSED_SIZE = { width: 280, height: 44 };
const SIDE_CLOSE_DELAY_MS = 170;
const MAX_TRANSCRIPT_ENTRIES = 200;

/** Single-line truncated transcript snippet for the panel list. */
function truncateTranscript(text: string, max = 104): string {
  const clean = text.replace(/\s+/g, " ").trim();
  return clean.length > max ? `${clean.slice(0, max - 1).trimEnd()}…` : clean;
}

const FOLLOW_UPS: Array<{ label: string; instruction: string }> = [
  { label: "Go deeper", instruction: "expand it with more specific detail" },
  { label: "Shorter", instruction: "cut it to about half the length, keeping the key point" },
  { label: "Give an example", instruction: "add one concrete example or illustration" },
];

const DEFAULT_LOCAL_STT = DEFAULT_LOCAL_MODELS.en;
const DEFAULT_GROQ_STT = "whisper-large-v3-turbo";
const GROQ_STT_META: { name: string; tag: string; tagIcon: ModelTagIconName } = {
  name: "Groq Whisper",
  tag: "Api",
  tagIcon: "api",
};

export default function Overlay() {
  const [opacity, setOpacity] = useState(80);
  const [preset, setPreset] = useState("semi");
  const [clickThrough, setClickThrough] = useState(false);
  const [mode, setMode] = useState("interview");
  const [audioSource, setAudioSource] = useState<AudioSource>("both");
  const [modes, setModes] = useState<Mode[]>(DEFAULT_MODES);
  const [shortcuts, setShortcuts] = useState<Shortcuts>(DEFAULT_SHORTCUTS);
  const [transcript, setTranscript] = useState<TranscriptEntry[]>([]);
  const [peekOpen, setPeekOpen] = useState(false);
  const [panelPinned, setPanelPinned] = useState(false);
  const [viewEntryId, setViewEntryId] = useState<string | null>(null);
  const [detailLocked, setDetailLocked] = useState(false);
  const sideCloseTimer = useRef<number | undefined>(undefined);
  const sideWrapRef = useRef<HTMLDivElement | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);
  const tpBodyRef = useRef<HTMLDivElement | null>(null);
  const [tpScrollable, setTpScrollable] = useState(false);
  const [ovSize, setOvSize] = useState("m");
  const [entry, setEntry] = useState<QaEntry | null>(null);
  const [pending, setPending] = useState("");
  const [collapsed, setCollapsed] = useState(false);
  const [listening, setListening] = useState(false);
  const [paused, setPaused] = useState(false);
  const [toast, setToast] = useState<{ msg: string; err?: boolean } | null>(null);
  const [copied, setCopied] = useState(false);
  const [level, setLevel] = useState(0);
  const [speech, setSpeech] = useState(false);
  const [busy, setBusy] = useState(false);
  const [stt, setStt] = useState<SttStatus | null>(null);
  const [refining, setRefining] = useState(false);
  const [sttEngine, setSttEngine] = useState("local");
  const [sttLanguage, setSttLanguage] = useState<SttLanguage>("en");
  const [autoDetectLanguage, setAutoDetectLanguage] = useState(false);
  const [sttLocalModel, setSttLocalModel] = useState(DEFAULT_LOCAL_STT);
  const [sttApiModel, setSttApiModel] = useState(DEFAULT_GROQ_STT);
  const [localReady, setLocalReady] = useState<Record<string, boolean>>({});
  const [hasGroqKey, setHasGroqKey] = useState(false);
  const [switchingStt, setSwitchingStt] = useState(false);
  const [cyclingLanguage, setCyclingLanguage] = useState(false);
  const [sttMenuOpen, setSttMenuOpen] = useState(false);
  const sttMenuOpenRef = useRef(false);
  const sttMenuWrapRef = useRef<HTMLDivElement | null>(null);
  const sttMenuTriggerRef = useRef<HTMLButtonElement | null>(null);
  const [switchError, setSwitchError] = useState("");
  const [notice, setNotice] = useState("");
  const saveTimer = useRef<number | undefined>(undefined);
  const noticeTimer = useRef<number | undefined>(undefined);
  const toastTimer = useRef<number | undefined>(undefined);

  useEffect(() => {
    sttMenuOpenRef.current = sttMenuOpen;
  }, [sttMenuOpen]);

  const flashToast = useCallback((msg: string, err = false) => {
    setToast({ msg, err });
    window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 3600);
  }, []);

  const hide = useCallback(async () => {
    try { await getCurrentWindow().hide(); } catch (e) { console.warn("[loki] hide failed", e); }
  }, []);

  const applyStt = useCallback((st: SttStatus) => {
    setStt(st);
    if (st.engine === "groq" || st.engine === "local") setSttEngine(st.engine);
    if (st.language === "en" || st.language === "fr") setSttLanguage(st.language);
    if (st.model) {
      if (st.engine === "groq") setSttApiModel(st.model);
      else setSttLocalModel(st.model);
      if (st.engine === "local" && st.state === "ready") {
        setLocalReady((prev) => ({ ...prev, [st.model]: true }));
      } else if (st.engine === "local" && st.state === "needs_model") {
        setLocalReady((prev) => ({ ...prev, [st.model]: false }));
      }
    }
    // A recovery (retry/switch/next successful transcription) supersedes the
    // transient "Transcription failed" notice.
    if (st.state === "ready" || st.state === "loading") setNotice("");
  }, []);

  const refreshLocalModels = useCallback(async () => {
    try {
      const pairs = await Promise.all(
        ALL_WHISPER_MODELS.map(async (m) => {
          try {
            const st = await api.getModelStatus(m.file);
            return [m.file, st.ready] as [string, boolean];
          } catch {
            return [m.file, false] as [string, boolean];
          }
        }),
      );
      const next: Record<string, boolean> = {};
      for (const [file, ready] of pairs) next[file] = ready;
      setLocalReady(next);
    } catch { /* keep last known availability */ }
  }, []);

  const persistSettings = useCallback(async (patch: Partial<Settings>) => {
    try {
      const fresh = await api.loadState();
      await api.saveSettings({ ...fresh.settings, ...patch });
    } catch (e) { console.warn("[loki] persist overlay settings failed", e); }
  }, []);

  useEffect(() => {
    let mounted = true;
    invoke<AppState>("load_state")
      .then((s) => {
        if (!mounted) return;
        setOpacity(s.settings.overlay_opacity);
        setPreset(s.settings.overlay_preset);
        setClickThrough(s.settings.click_through);
        setMode(s.settings.overlay_mode || "interview");
        setOvSize(s.settings.overlay_size || "m");
        setAudioSource(s.settings.audio_source === "mic" || s.settings.audio_source === "system"
          ? s.settings.audio_source
          : "both");
        setListening(!!s.is_listening);
        setPaused(!!s.is_paused);
        const lang = normalizeSttLanguage(s.settings.active_language);
        const activeModel = s.settings.local_model
          || (lang === "fr" ? s.settings.local_model_fr : s.settings.local_model_en)
          || DEFAULT_LOCAL_MODELS[lang];
        setSttEngine(s.settings.stt_engine === "groq" ? "groq" : "local");
        setSttLanguage(lang);
        setAutoDetectLanguage(!!s.settings.auto_detect_language);
        setSttLocalModel(activeModel);
        setSttApiModel(s.settings.stt_model || DEFAULT_GROQ_STT);
        setHasGroqKey(!!s.settings.has_groq_key);
        setLocalReady((prev) => ({
          ...prev,
          [activeModel]: !!s.settings.local_model_ready,
        }));
      })
      .catch(() => undefined);
    void refreshLocalModels();
    api.getSttStatus()
      .then((st) => { if (mounted) applyStt(st); })
      .catch(() => undefined);
    api.getModes()
      .then((m) => { if (mounted && Array.isArray(m)) setModes(m); })
      .catch(() => undefined);
    api.getShortcuts()
      .then((sc) => { if (mounted && sc) setShortcuts({ ...DEFAULT_SHORTCUTS, ...sc }); })
      .catch(() => undefined);
    api.getTranscript()
      .then((t) => { if (mounted && Array.isArray(t)) setTranscript(t); })
      .catch(() => undefined);

    const onFocus = () => {
      void refreshLocalModels();
      api.loadState()
        .then((s) => {
          const lang = normalizeSttLanguage(s.settings.active_language);
          setHasGroqKey(!!s.settings.has_groq_key);
          setSttLanguage(lang);
          setAutoDetectLanguage(!!s.settings.auto_detect_language);
          if (s.settings.stt_engine === "local") {
            setSttLocalModel(s.settings.local_model
              || (lang === "fr" ? s.settings.local_model_fr : s.settings.local_model_en)
              || DEFAULT_LOCAL_MODELS[lang]);
          } else {
            setSttApiModel(s.settings.stt_model || DEFAULT_GROQ_STT);
          }
        })
        .catch(() => undefined);
    };
    window.addEventListener("focus", onFocus);

    const unsubs: Array<() => void> = [];
    listen<OverlaySettingsMsg>("overlay-settings", (e) => {
      setOpacity(e.payload.opacity);
      setPreset(e.payload.preset);
      setClickThrough(e.payload.click_through);
      if (e.payload.mode) setMode(e.payload.mode);
      if (e.payload.size) setOvSize(e.payload.size);
      if (e.payload.audio_source) setAudioSource(e.payload.audio_source);
    }).then((u) => unsubs.push(u)).catch(() => undefined);

    listen<{ modes: Mode[] }>("modes-changed", (e) => {
      if (Array.isArray(e.payload?.modes)) setModes(e.payload.modes);
    }).then((u) => unsubs.push(u)).catch(() => undefined);

    listen<{ shortcuts: Shortcuts }>("shortcuts-changed", (e) => {
      if (e.payload?.shortcuts) setShortcuts({ ...DEFAULT_SHORTCUTS, ...e.payload.shortcuts });
    }).then((u) => unsubs.push(u)).catch(() => undefined);

    listen<{ message: string; error?: boolean }>("loki-toast", (e) => {
      if (!e.payload?.message) return;
      flashToast(e.payload.message, !!e.payload.error);
    }).then((u) => unsubs.push(u)).catch(() => undefined);

    listen<QaEntry>("copilot-answer", (e) => {
      setEntry(e.payload);
      setPending("");
      setCollapsed(false);
      setRefining(false);
    }).then((u) => unsubs.push(u)).catch(() => undefined);

    listen<TranscriptLineMsg>("copilot-transcript", (e) => {
      const p = e.payload;
      if (!p?.id) return;
      setTranscript((list) => {
        if (list.some((t) => t.id === p.id)) return list;
        const next: TranscriptEntry = {
          id: p.id,
          text: p.text,
          created_at: p.created_at,
          is_question: !!p.is_question,
          answer: null,
        };
        const appended = [...list, next];
        return appended.length > MAX_TRANSCRIPT_ENTRIES
          ? appended.slice(appended.length - MAX_TRANSCRIPT_ENTRIES)
          : appended;
      });
    }).then((u) => unsubs.push(u)).catch(() => undefined);

    listen<TranscriptEntry>("copilot-transcript-updated", (e) => {
      const updated = e.payload;
      if (!updated?.id) return;
      setTranscript((list) => list.map((t) => (t.id === updated.id ? updated : t)));
    }).then((u) => unsubs.push(u)).catch(() => undefined);

    listen("transcript-cleared", () => {
      setTranscript([]);
      setViewEntryId(null);
      setDetailLocked(false);
    }).then((u) => unsubs.push(u)).catch(() => undefined);

    listen<{ text: string }>("copilot-partial", (e) => {
      setPending(e.payload.text);
    }).then((u) => unsubs.push(u)).catch(() => undefined);

    listen<boolean>("listening-changed", (e) => {
      setListening(e.payload);
      if (!e.payload) {
        setPaused(false);
        setLevel(0);
        setSpeech(false);
        setBusy(false);
      }
    }).then((u) => unsubs.push(u)).catch(() => undefined);

    listen<boolean>("paused-changed", (e) => {
      setPaused(e.payload);
      if (e.payload) {
        setPending("");
        setLevel(0);
        setSpeech(false);
        setBusy(false);
      }
    }).then((u) => unsubs.push(u)).catch(() => undefined);

    listen<number>("audio-level", (e) => setLevel(Math.min(1, Math.max(0, e.payload))))
      .then((u) => unsubs.push(u)).catch(() => undefined);

    listen<{ speech: boolean; prob: number }>("vad-state", (e) => setSpeech(!!e.payload.speech))
      .then((u) => unsubs.push(u)).catch(() => undefined);

    listen<boolean>("stt-busy", (e) => setBusy(!!e.payload))
      .then((u) => unsubs.push(u)).catch(() => undefined);

    listen<SttStatus>("stt-status", (e) => applyStt(e.payload))
      .then((u) => unsubs.push(u)).catch(() => undefined);

    listen<SttAvailabilityMsg>("stt-availability", (e) => {
      const p = e.payload;
      setHasGroqKey(!!p.has_groq_key);
      if (p.local_ready) setLocalReady(p.local_ready);
      if (typeof p.auto_detect_language === "boolean") setAutoDetectLanguage(p.auto_detect_language);
      if (p.active_language === "en" || p.active_language === "fr") {
        const lang = p.active_language;
        setSttLanguage(lang);
        const activeModel = lang === "fr" ? p.local_model_fr : p.local_model_en;
        if (activeModel) setSttLocalModel(activeModel);
      }
    }).then((u) => unsubs.push(u)).catch(() => undefined);

    listen<LanguageChangedMsg>("language-changed", (e) => {
      const p = e.payload;
      if (!p) return;
      setSttLanguage(normalizeSttLanguage(p.language));
      setAutoDetectLanguage(!!p.auto_detect_language);
      if (p.local_model) setSttLocalModel(p.local_model);
      setSttMenuOpen(false);
    }).then((u) => unsubs.push(u)).catch(() => undefined);

    listen<string>("copilot-error", (e) => {
      // Only surface transcription/STT failures in the overlay; answer or
      // audio-device errors would mislabel the STT status banner.
      if (!e.payload.toLowerCase().startsWith("transcription")) return;
      setNotice(e.payload);
      window.clearTimeout(noticeTimer.current);
      noticeTimer.current = window.setTimeout(() => setNotice(""), 7000);
    }).then((u) => unsubs.push(u)).catch(() => undefined);

    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (sttMenuOpenRef.current) {
        setSttMenuOpen(false);
        sttMenuTriggerRef.current?.focus();
      } else {
        void hide();
      }
    };
    window.addEventListener("keydown", onKey);

    let unlistenMoved: (() => void) | undefined;
    getCurrentWindow()
      .onMoved(({ payload }) => {
        window.clearTimeout(saveTimer.current);
        saveTimer.current = window.setTimeout(() => {
          void api.saveOverlayPosition(Math.round(payload.x), Math.round(payload.y)).catch(() => undefined);
        }, 400);
      })
      .then((u) => { unlistenMoved = u; })
      .catch(() => undefined);

    return () => {
      mounted = false;
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("focus", onFocus);
      window.clearTimeout(noticeTimer.current);
      window.clearTimeout(toastTimer.current);
      window.clearTimeout(sideCloseTimer.current);
      unsubs.forEach((u) => u());
      unlistenMoved?.();
    };
  }, [hide, applyStt, refreshLocalModels, flashToast]);

  // Resize the real window when collapsing/expanding or changing size preset.
  useEffect(() => {
    const size = collapsed ? COLLAPSED_SIZE : (SIZES[ovSize] ?? SIZES.m);
    getCurrentWindow()
      .setSize(new LogicalSize(size.width, size.height))
      .catch((e) => console.warn("[loki] setSize failed", e));
  }, [collapsed, ovSize]);

  // STT model menu: close on outside click and focus the first option on open.
  useEffect(() => {
    if (!sttMenuOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (target && sttMenuWrapRef.current?.contains(target)) return;
      setSttMenuOpen(false);
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    return () => document.removeEventListener("pointerdown", onPointerDown, true);
  }, [sttMenuOpen]);

  useEffect(() => {
    if (!sttMenuOpen) return;
    const first = sttMenuWrapRef.current?.querySelector<HTMLButtonElement>(".stt-menu-item:not(:disabled)");
    first?.focus({ preventScroll: true });
  }, [sttMenuOpen]);

  // If a transcript line disappears while previewed, fall back to the list.
  useEffect(() => {
    if (viewEntryId && !transcript.some((t) => t.id === viewEntryId)) {
      setViewEntryId(null);
      setDetailLocked(false);
    }
  }, [transcript, viewEntryId]);

  // Closing the panel for good clears any locked/previewed answer.
  useEffect(() => {
    if (peekOpen || panelPinned) return;
    setViewEntryId(null);
    setDetailLocked(false);
  }, [peekOpen, panelPinned]);

  // Click-away: a locked answer returns to the transcript list first; the
  // next click outside closes the pinned panel.
  useEffect(() => {
    if (!panelPinned && !viewEntryId) return;
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (!target) return;
      if (sideWrapRef.current?.contains(target) || panelRef.current?.contains(target)) return;
      if (detailLocked && viewEntryId) {
        setViewEntryId(null);
        setDetailLocked(false);
        return;
      }
      setPanelPinned(false);
      setPeekOpen(false);
      setViewEntryId(null);
      setDetailLocked(false);
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    return () => document.removeEventListener("pointerdown", onPointerDown, true);
  }, [panelPinned, viewEntryId, detailLocked]);

  const openPeek = useCallback(() => {
    window.clearTimeout(sideCloseTimer.current);
    setPeekOpen(true);
  }, []);

  const cancelSideClose = useCallback(() => {
    window.clearTimeout(sideCloseTimer.current);
  }, []);

  const closePeekSoon = useCallback(() => {
    window.clearTimeout(sideCloseTimer.current);
    sideCloseTimer.current = window.setTimeout(() => setPeekOpen(false), SIDE_CLOSE_DELAY_MS);
  }, []);

  const closePanel = () => {
    cancelSideClose();
    setPanelPinned(false);
    setPeekOpen(false);
    setViewEntryId(null);
    setDetailLocked(false);
  };

  const togglePanelPinned = () => {
    if (panelPinned) closePanel();
    else {
      cancelSideClose();
      setPeekOpen(true);
      setPanelPinned(true);
    }
  };

  const previewEntry = (id: string) => {
    if (!detailLocked) setViewEntryId(id);
  };

  const lockEntry = (id: string) => {
    cancelSideClose();
    setViewEntryId(id);
    setDetailLocked(true);
    setPeekOpen(true);
    setPanelPinned(true);
  };

  const backToList = () => {
    setViewEntryId(null);
    setDetailLocked(false);
  };

  const clearTranscript = () => {
    setViewEntryId(null);
    setDetailLocked(false);
    void api.clearTranscript()
      .then(() => setTranscript([]))
      .catch(() => api.getTranscript().then(setTranscript).catch(() => undefined));
  };

  const onCardMouseDown = (e: React.MouseEvent) => {
    if ((e.target as HTMLElement).closest("button, a, input, textarea, select")) return;
    if (e.button !== 0) return;
    void getCurrentWindow().startDragging().catch((err) => console.warn("[loki] startDragging failed", err));
  };

  const copyAnswer = async () => {
    if (!entry) return;
    try {
      await navigator.clipboard.writeText(entry.answer);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch { /* clipboard unavailable */ }
  };

  const pickMode = (id: string) => {
    if (!modes.some((m) => m.id === id && m.visible)) return;
    setMode(id);
    void persistSettings({ overlay_mode: id });
  };

  const pickSize = (id: string) => {
    setOvSize(id);
    void persistSettings({ overlay_size: id });
  };

  const pickAudioSource = async (src: AudioSource) => {
    if (src === audioSource) return;
    const prev = audioSource;
    setAudioSource(src);
    try {
      await api.setAudioSource(src);
      flashToast(`Audio source: ${audioSourceShort(src)}${listening ? " — capture restarted." : "."}`);
    } catch (e) {
      setAudioSource(prev);
      flashToast(String(e), true);
    }
  };

  // Emergency model switch during a meeting: the backend persists the
  // selection and immediately starts warming the local model (or validates
  // the Groq key/settings), so the next utterance uses the new engine warm.
  const pickStt = async (value: string) => {
    setSttMenuOpen(false);
    const currentValue = sttEngine === "groq" ? `groq:${sttApiModel}` : `local:${sttLocalModel}`;
    if (value === currentValue) return;
    const sep = value.indexOf(":");
    const engine = sep >= 0 ? value.slice(0, sep) : value;
    const model = sep >= 0 ? value.slice(sep + 1) : "";
    setSwitchError("");
    setNotice("");
    setSwitchingStt(true);
    try {
      // Status arrives through the `stt-status` / `language-changed` events.
      // Do not apply the command's return value here: a warm model can emit
      // `ready` before this promise resolves, and re-applying the older
      // `loading` snapshot would leave the overlay stuck on "Warming…".
      await api.switchStt(
        engine,
        engine === "local" ? model : "",
        engine === "groq" ? model : "",
      );
    } catch (e) {
      setSwitchError(String(e));
    } finally {
      setSwitchingStt(false);
    }
  };

  // One-press language cycle: uses and warms the other language's saved
  // model without touching capture, VAD or pause state.
  const cycleLanguage = async () => {
    setSttMenuOpen(false);
    setSwitchError("");
    setNotice("");
    setCyclingLanguage(true);
    try {
      // See pickStt: the status UI is driven by backend events so an already
      // warm model can never be overwritten by a stale `loading` response.
      const st = await api.cycleLanguage();
      const label = sttLanguageLabel(st.language === "fr" ? "fr" : "en");
      if (st.engine === "local" && st.state === "needs_model") {
        flashToast(`Language: ${label} — download its model in Settings.`, true);
      } else {
        flashToast(`Language: ${label}.`);
      }
    } catch (e) {
      flashToast(String(e), true);
    } finally {
      setCyclingLanguage(false);
    }
  };

  const onSttMenuKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
    const items = Array.from(
      e.currentTarget.querySelectorAll<HTMLButtonElement>(".stt-menu-item:not(:disabled)"),
    );
    if (items.length === 0) return;
    e.preventDefault();
    const idx = items.indexOf(document.activeElement as HTMLButtonElement);
    let next = idx;
    if (e.key === "Home") next = 0;
    else if (e.key === "End") next = items.length - 1;
    else if (e.key === "ArrowDown") next = (idx + 1 + items.length) % items.length;
    else next = (idx - 1 + items.length) % items.length;
    items[next]?.focus();
  };

  const retryStt = async () => {
    setSwitchError("");
    setNotice("");
    setSwitchingStt(true);
    try {
      // Retry emits fresh `stt-status` events; ignore the returned snapshot.
      await api.retryStt();
    } catch (e) {
      setSwitchError(String(e));
    } finally {
      setSwitchingStt(false);
    }
  };

  const followUp = async (instruction: string) => {
    if (!entry || refining) return;
    setRefining(true);
    try {
      await api.generateAnswer(
        `${entry.question}\n\nPrevious answer draft: ${entry.answer}\n\nRewrite that draft: ${instruction}. Follow the same rules: answer theoretical questions directly without inventing personal experience, and refer to the candidate's own experience only when it is explicitly stated in the profile or resume.`,
      );
    } catch {
      setRefining(false);
    }
  };

  const toggleListening = async () => {
    setNotice("");
    try {
      if (listening) {
        await api.stopListening();
        setListening(false);
        setPaused(false);
      } else {
        await api.startListening(audioSource);
        setListening(true);
        setPaused(false);
      }
    } catch (e) {
      setNotice(String(e));
      window.clearTimeout(noticeTimer.current);
      noticeTimer.current = window.setTimeout(() => setNotice(""), 7000);
    }
  };

  const togglePause = async () => {
    setNotice("");
    try {
      const next = await api.togglePause();
      setPaused(next);
      if (next) {
        setPending("");
        setLevel(0);
        setSpeech(false);
        setBusy(false);
      }
    } catch (e) {
      flashToast(String(e), true);
    }
  };

  const alpha = Math.max(0, Math.min(1, opacity / 100));
  const ghost = preset === "transparent";
  const sttState = stt?.state ?? "off";
  const sttTone = sttState === "ready" ? "ok" : sttState === "loading" ? "wait" : sttState === "error" || sttState === "needs_model" ? "warn" : "";
  const sttLoading = switchingStt || sttState === "loading";
  const sttBaseShort = stt?.engine === "groq"
    ? sttState === "error" ? "Groq STT error" : "Groq STT"
    : sttLoading ? "Warming STT…"
      : sttState === "ready" ? "STT ready"
        : sttState === "needs_model" ? "STT model needed"
          : sttState === "error" ? "STT error"
            : "STT idle";
  const sttShort = `${sttLanguageShort(sttLanguage)} · ${sttBaseShort}`;
  const langShortcut = shortcuts.switch_language || DEFAULT_SHORTCUTS.switch_language;
  const currentModelOption = modelOption(sttLocalModel, sttLanguage);
  const selectedSttOption: { name: string; tag: string; tagIcon: ModelTagIconName } =
    sttEngine === "groq"
      ? GROQ_STT_META
      : { name: currentModelOption.name, tag: currentModelOption.tag, tagIcon: currentModelOption.tagIcon };
  const sttDown = sttState === "error";
  const alertKind = sttDown || switchError || notice ? "error" : "warn";
  const sttAlertRaw = sttDown
    ? (stt?.detail || "Speech-to-text stopped working. Switch model below or retry.")
    : switchError
      || notice
      || (sttState === "needs_model" ? (stt?.detail || "Speech-to-text model is not available.") : "");
  const sttAlert = humanizeSttDetail(sttAlertRaw);
  const sttDetailTitle = stt
    ? humanizeSttDetail(`${stt.detail}${stt.vad_detail ? ` · ${stt.vad_detail}` : ""}`)
    : "Switch STT model";
  const statusText = sttDown
    ? "STT ERROR"
    : listening
      ? (paused ? "PAUSED" : speech ? "SPEECH DETECTED" : busy ? "TRANSCRIBING" : "LISTENING")
      : "COPILOT";

  const visibleModes = modes.filter((m) => m.visible);
  const activeMode = visibleModes.some((m) => m.id === mode) ? mode : (visibleModes[0]?.id ?? mode);
  const shortcutLabel = shortcuts.toggle_copilot || DEFAULT_SHORTCUTS.toggle_copilot;
  const pauseShortcut = shortcuts.toggle_pause || DEFAULT_SHORTCUTS.toggle_pause;
  const listenShortcut = shortcuts.toggle_listening || DEFAULT_SHORTCUTS.toggle_listening;
  const panelOpen = peekOpen || panelPinned;
  // Newest transcript entries first: the backend stores lines chronologically
  // (oldest -> newest), so the panel renders a reversed view.
  const orderedTranscript = [...transcript].reverse();
  const detailEntry = viewEntryId ? transcript.find((t) => t.id === viewEntryId) ?? null : null;

  // The transcript scrollbar is wider than the global scrollbar for an easier
  // drag/scroll strip, so drop the body's right padding only while it is
  // actually scrolling. Short lists keep their normal padding.
  useLayoutEffect(() => {
    const el = tpBodyRef.current;
    if (!el) return;
    const sync = () => {
      const scrollable = el.scrollHeight > el.clientHeight + 1;
      setTpScrollable((prev) => (prev === scrollable ? prev : scrollable));
    };
    sync();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(sync);
    ro.observe(el);
    if (el.firstElementChild) ro.observe(el.firstElementChild);
    return () => ro.disconnect();
  }, [transcript, viewEntryId, peekOpen, panelPinned]);
  const liveClass = listening ? (paused ? "is-paused" : "is-live") : "";
  const head = (
    <div className="overlay-head">
      <span className="overlay-mark" aria-hidden="true"><LokiMark /></span>
      <span className={`title ${sttDown ? "title-err" : ""}`} title={sttDown ? sttAlert : undefined}>LOKI • {statusText}</span>
      {sttDown && <AlertTriangle size={14} className="head-stt-err" aria-hidden="true" />}
      {collapsed ? (
        <button type="button" title="Expand overlay" aria-label="Expand overlay"
          onClick={() => setCollapsed(false)}>
          <ChevronUp size={16} />
        </button>
      ) : (
        <>
          <div className="src-seg" role="group" aria-label="Audio source">
            {(["mic", "system", "both"] as AudioSource[]).map((s) => (
              <button key={s} type="button" className={audioSource === s ? "active" : ""}
                aria-pressed={audioSource === s}
                aria-label={s === "mic" ? "Microphone only" : s === "system" ? "System audio only" : "Microphone and system audio"}
                title={s === "mic"
                  ? "Mic only"
                  : s === "system"
                    ? "System audio only — the other party, not your mic"
                    : "Mic + system audio"}
                onClick={() => void pickAudioSource(s)}>
                <SourceGlyph id={s} size={13} />
              </button>
            ))}
          </div>
          <button type="button" title="Copy answer" aria-label="Copy answer" disabled={!entry}
            onClick={() => void copyAnswer()}>
            {copied ? <Check size={16} /> : <Copy size={16} />}
          </button>
          <button type="button" title="Collapse overlay" aria-label="Collapse overlay"
            onClick={() => setCollapsed(true)}>
            <Minus size={16} />
          </button>
          <button type="button" title={`Hide overlay (${shortcutLabel} to show again)`} aria-label="Hide overlay"
            onClick={() => void hide()}>
            <X size={16} />
          </button>
        </>
      )}
    </div>
  );

  if (collapsed) {
    return (
      <div className="overlay-root">
        <div className={`overlay-card collapsed ${ghost ? "ghost" : ""} ${liveClass} ${sttDown ? "stt-down" : ""}`} data-tauri-drag-region
          style={{ ["--ov-alpha" as string]: String(alpha) }}
          onMouseDown={onCardMouseDown}>
          {head}
        </div>
      </div>
    );
  }

  return (
    <div className="overlay-root">
      <div className={`overlay-card ${ghost ? "ghost" : ""} ${liveClass} ${sttDown ? "stt-down" : ""}`} data-tauri-drag-region
        style={{ ["--ov-alpha" as string]: String(alpha) }}
        onMouseDown={onCardMouseDown}>
        {head}

        <div className="mode-row" role="tablist" aria-label="Answer style">
          {visibleModes.map((m) => (
            <button key={m.id} type="button" role="tab" aria-selected={activeMode === m.id}
              className={`mode-pill ${activeMode === m.id ? "active" : ""}`}
              title={m.prompt}
              onClick={() => pickMode(m.id)}>
              <ModeIcon name={m.icon} size={13} /> {m.label}
            </button>
          ))}
          {visibleModes.length === 0 && <span className="mode-none">No modes shown</span>}
          <div className="side-wrap" ref={sideWrapRef} onMouseEnter={openPeek} onMouseLeave={closePeekSoon}>
            <button type="button"
              className={`mode-pill side-trigger ${panelOpen ? "open" : ""} ${panelPinned ? "pinned" : ""}`}
              aria-label="Meeting transcript — hover to peek, click to pin"
              aria-expanded={panelOpen}
              title={panelPinned
                ? "Meeting transcript pinned — click to close"
                : panelOpen
                  ? "Meeting transcript — click to pin"
                  : "Meeting transcript — hover to peek, click to pin"}
              onClick={togglePanelPinned}>
              <PanelRight size={13} aria-hidden="true" />
              {transcript.length > 0 && <span className="side-count">{transcript.length}</span>}
            </button>
          </div>
        </div>

        <div className="ov-stage">
        {sttAlert && (
          <div className={`stt-alert ${alertKind}`} role="alert" title={sttAlert}>
            <AlertTriangle size={14} aria-hidden="true" />
            <div className="stt-alert-copy">
              <strong>{alertKind === "error" ? "Speech-to-text error" : "Speech-to-text unavailable"}</strong>
              <span>{sttAlert}</span>
            </div>
            {sttDown && (
              <button type="button" className="stt-alert-btn" disabled={switchingStt}
                onClick={() => void retryStt()} title="Restart local Whisper / retry STT">
                {switchingStt ? <LoaderCircle size={12} className="spin" /> : <RefreshCw size={12} />} Retry
              </button>
            )}
            {!sttDown && (switchError || notice) && (
              <button type="button" className="stt-alert-btn icon" aria-label="Dismiss error"
                onClick={() => { setSwitchError(""); setNotice(""); }}>
                <X size={12} />
              </button>
            )}
          </div>
        )}

        <div className={`stt-switch-row ${sttDown ? "err" : ""}`}>
          <span className="stt-switch-label"><Mic size={12} aria-hidden="true" /> STT</span>
          <button type="button" className="lang-btn" disabled={cyclingLanguage}
            aria-label={`Switch transcription language — ${sttLanguageLabel(sttLanguage)} active (${langShortcut})`}
            title={`Language: ${sttLanguageLabel(sttLanguage)}${autoDetectLanguage ? " · Auto-detect on" : ""} — click or press ${langShortcut} to switch`}
            onClick={() => void cycleLanguage()}>
            {cyclingLanguage
              ? <LoaderCircle size={12} className="spin" aria-hidden="true" />
              : <Languages size={12} aria-hidden="true" />}
            <span>{sttLanguageShort(sttLanguage)}</span>
          </button>
          <div className="stt-picker-wrap" ref={sttMenuWrapRef}>
            <button type="button" ref={sttMenuTriggerRef}
              className={`stt-picker ${sttMenuOpen ? "open" : ""}`}
              disabled={switchingStt}
              aria-haspopup="menu" aria-expanded={sttMenuOpen} aria-controls="stt-model-menu"
              aria-label={`Switch speech-to-text model — ${selectedSttOption.name}`}
              title={sttDetailTitle}
              onClick={() => setSttMenuOpen((v) => !v)}>
              <span className="stt-picker-current">
                <span className="stt-picker-name">{selectedSttOption.name}</span>
                <ModelTag icon={selectedSttOption.tagIcon} label={selectedSttOption.tag} />
              </span>
              <ChevronDown size={12} className="stt-picker-chevron" aria-hidden="true" />
            </button>
            {sttMenuOpen && (
              <div id="stt-model-menu" className="stt-menu" role="menu" aria-label="Speech-to-text model"
                onKeyDown={onSttMenuKeyDown} onMouseDown={(e) => e.stopPropagation()}>
                <div className="stt-menu-section" role="presentation">Local Whisper · {sttLanguageLabel(sttLanguage)}</div>
                {WHISPER_MODELS[sttLanguage].map((m) => {
                  const ready = localReady[m.file];
                  const selected = sttEngine === "local" && sttLocalModel === m.file;
                  return (
                    <button key={m.file} type="button" role="menuitemradio" aria-checked={selected}
                      className={`stt-menu-item ${selected ? "active" : ""}`}
                      disabled={ready === false || switchingStt}
                      title={ready === false
                        ? `${m.name} isn't downloaded yet — download it in Settings.`
                        : `${m.blurb} · ${m.sizeMb} MB`}
                      onClick={() => void pickStt(`local:${m.file}`)}>
                      <span className="stt-menu-item-main">
                        <span className="stt-menu-item-name">{m.name}</span>
                        <ModelTag icon={m.tagIcon} label={m.tag} />
                      </span>
                      <span className="stt-menu-item-meta">
                        {selected && <Check size={13} aria-hidden="true" />}
                        {ready === false && <span className="stt-menu-item-note">Not downloaded</span>}
                        {!selected && ready !== false && <span className="stt-menu-item-size">{m.sizeMb} MB</span>}
                      </span>
                    </button>
                  );
                })}
                <div className="stt-menu-sep" role="separator" />
                <div className="stt-menu-section" role="presentation">Groq API · shared</div>
                <button type="button" role="menuitemradio" aria-checked={sttEngine === "groq"}
                  className={`stt-menu-item ${sttEngine === "groq" ? "active" : ""}`}
                  disabled={!hasGroqKey || switchingStt}
                  title={hasGroqKey
                    ? "Groq Whisper — shared by English and French (uses your saved Groq key and model)"
                    : "Groq Whisper needs a Groq API key — add one in Settings."}
                  onClick={() => void pickStt(`groq:${sttApiModel}`)}>
                  <span className="stt-menu-item-main">
                    <span className="stt-menu-item-name">{GROQ_STT_META.name}</span>
                    <ModelTag icon={GROQ_STT_META.tagIcon} label={GROQ_STT_META.tag} />
                  </span>
                  <span className="stt-menu-item-meta">
                    {sttEngine === "groq" && <Check size={13} aria-hidden="true" />}
                    {!hasGroqKey && <span className="stt-menu-item-note">Key needed</span>}
                  </span>
                </button>
              </div>
            )}
          </div>
          {sttLoading ? (
            <span className="stt-switch-state wait"><LoaderCircle size={12} className="spin" /> Warming…</span>
          ) : sttDown ? (
            <span className="stt-switch-state err"><AlertTriangle size={12} /> Error</span>
          ) : sttState === "needs_model" ? (
            <span className="stt-switch-state err">No model</span>
          ) : sttState === "ready" ? (
            <span className="stt-switch-state ok"><Check size={12} /> Warm</span>
          ) : (
            <span className="stt-switch-state idle">Idle</span>
          )}
        </div>

        <div className="overlay-body-txt">
          {entry ? (
            <>
              <div className="overlay-q">“{entry.question}”</div>
              <div className="suggested-row">
                <span className="suggested-label">Suggested answer</span>
                <span className="suggested-source">{entry.source}</span>
              </div>
              <Markdown className="overlay-a">{entry.answer}</Markdown>
              <div className="follow-row">
                <span className="follow-label">Follow-ups</span>
                {FOLLOW_UPS.map((f) => (
                  <button key={f.label} type="button" className="follow-chip" disabled={refining}
                    onClick={() => void followUp(f.instruction)}>
                    <ArrowUpRight size={12} /> {refining ? "Drafting…" : f.label}
                  </button>
                ))}
              </div>
            </>
          ) : pending ? (
            <div className="overlay-empty">
              <div className="overlay-q">“{pending}”</div>
              Listening for the rest of the question…
            </div>
          ) : (
            <div className="overlay-empty">
              {paused ? (
                <>
                  <strong>Transcriber paused.</strong>
                  <br />
                  Audio is ignored until you resume — press <b>Resume</b> or <b>{pauseShortcut}</b>.
                </>
              ) : listening ? (
                <>
                  <strong>{busy ? "Transcribing…" : speech ? "Speech detected…" : "Listening…"}</strong>
                  <br />
                  {busy
                    ? "Turning your question into an answer."
                    : speech
                      ? "Keep going — Loki drafts the answer once you pause."
                      : "Ask your question. The answer appears here when you pause."}
                </>
              ) : (
                <>
                  Waiting for a question…
                  <br />
                  Start listening below or in Loki — answers appear here.
                  <br /><br />
                  Drag anywhere to move. <b>×</b> hides ({shortcutLabel} shows again).
                </>
              )}
            </div>
          )}
        </div>

        <div className="transport-bar">
          <Waveform className="waveform-mini" height={24} level={level} active={listening && !paused}
            speech={speech} busy={busy} label="Live audio" />
          <button type="button" className="transport-btn" disabled={!listening}
            onClick={() => void togglePause()}
            title={paused
              ? `Resume transcriber (${pauseShortcut})`
              : listening
                ? `Pause transcriber (${pauseShortcut})`
                : "Pause transcriber — start listening first"}
            aria-label={paused ? "Resume transcriber" : "Pause transcriber"}>
            {paused ? <Play size={15} /> : <Pause size={15} />}
            <span>{paused ? "Resume" : "Pause"}</span>
          </button>
          <button type="button" className={`transport-btn ${listening ? "danger" : ""}`}
            onClick={() => void toggleListening()}
            title={listening
              ? `Stop listening (${listenShortcut})`
              : `Start listening — ${audioSourceShort(audioSource)} (${listenShortcut})`}
            aria-label={listening ? "Stop listening" : "Start listening"}>
            {listening ? <Square size={13} fill="currentColor" /> : <Play size={15} />}
            <span>{listening ? "Stop" : "Listen"}</span>
          </button>
          <div className="size-seg" role="group" aria-label="Overlay size">
            {["s", "m", "l", "xl", "full"].map((id) => (
              <button key={id} type="button" className={ovSize === id ? "active" : ""}
                onClick={() => pickSize(id)} aria-label={`Size ${id}`}>
                {id === "full" ? "Full" : id.toUpperCase()}
              </button>
            ))}
          </div>
        </div>

        <div className="overlay-foot">
          <span className={`ov-stt ${sttTone}`} title={sttDetailTitle}>
            <span className="ov-dot" />{sttShort}
          </span>
          {toast ? (
            <span className={`ov-state ov-toast ${toast.err ? "err" : ""}`} role="status">{toast.msg}</span>
          ) : clickThrough ? (
            <span className="warn-hint">Click-through on — {shortcutLabel} for mouse</span>
          ) : (
            <span className="ov-state">
              {busy
                ? "Transcribing…"
                : listening && paused
                  ? "Paused"
                  : speech && listening
                    ? "Speech detected"
                    : listening
                      ? audioSourceShort(audioSource)
                      : `Drag to move · ${preset === "custom" ? `Custom ${opacity}%` : `${preset} ${opacity}%`}`}
            </span>
          )}
        </div>

        {panelOpen && (
          <div className="transcript-panel" ref={panelRef} role="region" aria-label="Meeting transcript"
            onMouseEnter={openPeek}
            onMouseLeave={() => {
              if (!detailLocked) setViewEntryId(null);
              closePeekSoon();
            }}
            onMouseDown={(e) => e.stopPropagation()}>
            <div className="tp-head">
              {detailEntry ? (
                <button type="button" className="tp-icon-btn" aria-label="Back to transcript" title="Back to transcript"
                  onClick={backToList}>
                  <ArrowLeft size={14} />
                </button>
              ) : (
                <PanelRight size={14} className="tp-head-icon" aria-hidden="true" />
              )}
              <span className="tp-title">{detailEntry ? "Answer" : "Meeting transcript"}</span>
              {!detailEntry && transcript.length > 0 && (
                <span className="tp-count">{transcript.length}</span>
              )}
              {!detailEntry && transcript.length > 0 && (
                <button type="button" className="tp-icon-btn danger" aria-label="Clear session — transcript and AI context" title="Clear session — resets the transcript and what the AI remembers from this conversation"
                  onClick={clearTranscript}>
                  <Trash2 size={13} />
                </button>
              )}
              <button type="button" className="tp-icon-btn" aria-label="Close transcript panel" title="Close panel"
                onClick={closePanel}>
                <X size={14} />
              </button>
            </div>

            <div className={tpScrollable ? "tp-body has-scrollbar" : "tp-body"} ref={tpBodyRef}>
              {detailEntry ? (
                <div className="tp-detail">
                  <div className="tp-detail-meta">
                    <span>{detailEntry.is_question ? "Detected question" : "Transcript line"}</span>
                    <span className="tp-detail-time">{formatTime(detailEntry.created_at)}</span>
                  </div>
                  <p className="tp-detail-q">{detailEntry.text}</p>
                  {detailEntry.answer ? (
                    <>
                      <div className="suggested-row">
                        <span className="suggested-label">Suggested answer</span>
                        <span className="suggested-source">{detailEntry.answer.source}</span>
                      </div>
                      <Markdown className="tp-detail-a">{detailEntry.answer.answer}</Markdown>
                    </>
                  ) : (
                    <div className="tp-pending">
                      <Sparkles size={14} aria-hidden="true" />
                      <span>{detailEntry.is_question
                        ? "Answer pending or auto-answer is off."
                        : "This line wasn't a question, so no answer was drafted. Only question-like lines get an automatic reply."}</span>
                    </div>
                  )}
                </div>
              ) : transcript.length === 0 ? (
                <div className="tp-empty">
                  <ScrollText size={22} aria-hidden="true" />
                  <strong>No transcript yet</strong>
                  <span>Start listening and every line from this meeting appears here. Hover the left half of a line to preview its answer.</span>
                </div>
              ) : (
                <ul className="tp-list">
                  {orderedTranscript.map((t) => {
                    const kind = t.answer ? "Answer" : t.is_question ? "Question" : "Line";
                    const preview = truncateTranscript(t.text);
                    return (
                      <li key={t.id} className="tp-row">
                        {/* Only the left half of each row is interactive, so the
                            right half stays a safe wheel/drag zone that never
                            swaps the list for the answer detail on hover. */}
                        <button type="button" className="tp-item-hit"
                          aria-label={`${formatTime(t.created_at)} ${kind}: ${preview}`}
                          title={t.answer
                            ? "Left half: hover to preview the answer · click to lock it open"
                            : "Left half: hover or click to view this line"}
                          onMouseEnter={() => previewEntry(t.id)}
                          onFocus={() => previewEntry(t.id)}
                          onClick={() => lockEntry(t.id)} />
                        <div className={`tp-item ${t.is_question ? "is-q" : ""}`} aria-hidden="true">
                          <span className="tp-item-top">
                            <span className={`tp-mark ${t.answer ? "answered" : t.is_question ? "question" : "note"}`} aria-hidden="true" />
                            <span>{formatTime(t.created_at)}</span>
                            <span className="tp-kind">{kind}</span>
                          </span>
                          <span className="tp-item-text">{preview}</span>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>
          </div>
        )}
        </div>
      </div>
    </div>
  );
}
