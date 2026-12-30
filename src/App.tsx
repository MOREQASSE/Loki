import { useCallback, useEffect, useRef, useState, type CSSProperties } from "react";
import { listen } from "@tauri-apps/api/event";
import { api, fileToBase64, formatTime } from "./lib/api";
import Aurora from "./components/Aurora";
import LokiMark from "./components/LokiMark";
import Markdown from "./components/Markdown";
import ModelTag, { type ModelTagIconName } from "./components/ModelTag";
import TitleBar from "./components/TitleBar";
import Waveform from "./components/Waveform";
import {
  ALL_WHISPER_MODELS, DEFAULT_LOCAL_MODELS, DEMO_QUESTIONS, LLM_MODELS, LLM_PROVIDERS, PRESET_OPACITY,
  STT_LANGUAGES, TONES, WHISPER_MODELS,
  audioSourceHint, audioSourceLabel, audioSourceStartToast, clampOpacity, humanizeSttDetail,
  llmDefaultModel, llmProvider, modelOption, normalizeSttLanguage, presetForOpacity, profileCompleteness,
  shortcutFromKeyboardEvent, shortcutParts, sttLanguageLabel, sttLanguageShort,
} from "./lib/logic";
import { parseResumeText, resumeImportPreview, mergeResumeImport, type ResumeImport } from "./lib/resume";
import {
  DEFAULT_MODES, DEFAULT_SHORTCUTS, DEFAULT_PINNED_ICON, MAX_PINNED_ANSWER_CHARS, MAX_PINNED_QUESTION_CHARS,
  MAX_PINNED_QUESTIONS, PINNED_SUGGESTIONS, defaultSettings, emptyProfile,
  type AudioSource, type LanguageChangedMsg, type Mode, type OverlaySettingsMsg, type PinnedQuestion,
  type PinnedQuestionsMsg, type Profile, type ProviderTestResult, type QaEntry, type SessionContextPreview,
  type Settings, type Shortcuts, type SttAvailabilityMsg, type SttLanguage, type SttStatus, type TransparencyPreset,
} from "./lib/types";
import {
  Activity, AlertTriangle, AudioLines, Braces, Check, ChevronDown, ChevronRight, ChevronUp, Cloud, Copy, Download, Eye,
  EyeOff, FileText, History, Keyboard, KeyRound, Languages, LayoutDashboard, LoaderCircle, Mic, Pause, Pencil, Play, Plus,
  Power, RotateCcw, Settings as SettingsIcon, ShieldCheck, Sparkles, Square, Trash2, User, WandSparkles, X, type LucideIcon,
} from "lucide-react";
import { MODE_ICONS, ModeIcon } from "./components/ModeIcon";
import PinnedIcon, { PINNED_ICONS } from "./components/PinnedIcon";
import { SourceGlyph } from "./components/SourceGlyph";

type Tab = "dashboard" | "live" | "modes" | "shortcuts" | "profile" | "resume" | "settings" | "history";

const NAV: Array<{ id: Tab; label: string; Icon: LucideIcon }> = [
  { id: "dashboard", label: "Dashboard", Icon: LayoutDashboard },
  { id: "live", label: "Live Copilot", Icon: Mic },
  { id: "modes", label: "Modes", Icon: WandSparkles },
  { id: "shortcuts", label: "Shortcuts", Icon: Keyboard },
  { id: "profile", label: "My Profile", Icon: User },
  { id: "resume", label: "Resume", Icon: FileText },
  { id: "settings", label: "Settings & Overlay", Icon: SettingsIcon },
  { id: "history", label: "History", Icon: History },
];

const NAV_GROUPS: Array<{ label: string; items: typeof NAV }> = [
  { label: "Workspace", items: NAV.slice(0, 6) },
  { label: "System", items: NAV.slice(6) },
];

function ShortcutKeys({ value }: { value: string }) {
  const parts = shortcutParts(value);
  return (
    <span className="shortcut-chips" aria-label={parts.join(" plus ")}>
      {parts.map((part, i) => (
        <span className="shortcut-chord" key={`${part}-${i}`}>
          {i > 0 && <span className="shortcut-plus" aria-hidden="true">+</span>}
          <span className="kbd">{part}</span>
        </span>
      ))}
    </span>
  );
}

type ShortcutKey = keyof Shortcuts;

const GROQ_STT_META: { name: string; tag: string; tagIcon: ModelTagIconName } = {
  name: "Groq Whisper",
  tag: "Api",
  tagIcon: "api",
};

const SHORTCUT_ROWS: Array<{
  key: ShortcutKey;
  title: string;
  description: string;
  badge?: string;
  icon: "eye" | "mic" | "system" | "both" | "pause" | "play" | "language";
}> = [
  {
    key: "toggle_copilot",
    title: "Toggle copilot overlay",
    description: "Show or hide the floating Loki overlay from anywhere on your desktop.",
    badge: "Primary",
    icon: "eye",
  },
  {
    key: "audio_mic",
    title: "Audio source: microphone",
    description: "Switch listening to your microphone and restart capture if you’re already listening.",
    icon: "mic",
  },
  {
    key: "audio_system",
    title: "Audio source: system audio",
    description: "Listen to the other party only — system audio, without your microphone.",
    icon: "system",
  },
  {
    key: "audio_both",
    title: "Audio source: mic + system audio",
    description: "Listen to your microphone and system audio together.",
    icon: "both",
  },
  {
    key: "switch_language",
    title: "Switch transcription language",
    description: "Cycle English ↔ French with one press. Each language uses its own saved model and is warmed immediately — capture, VAD and pause state keep running.",
    icon: "language",
  },
  {
    key: "toggle_pause",
    title: "Pause / resume transcriber",
    description: "Pause transcription while keeping the listening session open, then resume where you left off.",
    icon: "pause",
  },
  {
    key: "toggle_listening",
    title: "Stop / start listening",
    description: "Stop an active listening session (even while paused), or start one on the saved audio source.",
    icon: "play",
  },
];

function shortcutTitle(key: ShortcutKey): string {
  return SHORTCUT_ROWS.find((row) => row.key === key)?.title ?? key;
}

function ShortcutIcon({ icon }: { icon: (typeof SHORTCUT_ROWS)[number]["icon"] }) {
  if (icon === "eye") return <Eye size={17} />;
  if (icon === "language") return <Languages size={17} />;
  if (icon === "pause") return <Pause size={17} />;
  if (icon === "play") return <Play size={17} />;
  return <SourceGlyph id={icon} size={17} />;
}

const OPACITY_PRESETS: Array<{ id: Exclude<TransparencyPreset, "custom">; label: string }> = [
  { id: "transparent", label: "Ghost" },
  { id: "semi", label: "Veil" },
  { id: "opaque", label: "Solid" },
];

function Toggle({ on, onChange, label, disabled = false }: { on: boolean; onChange: (v: boolean) => void; label: string; disabled?: boolean }) {
  return (
    <button type="button" className={`toggle ${on ? "on" : ""}`} aria-label={label} disabled={disabled}
      aria-pressed={on} onClick={() => onChange(!on)} />
  );
}

export default function App() {
  const [tab, setTab] = useState<Tab>("dashboard");
  const mainRef = useRef<HTMLElement | null>(null);
  // Every page starts at its top; without this, switching pages keeps the
  // previous page's scroll offset (e.g. History opens mid-archive after Settings).
  useEffect(() => {
    mainRef.current?.scrollTo({ top: 0 });
  }, [tab]);
  const [profile, setProfile] = useState<Profile>(emptyProfile);
  const [settings, setSettings] = useState<Settings>(defaultSettings);
  const [listening, setListening] = useState(false);
  const [paused, setPaused] = useState(false);
  const [modes, setModes] = useState<Mode[]>(DEFAULT_MODES);
  const [shortcuts, setShortcuts] = useState<Shortcuts>(DEFAULT_SHORTCUTS);
  // Modes page editor (modeOriginalId === null means a brand-new, unsaved mode).
  const [modeDraft, setModeDraft] = useState<Mode | null>(null);
  const [modeOriginalId, setModeOriginalId] = useState<string | null>(null);
  const [modeError, setModeError] = useState("");
  const [savingMode, setSavingMode] = useState(false);
  const [confirmDeleteMode, setConfirmDeleteMode] = useState(false);
  const [confirmResetModes, setConfirmResetModes] = useState(false);
  // Shortcuts page recorder.
  const [recordingShortcut, setRecordingShortcut] = useState<ShortcutKey | null>(null);
  const [pendingShortcut, setPendingShortcut] = useState<{ key: ShortcutKey; value: string } | null>(null);
  const [shortcutError, setShortcutError] = useState("");
  const [savingShortcut, setSavingShortcut] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [sysLevel, setSysLevel] = useState(0);
  const [level, setLevel] = useState(0);
  const [vadSpeech, setVadSpeech] = useState(false);
  const [sttBusy, setSttBusy] = useState(false);
  const [stt, setStt] = useState<SttStatus | null>(null);
  const [manual, setManual] = useState("");
  const [generating, setGenerating] = useState(false);
  const [current, setCurrent] = useState<QaEntry | null>(null);
  const [feed, setFeed] = useState<QaEntry[]>([]);
  const [history, setHistory] = useState<QaEntry[]>([]);
  const [toast, setToast] = useState<{ msg: string; err?: boolean } | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [resumeImportDraft, setResumeImportDraft] = useState<ResumeImport | null>(null);
  const [resumeImportName, setResumeImportName] = useState<string>("");
  const [resumeImportMode, setResumeImportMode] = useState<"fill-empty" | "replace">("fill-empty");
  const [dirtyProfile, setDirtyProfile] = useState(false);
  const [testingApi, setTestingApi] = useState(false);
  const [apiTest, setApiTest] = useState<ProviderTestResult | null>(null);
  const [testingFb, setTestingFb] = useState(false);
  const [fbTest, setFbTest] = useState<ProviderTestResult | null>(null);
  const [showFallback, setShowFallback] = useState(false);
  // Dev space: live session context summary + preview.
  const [contextPreview, setContextPreview] = useState<SessionContextPreview | null>(null);
  const [showContextPreview, setShowContextPreview] = useState(false);
  const [confirmClearSession, setConfirmClearSession] = useState(false);
  // Pinned Questions (profile editor + overlay tray).
  const [pinnedQuestions, setPinnedQuestions] = useState<PinnedQuestion[]>([]);
  const [pinDraft, setPinDraft] = useState<PinnedQuestion | null>(null);
  const [pinGenerating, setPinGenerating] = useState(false);
  const [pinGenSource, setPinGenSource] = useState("");
  const [pinGenError, setPinGenError] = useState("");
  const [pinError, setPinError] = useState("");
  const [pinSaving, setPinSaving] = useState(false);
  const [pinOverwriteConfirm, setPinOverwriteConfirm] = useState(false);
  const [pinDeleteConfirm, setPinDeleteConfirm] = useState<string | null>(null);
  const [pinReordering, setPinReordering] = useState(false);
  const pinDraftRef = useRef<PinnedQuestion | null>(null);
  const pinGenSeqRef = useRef(0);
  pinDraftRef.current = pinDraft;

  const refreshContextPreview = useCallback(async () => {
    try {
      setContextPreview(await api.getSessionContext());
    } catch {
      /* session preview is non-critical */
    }
  }, []);

  useEffect(() => {
    if (tab === "settings") void refreshContextPreview();
  }, [tab, refreshContextPreview]);

  // Reveal the fallback section when a fallback provider is already saved.
  useEffect(() => {
    if (settings.fallback_provider && settings.fallback_provider !== "local") {
      setShowFallback(true);
    }
  }, [settings.fallback_provider]);
  const [downloadingModel, setDownloadingModel] = useState(false);
  const [downloadProgress, setDownloadProgress] = useState<{ downloaded: number; total: number } | null>(null);
  const [localReady, setLocalReady] = useState<Record<string, boolean>>({});
  const localReadyRef = useRef<Record<string, boolean>>({});
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const modelMenuWrapRef = useRef<HTMLDivElement | null>(null);
  const modelMenuTriggerRef = useRef<HTMLButtonElement | null>(null);
  const [switchingModel, setSwitchingModel] = useState(false);
  const [switchingLanguage, setSwitchingLanguage] = useState(false);
  const toastTimer = useRef<number | undefined>(undefined);

  // Active language + its saved local model (always kept in sync from backend events).
  const activeLanguage = normalizeSttLanguage(settings.active_language);
  const activeLocalModel = activeLanguage === "fr"
    ? (settings.local_model_fr || DEFAULT_LOCAL_MODELS.fr)
    : (settings.local_model_en || DEFAULT_LOCAL_MODELS.en);
  const activeLocalOption = modelOption(activeLocalModel, activeLanguage);
  const activeLocalReady = localReady[activeLocalModel] ?? settings.local_model_ready;
  const languageShortcut = shortcuts.switch_language || DEFAULT_SHORTCUTS.switch_language;

  const showToast = useCallback((msg: string, err = false) => {
    setToast({ msg, err });
    window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 4200);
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
      localReadyRef.current = next;
      setLocalReady(next);
    } catch { /* keep last known availability */ }
  }, []);

  /** Mirror a backend STT status into settings + model availability maps. */
  const applySttStatus = useCallback((st: SttStatus) => {
    setStt(st);
    if (
      st.engine === "local" && st.model
      && (st.state === "needs_model" || st.state === "ready" || st.state === "loading")
    ) {
      const next = { ...localReadyRef.current, [st.model]: st.state !== "needs_model" };
      localReadyRef.current = next;
      setLocalReady(next);
    }
    setSettings((s) => {
      const lang = st.language === "en" || st.language === "fr"
        ? st.language
        : normalizeSttLanguage(s.active_language);
      const next: Settings = { ...s, active_language: lang };
      if (st.engine === "groq" || st.engine === "local") next.stt_engine = st.engine;
      if (st.model && st.engine === "groq") next.stt_model = st.model;
      if (st.model && st.engine === "local") {
        next.local_model = st.model;
        if (lang === "fr") next.local_model_fr = st.model;
        else next.local_model_en = st.model;
        if (st.state === "needs_model") next.local_model_ready = false;
        else if (st.state === "ready" || st.state === "loading") next.local_model_ready = true;
      }
      return next;
    });
  }, []);

  const reload = useCallback(async () => {
    // The first invoke right after the window mounts can occasionally race
    // backend startup; retry briefly before surfacing an error so the UI never
    // gets stuck showing default settings/empty history.
    let lastErr: unknown;
    for (let attempt = 0; attempt < 6; attempt++) {
      try {
        const s = await api.loadState();
        const h = await api.getHistory();
        const [m, sc, pins] = await Promise.all([api.getModes(), api.getShortcuts(), api.getPinnedQuestions()]);
        setProfile(s.profile);
        setSettings(s.settings);
        const seed = { ...localReadyRef.current, [s.settings.local_model]: !!s.settings.local_model_ready };
        localReadyRef.current = seed;
        setLocalReady(seed);
        setListening(!!s.is_listening);
        setPaused(!!s.is_paused);
        setHistory(h);
        setModes(m);
        setShortcuts(sc);
        setPinnedQuestions(Array.isArray(pins) ? pins : []);
        api.getSttStatus().then(applySttStatus).catch(() => undefined);
        void refreshLocalModels();
        return;
      } catch (e) {
        lastErr = e;
        await new Promise((resolve) => window.setTimeout(resolve, 200 * (attempt + 1)));
      }
    }
    showToast(`Could not load saved data: ${String(lastErr)}`, true);
  }, [showToast, applySttStatus, refreshLocalModels]);

  useEffect(() => { void reload(); }, [reload]);

  // Close the Settings model menu on outside click / Escape / page change and
  // focus the first enabled option when it opens.
  useEffect(() => {
    if (!modelMenuOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (target && modelMenuWrapRef.current?.contains(target)) return;
      setModelMenuOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setModelMenuOpen(false);
      modelMenuTriggerRef.current?.focus();
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown, true);
      document.removeEventListener("keydown", onKey);
    };
  }, [modelMenuOpen]);

  useEffect(() => {
    if (!modelMenuOpen) return;
    const first = modelMenuWrapRef.current?.querySelector<HTMLButtonElement>(".stt-menu-item:not(:disabled)");
    first?.focus({ preventScroll: true });
  }, [modelMenuOpen]);

  useEffect(() => {
    if (tab !== "settings") setModelMenuOpen(false);
  }, [tab]);

  // When opening the Modes page with nothing selected, edit the first mode.
  useEffect(() => {
    if (tab !== "modes" || modeDraft || modes.length === 0) return;
    setModeDraft({ ...modes[0] });
    setModeOriginalId(modes[0].id);
  }, [tab, modes, modeDraft]);

  useEffect(() => {
    const unsubs: Array<() => void> = [];
    listen<QaEntry>("copilot-answer", (e) => {
      setCurrent(e.payload);
      setFeed((f) => [e.payload, ...f].slice(0, 30));
      void api.getHistory().then(setHistory).catch(() => undefined);
    }).then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<{ text: string }>("copilot-transcript", (e) => {
      setManual(e.payload.text);
    }).then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<{ text: string }>("copilot-partial", (e) => {
      setManual(e.payload.text);
    }).then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<number>("audio-level", (e) => setLevel(Math.min(1, Math.max(0, e.payload))))
      .then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<{ source: string; level: number }>("audio-source-level", (e) => {
      if (e.payload.source === "mic") setMicLevel(Math.min(1, Math.max(0, e.payload.level)));
      else if (e.payload.source === "system") setSysLevel(Math.min(1, Math.max(0, e.payload.level)));
    }).then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<boolean>("listening-changed", (e) => {
      setListening(e.payload);
      if (!e.payload) {
        setPaused(false);
        setLevel(0);
        setMicLevel(0);
        setSysLevel(0);
        setVadSpeech(false);
        setSttBusy(false);
      }
    }).then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<boolean>("paused-changed", (e) => {
      setPaused(!!e.payload);
      if (e.payload) {
        setLevel(0);
        setMicLevel(0);
        setSysLevel(0);
        setVadSpeech(false);
        setSttBusy(false);
      }
    }).then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<{ speech: boolean; prob: number }>("vad-state", (e) => setVadSpeech(!!e.payload.speech))
      .then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<boolean>("stt-busy", (e) => setSttBusy(!!e.payload))
      .then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<SttStatus>("stt-status", (e) => applySttStatus(e.payload))
      .then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<SttAvailabilityMsg>("stt-availability", (e) => {
      const p = e.payload;
      if (p.local_ready) {
        localReadyRef.current = p.local_ready;
        setLocalReady(p.local_ready);
      }
      setSettings((s) => {
        const lang = p.active_language === "en" || p.active_language === "fr"
          ? p.active_language
          : normalizeSttLanguage(s.active_language);
        const en = p.local_model_en ?? s.local_model_en;
        const fr = p.local_model_fr ?? s.local_model_fr;
        const activeModel = lang === "fr" ? fr : en;
        const ready = typeof p.local_ready?.[activeModel] === "boolean"
          ? p.local_ready[activeModel]
          : s.local_model_ready;
        return {
          ...s,
          has_groq_key: !!p.has_groq_key,
          active_language: lang,
          local_model_en: en,
          local_model_fr: fr,
          local_model: activeModel,
          auto_detect_language: typeof p.auto_detect_language === "boolean"
            ? p.auto_detect_language
            : s.auto_detect_language,
          local_model_ready: ready,
        };
      });
    })
      .then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<LanguageChangedMsg>("language-changed", (e) => {
      const p = e.payload;
      if (!p) return;
      const lang = normalizeSttLanguage(p.language);
      const localModel = p.local_model || (lang === "fr" ? p.local_model_fr : p.local_model_en);
      setModelMenuOpen(false);
      setSettings((s) => {
        const en = p.local_model_en || s.local_model_en;
        const fr = p.local_model_fr || s.local_model_fr;
        const activeModel = localModel || (lang === "fr" ? fr : en);
        const ready = typeof localReadyRef.current[activeModel] === "boolean"
          ? localReadyRef.current[activeModel]
          : s.local_model_ready;
        return {
          ...s,
          active_language: lang,
          auto_detect_language: !!p.auto_detect_language,
          local_model_en: en,
          local_model_fr: fr,
          local_model: activeModel,
          local_model_ready: ready,
        };
      });
      if (localModel) {
        api.getModelStatus(localModel).then((ms) => {
          const next = { ...localReadyRef.current, [localModel]: ms.ready };
          localReadyRef.current = next;
          setLocalReady(next);
          setSettings((s) => {
            const langNow = normalizeSttLanguage(s.active_language);
            const activeNow = langNow === "fr" ? s.local_model_fr : s.local_model_en;
            return activeNow === localModel || s.local_model === localModel
              ? { ...s, local_model_ready: ms.ready, local_model_size: ms.size }
              : s;
          });
        }).catch(() => undefined);
      }
    })
      .then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<string>("copilot-error", (e) => showToast(e.payload, true))
      .then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<{ message: string; error?: boolean }>("loki-toast", (e) => {
      // Errors also arrive as copilot-error; only mirror info toasts here.
      if (e.payload?.message && !e.payload.error) showToast(e.payload.message);
    }).then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<{ filename: string; downloaded: number; total: number }>("model-download-progress", (e) => {
      setDownloadProgress({ downloaded: e.payload.downloaded, total: e.payload.total });
    }).then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<{ modes: Mode[] }>("modes-changed", (e) => {
      if (Array.isArray(e.payload?.modes)) setModes(e.payload.modes);
    }).then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<{ shortcuts: Shortcuts }>("shortcuts-changed", (e) => {
      if (e.payload?.shortcuts) setShortcuts({ ...DEFAULT_SHORTCUTS, ...e.payload.shortcuts });
    }).then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<PinnedQuestionsMsg>("pinned-questions-changed", (e) => {
      if (Array.isArray(e.payload?.questions)) setPinnedQuestions(e.payload.questions);
    }).then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<{ visible: boolean }>("overlay-toggled", (e) => {
      showToast(e.payload.visible ? "Overlay shown." : "Overlay hidden.");
    }).then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    listen<OverlaySettingsMsg>("overlay-settings", (e) => {
      const p = e.payload;
      setSettings((s) => ({
        ...s,
        ...(typeof p.opacity === "number" ? { overlay_opacity: p.opacity } : {}),
        ...(p.preset ? { overlay_preset: p.preset as TransparencyPreset } : {}),
        ...(p.mode ? { overlay_mode: p.mode } : {}),
        ...(p.size ? { overlay_size: p.size } : {}),
        ...(p.audio_source ? { audio_source: p.audio_source } : {}),
      }));
    }).then((u: unknown) => unsubs.push(u as () => void)).catch(() => undefined);
    return () => unsubs.forEach((u) => u());
  }, [showToast, applySttStatus]);

  const audioSource: AudioSource = settings.audio_source === "mic" || settings.audio_source === "system"
    ? settings.audio_source
    : "both";
  const shortcutLabel = shortcuts.toggle_copilot || DEFAULT_SHORTCUTS.toggle_copilot;
  const overlayModeChoices = modes.filter((m) => m.visible);
  const overlayModeSelectOptions = overlayModeChoices.length > 0 ? overlayModeChoices : modes;
  const overlayModeMissing = !overlayModeSelectOptions.some((m) => m.id === settings.overlay_mode);

  const setField = (k: keyof Profile, v: string) => {
    setProfile((p) => ({ ...p, [k]: v }));
    setDirtyProfile(true);
  };

  const saveProfile = async () => {
    try {
      await api.saveProfile(profile);
      setDirtyProfile(false);
      showToast("Profile saved. Future answers will use it.");
    } catch (e) { showToast(String(e), true); }
  };

  /** Apply transparency preset/slider to BOTH the live overlay and saved settings. */
  const applyTransparency = async (preset: TransparencyPreset, opacity?: number) => {
    const value = clampOpacity(opacity ?? PRESET_OPACITY[preset as Exclude<TransparencyPreset, "custom">]);
    const resolvedPreset = preset === "custom" ? presetForOpacity(value) === "custom" ? "custom" : presetForOpacity(value) : preset;
    setSettings((s) => ({ ...s, overlay_opacity: value, overlay_preset: resolvedPreset }));
    try {
      await api.setOverlayOpacity(value, resolvedPreset);
    } catch (e) { showToast(String(e), true); }
  };

  const applyFlag = async (patch: Partial<Settings>) => {
    const next = { ...settings, ...patch };
    setSettings(next);
    try {
      await api.saveSettings(next);
      await api.setOverlayFlags(next.always_on_top, next.click_through);
      if (
        "context_enabled" in patch ||
        "context_budget" in patch ||
        "context_include_typed" in patch ||
        "context_include_drafts" in patch
      ) {
        await refreshContextPreview();
      }
    } catch (e) { showToast(String(e), true); }
  };

  /** Show/hide each window in screenshots and screen sharing (default: shown). */
  const applyCapturePrivacy = async (
    patch: Partial<Pick<Settings, "hide_main_from_capture" | "hide_overlay_from_capture">>,
  ) => {
    const prev = settings;
    const next = { ...settings, ...patch };
    setSettings(next);
    try {
      await api.setCapturePrivacy(next.hide_main_from_capture, next.hide_overlay_from_capture);
    } catch (e) {
      setSettings(prev);
      showToast(String(e), true);
    }
  };

  const testConnectionFor = async (
    provider: string,
    model: string,
    setResult: (r: ProviderTestResult | null) => void,
    setBusy: (b: boolean) => void,
  ) => {
    setBusy(true);
    setResult(null);
    try {
      // Save first so typed-but-unsaved keys are what gets tested.
      await api.saveSettings(settings);
      const r = await api.testProvider(provider, model);
      setResult(r);
    } catch (e) {
      setResult({ ok: false, message: `Test failed: ${String(e)}`, latency_ms: 0, provider, model });
    } finally {
      setBusy(false);
    }
  };

  const getProviderKey = (p: string): string =>
    p === "openrouter" ? settings.openrouter_api_key : p === "gemini" ? settings.gemini_api_key : settings.groq_api_key;
  const providerHasKey = (p: string): boolean =>
    p === "openrouter" ? settings.has_openrouter_key : p === "gemini" ? settings.has_gemini_key : settings.has_groq_key;
  const providerKeyHint = (p: string): string =>
    p === "openrouter" ? settings.openrouter_key_hint : p === "gemini" ? settings.gemini_key_hint : settings.groq_key_hint;
  const providerKeyPlaceholder = (p: string): string =>
    p === "openrouter" ? "sk-or-…" : p === "gemini" ? "AIza…" : "gsk_…";
  const setProviderKey = (p: string, v: string) => {
    if (p === "openrouter") setSettings((s) => ({ ...s, openrouter_api_key: v }));
    else if (p === "gemini") setSettings((s) => ({ ...s, gemini_api_key: v }));
    else setSettings((s) => ({ ...s, groq_api_key: v }));
  };

  const saveKeys = async () => {
    try {
      await api.saveSettings(settings);
      await reload();
      showToast("Settings saved.");
    } catch (e) { showToast(String(e), true); }
  };

  const selectModel = async (file: string) => {
    setModelMenuOpen(false);
    setSwitchingModel(true);
    const lang = activeLanguage;
    try {
      await applyFlag({
        stt_engine: "local",
        active_language: lang,
        local_model: file,
        local_model_en: lang === "en" ? file : (settings.local_model_en || DEFAULT_LOCAL_MODELS.en),
        local_model_fr: lang === "fr" ? file : (settings.local_model_fr || DEFAULT_LOCAL_MODELS.fr),
      });
      const st = await api.getModelStatus(file);
      const readyMap = { ...localReadyRef.current, [file]: st.ready };
      localReadyRef.current = readyMap;
      setLocalReady(readyMap);
      setSettings((s) => {
        const langNow = normalizeSttLanguage(s.active_language);
        const activeNow = langNow === "fr" ? s.local_model_fr : s.local_model_en;
        return activeNow === file || s.local_model === file
          ? { ...s, local_model_ready: st.ready, local_model_size: st.size }
          : s;
      });
      const opt = modelOption(file, lang);
      showToast(st.ready
        ? `${opt.name} (${sttLanguageLabel(lang)}) selected — ${opt.tag}.`
        : `${opt.name} (${sttLanguageLabel(lang)}) selected — download it to enable local transcription.`);
    } catch (e) { showToast(humanizeSttDetail(String(e)), true); }
    finally { setSwitchingModel(false); }
  };

  const downloadModel = async () => {
    const file = activeLocalModel;
    const lang = activeLanguage;
    const opt = modelOption(file, lang);
    setDownloadingModel(true);
    setDownloadProgress(null);
    try {
      const st = await api.downloadWhisperModel(file);
      const readyMap = { ...localReadyRef.current, [file]: st.ready };
      localReadyRef.current = readyMap;
      setLocalReady(readyMap);
      setSettings((s) => {
        const langNow = normalizeSttLanguage(s.active_language);
        const activeNow = langNow === "fr" ? s.local_model_fr : s.local_model_en;
        return activeNow === file || s.local_model === file
          ? { ...s, local_model_ready: st.ready, local_model_size: st.size }
          : s;
      });
      showToast(`${opt.name} (${sttLanguageLabel(lang)}) downloaded (${(st.size / 1024 / 1024).toFixed(0)} MB). Local transcription is ready.`);
    } catch (e) {
      showToast(`Model download failed: ${humanizeSttDetail(String(e))}`, true);
    } finally {
      setDownloadingModel(false);
      setDownloadProgress(null);
    }
  };

  const deleteModel = async () => {
    const file = activeLocalModel;
    const lang = activeLanguage;
    const opt = modelOption(file, lang);
    try {
      await api.deleteWhisperModel(file);
      const readyMap = { ...localReadyRef.current, [file]: false };
      localReadyRef.current = readyMap;
      setLocalReady(readyMap);
      setSettings((s) => ({ ...s, local_model_ready: false, local_model_size: 0 }));
      showToast(`${opt.name} (${sttLanguageLabel(lang)}) deleted from this computer.`);
    } catch (e) { showToast(humanizeSttDetail(String(e)), true); }
  };

  /** Switch active language via the backend so it persists + prewarms the
   *  saved model immediately without touching capture/VAD/pause. */
  const pickLanguage = async (language: SttLanguage) => {
    if (switchingLanguage) return;
    if (language === activeLanguage) return;
    setModelMenuOpen(false);
    setSwitchingLanguage(true);
    const slot = language === "fr"
      ? (settings.local_model_fr || DEFAULT_LOCAL_MODELS.fr)
      : (settings.local_model_en || DEFAULT_LOCAL_MODELS.en);
    try {
      // Status and language updates arrive via backend events. Don't apply the
      // command's returned snapshot: an already-warm model can emit `ready`
      // before the invoke resolves and a stale `loading` would stick.
      const st = await api.setLanguage(language);
      setSettings((s) => {
        const nextModel = language === "fr"
          ? (s.local_model_fr || DEFAULT_LOCAL_MODELS.fr)
          : (s.local_model_en || DEFAULT_LOCAL_MODELS.en);
        const ready = typeof localReadyRef.current[nextModel] === "boolean"
          ? localReadyRef.current[nextModel]
          : s.local_model_ready;
        return { ...s, active_language: language, local_model: nextModel, local_model_ready: ready };
      });
      api.getModelStatus(slot).then((ms) => {
        const next = { ...localReadyRef.current, [slot]: ms.ready };
        localReadyRef.current = next;
        setLocalReady(next);
        setSettings((s) => {
          const langNow = normalizeSttLanguage(s.active_language);
          const activeNow = langNow === "fr" ? s.local_model_fr : s.local_model_en;
          return activeNow === slot || s.local_model === slot
            ? { ...s, local_model_ready: ms.ready, local_model_size: ms.size }
            : s;
        });
      }).catch(() => undefined);
      const opt = modelOption(slot, language);
      const label = sttLanguageLabel(language);
      if (st.engine === "local" && st.state === "needs_model") {
        showToast(`Language: ${label} — download ${opt.name} in Settings to enable local transcription.`, true);
      } else {
        showToast(`Language: ${label} — using ${opt.name} (${opt.tag}).`);
      }
    } catch (e) {
      showToast(humanizeSttDetail(String(e)), true);
    } finally {
      setSwitchingLanguage(false);
    }
  };

  /** Switch to the shared Groq Whisper option (same config for EN + FR). */
  const pickGroqStt = async () => {
    setModelMenuOpen(false);
    if (!settings.has_groq_key) {
      showToast("Groq Whisper needs a Groq API key — add one in Settings first.", true);
      return;
    }
    setSwitchingModel(true);
    try {
      // `stt-status` drives the UI status; see pickLanguage for the race.
      await api.switchStt("groq", "", settings.stt_model || "whisper-large-v3-turbo");
      showToast(`Speech-to-text: Groq Whisper (Api) · ${sttLanguageLabel(activeLanguage)}.`);
    } catch (e) {
      showToast(humanizeSttDetail(String(e)), true);
    } finally {
      setSwitchingModel(false);
    }
  };

  const onModelMenuKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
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

  const generate = async (question: string) => {
    const q = question.trim();
    if (!q) { showToast("Type or dictate a question first.", true); return; }
    setGenerating(true);
    try {
      const r = await api.generateAnswer(q);
      const entry: QaEntry = {
        id: `${Date.now()}`, question: r.question, answer: r.answer,
        source: r.source, created_at: new Date().toISOString(),
      };
      setCurrent(entry);
      setFeed((f) => [entry, ...f].slice(0, 30));
      setHistory(await api.getHistory());
      showToast(`Answer ready (${r.source}).`);
    } catch (e) {
      showToast(String(e), true);
    } finally { setGenerating(false); }
  };

  /** Persist an audio source change; if capture is running, the backend restarts it on the new source (preserving pause). */
  const pickAudioSource = async (src: AudioSource) => {
    if (src === audioSource) return;
    const prevSource = audioSource;
    setSettings((s) => ({ ...s, audio_source: src }));
    try {
      await api.setAudioSource(src);
      showToast(`Audio source: ${audioSourceLabel(src)}${listening ? ". Capture restarted." : "."}`);
    } catch (e) {
      setSettings((s) => ({ ...s, audio_source: prevSource }));
      showToast(String(e), true);
    }
  };

  const toggleListening = async () => {
    try {
      if (listening) {
        await api.stopListening();
        setListening(false);
        setPaused(false);
        setLevel(0);
        setMicLevel(0);
        setSysLevel(0);
        setVadSpeech(false);
        setSttBusy(false);
        showToast("Listening stopped.");
      } else {
        await api.startListening(audioSource);
        setListening(true);
        setPaused(false);
        setTab("live");
        showToast(audioSourceStartToast(audioSource));
      }
    } catch (e) { showToast(String(e), true); }
  };

  const togglePause = async () => {
    try {
      const next = await api.togglePause();
      setPaused(next);
      if (next) {
        setLevel(0);
        setMicLevel(0);
        setSysLevel(0);
        setVadSpeech(false);
        setSttBusy(false);
        showToast("Transcriber paused.");
      } else {
        showToast("Transcriber resumed.");
      }
    } catch (e) { showToast(String(e), true); }
  };

  // ---- Modes page ---------------------------------------------------------
  const selectModeForEdit = (m: Mode) => {
    setModeDraft({ ...m });
    setModeOriginalId(m.id);
    setModeError("");
    setConfirmDeleteMode(false);
  };

  const startNewMode = () => {
    const existing = new Set(modes.map((m) => m.id));
    let n = modes.length + 1;
    let id = `custom-${n}`;
    while (existing.has(id)) { n += 1; id = `custom-${n}`; }
    setModeDraft({ id, label: "", icon: "sparkles", prompt: "", visible: true });
    setModeOriginalId(null);
    setModeError("");
    setConfirmDeleteMode(false);
    setConfirmResetModes(false);
  };

  const cancelModeEdit = () => {
    setModeError("");
    setConfirmDeleteMode(false);
    const current = modeOriginalId ? modes.find((m) => m.id === modeOriginalId) : undefined;
    const fallback = current ?? modes[0];
    if (fallback) {
      setModeDraft({ ...fallback });
      setModeOriginalId(fallback.id);
    }
  };

  const toggleModeVisible = async (m: Mode) => {
    const nextVisible = !m.visible;
    const optimistic = modes.map((x) => (x.id === m.id ? { ...x, visible: nextVisible } : x));
    setModes(optimistic);
    setModeDraft((d) => (d && modeOriginalId === m.id ? { ...d, visible: nextVisible } : d));
    setModeError("");
    try {
      const saved = await api.saveModes(optimistic);
      setModes(saved);
    } catch (e) {
      setModes(modes);
      setModeDraft((d) => (d && modeOriginalId === m.id ? { ...d, visible: m.visible } : d));
      showToast(String(e), true);
    }
  };

  const onEditorVisibleChange = (visible: boolean) => {
    if (!modeDraft) return;
    if (modeOriginalId === null) {
      setModeDraft({ ...modeDraft, visible });
      return;
    }
    const current = modes.find((m) => m.id === modeOriginalId);
    if (current && current.visible !== visible) void toggleModeVisible(current);
  };

  const modeDirty = !!modeDraft && (modeOriginalId === null || (() => {
    const original = modes.find((m) => m.id === modeOriginalId);
    if (!original) return true;
    return original.label !== modeDraft.label || original.prompt !== modeDraft.prompt
      || original.icon !== modeDraft.icon || original.visible !== modeDraft.visible;
  })());

  const saveModeDraft = async () => {
    const draft = modeDraft;
    if (!draft) return;
    const id = (modeOriginalId ?? draft.id).trim().toLowerCase();
    const label = draft.label.trim();
    const prompt = draft.prompt.trim();
    const icon = draft.icon.trim() || "sparkles";
    if (modeOriginalId === null) {
      if (!id) { setModeError("Give this mode an id."); return; }
      if (!/^[a-z0-9_-]{1,40}$/.test(id)) {
        setModeError("Mode id can only use lowercase letters, numbers, - and _ (max 40 characters).");
        return;
      }
      if (modes.some((m) => m.id.toLowerCase() === id)) {
        setModeError(`A mode with the id “${id}” already exists. Pick another id.`);
        return;
      }
      if (modes.length >= 24) {
        setModeError("You can keep at most 24 modes.");
        return;
      }
    }
    if (!label) { setModeError("Give this mode a name."); return; }
    if (label.length > 28) { setModeError("Mode names can be at most 28 characters."); return; }
    if (!prompt) { setModeError("Add a prompt so Loki knows how to answer in this mode."); return; }
    if (prompt.length > 4000) { setModeError("Prompts can be at most 4,000 characters."); return; }
    const entry: Mode = { id, label, icon, prompt, visible: draft.visible };
    const next = modeOriginalId === null
      ? [...modes, entry]
      : modes.map((m) => (m.id === modeOriginalId ? entry : m));
    setSavingMode(true);
    setModeError("");
    try {
      const saved = await api.saveModes(next);
      setModes(saved);
      const persisted = saved.find((m) => m.id === id) ?? saved[0];
      if (persisted) {
        setModeDraft({ ...persisted });
        setModeOriginalId(persisted.id);
      }
      setConfirmDeleteMode(false);
      showToast(modeOriginalId === null ? "Mode created." : "Mode saved.");
    } catch (e) {
      setModeError(String(e));
    } finally {
      setSavingMode(false);
    }
  };

  const deleteMode = async () => {
    if (!modeOriginalId) return;
    if (modes.length <= 1) { setModeError("Keep at least one mode."); return; }
    setSavingMode(true);
    setModeError("");
    try {
      const saved = await api.saveModes(modes.filter((m) => m.id !== modeOriginalId));
      setModes(saved);
      setConfirmDeleteMode(false);
      const nextSelected = saved[0];
      if (nextSelected) {
        setModeDraft({ ...nextSelected });
        setModeOriginalId(nextSelected.id);
      } else {
        setModeDraft(null);
        setModeOriginalId(null);
      }
      showToast("Mode deleted.");
    } catch (e) {
      setModeError(String(e));
    } finally {
      setSavingMode(false);
    }
  };

  const restoreDefaultModes = async () => {
    if (!confirmResetModes) {
      setConfirmResetModes(true);
      window.setTimeout(() => setConfirmResetModes(false), 4000);
      return;
    }
    setConfirmResetModes(false);
    setSavingMode(true);
    setModeError("");
    try {
      const saved = await api.saveModes(DEFAULT_MODES.map((m) => ({ ...m })));
      setModes(saved);
      const first = saved[0];
      if (first) {
        setModeDraft({ ...first });
        setModeOriginalId(first.id);
      }
      setConfirmDeleteMode(false);
      showToast("Default modes restored.");
    } catch (e) {
      showToast(String(e), true);
    } finally {
      setSavingMode(false);
    }
  };

  // ---- Shortcuts page -----------------------------------------------------
  const startShortcutRecording = (key: ShortcutKey) => {
    setShortcutError("");
    setPendingShortcut(null);
    setRecordingShortcut(key);
  };

  const cancelShortcutRecording = () => {
    setRecordingShortcut(null);
    setShortcutError("");
  };

  useEffect(() => {
    if (!recordingShortcut) return;
    const onKey = (e: KeyboardEvent) => {
      const captured = shortcutFromKeyboardEvent(e);
      if (captured.kind === "ignore") return;
      e.preventDefault();
      e.stopPropagation();
      if (captured.kind === "cancel") {
        setRecordingShortcut(null);
        setShortcutError("");
      } else if (captured.kind === "invalid") {
        setShortcutError(captured.error);
      } else {
        setPendingShortcut({ key: recordingShortcut, value: captured.value });
        setShortcutError("");
        setRecordingShortcut(null);
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [recordingShortcut]);

  const saveShortcut = async (key: ShortcutKey, value?: string) => {
    const nextValue = (value ?? pendingShortcut?.value ?? "").trim();
    if (!nextValue) return;
    setSavingShortcut(true);
    setShortcutError("");
    try {
      const next: Shortcuts = { ...shortcuts, [key]: nextValue };
      const saved = await api.saveShortcuts(next);
      setShortcuts(saved);
      setPendingShortcut(null);
      setRecordingShortcut(null);
      showToast(`Shortcut saved: ${saved[key]}`);
    } catch (e) {
      setShortcutError(String(e));
    } finally {
      setSavingShortcut(false);
    }
  };

  const resetShortcut = async (key: ShortcutKey) => {
    setRecordingShortcut(null);
    setPendingShortcut(null);
    await saveShortcut(key, DEFAULT_SHORTCUTS[key]);
  };

  const importFile = async (file: File) => {
    try {
      const b64 = await fileToBase64(file);
      const text = await api.importResume(b64, file.name);
      setProfile((p) => ({ ...p, resume_text: text, resume_name: file.name }));
      setDirtyProfile(true);

      // Parse the extracted resume into profile fields and offer a smart import.
      const parsed = parseResumeText(text);
      const preview = resumeImportPreview(parsed);
      if (preview.length > 0) {
        setResumeImportDraft(parsed);
        setResumeImportName(file.name);
        setResumeImportMode("fill-empty");
      } else {
        setResumeImportDraft(null);
      }

      showToast(`Resume imported: ${text.length.toLocaleString()} characters extracted.`);
    } catch (e) { showToast(`Resume import failed: ${String(e)}`, true); }
  };

  const applyResumeImport = () => {
    if (!resumeImportDraft) return;
    setProfile((p) => mergeResumeImport(p, resumeImportDraft, resumeImportMode === "fill-empty"));
    setDirtyProfile(true);
    const mode = resumeImportMode;
    setResumeImportDraft(null);
    setResumeImportName("");
    showToast(mode === "fill-empty"
      ? "Resume details imported into empty profile fields. Review and save when ready."
      : "Profile fields updated from the resume. Review and save when ready.");
  };

  const dismissResumeImport = () => {
    setResumeImportDraft(null);
    setResumeImportName("");
  };

  const quitLoki = async () => {
    try {
      await api.quitApp();
    } catch (e) {
      showToast(`Could not quit Loki: ${String(e)}`, true);
    }
  };

  /* ----- Pinned Questions editor ----- */

  const resetPinTransient = () => {
    setPinOverwriteConfirm(false);
    setPinGenError("");
    setPinError("");
    setPinGenSource("");
  };

  const openNewPin = (question = "") => {
    if (pinnedQuestions.length >= MAX_PINNED_QUESTIONS) {
      showToast(`You can pin up to ${MAX_PINNED_QUESTIONS} questions. Delete one before adding another.`, true);
      return;
    }
    pinGenSeqRef.current += 1;
    setPinGenerating(false);
    resetPinTransient();
    setPinDeleteConfirm(null);
    setPinDraft({ id: "", question, answer: "", icon: DEFAULT_PINNED_ICON });
  };

  const openEditPin = (pin: PinnedQuestion) => {
    pinGenSeqRef.current += 1;
    setPinGenerating(false);
    resetPinTransient();
    setPinDeleteConfirm(null);
    setPinDraft({ ...pin });
  };

  const closePinEditor = () => {
    pinGenSeqRef.current += 1;
    setPinGenerating(false);
    resetPinTransient();
    setPinDraft(null);
  };

  const updatePinQuestion = (question: string) => {
    setPinDraft((d) => (d ? { ...d, question } : d));
    setPinOverwriteConfirm(false);
    setPinGenError("");
    setPinError("");
  };

  const updatePinAnswer = (answer: string) => {
    setPinDraft((d) => (d ? { ...d, answer } : d));
    setPinGenError("");
    setPinError("");
    setPinGenSource("");
  };

  const updatePinIcon = (icon: string) => {
    setPinDraft((d) => (d ? { ...d, icon } : d));
  };

  const runPinGenerate = async () => {
    const draft = pinDraftRef.current;
    const q = draft?.question.trim() ?? "";
    if (!draft || !q) return;
    const seq = ++pinGenSeqRef.current;
    const targetId = draft.id;
    setPinOverwriteConfirm(false);
    setPinGenError("");
    setPinGenSource("");
    setPinGenerating(true);
    try {
      const res = await api.generatePinnedAnswer(q);
      if (seq !== pinGenSeqRef.current) return;
      const cur = pinDraftRef.current;
      // Discard stale output when the editor closed, switched entries, or the
      // question was edited while the request was in flight.
      if (!cur || cur.id !== targetId || cur.question.trim() !== q) return;
      setPinDraft((d) => (d && d.id === targetId && d.question.trim() === q ? { ...d, answer: res.answer } : d));
      setPinGenSource(res.source || "AI");
    } catch (e) {
      if (seq !== pinGenSeqRef.current) return;
      const cur = pinDraftRef.current;
      if (!cur || cur.id !== targetId || cur.question.trim() !== q) return;
      setPinGenError(String(e));
    } finally {
      if (seq === pinGenSeqRef.current) setPinGenerating(false);
    }
  };

  const requestPinGenerate = () => {
    const draft = pinDraftRef.current;
    if (!draft || !draft.question.trim() || pinGenerating) return;
    if (draft.answer.trim()) {
      // Never silently replace text the user already wrote or drafted.
      setPinOverwriteConfirm(true);
      return;
    }
    void runPinGenerate();
  };

  const savePinDraft = async () => {
    const draft = pinDraftRef.current;
    if (!draft || pinSaving) return;
    const question = draft.question.trim();
    const answer = draft.answer.trim();
    if (!question) { setPinError("Add a question before saving."); return; }
    if (!answer) { setPinError("Add an answer before saving."); return; }
    setPinSaving(true);
    setPinError("");
    try {
      const next = await api.savePinnedQuestion({ ...draft, question, answer });
      setPinnedQuestions(next);
      pinGenSeqRef.current += 1;
      setPinGenerating(false);
      resetPinTransient();
      setPinDraft(null);
      showToast(draft.id ? "Pinned question updated." : "Pinned question added to the overlay.");
    } catch (e) {
      setPinError(String(e));
    } finally {
      setPinSaving(false);
    }
  };

  const deletePin = async (id: string) => {
    try {
      const next = await api.deletePinnedQuestion(id);
      setPinnedQuestions(next);
      setPinDeleteConfirm(null);
      if (pinDraftRef.current?.id === id) {
        pinGenSeqRef.current += 1;
        setPinGenerating(false);
        resetPinTransient();
        setPinDraft(null);
      }
      showToast("Pinned question removed.");
    } catch (e) {
      showToast(String(e), true);
    }
  };

  const movePin = async (id: string, dir: -1 | 1) => {
    if (pinReordering) return;
    const idx = pinnedQuestions.findIndex((p) => p.id === id);
    const swap = idx + dir;
    if (idx < 0 || swap < 0 || swap >= pinnedQuestions.length) return;
    const ids = pinnedQuestions.map((p) => p.id);
    [ids[idx], ids[swap]] = [ids[swap], ids[idx]];
    setPinReordering(true);
    try {
      const next = await api.reorderPinnedQuestions(ids);
      setPinnedQuestions(next);
    } catch (e) {
      showToast(String(e), true);
    } finally {
      setPinReordering(false);
    }
  };

  const renderPinEditor = (draft: PinnedQuestion) => {
    const draftKey = draft.id || "new";
    const canGenerate = draft.question.trim().length > 0 && !pinGenerating;
    return (
      <div className="pin-editor" onMouseDown={(e) => e.stopPropagation()}>
        <div className="pin-editor-row">
          <div className="field pin-editor-field">
            <label htmlFor={`pin-q-${draftKey}`}>Question</label>
            <input id={`pin-q-${draftKey}`} type="text" value={draft.question}
              maxLength={MAX_PINNED_QUESTION_CHARS}
              placeholder="e.g. Tell me about a challenging project you worked on."
              onChange={(e) => updatePinQuestion(e.target.value)} />
          </div>
        </div>

        <div className="field pin-icon-field">
          <label id={`pin-icon-label-${draftKey}`}>Icon</label>
          <div className="pin-icon-picker" role="radiogroup" aria-labelledby={`pin-icon-label-${draftKey}`}>
            {PINNED_ICONS.map((opt) => {
              const selected = draft.icon === opt.id;
              return (
                <button key={opt.id} type="button" role="radio" aria-checked={selected}
                  className={`pin-icon-opt ${selected ? "active" : ""}`}
                  aria-label={opt.label} title={opt.label}
                  onClick={() => updatePinIcon(opt.id)}>
                  <opt.Icon size={15} aria-hidden="true" />
                </button>
              );
            })}
          </div>
        </div>

        <div className="field pin-editor-field">
          <div className="pin-answer-label-row">
            <label htmlFor={`pin-a-${draftKey}`}>Answer (Markdown supported)</label>
            <button type="button" className="btn sm soft pin-ai-btn" disabled={!canGenerate}
              title={!draft.question.trim()
                ? "Write a question first"
                : pinGenerating
                  ? "Drafting an answer…"
                  : "Draft an answer from your saved profile, resume, active mode and session context"}
              onClick={requestPinGenerate}>
              {pinGenerating
                ? <LoaderCircle size={13} className="spin" aria-hidden="true" />
                : <Sparkles size={13} aria-hidden="true" />}
              {pinGenerating ? "Drafting…" : "AI draft"}
            </button>
          </div>
          <textarea id={`pin-a-${draftKey}`} rows={8} value={draft.answer}
            maxLength={MAX_PINNED_ANSWER_CHARS}
            placeholder="Write the polished answer you want to read in the interview — or let AI draft one from your profile."
            onChange={(e) => updatePinAnswer(e.target.value)} />
          {pinOverwriteConfirm && (
            <div className="pin-overwrite" role="alertdialog" aria-label="Replace answer draft">
              <span>Replace your current answer draft with a fresh AI draft?</span>
              <div className="pin-overwrite-actions">
                <button type="button" className="btn sm primary" onClick={() => void runPinGenerate()}>
                  Replace draft
                </button>
                <button type="button" className="btn sm ghost" onClick={() => setPinOverwriteConfirm(false)}>
                  Keep mine
                </button>
              </div>
            </div>
          )}
          {pinGenSource && !pinGenerating && (
            <span className="hint">AI draft from {pinGenSource} — review it, then Save to pin.</span>
          )}
          {pinGenError && <div className="pin-inline-err" role="alert">{pinGenError}</div>}
          {pinError && <div className="pin-inline-err" role="alert">{pinError}</div>}
        </div>

        <div className="pin-editor-actions">
          <span className="hint pin-editor-hint">
            {draft.question.trim().length}/{MAX_PINNED_QUESTION_CHARS} question chars
          </span>
          <button type="button" className="btn ghost" onClick={closePinEditor}>Cancel</button>
          <button type="button" className="btn primary" disabled={pinSaving || !draft.question.trim() || !draft.answer.trim()}
            onClick={() => void savePinDraft()}>
            {pinSaving ? <LoaderCircle size={14} className="spin" aria-hidden="true" /> : <Check size={14} aria-hidden="true" />}
            {draft.id ? "Save changes" : "Pin question"}
          </button>
        </div>
      </div>
    );
  };

  const completeness = profileCompleteness(profile);
  const isLocalStt = settings.stt_engine !== "groq";
  const sttReady = isLocalStt ? activeLocalReady : settings.has_groq_key;
  const sttBadge = isLocalStt
    ? activeLocalReady
      ? `Local Whisper ready`
      : "Download model"
    : settings.has_groq_key
      ? "Groq connected"
      : "Key needed";
  const preset = settings.overlay_preset;
  const sttState = stt?.state ?? "off";
  const sttTone = sttState === "error" || sttState === "needs_model" ? "warn"
    : sttState === "loading" ? "" : sttReady ? "ok" : "warn";
  const sttStateLabel = !isLocalStt
    ? sttState === "error" ? "Groq STT error" : settings.has_groq_key ? "Groq Whisper ready" : "Groq key needed"
    : sttState === "loading" ? "Warming up…"
      : sttState === "error" ? "STT error"
        : activeLocalReady
          ? sttState === "ready"
            ? `Warmed${stt?.warm_ms ? ` in ${(stt.warm_ms / 1000).toFixed(1)}s` : ""}`
            : "Local STT ready"
          : "Model needed";
  const sttDetail = humanizeSttDetail(stt?.detail || (isLocalStt
    ? activeLocalReady
      ? `${activeLocalOption.name} (${sttLanguageLabel(activeLanguage)}) downloaded. Warms up automatically.`
      : `Download the ${sttLanguageLabel(activeLanguage)} model in Settings.`
    : "Add a Groq key in Settings."));
  const activeNav = NAV.find((n) => n.id === tab) ?? NAV[0];
  const localModelShort = activeLocalOption.name;
  const presetLabel = preset === "transparent" ? "Ghost" : preset === "semi" ? "Veil" : preset === "opaque" ? "Solid" : "Custom";
  const overlayPresetName = preset === "custom" ? `${settings.overlay_opacity}% custom` : preset === "semi" ? "Semi-transparent" : preset.charAt(0).toUpperCase() + preset.slice(1);
  return (
    <div className="app-frame">
      <TitleBar />
      <Aurora className="aurora-layer" />
      <div className="shell">
      <aside className="sidebar" aria-label="Loki navigation">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true"><LokiMark /></div>
          <div className="brand-copy">
            <h1>Loki</h1>
            <p>Interview Copilot</p>
          </div>
        </div>

        <nav className="nav" aria-label="Primary">
          {NAV_GROUPS.map((group) => (
            <div className="nav-group" key={group.label}>
              <span className="nav-label">{group.label}</span>
              {group.items.map((n) => (
                <button key={n.id} type="button" className={tab === n.id ? "active" : ""}
                  aria-current={tab === n.id ? "page" : undefined} onClick={() => setTab(n.id)}>
                  <span className="nav-icon"><n.Icon size={17} /></span>
                  <span>{n.label}</span>
                </button>
              ))}
            </div>
          ))}
        </nav>

        <div className="sidebar-quit">
          <span className="quit-label">Session</span>
          <button type="button" className="quit-btn" onClick={() => void quitLoki()}
            title="Quit Loki and stop listening / local Whisper">
            <Power size={16} aria-hidden="true" /> Quit Loki
          </button>
        </div>

        <div className="sidebar-foot">
          <div className="side-status">
            <span className={`dot ${listening ? (sttBusy ? "rec" : "on") : "idle"}`} />
            <span>{listening ? (sttBusy ? "Transcribing…" : vadSpeech ? "Hearing speech…" : "Listening…") : "Standby"}</span>
          </div>
          <div className="side-meta">
            <div className="row"><span>Speech</span><span className="row-val">{isLocalStt ? `Local Whisper · ${sttLanguageShort(activeLanguage)}` : `Groq API · ${sttLanguageShort(activeLanguage)}`}</span></div>
            <div className="row"><span>Model</span><span className="row-val">{isLocalStt ? `${localModelShort} · ${activeLocalOption.tag}` : "Groq Whisper · Api"}</span></div>
            <div className="row"><span>Overlay</span><span className="row-val">{presetLabel} · {settings.overlay_opacity}%</span></div>
            <div className="row"><span>Profile</span><span className="row-val">{completeness}% complete</span></div>
          </div>
        </div>
      </aside>

      <main className="main" ref={mainRef}>
        <header className="topbar">
          <div className="crumbs" aria-label="Current page">
            <span className="crumb-root">Loki</span>
            <ChevronRight size={13} aria-hidden="true" />
            <span className="crumb-current">{activeNav.label}</span>
          </div>
          <div className="topbar-actions">
            <button type="button" className="btn sm topbar-overlay"
              title={`Toggle overlay (${shortcutLabel})`}
              onClick={() => void api.toggleOverlay().catch((e) => showToast(String(e), true))}>
              <Eye size={15} /><span>Toggle overlay</span><span className="kbd">{shortcutLabel}</span>
            </button>
          </div>
        </header>

        {tab === "dashboard" && (
          <section className="page">
            <div className="page-head dashboard-head">
              <div>
                <div className="eyebrow"><Sparkles size={12} aria-hidden="true" /><span>Overview</span><Sparkles size={12} aria-hidden="true" /></div>
                <h2>Ready for your next interview</h2>
                <p>Loki listens during your interview, spots the question, and drafts an answer in your voice — grounded in your resume, experience, and the role you applied for.</p>
              </div>
              <div className="page-actions">
                <button type="button" className={`btn hero-cta ${listening ? "danger" : "primary"}`} onClick={() => void toggleListening()}>
                  {listening ? <><Square size={15} fill="currentColor" /> Stop listening</> : <><Mic size={16} /> Start listening</>}
                </button>
              </div>
            </div>

            <div className="grid grid-3">
              <article className="card stat-card bento-profile">
                <div className="stat-head">
                  <span className="stat-label">Profile completeness</span>
                  <span className="icon-tile"><User size={18} /></span>
                </div>
                <div className="stat-num">{completeness}<span className="stat-unit">%</span></div>
                <div className="progress" aria-hidden="true"><div style={{ width: `${completeness}%` }} /></div>
                <p className="sub">{completeness >= 70 ? "Strong profile — answers will sound specific to you." : "Add your resume and experience so answers reference your real work."}</p>
                <div className="card-foot">
                  <button type="button" className="btn sm bento-btn" onClick={() => setTab("resume")}>Import resume <ChevronRight size={14} /></button>
                </div>
              </article>

              <article className="card stat-card bento-transcription">
                <div className="stat-head">
                  <span className="stat-label">Transcription</span>
                  <span className="icon-tile"><AudioLines size={18} /></span>
                </div>
                <div className="stat-title">{isLocalStt ? "Local Whisper" : "Groq Whisper"}</div>
                <div className="stat-status">
                  <span className={`badge ${sttReady ? "ok" : "warn"}`}>{sttBadge}</span>
                  <span className="badge gold"><Languages size={12} aria-hidden="true" />{sttLanguageLabel(activeLanguage)}</span>
                </div>
                <p className="sub">{isLocalStt
                  ? activeLocalReady
                    ? `Runs locally on your CPU — no API key, no daily limit, works offline. Active model: ${localModelShort} (${sttLanguageLabel(activeLanguage)}) · ${activeLocalOption.tag}.`
                    : `Runs locally on your CPU — no API key, no daily limit, works offline. Download the ${sttLanguageLabel(activeLanguage)} model (${localModelShort}) in Settings.`
                  : "Whisper via Groq API, shared by English and French. Note the free tier's daily request limit; Local Whisper has none."}</p>
                {isLocalStt && (
                  <svg className="bento-wave" viewBox="0 0 260 24" preserveAspectRatio="none" aria-hidden="true" focusable="false">
                    <path className="bw-gold" vectorEffect="non-scaling-stroke"
                      d="M1 12h22c9 0 10-5 19-5s10 10 20 10 11-13 21-13 12 14 22 14 10-9 21-9 11 6 21 6 10-8 20-8 11 6 21 6 10-3 20-3 11 4 21 4 10-6 20-6h11" />
                    <path className="bw-emerald" vectorEffect="non-scaling-stroke"
                      d="M1 12h30c9 0 10 4 19 4s10-8 20-8 11 11 21 11 12-9 22-9 10 7 21 7 11-10 21-10 10 9 20 9 11-5 21-5 10 2 20 2 11-6 21-6 10 5 20 5h12" />
                  </svg>
                )}
                <div className="card-foot">
                  <button type="button" className="btn sm bento-btn" onClick={() => setTab("settings")}>STT settings <ChevronRight size={14} /></button>
                </div>
              </article>

              <article className="card stat-card bento-opacity">
                <div className="stat-head">
                  <span className="stat-label">Overlay opacity</span>
                  <span className="icon-tile"><Eye size={18} /></span>
                </div>
                <div className="stat-title">{overlayPresetName}</div>
                <div className="stat-status"><span className="badge gold"><span className="status-dot" />{settings.overlay_opacity}% opacity</span></div>
                <p className="sub">Ghost, Veil, or Solid — tune the floating overlay live, even mid-call.</p>
                <div className="card-foot">
                  <div className="opacity-seg" role="group" aria-label="Overlay opacity preset">
                    {OPACITY_PRESETS.map((p) => (
                      <button key={p.id} type="button" className={preset === p.id ? "active" : ""}
                        aria-pressed={preset === p.id} onClick={() => void applyTransparency(p.id)}>
                        {p.label}
                      </button>
                    ))}
                  </div>
                </div>
              </article>
            </div>

            <article className="card demo-card">
              <div className="card-head">
                <div className="card-title-group">
                  <span className="icon-tile sm"><Sparkles size={17} /></span>
                  <div>
                    <h3>Try it right now — no microphone needed</h3>
                    <p className="sub">Pick a typical interviewer question. Loki answers using your saved profile (or a local draft if no API key is set yet).</p>
                  </div>
                </div>
              </div>
              <div className="chip-row demo-chips">
                {DEMO_QUESTIONS.slice(0, 2).map((q) => (
                  <button key={q} type="button" className="demo-chip" disabled={generating} onClick={() => void generate(q)}>
                    <span>{q}</span><ChevronRight size={14} />
                  </button>
                ))}
              </div>
              {current && (
                <div className="answer-panel">
                  <div className="answer-meta">
                    <span className="answer-label">Latest draft</span>
                    <span className="badge">{current.source}</span>
                  </div>
                  <p className="question-text">“{current.question}”</p>
                  <Markdown className="answer-text">{current.answer}</Markdown>
                  <div className="answer-actions">
                    <button type="button" className="btn sm" onClick={() => { void navigator.clipboard.writeText(current.answer); showToast("Answer copied."); }}>
                      <Copy size={14} /> Copy answer
                    </button>
                  </div>
                </div>
              )}
            </article>

            <div className="grid grid-2 below-fold-grid">
              <article className="card">
                <div className="card-head">
                  <div className="card-title-group">
                    <span className="icon-tile sm"><WandSparkles size={17} /></span>
                    <div><h3>How it works</h3><p className="sub">From spoken question to grounded answer in five steps.</p></div>
                  </div>
                </div>
                <ol className="steps">
                  <li><span className="step-num">1</span><div><strong>Start listening</strong><span>Microphone, system audio, or both.</span></div></li>
                  <li><span className="step-num">2</span><div><strong>Silero VAD detects speech</strong><span>It waits for a natural pause at the end of the question.</span></div></li>
                  <li><span className="step-num">3</span><div><strong>Local Whisper transcribes</strong><span>Or Groq API if you prefer the cloud engine.</span></div></li>
                  <li><span className="step-num">4</span><div><strong>Loki drafts from your profile</strong><span>Answers stay grounded in your resume and experience.</span></div></li>
                  <li><span className="step-num">5</span><div><strong>Answer appears in the overlay</strong><span>Copy it with one click, or ask for a follow-up.</span></div></li>
                </ol>
                <div className="card-foot">
                  <button type="button" className="btn soft" onClick={() => setTab("live")}>Open Live Copilot <ChevronRight size={15} /></button>
                </div>
              </article>

              <article className="card">
                <div className="card-head">
                  <div className="card-title-group">
                    <span className="icon-tile sm"><History size={17} /></span>
                    <div><h3>Recent activity</h3><p className="sub">Answers you have drafted, saved on this computer.</p></div>
                  </div>
                  {history.length > 0 && (
                    <button type="button" className="btn sm ghost" onClick={() => setTab("history")}>View all <ChevronRight size={14} /></button>
                  )}
                </div>
                {history.length === 0 ? (
                  <div className="empty-inline">
                    <span className="empty-icon"><History size={20} /></span>
                    <p className="sub">No answers yet. Your questions and answers will be saved here automatically.</p>
                  </div>
                ) : (
                  <div className="activity-list">
                    {history.slice(0, 4).map((h, i) => (
                      <div className="activity-item" key={h.id}>
                        <span className="activity-index">{String(i + 1).padStart(2, "0")}</span>
                        <div className="activity-copy">
                          <p>{h.question}</p>
                          <span>{formatTime(h.created_at)} · {h.source}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </article>
            </div>
          </section>
        )}

        {tab === "live" && (
          <section className="page">
            <div className="page-head">
              <div>
                <div className="eyebrow eyebrow-line"><AudioLines size={12} aria-hidden="true" /><span>Live session</span><span className="eyebrow-rule" aria-hidden="true" /></div>
                <h2>Live Copilot</h2>
                <p>Start listening, or paste what the interviewer said. Loki detects the question and drafts a reply in your tone.</p>
              </div>
            </div>

            <article className="card capture-card">
              <div className="capture-head">
                <button type="button" className={`mic-btn ${listening ? "live" : ""}`} onClick={() => void toggleListening()}
                  aria-label={listening ? "Stop listening" : "Start listening"}>
                  {listening ? <Square size={24} fill="currentColor" /> : <Mic size={28} />}
                </button>
                <div className="capture-info">
                  <div className="capture-title-row">
                    <h3 className="capture-title">{listening ? (paused ? "Paused" : sttBusy ? "Transcribing…" : vadSpeech ? "Hearing speech…" : "Listening…") : "Ready when you are"}</h3>
                    <span className={`badge ${sttTone}`} title={sttDetail}>
                      {sttState === "loading" ? <LoaderCircle size={12} className="spin" /> : <AudioLines size={12} />}
                      {isLocalStt
                        ? `Local Whisper · ${localModelShort} · ${sttLanguageShort(activeLanguage)} · ${sttStateLabel}`
                        : `Groq Whisper · ${sttLanguageShort(activeLanguage)} · ${sttStateLabel}`}
                    </span>
                    {listening && (paused ? (
                      <span className="badge gold"><Pause size={12} /> Paused</span>
                    ) : (
                      <span className={`badge ${vadSpeech ? "ok" : ""}`} title={stt?.vad_detail || "Silero VAD speech decision"}>
                        {vadSpeech ? "Speech detected" : "Quiet"}
                      </span>
                    ))}
                    {listening && (
                      <button type="button" className="btn sm" onClick={() => void togglePause()}>
                        {paused ? <Play size={13} /> : <Pause size={13} />} {paused ? "Resume" : "Pause"}
                      </button>
                    )}
                  </div>
                  <p className="sub">Choose what Loki should hear. System audio only listens to the other party — never your own voice.</p>
                  <div className="pills source-seg" role="group" aria-label="Audio source">
                    <button type="button" className={`pill ${audioSource === "mic" ? "active" : ""}`} aria-pressed={audioSource === "mic"}
                      title="Microphone only" onClick={() => void pickAudioSource("mic")}>
                      <SourceGlyph id="mic" size={14} /> Microphone
                    </button>
                    <button type="button" className={`pill ${audioSource === "system" ? "active" : ""}`} aria-pressed={audioSource === "system"}
                      title="System audio only — transcribes the other party, not your mic" onClick={() => void pickAudioSource("system")}>
                      <SourceGlyph id="system" size={14} /> System audio only
                    </button>
                    <button type="button" className={`pill ${audioSource === "both" ? "active" : ""}`} aria-pressed={audioSource === "both"}
                      title="Microphone + system audio" onClick={() => void pickAudioSource("both")}>
                      <SourceGlyph id="both" size={14} /> Mic + system audio
                    </button>
                  </div>
                  <p className="sub capture-hint">{audioSourceHint(audioSource)}</p>
                </div>
              </div>

              <div className="wave-stage">
                <Waveform className="waveform-live" height={40} level={level} active={listening && !paused}
                  speech={vadSpeech} busy={sttBusy} label="Live audio" />
                <div className="wave-meta">
                  <span>{listening ? (paused ? "Transcriber paused" : sttBusy ? "Transcribing speech" : vadSpeech ? "Speech detected" : "Listening for speech") : "Waveform idle"}</span>
                  <span>{audioSource === "both" ? "Mic + system" : audioSource === "system" ? "System audio" : "Microphone"}</span>
                </div>
              </div>

              <div className="stt-meta">
                <span className={`stt-dot ${sttState === "loading" ? "wait" : sttReady && sttState !== "error" && sttState !== "needs_model" ? "ok" : "warn"}`} />
                <span className="stt-meta-msg">{sttDetail}</span>
                <span className="stt-meta-sep">·</span>
                <span className={`stt-meta-vad ${stt?.vad_ready ? "ok" : ""}`} title={stt?.vad_detail || undefined}>
                  {stt?.vad_ready ? "Silero VAD active" : stt?.vad_detail || "VAD status pending"}
                </span>
              </div>

              {audioSource !== "system" && audioSource !== "mic" && (
                <div className="source-meters">
                  <div className="source-meter">
                    <div className="sm-head"><span className="sm-label">Microphone level</span><span className="sm-value">{Math.round(micLevel * 100)}%</span></div>
                    <div className="progress"><div style={{ width: `${Math.round(micLevel * 100)}%` }} /></div>
                  </div>
                  <div className="source-meter">
                    <div className="sm-head"><span className="sm-label">System audio level</span><span className="sm-value">{Math.round(sysLevel * 100)}%</span></div>
                    <div className="progress"><div style={{ width: `${Math.round(sysLevel * 100)}%` }} /></div>
                    {listening && !paused && sysLevel < 0.05 && <span className="sm-hint">Silent — check your default output or play a sound.</span>}
                  </div>
                </div>
              )}
              {audioSource === "mic" && (
                <div className="source-meters single">
                  <div className="source-meter">
                    <div className="sm-head"><span className="sm-label">Microphone level</span><span className="sm-value">{Math.round(micLevel * 100)}%</span></div>
                    <div className="progress"><div style={{ width: `${Math.round(micLevel * 100)}%` }} /></div>
                  </div>
                </div>
              )}
              {audioSource === "system" && (
                <div className="source-meters single">
                  <div className="source-meter">
                    <div className="sm-head"><span className="sm-label">System audio level</span><span className="sm-value">{Math.round(sysLevel * 100)}%</span></div>
                    <div className="progress"><div style={{ width: `${Math.round(sysLevel * 100)}%` }} /></div>
                    {listening && !paused && sysLevel < 0.05 && <span className="sm-hint">Silent — check your default output or play a sound.</span>}
                  </div>
                </div>
              )}
            </article>

            <div className="grid grid-2" style={{ marginTop: 18 }}>
              <article className="card">
                <div className="card-head">
                  <div className="card-title-group">
                    <span className="icon-tile sm"><Sparkles size={17} /></span>
                    <div>
                      <h3>Paste what they asked</h3>
                      <p className="sub">Works instantly, with or without a microphone. Press <span className="kbd">Ctrl</span> + <span className="kbd">Enter</span> to answer.</p>
                    </div>
                  </div>
                </div>
                <textarea rows={4} value={manual} placeholder="e.g. Tell me about a project where you used PostgreSQL…"
                  onChange={(e) => setManual(e.target.value)}
                  onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) void generate(manual); }} />
                <div className="form-actions-inline">
                  <button type="button" className="btn primary" disabled={generating} onClick={() => void generate(manual)}>
                    {generating ? <><LoaderCircle size={15} className="spin" /> Drafting…</> : <><Sparkles size={16} /> Draft my answer</>}
                  </button>
                </div>
                <div className="card-divider" />
                <h3 className="sub-title">Or try a demo question</h3>
                <div className="chip-row">
                  {DEMO_QUESTIONS.slice(0, 3).map((q) => (
                    <button key={q} type="button" className="demo-chip" disabled={generating} onClick={() => void generate(q)}>
                      <span>{q}</span><ChevronRight size={14} />
                    </button>
                  ))}
                </div>
              </article>

              <article className="card">
                <div className="card-head">
                  <div className="card-title-group">
                    <span className="icon-tile sm"><Check size={17} /></span>
                    <div><h3>Latest answer</h3><p className="sub">Your draft appears here and in the floating overlay.</p></div>
                  </div>
                </div>
                {current ? (
                  <div className="answer-panel">
                    <div className="answer-meta">
                      <span className="answer-label">Question</span>
                      <span className="badge">{current.source}</span>
                    </div>
                    <p className="question-text">“{current.question}”</p>
                    <Markdown className="answer-text">{current.answer}</Markdown>
                    <div className="answer-actions">
                      <button type="button" className="btn sm primary" onClick={() => { void navigator.clipboard.writeText(current.answer); showToast("Answer copied."); }}><Copy size={14} /> Copy answer</button>
                    </div>
                  </div>
                ) : (
                  <div className="empty-inline">
                    <span className="empty-icon"><Sparkles size={20} /></span>
                    <p className="sub">Start listening or paste a question to see your draft here.</p>
                  </div>
                )}
                <div className="card-divider" />
                <h3 className="sub-title">This session</h3>
                <div className="feed">
                  {feed.length === 0 && <p className="sub" style={{ margin: 0 }}>Nothing yet this session.</p>}
                  {feed.map((f) => (
                    <div className="feed-item" key={f.id}>
                      <div className="q">{f.question}</div>
                      <Markdown className="a">{f.answer}</Markdown>
                    </div>
                  ))}
                </div>
              </article>
            </div>
          </section>
        )}

        {tab === "modes" && (
          <section className="page">
            <div className="page-head">
              <div>
                <div className="eyebrow eyebrow-line"><WandSparkles size={12} aria-hidden="true" /><span>Workspace</span><span className="eyebrow-rule" aria-hidden="true" /></div>
                <h2>Modes</h2>
                <p>Shape how Loki answers in each situation. Every mode carries its own instruction prompt, and the visibility switch adds or removes it from the copilot overlay instantly.</p>
              </div>
              <div className="page-actions">
                <button type="button" className="btn ghost" disabled={savingMode}
                  onClick={() => void restoreDefaultModes()}>
                  <RotateCcw size={15} /> {confirmResetModes ? "Click again to restore" : "Restore defaults"}
                </button>
                <button type="button" className="btn primary" disabled={savingMode || modes.length >= 24} onClick={startNewMode}>
                  <Plus size={16} /> New mode
                </button>
              </div>
            </div>

            <div className="modes-layout">
              <div className="mode-list" role="list" aria-label="Modes">
                {modes.map((m) => {
                  const selected = modeOriginalId === m.id;
                  const inOverlay = settings.overlay_mode === m.id;
                  return (
                    <div key={m.id} role="listitem"
                      className={`mode-card ${selected ? "selected" : ""} ${m.visible ? "" : "is-hidden"}`}>
                      <button type="button" className="mode-card-main" aria-pressed={selected}
                        onClick={() => selectModeForEdit(m)}>
                        <span className="icon-tile sm mode-card-icon"><ModeIcon name={m.icon} size={16} /></span>
                        <span className="mode-card-copy">
                          <span className="mode-card-title-row">
                            <strong>{m.label}</strong>
                            {inOverlay && <span className="badge ok">In overlay</span>}
                            {!m.visible && <span className="badge">Hidden</span>}
                          </span>
                          <span className="mode-card-id">{m.id}</span>
                          <span className="mode-card-prompt">{m.prompt}</span>
                        </span>
                      </button>
                      <div className="mode-card-vis">
                        <span className="vis-label">{m.visible ? "Shown" : "Hidden"}</span>
                        <Toggle label={`${m.visible ? "Hide" : "Show"} ${m.label} in the copilot overlay`}
                          on={m.visible} onChange={() => void toggleModeVisible(m)} />
                      </div>
                    </div>
                  );
                })}
              </div>

              <article className="card mode-editor">
                {modeDraft ? (
                  <>
                    <div className="card-head">
                      <div className="card-title-group">
                        <span className="icon-tile sm"><ModeIcon name={modeDraft.icon} size={17} /></span>
                        <div>
                          <h3>{modeOriginalId === null
                            ? "New mode"
                            : `Edit ${modes.find((m) => m.id === modeOriginalId)?.label || modeOriginalId}`}</h3>
                          <p className="sub">{modeOriginalId === null
                            ? "Name it, pick an icon, and describe how Loki should answer in this mode."
                            : "Prompt changes apply the next time Loki drafts an answer in this mode."}</p>
                        </div>
                      </div>
                    </div>

                    <div className="field">
                      <label htmlFor="mode-label">Mode name</label>
                      <input id="mode-label" type="text" maxLength={28} value={modeDraft.label}
                        placeholder="e.g. Sales call, System design, Behavioral…"
                        onChange={(e) => { setModeDraft({ ...modeDraft, label: e.target.value }); setModeError(""); }} />
                    </div>

                    {modeOriginalId === null ? (
                      <div className="field">
                        <label htmlFor="mode-id">Mode id <span className="hint-inline">lowercase letters, numbers, - and _</span></label>
                        <input id="mode-id" type="text" className="mono" maxLength={40} value={modeDraft.id}
                          placeholder="e.g. sales-call"
                          onChange={(e) => {
                            setModeDraft({ ...modeDraft, id: e.target.value.toLowerCase().replace(/[^a-z0-9_-]/g, "-") });
                            setModeError("");
                          }} />
                        <span className="hint">Short unique identifier used in settings and saved as the active overlay mode.</span>
                      </div>
                    ) : (
                      <div className="field">
                        <label>Mode id</label>
                        <div className="mode-id-readonly">
                          <code>{modeDraft.id}</code>
                          <span className="hint">Ids stay fixed so existing selections keep working.</span>
                        </div>
                      </div>
                    )}

                    <div className="field">
                      <label>Icon</label>
                      <div className="icon-picker" role="group" aria-label="Mode icon">
                        {MODE_ICONS.map(({ id, label, Icon }) => (
                          <button key={id} type="button" title={label} aria-label={label}
                            aria-pressed={modeDraft.icon === id}
                            className={`icon-pick ${modeDraft.icon === id ? "active" : ""}`}
                            onClick={() => setModeDraft({ ...modeDraft, icon: id })}>
                            <Icon size={16} aria-hidden="true" />
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="field">
                      <label htmlFor="mode-prompt">Instruction prompt
                        <span className="prompt-count">{modeDraft.prompt.length}/4000</span></label>
                      <textarea id="mode-prompt" rows={6} maxLength={4000} value={modeDraft.prompt}
                        placeholder="Tell Loki how to answer in this mode: tone, structure, length, what to emphasize…"
                        onChange={(e) => { setModeDraft({ ...modeDraft, prompt: e.target.value }); setModeError(""); }} />
                      <span className="hint">Sent as “Mode instructions: …” together with your profile when Loki drafts a reply in this mode.</span>
                    </div>

                    <div className="switch-list mode-vis-row">
                      <div className="switch-row">
                        <div>
                          <div className="t">Show in copilot overlay</div>
                          <div className="d">Toggles live — hidden modes leave the overlay pill row and the answer-style picker right away.</div>
                        </div>
                        <Toggle label="Show mode in copilot overlay" on={modeDraft.visible}
                          onChange={(v) => onEditorVisibleChange(v)} />
                      </div>
                    </div>

                    {modeError && (
                      <div className="shortcut-error" role="alert">
                        <AlertTriangle size={15} aria-hidden="true" />
                        <span>{modeError}</span>
                      </div>
                    )}

                    <div className="form-actions mode-editor-actions">
                      {modeOriginalId !== null && modeDirty && (
                        <span className="unsaved"><span className="status-dot" />Unsaved changes</span>
                      )}
                      {modeOriginalId !== null && (
                        <button type="button" className="btn danger" disabled={savingMode || modes.length <= 1}
                          title={modes.length <= 1 ? "Keep at least one mode" : undefined}
                          onClick={() => {
                            if (confirmDeleteMode) void deleteMode();
                            else {
                              setConfirmDeleteMode(true);
                              setModeError("");
                              window.setTimeout(() => setConfirmDeleteMode(false), 4000);
                            }
                          }}>
                          <Trash2 size={15} /> {confirmDeleteMode ? "Confirm delete" : "Delete"}
                        </button>
                      )}
                      <span className="mode-actions-spacer" />
                      {(modeDirty || modeOriginalId === null) && (
                        <button type="button" className="btn ghost" disabled={savingMode} onClick={cancelModeEdit}>
                          Cancel
                        </button>
                      )}
                      <button type="button" className="btn primary"
                        disabled={savingMode || (modeOriginalId !== null && !modeDirty)}
                        onClick={() => void saveModeDraft()}>
                        {savingMode ? <LoaderCircle size={15} className="spin" /> : <Check size={15} />}
                        {modeOriginalId === null ? "Create mode" : "Save mode"}
                      </button>
                    </div>
                  </>
                ) : (
                  <div className="empty-state mode-editor-empty">
                    <span className="empty-icon lg"><WandSparkles size={22} /></span>
                    <h3>Select a mode to edit</h3>
                    <p className="sub">Pick a mode from the list, or create a new one with its own instruction prompt.</p>
                  </div>
                )}
              </article>
            </div>
          </section>
        )}

        {tab === "shortcuts" && (
          <section className="page">
            <div className="page-head">
              <div>
                <div className="eyebrow eyebrow-line"><Keyboard size={12} aria-hidden="true" /><span>Workspace</span><span className="eyebrow-rule" aria-hidden="true" /></div>
                <h2>Shortcuts</h2>
                <p>Global shortcuts are registered with Windows, so they work while Loki is in the background and another app has focus. Toggle the overlay, switch audio sources, cycle the transcription language, pause or resume the transcriber, and stop or start listening.</p>
              </div>
              <div className="page-actions">
                <span className="badge ok"><ShieldCheck size={13} /> System-wide</span>
              </div>
            </div>

            <article className="card shortcut-card">
              <div className="card-head">
                <div className="card-title-group">
                  <span className="icon-tile sm"><Keyboard size={17} /></span>
                  <div>
                    <h3>Global shortcuts</h3>
                    <p className="sub">Record any key combination to replace a binding. Changes apply immediately and are saved for the next launch.</p>
                  </div>
                </div>
              </div>

              <div className="shortcut-list">
                {SHORTCUT_ROWS.map((row) => {
                  const current = shortcuts[row.key] || DEFAULT_SHORTCUTS[row.key];
                  const isRecording = recordingShortcut === row.key;
                  return (
                    <div className="shortcut-row" key={row.key}>
                      <span className="icon-tile sm shortcut-row-icon"><ShortcutIcon icon={row.icon} /></span>
                      <div className="shortcut-info">
                        <div className="shortcut-title-row">
                          <span className="t">{row.title}</span>
                          {row.badge && <span className="badge gold"><span className="status-dot" />{row.badge}</span>}
                        </div>
                        <span className="d">{row.description}</span>
                        <div className="shortcut-current">
                          <span className="shortcut-current-label">Current shortcut</span>
                          <ShortcutKeys value={current} />
                        </div>
                      </div>
                      <div className="shortcut-actions">
                        <button type="button" className={`btn ${isRecording ? "primary" : ""}`}
                          disabled={savingShortcut}
                          onClick={() => (isRecording ? cancelShortcutRecording() : startShortcutRecording(row.key))}>
                          {isRecording ? <Square size={13} fill="currentColor" /> : <Keyboard size={15} />}
                          {isRecording ? "Cancel recording" : "Record shortcut"}
                        </button>
                        {current !== DEFAULT_SHORTCUTS[row.key] && (
                          <button type="button" className="btn ghost sm" disabled={savingShortcut || recordingShortcut !== null}
                            onClick={() => void resetShortcut(row.key)}>
                            <RotateCcw size={14} /> Reset to {DEFAULT_SHORTCUTS[row.key]}
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>

              {recordingShortcut && (
                <div className="shortcut-recorder" role="status" aria-live="polite">
                  <span className="rec-dot" aria-hidden="true" />
                  <div>
                    <strong>Press a new shortcut for “{shortcutTitle(recordingShortcut)}”…</strong>
                    <span>Hold Ctrl, Alt, Shift or the Windows key with any letter, number, arrow, Space or punctuation key — or press a function key (F1–F24) on its own. Press Esc to cancel.</span>
                  </div>
                </div>
              )}

              {!recordingShortcut && pendingShortcut && pendingShortcut.value !== shortcuts[pendingShortcut.key] && (
                <div className="shortcut-pending">
                  <span className="shortcut-pending-label">{shortcutTitle(pendingShortcut.key)}</span>
                  <ShortcutKeys value={pendingShortcut.value} />
                  <span className="mode-actions-spacer" />
                  <button type="button" className="btn sm primary" disabled={savingShortcut}
                    onClick={() => void saveShortcut(pendingShortcut.key)}>
                    {savingShortcut ? <LoaderCircle size={13} className="spin" /> : <Check size={14} />} Save shortcut
                  </button>
                  <button type="button" className="btn sm ghost" disabled={savingShortcut}
                    onClick={() => { setPendingShortcut(null); setShortcutError(""); }}>
                    Discard
                  </button>
                </div>
              )}

              {shortcutError && (
                <div className="shortcut-error" role="alert">
                  <AlertTriangle size={15} aria-hidden="true" />
                  <span>{shortcutError}</span>
                </div>
              )}

              <div className="shortcut-notes">
                <div><span className="status-dot" /><span>Works even when the Loki dashboard isn’t focused.</span></div>
                <div><span className="status-dot" /><span>If Windows or another app already owns a combination, Loki keeps the previous working shortcuts and explains why.</span></div>
                <div><span className="status-dot" /><span>A single letter or number must be paired with Ctrl, Alt or Shift so it never fires while typing; function keys work alone.</span></div>
              </div>
            </article>
          </section>
        )}

        {tab === "profile" && (
          <section className="page">
            <div className="page-head">
              <div>
                <div className="eyebrow"><User size={13} /> Grounding</div>
                <h2>My Profile</h2>
                <p>This is what makes Loki sound like you. Everything is stored only on this computer and sent to your chosen LLM provider when you generate an answer.</p>
              </div>
              <div className="page-actions">
                <span className="badge ok"><ShieldCheck size={13} /> Stored on this PC</span>
              </div>
            </div>
            <article className="card pinned-card">
              <div className="card-head pinned-card-head">
                <div className="card-title-group">
                  <span className="icon-tile sm"><PinnedIcon name="sparkles" size={17} /></span>
                  <div>
                    <h3>Pinned Questions</h3>
                    <p className="sub">Save up to {MAX_PINNED_QUESTIONS} questions with polished answers. Each one appears as an icon in the overlay’s mode row — click it to open an attached side wing without disturbing your current answer.</p>
                  </div>
                </div>
                <span className={`badge ${pinnedQuestions.length >= MAX_PINNED_QUESTIONS ? "gold" : ""}`}>
                  {pinnedQuestions.length} / {MAX_PINNED_QUESTIONS} pinned
                </span>
              </div>

              {pinnedQuestions.length === 0 && !pinDraft && (
                <div className="pinned-empty">
                  <div className="pinned-empty-copy">
                    <strong>No pinned questions yet</strong>
                    <p className="sub">Start from a common interviewer question or write your own — then edit the answer or let AI draft it from your profile.</p>
                  </div>
                  <div className="pin-suggestions" role="group" aria-label="Suggested questions">
                    {PINNED_SUGGESTIONS.map((q) => (
                      <button key={q} type="button" className="pin-suggestion" onClick={() => openNewPin(q)}>
                        <Plus size={12} aria-hidden="true" /> {q}
                      </button>
                    ))}
                  </div>
                  <button type="button" className="btn soft" onClick={() => openNewPin()}>
                    <Plus size={14} /> Add your own question
                  </button>
                </div>
              )}

              {(pinnedQuestions.length > 0 || pinDraft) && (
                <>
                  {pinnedQuestions.length > 0 && (
                    <ul className="pinned-list">
                      {pinnedQuestions.map((pin, index) => {
                        const editing = pinDraft?.id === pin.id;
                        return (
                          <li key={pin.id} className={`pinned-item ${editing ? "editing" : ""}`}>
                            {editing && pinDraft ? renderPinEditor(pinDraft) : (
                              <div className="pinned-row">
                                <span className="pinned-row-icon" aria-hidden="true">
                                  <PinnedIcon name={pin.icon} size={16} />
                                </span>
                                <div className="pinned-row-copy">
                                  <strong className="pinned-row-q">{pin.question}</strong>
                                  <p className="pinned-row-a">{pin.answer}</p>
                                </div>
                                <div className="pinned-row-actions">
                                  <button type="button" className="btn sm ghost icon-only"
                                    aria-label={`Move "${pin.question}" up`} title="Move up"
                                    disabled={index === 0 || pinReordering || !!pinDraft}
                                    onClick={() => void movePin(pin.id, -1)}>
                                    <ChevronUp size={15} />
                                  </button>
                                  <button type="button" className="btn sm ghost icon-only"
                                    aria-label={`Move "${pin.question}" down`} title="Move down"
                                    disabled={index === pinnedQuestions.length - 1 || pinReordering || !!pinDraft}
                                    onClick={() => void movePin(pin.id, 1)}>
                                    <ChevronDown size={15} />
                                  </button>
                                  <button type="button" className="btn sm ghost"
                                    aria-label={`Edit "${pin.question}"`} title="Edit"
                                    disabled={!!pinDraft} onClick={() => openEditPin(pin)}>
                                    <Pencil size={14} /> Edit
                                  </button>
                                  {pinDeleteConfirm === pin.id ? (
                                    <span className="pin-delete-confirm" role="group" aria-label="Confirm delete">
                                      <button type="button" className="btn sm danger"
                                        onClick={() => void deletePin(pin.id)}>Delete</button>
                                      <button type="button" className="btn sm ghost"
                                        onClick={() => setPinDeleteConfirm(null)}>Cancel</button>
                                    </span>
                                  ) : (
                                    <button type="button" className="btn sm ghost icon-only"
                                      aria-label={`Delete "${pin.question}"`} title="Delete"
                                      onClick={() => setPinDeleteConfirm(pin.id)}>
                                      <Trash2 size={15} />
                                    </button>
                                  )}
                                </div>
                              </div>
                            )}
                          </li>
                        );
                      })}
                    </ul>
                  )}

                  {pinDraft && pinDraft.id === "" && (
                    <div className="pinned-new">
                      {pinDraft.question.trim() === "" && (
                        <div className="pin-suggestions" role="group" aria-label="Suggested questions">
                          {PINNED_SUGGESTIONS.slice(0, 6).map((q) => (
                            <button key={q} type="button" className="pin-suggestion"
                              onClick={() => updatePinQuestion(q)}>
                              {q}
                            </button>
                          ))}
                        </div>
                      )}
                      {renderPinEditor(pinDraft)}
                    </div>
                  )}

                  {!pinDraft && pinnedQuestions.length > 0 && (
                    <div className="pinned-card-foot">
                      {pinnedQuestions.length < MAX_PINNED_QUESTIONS ? (
                        <button type="button" className="btn soft" onClick={() => openNewPin()}>
                          <Plus size={14} /> Add question
                        </button>
                      ) : (
                        <span className="hint">You’ve pinned {MAX_PINNED_QUESTIONS} of {MAX_PINNED_QUESTIONS} questions — delete one to add another.</span>
                      )}
                    </div>
                  )}
                </>
              )}
            </article>

            <div className="card profile-card">
              <div className="completeness-panel">
                <div className="completeness-head">
                  <div>
                    <span className="stat-label">Profile strength</span>
                    <div className="completeness-num">{completeness}<span className="stat-unit">%</span></div>
                  </div>
                  <span className="badge">{profile.resume_name ? `Resume: ${profile.resume_name}` : "No resume yet"}</span>
                </div>
                <div className="progress" aria-hidden="true"><div style={{ width: `${completeness}%` }} /></div>
                <p className="sub">{completeness >= 70 ? "Strong profile — answers will sound specific to you." : "Complete more fields below, or import your resume, for more specific answers."}</p>
              </div>

              <div className="form-section">
                <div className="section-head">
                  <h3>Identity &amp; targets</h3>
                  <p className="sub">Who you are, the role you want, and how answers should sound.</p>
                </div>
                <div className="grid grid-2">
                  <div className="field"><label htmlFor="profile-name">Full name</label>
                    <input id="profile-name" type="text" value={profile.full_name} placeholder="Your name" onChange={(e) => setField("full_name", e.target.value)} /></div>
                  <div className="field"><label htmlFor="profile-role">Target role</label>
                    <input id="profile-role" type="text" value={profile.target_role} placeholder="e.g. Frontend Developer Intern" onChange={(e) => setField("target_role", e.target.value)} /></div>
                  <div className="field"><label htmlFor="profile-company">Target company / type</label>
                    <input id="profile-company" type="text" value={profile.target_company} placeholder="e.g. Fintech startup, product-based" onChange={(e) => setField("target_company", e.target.value)} /></div>
                  <div className="field"><label htmlFor="profile-years">Years of experience</label>
                    <input id="profile-years" type="text" value={profile.years_experience} placeholder="e.g. 2 years, final-year student" onChange={(e) => setField("years_experience", e.target.value)} /></div>
                  <div className="field"><label htmlFor="profile-location">Location</label>
                    <input id="profile-location" type="text" value={profile.location} placeholder="City, country (optional)" onChange={(e) => setField("location", e.target.value)} /></div>
                  <div className="field"><label htmlFor="profile-skills">Skills (comma separated)</label>
                    <input id="profile-skills" type="text" value={profile.skills} placeholder="React, TypeScript, PostgreSQL…" onChange={(e) => setField("skills", e.target.value)} /></div>
                </div>
                <div className="field">
                  <label>Preferred tone</label>
                  <div className="pills">
                    {TONES.map((t) => (
                      <button key={t.id} type="button" className={`pill ${profile.tone === t.id ? "active" : ""}`}
                        aria-pressed={profile.tone === t.id} title={t.hint} onClick={() => setField("tone", t.id)}>
                        {profile.tone === t.id && <Check size={14} />}{t.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <div className="form-section">
                <div className="section-head">
                  <h3>Experience narrative</h3>
                  <p className="sub">Concrete details and numbers make answers specific and credible.</p>
                </div>
                <div className="field"><label htmlFor="profile-summary">Professional summary</label>
                  <textarea id="profile-summary" rows={3} value={profile.summary} placeholder="2–3 sentences: who you are, what you build, what you're looking for."
                    onChange={(e) => setField("summary", e.target.value)} /></div>
                <div className="field"><label htmlFor="profile-education">Education</label>
                  <textarea id="profile-education" rows={3} value={profile.education} placeholder="Degree, university, years, relevant coursework/GPA."
                    onChange={(e) => setField("education", e.target.value)} /></div>
                <div className="field"><label htmlFor="profile-work">Work experience</label>
                  <textarea id="profile-work" rows={4} value={profile.work_experience} placeholder="Role — company (dates). What you built and the impact, with numbers where you can."
                    onChange={(e) => setField("work_experience", e.target.value)} /></div>
                <div className="field"><label htmlFor="profile-projects">Key projects</label>
                  <textarea id="profile-projects" rows={4} value={profile.projects} placeholder="Project name, stack, what it does, your role, result."
                    onChange={(e) => setField("projects", e.target.value)} /></div>
                <div className="field"><label htmlFor="profile-notes">Anything else Loki should know</label>
                  <textarea id="profile-notes" rows={3} value={profile.custom_notes} placeholder="Preferred salary range, availability, visa status, stories you love telling, weaknesses + how you handle them…"
                    onChange={(e) => setField("custom_notes", e.target.value)} />
                  <span className="hint">Never invent facts: Loki is instructed to use only what you write here and in your resume.</span></div>
              </div>

              <div className="form-actions">
                {dirtyProfile && <span className="unsaved"><span className="status-dot" />Unsaved changes</span>}
                <button type="button" className={`btn ${dirtyProfile ? "primary" : ""}`} onClick={() => void saveProfile()}>Save profile</button>
              </div>
            </div>

          </section>
        )}

        {tab === "resume" && (
          <section className="page">
            <div className="page-head">
              <div>
                <div className="eyebrow"><FileText size={13} /> Grounding</div>
                <h2>Resume</h2>
                <p>Drop your resume once. Loki extracts its text and uses it as grounding for every answer — so it mentions your actual projects, stack, and achievements.</p>
              </div>
            </div>
            <div
              className={`dropzone ${dragOver ? "over" : ""}`}
              onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault(); setDragOver(false);
                const f = e.dataTransfer.files?.[0];
                if (f) void importFile(f);
              }}
            >
              <span className="dropzone-icon"><FileText size={28} /></span>
              <strong>Drag &amp; drop your resume here</strong>
              <p className="sub">PDF, TXT, or Markdown · Extracted locally on this PC</p>
              <label className="btn primary">
                <FileText size={16} /> Browse files
                <input type="file" accept=".pdf,.txt,.md" hidden
                  onChange={(e) => { const f = e.target.files?.[0]; if (f) void importFile(f); e.target.value = ""; }} />
              </label>
            </div>
            {profile.resume_text ? (
              <div className="card" style={{ marginTop: 16 }}>
                <div className="card-head">
                  <div className="card-title-group">
                    <span className="icon-tile sm"><FileText size={17} /></span>
                    <div>
                      <h3>{profile.resume_name || "Resume text"}</h3>
                      <p className="sub">Edit the extracted text directly — this edited version is what Loki uses. Remember to save your profile.</p>
                    </div>
                  </div>
                  <span className="badge ok">{profile.resume_text.length.toLocaleString()} chars extracted</span>
                </div>
                <textarea className="mono resume-editor" rows={14} value={profile.resume_text}
                  onChange={(e) => setField("resume_text", e.target.value)} />
                <div className="form-actions">
                  <button type="button" className="btn danger" onClick={() => { setField("resume_text", ""); setField("resume_name", ""); }}>
                    <Trash2 size={15} /> Remove resume
                  </button>
                  <button type="button" className="btn primary" onClick={() => void saveProfile()}>Save resume text</button>
                </div>
              </div>
            ) : (
              <div className="card empty-state" style={{ marginTop: 16 }}>
                <span className="empty-icon lg"><FileText size={24} /></span>
                <h3>No resume yet</h3>
                <p className="sub">Without it, Loki relies on the Profile tab. With it, answers get much more specific — hiring managers notice the difference between generic and grounded.</p>
                <button type="button" className="btn" onClick={() => setTab("profile")}>Fill profile manually instead</button>
              </div>
            )}
          </section>
        )}

        {tab === "settings" && (
          <section className="page">
            <div className="page-head">
              <div>
                <div className="eyebrow"><SettingsIcon size={13} /> System</div>
                <h2>Settings &amp; Overlay</h2>
                <p>Transcription runs locally by default, with no API limit. Groq, Gemini, and OpenRouter keys power answer generation with automatic fallback — and stay on this computer.</p>
              </div>
            </div>

            <article className="card">
              <div className="card-head">
                <div className="card-title-group">
                  <span className="icon-tile sm"><Eye size={17} /></span>
                  <div>
                    <h3>Overlay transparency</h3>
                    <p className="sub">Applies instantly to the floating overlay window. Try switching while a call is running.</p>
                  </div>
                </div>
                <span className="badge ok"><span className="status-dot" />Live preview</span>
              </div>

              <div className="seg">
                <button type="button" className={preset === "transparent" ? "active" : ""} aria-pressed={preset === "transparent"}
                  onClick={() => void applyTransparency("transparent")}>
                  <span className="swatch swatch-ghost" aria-hidden="true" />
                  <span className="seg-copy"><strong>Transparent</strong><small>Ghost — 62% scrim</small></span>
                  {preset === "transparent" && <span className="seg-check"><Check size={13} /></span>}
                </button>
                <button type="button" className={preset === "semi" ? "active" : ""} aria-pressed={preset === "semi"}
                  onClick={() => void applyTransparency("semi")}>
                  <span className="swatch swatch-veil" aria-hidden="true" />
                  <span className="seg-copy"><strong>Semi-transparent</strong><small>Veil — 80% scrim</small></span>
                  {preset === "semi" && <span className="seg-check"><Check size={13} /></span>}
                </button>
                <button type="button" className={preset === "opaque" ? "active" : ""} aria-pressed={preset === "opaque"}
                  onClick={() => void applyTransparency("opaque")}>
                  <span className="swatch swatch-solid" aria-hidden="true" />
                  <span className="seg-copy"><strong>Opaque</strong><small>Solid — full card, 100%</small></span>
                  {preset === "opaque" && <span className="seg-check"><Check size={13} /></span>}
                </button>
              </div>

              <div className="slider-field">
                <div className="slider-head">
                  <label htmlFor="overlay-opacity">Fine-tune opacity</label>
                  <span className="slider-value">{settings.overlay_opacity}%</span>
                </div>
                <input id="overlay-opacity" type="range" min={55} max={100} value={settings.overlay_opacity}
                  onChange={(e) => void applyTransparency("custom", Number(e.target.value))} />
                <span className="hint">55% minimum keeps overlay text readable over any background (WCAG AA) · 100% = solid</span>
              </div>

              <div className="grid grid-2">
                <div className="field"><label htmlFor="overlay-mode">Answer style (overlay mode)</label>
                  <select id="overlay-mode" value={settings.overlay_mode} onChange={(e) => void applyFlag({ overlay_mode: e.target.value })}>
                    {overlayModeSelectOptions.map((m) => (
                      <option key={m.id} value={m.id}>{m.label}</option>
                    ))}
                    {overlayModeMissing && <option value={settings.overlay_mode}>{settings.overlay_mode} (hidden)</option>}
                  </select>
                  <span className="hint">Also switchable from the pills at the top of the overlay. <button type="button" className="link-btn" onClick={() => setTab("modes")}>Manage modes</button></span></div>
                <div className="field"><label htmlFor="overlay-size">Overlay size</label>
                  <select id="overlay-size" value={settings.overlay_size} onChange={(e) => void applyFlag({ overlay_size: e.target.value })}>
                    <option value="s">Small (420×260)</option>
                    <option value="m">Medium (540×330)</option>
                    <option value="l">Large (640×420)</option>
                    <option value="xl">XL (720×500)</option>
                    <option value="full">Full (960×640)</option>
                  </select>
                  <span className="hint">Applies when the overlay expands.</span></div>
              </div>

              <div className="field settings-source-field">
                <div style={{ display: "flex", alignItems: "flex-end", justifyContent: "space-between", gap: 16, flexWrap: "wrap" }}>
                  <div style={{ display: "flex", flexDirection: "column", gap: 6, minWidth: 0 }}>
                    <label>Audio source</label>
                    <div className="pills source-seg" role="group" aria-label="Audio source">
                      <button type="button" className={`pill ${audioSource === "mic" ? "active" : ""}`} aria-pressed={audioSource === "mic"}
                        onClick={() => void pickAudioSource("mic")}><SourceGlyph id="mic" size={14} /> Microphone</button>
                      <button type="button" className={`pill ${audioSource === "system" ? "active" : ""}`} aria-pressed={audioSource === "system"}
                        onClick={() => void pickAudioSource("system")}><SourceGlyph id="system" size={14} /> System audio only</button>
                      <button type="button" className={`pill ${audioSource === "both" ? "active" : ""}`} aria-pressed={audioSource === "both"}
                        onClick={() => void pickAudioSource("both")}><SourceGlyph id="both" size={14} /> Mic + system audio</button>
                    </div>
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 6, minWidth: 0 }}>
                    <label>Default overlay tab</label>
                    <div className="pills source-seg" role="group" aria-label="Default overlay tab">
                      <button type="button" className={`pill ${settings.overlay_default_view === "listen" ? "active" : ""}`}
                        aria-pressed={settings.overlay_default_view === "listen"}
                        onClick={() => void applyFlag({ overlay_default_view: "listen" })}><Mic size={14} /> Listen</button>
                      <button type="button" className={`pill ${settings.overlay_default_view === "ask" ? "active" : ""}`}
                        aria-pressed={settings.overlay_default_view === "ask"}
                        onClick={() => void applyFlag({ overlay_default_view: "ask" })}><Sparkles size={14} /> Ask</button>
                    </div>
                  </div>
                </div>
                <span className="hint">{audioSourceHint(audioSource)} Default tab: Listen.</span>
              </div>

              <div className="preview-stage" aria-label="Overlay transparency preview">
                <div className="overlay-preview" style={{ "--preview-alpha": settings.overlay_opacity / 100 } as CSSProperties}>
                  <div className="preview-kicker">PREVIEW — {preset === "custom" ? "CUSTOM" : preset.toUpperCase()} · {settings.overlay_opacity}%</div>
                  <div className="preview-text">“Tell me about yourself.” → “I'm a developer focused on fast, user-facing products…”</div>
                </div>
              </div>

              <div className="switch-list">
                <div className="switch-row">
                  <div><div className="t">Always on top</div><div className="d">Overlay stays above your meeting and other apps.</div></div>
                  <Toggle label="Always on top" on={settings.always_on_top} onChange={(v) => void applyFlag({ always_on_top: v })} />
                </div>
                <div className="switch-row">
                  <div><div className="t">Click-through overlay</div><div className="d">Mouse clicks pass through the overlay to the app beneath. Turn off to scroll or copy inside it.</div></div>
                  <Toggle label="Click-through" on={settings.click_through} onChange={(v) => void applyFlag({ click_through: v })} />
                </div>
                <div className="switch-row">
                  <div><div className="t">Auto-answer detected questions</div><div className="d">When live transcription hears a question, draft a reply automatically.</div></div>
                  <Toggle label="Auto-answer" on={settings.auto_answer} onChange={(v) => void applyFlag({ auto_answer: v })} />
                </div>
              </div>
            </article>

            <article className="card" style={{ marginTop: 16 }}>
              <div className="card-head">
                <div className="card-title-group">
                  <span className="icon-tile sm"><ShieldCheck size={17} /></span>
                  <div>
                    <h3>Screenshots &amp; screen sharing</h3>
                    <p className="sub">Choose whether each Loki window appears in screenshots, recordings, and screen shares. Hidden windows stay visible to you. Requires Windows 10 version 2004 or newer.</p>
                  </div>
                </div>
              </div>
              <div className="switch-list">
                <div className="switch-row">
                  <div>
                    <div className="t">Main window (dashboard)</div>
                    <div className="d">The Loki dashboard with profile, history, and settings.</div>
                  </div>
                  <div className="pills" role="group" aria-label="Main window visibility in screenshots and screen sharing">
                    <button type="button" className={`pill ${!settings.hide_main_from_capture ? "active" : ""}`}
                      aria-pressed={!settings.hide_main_from_capture}
                      onClick={() => void applyCapturePrivacy({ hide_main_from_capture: false })}>
                      <Eye size={15} /> Shown
                    </button>
                    <button type="button" className={`pill ${settings.hide_main_from_capture ? "active" : ""}`}
                      aria-pressed={settings.hide_main_from_capture}
                      onClick={() => void applyCapturePrivacy({ hide_main_from_capture: true })}>
                      <EyeOff size={15} /> Hidden
                    </button>
                  </div>
                </div>
                <div className="switch-row">
                  <div>
                    <div className="t">Copilot overlay</div>
                    <div className="d">The floating answer window that sits over your call.</div>
                  </div>
                  <div className="pills" role="group" aria-label="Copilot overlay visibility in screenshots and screen sharing">
                    <button type="button" className={`pill ${!settings.hide_overlay_from_capture ? "active" : ""}`}
                      aria-pressed={!settings.hide_overlay_from_capture}
                      onClick={() => void applyCapturePrivacy({ hide_overlay_from_capture: false })}>
                      <Eye size={15} /> Shown
                    </button>
                    <button type="button" className={`pill ${settings.hide_overlay_from_capture ? "active" : ""}`}
                      aria-pressed={settings.hide_overlay_from_capture}
                      onClick={() => void applyCapturePrivacy({ hide_overlay_from_capture: true })}>
                      <EyeOff size={15} /> Hidden
                    </button>
                  </div>
                </div>
              </div>
            </article>

            <article className="card stt-settings-card" style={{ marginTop: 16 }}>
              <div className="card-head">
                <div className="card-title-group">
                  <span className="icon-tile sm"><AudioLines size={17} /></span>
                  <div>
                    <h3>Speech-to-text engine</h3>
                    <p className="sub">Silero VAD listens for real speech and sends each sentence to Whisper as soon as you pause. English and French each keep their own local model; switching language never restarts capture or VAD.</p>
                  </div>
                </div>
              </div>

              <div className="stt-language-block">
                <div className="field">
                  <label>Transcription language</label>
                  <div className="lang-seg" role="group" aria-label="Transcription language">
                    {STT_LANGUAGES.map((l) => {
                      const savedFile = l.id === "fr"
                        ? (settings.local_model_fr || DEFAULT_LOCAL_MODELS.fr)
                        : (settings.local_model_en || DEFAULT_LOCAL_MODELS.en);
                      const savedOpt = modelOption(savedFile, l.id);
                      const active = activeLanguage === l.id;
                      return (
                        <button key={l.id} type="button" className={`lang-option ${active ? "active" : ""}`}
                          aria-pressed={active} disabled={switchingLanguage}
                          title={`${savedOpt.name} (${l.label}) · ${savedOpt.tag}`}
                          onClick={() => void pickLanguage(l.id)}>
                          <span className="lang-option-top">
                            <Languages size={14} aria-hidden="true" />
                            <span className="lang-option-name">{l.label}</span>
                            {active && <Check size={13} aria-hidden="true" />}
                          </span>
                          <span className="lang-option-model">
                            <span>{savedOpt.name}</span>
                            <ModelTag icon={savedOpt.tagIcon} label={savedOpt.tag} />
                          </span>
                        </button>
                      );
                    })}
                  </div>
                  <span className="hint">
                    Each language keeps its own saved local model. Press <span className="kbd">{languageShortcut}</span> or click the EN/FR button in the overlay to switch instantly — capture, VAD and pause state stay untouched, and stale results from the previous language are discarded.
                  </span>
                </div>
                <div className="stt-auto-detect">
                  <div>
                    <div className="t">Auto-detect English / French</div>
                    <div className="d">Optional saved preference for automatic EN/FR detection. Manual switching with {languageShortcut} always takes effect immediately.</div>
                  </div>
                  <Toggle label="Auto-detect English or French" on={!!settings.auto_detect_language}
                    onChange={(v) => void applyFlag({ auto_detect_language: v })} />
                </div>
              </div>

              <div className="pills" style={{ marginBottom: 16 }}>
                <button type="button" className={`pill ${isLocalStt ? "active" : ""}`} aria-pressed={isLocalStt}
                  onClick={() => void applyFlag({ stt_engine: "local", active_language: activeLanguage, local_model: activeLocalModel })}>
                  <Mic size={15} /> Local Whisper (recommended)
                </button>
                <button type="button" className={`pill ${!isLocalStt ? "active" : ""}`} aria-pressed={!isLocalStt}
                  onClick={() => void pickGroqStt()}>
                  <Cloud size={15} /> Groq Whisper <ModelTag icon="api" label="Api" />
                </button>
              </div>
              {isLocalStt && (
                <>
                  <div className="feature-note">
                    <Sparkles size={16} />
                    <span><strong>Local Whisper</strong> runs on your CPU — no API key, no daily request limit, works offline. Each language's saved model is preloaded and kept warm so switching or your first answer does not wait for it.</span>
                  </div>
                  <div className="field stt-model-field">
                    <label htmlFor="local-model-trigger">{sttLanguageLabel(activeLanguage)} local model</label>
                    <div className={`stt-picker-wrap settings-picker ${modelMenuOpen ? "open" : ""}`} ref={modelMenuWrapRef}>
                      <button id="local-model-trigger" type="button" ref={modelMenuTriggerRef}
                        className={`stt-picker ${modelMenuOpen ? "open" : ""}`}
                        disabled={switchingModel}
                        aria-haspopup="menu" aria-expanded={modelMenuOpen} aria-controls="settings-stt-menu"
                        aria-label={`${sttLanguageLabel(activeLanguage)} local Whisper model — ${activeLocalOption.name}`}
                        onClick={() => setModelMenuOpen((v) => !v)}>
                        <span className="stt-picker-current">
                          <span className="stt-picker-name">{activeLocalOption.name}</span>
                          <ModelTag icon={activeLocalOption.tagIcon} label={activeLocalOption.tag} />
                          <span className="stt-picker-size">{activeLocalOption.sizeMb} MB</span>
                        </span>
                        <ChevronDown size={14} className="stt-picker-chevron" aria-hidden="true" />
                      </button>
                      {modelMenuOpen && (
                        <div id="settings-stt-menu" className="stt-menu" role="menu"
                          aria-label={`${sttLanguageLabel(activeLanguage)} local Whisper model`}
                          onKeyDown={onModelMenuKeyDown}>
                          <div className="stt-menu-section" role="presentation">Local Whisper · {sttLanguageLabel(activeLanguage)}</div>
                          {WHISPER_MODELS[activeLanguage].map((m) => {
                            const ready = localReady[m.file];
                            const selected = isLocalStt && activeLocalModel === m.file;
                            return (
                              <button key={m.file} type="button" role="menuitemradio" aria-checked={selected}
                                className={`stt-menu-item ${selected ? "active" : ""}`}
                                disabled={switchingModel}
                                title={`${m.blurb} · ${m.sizeMb} MB`}
                                onClick={() => void selectModel(m.file)}>
                                <span className="stt-menu-item-main">
                                  <span className="stt-menu-item-name">{m.name}</span>
                                  <ModelTag icon={m.tagIcon} label={m.tag} />
                                </span>
                                <span className="stt-menu-item-meta">
                                  {selected && <Check size={14} aria-hidden="true" />}
                                  {ready === false && <span className="stt-menu-item-note">Not downloaded</span>}
                                  {ready !== false && <span className="stt-menu-item-size">{m.sizeMb} MB</span>}
                                </span>
                              </button>
                            );
                          })}
                          <div className="stt-menu-sep" role="separator" />
                          <div className="stt-menu-section" role="presentation">Groq API · shared</div>
                          <button type="button" role="menuitemradio" aria-checked={!isLocalStt}
                            className={`stt-menu-item ${!isLocalStt ? "active" : ""}`}
                            disabled={!settings.has_groq_key || switchingModel}
                            title={settings.has_groq_key
                              ? "Groq Whisper — shared by English and French (uses your saved Groq key and model)"
                              : "Groq Whisper needs a Groq API key — add one below."}
                            onClick={() => void pickGroqStt()}>
                            <span className="stt-menu-item-main">
                              <span className="stt-menu-item-name">{GROQ_STT_META.name}</span>
                              <ModelTag icon={GROQ_STT_META.tagIcon} label={GROQ_STT_META.tag} />
                            </span>
                            <span className="stt-menu-item-meta">
                              {!isLocalStt && <Check size={14} aria-hidden="true" />}
                              {!settings.has_groq_key && <span className="stt-menu-item-note">Key needed</span>}
                            </span>
                          </button>
                        </div>
                      )}
                    </div>
                    <span className="hint">{activeLocalOption.blurb} Each language keeps its own saved choice.</span>
                  </div>
                  <div className="stt-status-row">
                    {activeLocalReady ? (
                      <span className="stt-status ok"><span className="status-dot" />Downloaded · {activeLocalOption.sizeMb} MB</span>
                    ) : (
                      <span className="stt-status warn"><span className="status-dot" />Not downloaded yet</span>
                    )}
                    <span className={`stt-status ${settings.whisper_cli_ready ? "ok" : "warn"}`}>
                      <span className="status-dot" />{settings.whisper_cli_ready ? "Whisper engine bundled" : "Whisper engine missing (reinstall Loki)"}
                    </span>
                    <span className={`stt-status ${stt?.vad_ready ? "ok" : "warn"}`} title={stt?.vad_detail || undefined}>
                      <span className="status-dot" />{stt?.vad_ready ? "Silero VAD bundled" : "VAD not verified yet"}
                    </span>
                    <span className={`stt-status ${sttState === "ready" ? "ok" : sttState === "error" || sttState === "needs_model" ? "warn" : ""}`}>
                      <span className="status-dot" />{sttState === "loading" ? "Warming up model…" : sttState === "ready" ? `Model warm${stt?.warm_ms ? ` · ${(stt.warm_ms / 1000).toFixed(1)}s` : ""}` : sttState === "error" ? "Warm-up failed" : sttState === "needs_model" ? "Needs model" : "Not warmed yet"}
                    </span>
                  </div>
                  <p className="sub detail-line">
                    {sttDetail}
                    {stt?.vad_detail ? ` · ${stt.vad_detail}` : ""}
                  </p>
                  {downloadingModel && downloadProgress && downloadProgress.total > 0 && (
                    <div className="download-progress">
                      <div className="progress">
                        <div style={{ width: `${Math.min(100, Math.round((downloadProgress.downloaded / downloadProgress.total) * 100))}%` }} />
                      </div>
                      <p className="sub">
                        Downloading… {(downloadProgress.downloaded / 1024 / 1024).toFixed(1)} / {(downloadProgress.total / 1024 / 1024).toFixed(1)} MB
                      </p>
                    </div>
                  )}
                  <div className="form-actions-inline">
                    {!activeLocalReady && (
                      <button type="button" className="btn primary" disabled={downloadingModel} onClick={() => void downloadModel()}>
                        {downloadingModel ? <><LoaderCircle size={15} className="spin" /> Downloading…</> : <><Download size={16} /> Download {activeLocalOption.name} ({activeLocalOption.sizeMb} MB)</>}
                      </button>
                    )}
                    {activeLocalReady && (
                      <>
                        <button type="button" className="btn sm bento-btn" onClick={() => void api.prewarmStt()
                          .then(() => showToast(`Warming up ${activeLocalOption.name} (${sttLanguageLabel(activeLanguage)})…`))
                          .catch((e) => showToast(humanizeSttDetail(String(e)), true))}>
                          <LoaderCircle size={15} className={sttState === "loading" ? "spin" : undefined} /> Prewarm now
                        </button>
                        <button type="button" className="btn sm bento-btn danger" onClick={() => void deleteModel()}>
                          <Trash2 size={15} /> Delete {activeLocalOption.name}
                        </button>
                      </>
                    )}
                  </div>
                  <p className="sub detail-line">
                    Decode uses greedy search (measured ~2.5× faster than beam search on low-core CPUs). Threads: {settings.whisper_threads}.
                  </p>
                </>
              )}
            </article>

            <article className="card" style={{ marginTop: 16 }}>
              <div className="card-head">
                <div className="card-title-group">
                  <span className="icon-tile sm"><KeyRound size={17} /></span>
                  <div>
                    <h3>Main provider — answers</h3>
                    <p className="sub">Pick one provider and model, then paste its key. Leave the key field blank to keep the saved key; type to replace it.</p>
                  </div>
                </div>
              </div>
              <div className="grid grid-2">
                <div className="field"><label htmlFor="llm-provider">AI provider (answers)</label>
                  <select id="llm-provider" value={settings.llm_provider} onChange={(e) => {
                    const id = e.target.value;
                    setApiTest(null);
                    void applyFlag({ llm_provider: id, llm_model: llmDefaultModel(id) });
                  }}>
                    {LLM_PROVIDERS.map((p) => (
                      <option key={p.id} value={p.id}>{p.label}</option>
                    ))}
                  </select>
                  <span className="hint">{llmProvider(settings.llm_provider).blurb}</span></div>
                <div className="field"><label htmlFor="llm-model">Model</label>
                  <select id="llm-model" value={settings.llm_model} disabled={settings.llm_provider === "local"}
                    onChange={(e) => { setApiTest(null); void applyFlag({ llm_model: e.target.value }); }}>
                    {settings.llm_provider === "local" ? (
                      <option value="">Built-in draft engine (no model)</option>
                    ) : (
                      (LLM_MODELS[settings.llm_provider as keyof typeof LLM_MODELS] ?? []).map((m) => (
                        <option key={m.id} value={m.id}>{m.label}</option>
                      ))
                    )}
                  </select>
                  <span className="hint">
                    {settings.llm_provider === "local"
                      ? "Answers use only your profile + the local template engine."
                      : "If this provider fails, your fallback provider (below) is used."}
                  </span></div>
              </div>
              {settings.llm_provider !== "local" ? (
                <div className="field">
                  <label htmlFor="llm-key">{llmProvider(settings.llm_provider).label} API key {providerHasKey(settings.llm_provider) && <span className="badge ok">{providerKeyHint(settings.llm_provider)}</span>}</label>
                  <input id="llm-key" type="password" value={getProviderKey(settings.llm_provider)}
                    placeholder={providerHasKey(settings.llm_provider) ? "Saved — type to replace" : providerKeyPlaceholder(settings.llm_provider)}
                    onChange={(e) => setProviderKey(settings.llm_provider, e.target.value)} />
                </div>
              ) : (
                <p className="sub">No key needed for the local draft engine.</p>
              )}
              {settings.stt_engine === "groq" && (
                <div className="field"><label htmlFor="groq-stt-model">Transcription model (Groq Whisper STT)</label>
                  <select id="groq-stt-model" value={settings.stt_model} onChange={(e) => setSettings((s) => ({ ...s, stt_model: e.target.value }))}>
                    <option value="whisper-large-v3-turbo">Whisper Large v3 Turbo — fast</option>
                    <option value="whisper-large-v3">Whisper Large v3 — most accurate</option>
                  </select></div>
              )}
              <div className="form-actions-inline provider-actions">
                <button type="button" className="btn sm bento-btn" disabled={testingApi} onClick={() => void testConnectionFor(settings.llm_provider, settings.llm_model, setApiTest, setTestingApi)}>
                  <Activity size={15} /> {testingApi ? "Testing…" : "Test connection"}
                </button>
                {settings.llm_provider !== "local" && providerHasKey(settings.llm_provider) && (
                  <button type="button" className="btn sm bento-btn danger" onClick={() => void api.clearKey(settings.llm_provider).then(reload)}>
                    <Trash2 size={15} /> Remove {llmProvider(settings.llm_provider).label} key
                  </button>
                )}
                <button type="button" className="btn sm bento-btn primary" onClick={() => void saveKeys()}>Save keys &amp; settings</button>
              </div>
              {apiTest && (
                <div className="test-result-row">
                  <span className={`badge test-result ${apiTest.ok ? "ok" : "warn"}`}>
                    {apiTest.ok ? <Check size={13} /> : <X size={13} />} {apiTest.message}
                  </span>
                </div>
              )}

              <div className="fallback-panel">
                {!showFallback ? (
                  <div className="fallback-empty">
                    <div>
                      <strong>Fallback provider</strong>
                      <p className="sub">Optional. Used only if the main provider above fails.</p>
                    </div>
                    <button type="button" className="btn sm" onClick={() => {
                      setShowFallback(true);
                      if (!settings.fallback_provider) {
                        const def = settings.llm_provider !== "groq" ? "groq" : "gemini";
                        void applyFlag({ fallback_provider: def, fallback_model: llmDefaultModel(def) });
                      }
                    }}>
                      <Plus size={15} /> Add fallback
                    </button>
                  </div>
                ) : (
                  <>
                    <div className="fallback-head">
                      <div>
                        <strong>Fallback provider</strong>
                        <p className="sub">Used only if the main provider fails.</p>
                      </div>
                      <button type="button" className="btn sm danger" onClick={() => {
                        setShowFallback(false);
                        setFbTest(null);
                        void applyFlag({ fallback_provider: "", fallback_model: "" });
                      }}>
                        <X size={14} /> Remove fallback
                      </button>
                    </div>
                    <div className="grid grid-2">
                      <div className="field"><label htmlFor="fallback-provider">Fallback provider</label>
                        <select id="fallback-provider" value={settings.fallback_provider || "gemini"} onChange={(e) => {
                          setFbTest(null);
                          void applyFlag({ fallback_provider: e.target.value, fallback_model: llmDefaultModel(e.target.value) });
                        }}>
                          {LLM_PROVIDERS.filter((p) => p.id !== "local").map((p) => (
                            <option key={p.id} value={p.id}>{p.label}</option>
                          ))}
                        </select></div>
                      <div className="field"><label htmlFor="fallback-model">Fallback model</label>
                        <select id="fallback-model" value={settings.fallback_model} onChange={(e) => {
                          setFbTest(null);
                          void applyFlag({ fallback_model: e.target.value });
                        }}>
                          {(LLM_MODELS[settings.fallback_provider as keyof typeof LLM_MODELS] ?? []).map((m) => (
                            <option key={m.id} value={m.id}>{m.label}</option>
                          ))}
                        </select></div>
                    </div>
                    <div className="field">
                      <label htmlFor="fallback-key">{llmProvider(settings.fallback_provider || "gemini").label} API key (fallback) {providerHasKey(settings.fallback_provider || "gemini") && <span className="badge ok">{providerKeyHint(settings.fallback_provider || "gemini")}</span>}</label>
                      <input id="fallback-key" type="password" value={getProviderKey(settings.fallback_provider || "gemini")}
                        placeholder={providerHasKey(settings.fallback_provider || "gemini") ? "Saved — type to replace" : providerKeyPlaceholder(settings.fallback_provider || "gemini")}
                        onChange={(e) => setProviderKey(settings.fallback_provider || "gemini", e.target.value)} />
                    </div>
                    <div className="form-actions-inline">
                      <button type="button" className="btn sm" disabled={testingFb} onClick={() => void testConnectionFor(settings.fallback_provider || "gemini", settings.fallback_model, setFbTest, setTestingFb)}>
                        <Activity size={15} /> {testingFb ? "Testing…" : "Test fallback connection"}
                      </button>
                      {fbTest && (
                        <span className={`badge test-result ${fbTest.ok ? "ok" : "warn"}`}>
                          {fbTest.ok ? <Check size={13} /> : <X size={13} />} {fbTest.message}
                        </span>
                      )}
                    </div>
                  </>
                )}
              </div>
            </article>

            <article className="card dev-space-card" style={{ marginTop: 16 }}>
              <div className="card-head">
                <div className="card-title-group">
                  <span className="icon-tile sm"><Braces size={17} /></span>
                  <div>
                    <h3>Dev space</h3>
                    <p className="sub">Advanced control over how Loki carries this session’s conversation into future answers. Changes save locally and apply to the next answer.</p>
                  </div>
                </div>
                <span className="badge">Advanced</span>
              </div>

              <div className="switch-list">
                <div className="switch-row">
                  <div>
                    <div className="t">Session context</div>
                    <div className="d">Send earlier turns from this app run with each answer request. Stopping or restarting listening does not reset the conversation.</div>
                  </div>
                  <Toggle label="Session context" on={settings.context_enabled}
                    onChange={(v) => void applyFlag({ context_enabled: v })} />
                </div>
              </div>

              <div className={`dev-space-depth ${settings.context_enabled ? "" : "is-disabled"}`}>
                <div className="dev-space-label">
                  <span>Context depth</span>
                  <span className="hint">Prompt budget for session turns · profile and resume are never reduced</span>
                </div>
                <div className="seg" role="group" aria-label="Context depth" aria-disabled={!settings.context_enabled}>
                  {([
                    { id: "compact", label: "Compact", chars: "6,000", tokens: "~1.5k tokens" },
                    { id: "balanced", label: "Balanced", chars: "12,000", tokens: "~3k tokens" },
                    { id: "extended", label: "Extended", chars: "24,000", tokens: "~6k tokens" },
                  ] as const).map((opt) => (
                    <button type="button" key={opt.id} disabled={!settings.context_enabled}
                      className={settings.context_budget === opt.id ? "active" : ""}
                      aria-pressed={settings.context_budget === opt.id}
                      onClick={() => void applyFlag({ context_budget: opt.id })}>
                      <span className="seg-copy">
                        <strong>{opt.label}{opt.id === "balanced" ? " · default" : ""}</strong>
                        <small>{opt.chars} chars · {opt.tokens}</small>
                      </span>
                      {settings.context_budget === opt.id && <span className="seg-check"><Check size={13} /></span>}
                    </button>
                  ))}
                </div>
              </div>

              <div className="switch-list">
                <div className="switch-row">
                  <div>
                    <div className="t">Include typed questions</div>
                    <div className="d">Add questions you type in Live Copilot or the overlay, and their answers, to the session timeline.</div>
                  </div>
                  <Toggle label="Include typed questions" on={settings.context_include_typed}
                    disabled={!settings.context_enabled}
                    onChange={(v) => void applyFlag({ context_include_typed: v })} />
                </div>
                <div className="switch-row">
                  <div>
                    <div className="t">Include earlier drafts</div>
                    <div className="d">Let later answers see previous AI drafts for continuity. Drafts stay marked unverified and never become facts about you.</div>
                  </div>
                  <Toggle label="Include earlier drafts" on={settings.context_include_drafts}
                    disabled={!settings.context_enabled}
                    onChange={(v) => void applyFlag({ context_include_drafts: v })} />
                </div>
              </div>

              <div className="dev-space-session">
                <div className="dev-space-session-head">
                  <div>
                    <strong>Current session</strong>
                    <div className="hint">
                      {!contextPreview
                        ? "Reading session…"
                        : contextPreview.total_turns === 0
                          ? "Nothing recorded yet. Spoken lines and typed questions will appear here."
                          : settings.context_enabled
                            ? `${contextPreview.included_turns} turn${contextPreview.included_turns === 1 ? "" : "s"} in context${contextPreview.omitted_turns > 0 ? ` · ${contextPreview.omitted_turns} older omitted at ${contextPreview.budget_label}` : ` at ${contextPreview.budget_label}`}`
                            : `${contextPreview.total_turns} turn${contextPreview.total_turns === 1 ? "" : "s"} recorded · context is off, so nothing is sent`}
                    </div>
                  </div>
                  <div className="dev-space-actions">
                    <button type="button" className="btn sm" disabled={!contextPreview || contextPreview.total_turns === 0}
                      aria-expanded={showContextPreview}
                      onClick={() => { setShowContextPreview((v) => !v); void refreshContextPreview(); }}>
                      <Eye size={14} /> {showContextPreview ? "Hide preview" : "Inspect"}
                    </button>
                    <button type="button" className="btn sm danger" disabled={!contextPreview || contextPreview.total_turns === 0}
                      onClick={() => setConfirmClearSession(true)}>
                      <Trash2 size={14} /> Clear session
                    </button>
                  </div>
                </div>

                {confirmClearSession && (
                  <div className="dev-space-confirm" role="alertdialog" aria-label="Clear current session">
                    <div>
                      <strong>Start a fresh conversation?</strong>
                      <p className="hint">This clears the spoken log and everything the AI remembers from this session, including typed questions. Saved History stays untouched. Only closing the app does this automatically.</p>
                    </div>
                    <div className="dev-space-actions">
                      <button type="button" className="btn sm" onClick={() => setConfirmClearSession(false)}>Cancel</button>
                      <button type="button" className="btn sm danger" onClick={() => {
                        setConfirmClearSession(false);
                        setShowContextPreview(false);
                        void api.clearTranscript()
                          .then(() => refreshContextPreview())
                          .then(() => showToast("Session cleared."))
                          .catch((e) => showToast(String(e), true));
                      }}><Trash2 size={14} /> Clear session</button>
                    </div>
                  </div>
                )}

                {showContextPreview && contextPreview && (
                  <div className="dev-space-preview">
                    <div className="dev-space-preview-head">
                      <span>What the next answer would see</span>
                      <span className="badge">{contextPreview.budget_label} · {contextPreview.budget_chars.toLocaleString()} chars</span>
                    </div>
                    {!contextPreview.enabled
                      ? <p className="hint">Session context is off. Turn it on to include recorded turns in the next answer.</p>
                      : contextPreview.text
                        ? <pre>{contextPreview.text}</pre>
                        : <p className="hint">No turns are included with the current options. Spoken lines are always eligible; enable typed questions or earlier drafts to widen the preview.</p>}
                    <p className="hint">Preview only shows session turns. The immutable system prompt with your profile and resume is sent separately. The current question is added after this block.</p>
                  </div>
                )}
              </div>
            </article>
          </section>
        )}

        {tab === "history" && (
          <section className="page">
            <div className="page-head">
              <div>
                <div className="eyebrow"><History size={13} /> Archive</div>
                <h2>History</h2>
                <p>Every question Loki answered, saved on this computer. Reuse your best answers for practice.</p>
              </div>
            </div>
            {history.length === 0 ? (
              <div className="card empty-state">
                <span className="empty-icon lg"><History size={24} /></span>
                <h3>No history yet</h3>
                <p className="sub">Generate an answer from Live Copilot or a demo question — it will be saved here for practice.</p>
                <button type="button" className="btn primary" onClick={() => setTab("live")}><Mic size={16} /> Open Live Copilot</button>
              </div>
            ) : (
              <>
                <div className="history-toolbar">
                  <div className="history-summary">
                    <span className="badge"><History size={13} /> {history.length} saved</span>
                    <span className="sub">Stored locally on this computer.</span>
                  </div>
                  <button type="button" className="btn sm danger" onClick={() => void api.clearHistory().then(() => { setHistory([]); setFeed([]); showToast("History cleared."); })}>
                    <Trash2 size={14} /> Clear history
                  </button>
                </div>
                <div className="history-list">
                  {history.map((h) => (
                    <article className="card history-card" key={h.id}>
                      <div className="history-top">
                        <div className="history-q-wrap">
                          <span className="history-q-mark">Q</span>
                          <h3 className="history-q">{h.question}</h3>
                        </div>
                        <span className="badge history-time">{formatTime(h.created_at)}</span>
                      </div>
                      <Markdown className="answer-text">{h.answer}</Markdown>
                      <div className="history-foot">
                        <span className="badge">{h.source}</span>
                        <button type="button" className="btn sm" onClick={() => { void navigator.clipboard.writeText(h.answer); showToast("Copied."); }}>
                          <Copy size={14} /> Copy
                        </button>
                      </div>
                    </article>
                  ))}
                </div>
              </>
            )}
          </section>
        )}
      </main>
      </div>

      {resumeImportDraft && (() => {
        const rows = resumeImportPreview(resumeImportDraft);
        return (
          <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Import resume details">
            <div className="modal-card resume-import-modal">
              <div className="modal-head">
                <div className="card-title-group">
                  <span className="icon-tile sm gold"><Sparkles size={16} /></span>
                  <div>
                    <div className="eyebrow">Resume parsed</div>
                    <h3>Import details into your profile?</h3>
                    <p className="sub">
                      Loki extracted structured details from <strong>{resumeImportName || "your resume"}</strong>.
                      Choose how to merge them into your profile fields. Your full resume text is already saved.
                    </p>
                  </div>
                </div>
                <button type="button" className="btn ghost icon-only sm" aria-label="Dismiss" onClick={dismissResumeImport}>
                  <X size={16} />
                </button>
              </div>

              <div className="resume-import-mode" role="radiogroup" aria-label="Import mode">
                <label className={`resume-import-mode-opt ${resumeImportMode === "fill-empty" ? "active" : ""}`}>
                  <input type="radio" name="resume-import-mode" value="fill-empty"
                    checked={resumeImportMode === "fill-empty"}
                    onChange={() => setResumeImportMode("fill-empty")} />
                  <span className="resume-import-mode-copy">
                    <strong>Fill empty fields</strong>
                    <span>Keep what you already wrote and only fill missing profile fields.</span>
                  </span>
                </label>
                <label className={`resume-import-mode-opt ${resumeImportMode === "replace" ? "active" : ""}`}>
                  <input type="radio" name="resume-import-mode" value="replace"
                    checked={resumeImportMode === "replace"}
                    onChange={() => setResumeImportMode("replace")} />
                  <span className="resume-import-mode-copy">
                    <strong>Replace with resume data</strong>
                    <span>Overwrite profile fields with the parsed resume values (you can still edit before saving).</span>
                  </span>
                </label>
              </div>

              <div className="resume-import-preview">
                <div className="resume-import-preview-head">
                  <span className="stat-label">Detected fields</span>
                  <span className="badge">{rows.length} field{rows.length === 1 ? "" : "s"}</span>
                </div>
                <div className="resume-import-rows">
                  {rows.map((row) => (
                    <div className="resume-import-row" key={row.key}>
                      <span className="resume-import-key">{row.label}</span>
                      <p className="resume-import-val">{row.value.length > 280 ? row.value.slice(0, 279) + "…" : row.value}</p>
                    </div>
                  ))}
                </div>
              </div>

              <div className="modal-actions">
                <button type="button" className="btn ghost" onClick={dismissResumeImport}>Not now</button>
                <button type="button" className="btn primary" onClick={applyResumeImport}>
                  <Check size={14} /> Import into profile
                </button>
              </div>
            </div>
          </div>
        );
      })()}

      {toast && <div className={`toast ${toast.err ? "err" : ""}`} role="status">{toast.msg}</div>}
    </div>
  );
}
