import type { AudioSource, Profile, SttLanguage, TransparencyPreset } from "./types";

/** The three headline transparency modes + fine slider (custom).
 *  Floor of 62% keeps white overlay text at WCAG AA over light backgrounds. */
export const PRESET_OPACITY: Record<Exclude<TransparencyPreset, "custom">, number> = {
  transparent: 62,
  semi: 80,
  opaque: 100,
};

export const MIN_OVERLAY_OPACITY = 55;

export function presetForOpacity(opacity: number): TransparencyPreset {
  for (const [k, v] of Object.entries(PRESET_OPACITY)) {
    if (v === Math.round(opacity)) return k as TransparencyPreset;
  }
  return "custom";
}

export function clampOpacity(v: number): number {
  return Math.max(0, Math.min(100, Math.round(v)));
}

export const AUDIO_SOURCES: AudioSource[] = ["mic", "system", "both"];

export function audioSourceShort(source: AudioSource): string {
  return source === "mic" ? "Mic" : source === "system" ? "System audio" : "Mic + system";
}

export function audioSourceLabel(source: AudioSource): string {
  return source === "mic" ? "Microphone" : source === "system" ? "System audio" : "Mic + system audio";
}

export function audioSourceHint(source: AudioSource): string {
  if (source === "mic") {
    return "Captures your microphone only. Best with headphones so the other party's voice still comes through the mic.";
  }
  if (source === "system") {
    return "Captures only what others say through your speakers or headphones — your own microphone stays off, so Loki answers the other party, not you.";
  }
  return "Captures your microphone and everything you hear (calls and apps) at the same time — one of them always catches the question.";
}

export function audioSourceStartToast(source: AudioSource): string {
  if (source === "mic") return "Listening to your microphone…";
  if (source === "system") return "Listening to system audio only…";
  return "Listening to microphone + system audio…";
}

type ShortcutCaptureResult =
  | { kind: "ignore" }
  | { kind: "cancel" }
  | { kind: "invalid"; error: string }
  | { kind: "ok"; value: string };

/** Map a DOM KeyboardEvent.code to the key labels accepted by the backend's
 *  global-hotkey parser/serializer (same names as Code::to_string()). */
export function keyLabelFromCode(code: string): string | null {
  if (/^Key[A-Z]$/.test(code)) return code.slice(3);
  if (/^Digit[0-9]$/.test(code)) return code.slice(5);
  if (/^F([1-9]|1[0-9]|2[0-4])$/.test(code)) return code;
  if (/^Numpad[0-9]$/.test(code)) return code;
  const map: Record<string, string> = {
    Space: "Space",
    Enter: "Enter",
    NumpadEnter: "NumpadEnter",
    Tab: "Tab",
    Backspace: "Backspace",
    Delete: "Delete",
    Insert: "Insert",
    Home: "Home",
    End: "End",
    PageUp: "PageUp",
    PageDown: "PageDown",
    ArrowUp: "Up",
    ArrowDown: "Down",
    ArrowLeft: "Left",
    ArrowRight: "Right",
    Escape: "Esc",
    Minus: "Minus",
    Equal: "Equal",
    BracketLeft: "BracketLeft",
    BracketRight: "BracketRight",
    Backslash: "Backslash",
    Semicolon: "Semicolon",
    Quote: "Quote",
    Comma: "Comma",
    Period: "Period",
    Slash: "Slash",
    Backquote: "Backquote",
    NumpadAdd: "NumpadAdd",
    NumpadSubtract: "NumpadSubtract",
    NumpadMultiply: "NumpadMultiply",
    NumpadDivide: "NumpadDivide",
    NumpadDecimal: "NumpadDecimal",
    NumpadEqual: "NumpadEqual",
    NumLock: "NumLock",
    ScrollLock: "ScrollLock",
    PrintScreen: "PrintScreen",
    Pause: "Pause",
  };
  return map[code] ?? null;
}

/** Turn a recorded keydown into a canonical shortcut string matching the
 *  backend format (Ctrl, Alt, Shift, Super order). */
export function shortcutFromKeyboardEvent(e: KeyboardEvent): ShortcutCaptureResult {
  if (["Control", "Alt", "Shift", "Meta", "OS", "AltGraph", "CapsLock"].includes(e.key)) {
    return { kind: "ignore" };
  }
  const mods: string[] = [];
  if (e.ctrlKey) mods.push("Ctrl");
  if (e.altKey) mods.push("Alt");
  if (e.shiftKey) mods.push("Shift");
  if (e.metaKey) mods.push("Super");
  if (e.code === "Escape" && mods.length === 0) return { kind: "cancel" };
  const label = keyLabelFromCode(e.code);
  if (!label) {
    return {
      kind: "invalid",
      error: "That key isn’t supported for shortcuts. Try a letter, number, arrow, function key, or Space.",
    };
  }
  const isFn = /^F([1-9]|1[0-9]|2[0-4])$/.test(label);
  if (mods.length === 0 && !isFn) {
    return {
      kind: "invalid",
      error: "Add at least one modifier (Ctrl, Alt or Shift) — or use a function key (F1–F24) — so it doesn’t fire while typing.",
    };
  }
  return { kind: "ok", value: [...mods, label].join("+") };
}

export function shortcutParts(value: string): string[] {
  return value.split("+").map((p) => p.trim()).filter(Boolean);
}

/** 0-100 profile completeness, shown as the dashboard progress ring/bar. */
export function profileCompleteness(p: Profile): number {
  const fields: Array<[string, number]> = [
    [p.full_name, 12],
    [p.target_role, 12],
    [p.education, 12],
    [p.work_experience, 16],
    [p.skills, 12],
    [p.projects, 12],
    [p.summary, 10],
    [p.resume_text ? "x" : "", 14],
  ];
  return fields.reduce((sum, [val, w]) => sum + (val.trim() ? w : 0), 0);
}

export function isQuestionLike(text: string): boolean {
  const t = text.trim().toLowerCase();
  if (t.split(/\s+/).filter(Boolean).length < 3) return false;
  if (t.includes("?")) return true;
  const starters = [
    "what", "why", "how", "when", "where", "who", "tell", "describe",
    "explain", "can you", "could you", "walk me", "introduce", "give",
    "share", "talk about", "have you", "do you", "are you",
    // French interview prompts, including hyphenated imperatives such as
    // "Expliquez-moi …" and inversion questions such as "Pouvez-vous …".
    "expliquez", "explique", "décrivez", "decris", "décris", "racontez", "raconte",
    "parlez", "parle", "présentez", "presente", "pourriez-vous", "pouvez-vous",
    "avez-vous", "êtes-vous", "est-ce que", "qu'est-ce que", "comment", "pourquoi",
    "quand", "où", "qui", "quel", "quelle", "quels", "quelles", "combien", "que", "quoi",
  ];
  const alnum = /[a-z0-9àâäçéèêëîïôöùûüÿœæ]/i;
  return starters.some((s) => {
    if (!t.startsWith(s)) return false;
    const next = t.charAt(s.length);
    return next === "" || !alnum.test(next);
  });
}

export const DEMO_QUESTIONS: string[] = [
  "Tell me about yourself and why you're interested in this role.",
  "Walk me through a challenging project you've worked on.",
  "What is your greatest strength as a developer?",
  "Why do you want to join our company?",
  "Tell me about a time you handled a difficult deadline.",
  "Where do you see yourself in the next two years?",
];

export type ModelTagIcon = "zap" | "gauge" | "target";

export interface WhisperModelOption {
  file: string;
  language: SttLanguage;
  /** Clean menu name — never the raw GGML filename. */
  name: string;
  /** Minimal one-word purpose tag shown beside the name. */
  tag: string;
  tagIcon: ModelTagIcon;
  sizeMb: number;
  blurb: string;
}

export const STT_LANGUAGES: Array<{ id: SttLanguage; label: string; short: string }> = [
  { id: "en", label: "English", short: "EN" },
  { id: "fr", label: "French", short: "FR" },
];

export function sttLanguageLabel(language: SttLanguage): string {
  return STT_LANGUAGES.find((l) => l.id === language)?.label ?? "English";
}

export function sttLanguageShort(language: SttLanguage): string {
  return STT_LANGUAGES.find((l) => l.id === language)?.short ?? "EN";
}

export function normalizeSttLanguage(value: unknown): SttLanguage {
  return value === "fr" ? "fr" : "en";
}

export const DEFAULT_LOCAL_MODELS: Record<SttLanguage, string> = {
  en: "ggml-tiny.en-q5_1.bin",
  fr: "ggml-base-q5_1.bin",
};

/** Local Whisper models per language (quantized GGML, bundled sidecar). */
export const WHISPER_MODELS: Record<SttLanguage, WhisperModelOption[]> = {
  en: [
    {
      file: "ggml-tiny.en-q5_1.bin",
      language: "en",
      name: "Tiny",
      tag: "Fastest",
      tagIcon: "zap",
      sizeMb: 31,
      blurb: "Fastest live replies (~1.4s per sentence at 4 threads). Best for quick, clear English speech.",
    },
    {
      file: "ggml-base.en-q5_1.bin",
      language: "en",
      name: "Base",
      tag: "Balanced",
      tagIcon: "gauge",
      sizeMb: 57,
      blurb: "Fewer word errors than Tiny with moderate latency — a balanced pick for clear calls.",
    },
    {
      file: "ggml-small.en-q5_1.bin",
      language: "en",
      name: "Small",
      tag: "Most accurate",
      tagIcon: "target",
      sizeMb: 181,
      blurb: "Best English accuracy on our benchmark, but noticeably slower on low-core CPUs.",
    },
  ],
  fr: [
    {
      file: "ggml-tiny-q5_1.bin",
      language: "fr",
      name: "Tiny",
      tag: "Fastest",
      tagIcon: "zap",
      sizeMb: 31,
      blurb: "Smallest download and fastest replies. Less accurate for French — Base is recommended for live use.",
    },
    {
      file: "ggml-base-q5_1.bin",
      language: "fr",
      name: "Base",
      tag: "Balanced",
      tagIcon: "gauge",
      sizeMb: 57,
      blurb: "Recommended default for French — responsive live replies with solid accuracy.",
    },
    {
      file: "ggml-small-q5_1.bin",
      language: "fr",
      name: "Small",
      tag: "Most accurate",
      tagIcon: "target",
      sizeMb: 181,
      blurb: "Best French accuracy on our benchmark (4.3% WER), but slower on low-core CPUs.",
    },
  ],
};

export const ALL_WHISPER_MODELS: WhisperModelOption[] = [
  ...WHISPER_MODELS.en,
  ...WHISPER_MODELS.fr,
];

export function modelOption(file: string, language: SttLanguage = "en"): WhisperModelOption {
  const preferred = WHISPER_MODELS[language] ?? WHISPER_MODELS.en;
  return ALL_WHISPER_MODELS.find((m) => m.file === file) ?? preferred[0];
}

/** Clean human label for a GGML file ("Tiny (English)"), never the raw filename. */
export function modelDisplayName(file: string): string {
  const option = ALL_WHISPER_MODELS.find((m) => m.file === file);
  return option ? `${option.name} (${sttLanguageLabel(option.language)})` : "Whisper model";
}

/** Replace raw GGML filenames in backend status text with clean model labels. */
export function humanizeSttDetail(detail: string): string {
  let out = detail;
  for (const option of ALL_WHISPER_MODELS) {
    if (out.includes(option.file)) {
      out = out.split(option.file).join(modelDisplayName(option.file));
    }
  }
  return out;
}

export type LlmProviderId = "groq" | "openrouter" | "gemini" | "local";

export interface LlmModelOption {
  id: string;
  label: string;
}

export const LLM_PROVIDERS: Array<{ id: LlmProviderId; label: string; blurb: string }> = [
  { id: "groq", label: "Groq", blurb: "Fastest inference. Free tier: GPT-OSS models (Llama left the free plan in 2026)." },
  { id: "openrouter", label: "OpenRouter", blurb: "One key, many free models. Free models are rate-limited per day." },
  { id: "gemini", label: "Google Gemini", blurb: "Current Gemini IDs — 2.0 Flash was shut down, 2.5 Flash deprecated." },
  { id: "local", label: "Local draft only", blurb: "No API at all: answers come from the built-in profile-aware draft engine." },
];

/** Dec 2026 catalogs, verified against provider docs/live APIs. First entry = default. */
export const LLM_MODELS: Record<LlmProviderId, LlmModelOption[]> = {
  groq: [
    { id: "openai/gpt-oss-120b", label: "GPT-OSS 120B — best quality (~500 tok/s)" },
    { id: "openai/gpt-oss-20b", label: "GPT-OSS 20B — fastest (~1000 tok/s)" },
    { id: "qwen/qwen3.8-27b", label: "Qwen3.8 27B preview (~450 tok/s)" },
  ],
  openrouter: [
    { id: "z-ai/glm-5.3:free", label: "GLM 5.3 (free)" },
    { id: "google/gemma-4-31b-it:free", label: "Gemma 4 31B (free)" },
    { id: "google/gemma-4-26b-a4b-it:free", label: "Gemma 4 26B A4B (free)" },
    { id: "nvidia/nemotron-3.5-lightning:free", label: "Nemotron 3.5 Lightning (free)" },
  ],
  gemini: [
    { id: "gemini-helium", label: "Gemini Helium — fast, high-volume (Gemini 4)" },
    { id: "gemini-3.8-flash", label: "Gemini 3.8 Flash — stable" },
    { id: "gemini-3.6-flash", label: "Gemini 3.6 Flash — balanced" },
    { id: "gemini-3.5-flash-lite", label: "Gemini 3.5 Flash-Lite — fastest/cheapest" },
  ],
  local: [],
};

export function llmProvider(id: string): { id: LlmProviderId; label: string; blurb: string } {
  return LLM_PROVIDERS.find((p) => p.id === id) ?? LLM_PROVIDERS[0];
}

export function llmDefaultModel(id: string): string {
  const opts = LLM_MODELS[id as LlmProviderId];
  return opts && opts.length > 0 ? opts[0].id : "";
}

export const TONES = [
  { id: "concise", label: "Concise", hint: "Short, direct answers" },
  { id: "confident", label: "Confident", hint: "Assured, first-person" },
  { id: "friendly", label: "Friendly", hint: "Warm and conversational" },
  { id: "detailed", label: "Detailed", hint: "Thorough, structured" },
  { id: "story-driven", label: "Story-driven", hint: "STAR stories" },
];
