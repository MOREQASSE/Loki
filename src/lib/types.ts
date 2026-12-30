export interface Profile {
  full_name: string;
  target_role: string;
  target_company: string;
  tone: string;
  years_experience: string;
  location: string;
  education: string;
  work_experience: string;
  projects: string;
  skills: string;
  summary: string;
  custom_notes: string;
  resume_text: string;
  resume_name: string;
}

export type TransparencyPreset = "transparent" | "semi" | "opaque" | "custom";

export type AudioSource = "mic" | "system" | "both";

export type SttLanguage = "en" | "fr";

export type ContextBudget = "compact" | "balanced" | "extended";

export interface SessionContextPreview {
  session_started_at: string;
  total_turns: number;
  included_turns: number;
  omitted_turns: number;
  text: string;
  enabled: boolean;
  budget: ContextBudget;
  budget_label: string;
  budget_chars: number;
}

export type OverlayView = "listen" | "ask";

export interface AskAttachment {
  id: string;
  name: string;
  kind: "image" | "pdf" | "text";
  mime: string;
  data_base64: string;
  size_bytes: number;
  text_preview?: string;
}

export interface AskMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  attachments?: AskAttachment[];
  source?: string;
  created_at: string;
  error?: boolean;
}

export interface CapturedImage {
  name: string;
  mime: string;
  data_base64: string;
  width: number;
  height: number;
}

export interface Settings {
  groq_api_key: string;
  gemini_api_key: string;
  openrouter_api_key: string;
  has_groq_key: boolean;
  has_gemini_key: boolean;
  has_openrouter_key: boolean;
  groq_key_hint: string;
  gemini_key_hint: string;
  openrouter_key_hint: string;
  llm_model: string;
  llm_provider: string; // "groq" | "openrouter" | "gemini" | "local"
  fallback_provider: string; // "" = disabled, else groq/openrouter/gemini
  fallback_model: string;
  overlay_mode: string; // general | interview | coding | meeting | custom mode id
  overlay_size: string; // s | m | l | xl | full
  overlay_default_view: OverlayView; // listen | ask
  audio_source: AudioSource; // mic | system | both
  hide_main_from_capture: boolean; // hide dashboard in screenshots / screen share
  hide_overlay_from_capture: boolean; // hide copilot overlay in screenshots / screen share
  context_enabled: boolean; // send current-session context to LLM providers
  context_budget: ContextBudget; // compact | balanced | extended
  context_include_typed: boolean; // include typed questions and follow-ups
  context_include_drafts: boolean; // include earlier AI drafts
  stt_model: string;
  overlay_opacity: number; // 0-100
  overlay_preset: TransparencyPreset;
  always_on_top: boolean;
  click_through: boolean;
  auto_answer: boolean;
  stt_engine: string; // "local" | "groq"
  local_model: string; // Selected GGML filename for the active language
  local_model_en: string; // Saved English GGML filename
  local_model_fr: string; // Saved French (multilingual) GGML filename
  active_language: SttLanguage; // "en" | "fr"
  auto_detect_language: boolean;
  whisper_threads: number;
  local_model_ready: boolean;
  local_model_size: number;
  whisper_cli_ready: boolean;
  overlay_x: number | null;
  overlay_y: number | null;
}

export interface ProviderTestResult {
  ok: boolean;
  message: string;
  latency_ms: number;
  provider: string;
  model: string;
}

export interface ModelStatus {
  filename: string;
  ready: boolean;
  size: number;
  path: string;
}

export interface QaEntry {
  id: string;
  question: string;
  answer: string;
  source: string;
  created_at: string;
}

export interface AnswerResult {
  answer: string;
  source: string;
  question: string;
}

export interface PinnedQuestion {
  id: string;
  question: string;
  answer: string;
  icon: string;
}

export interface PinnedAnswerDraft {
  answer: string;
  source: string;
}

/** Event payload for `pinned-questions-changed`. */
export interface PinnedQuestionsMsg {
  questions: PinnedQuestion[];
}

export const MAX_PINNED_QUESTIONS = 5;
export const MAX_PINNED_QUESTION_CHARS = 240;
export const MAX_PINNED_ANSWER_CHARS = 12000;
export const DEFAULT_PINNED_ICON = "sparkles";

/** Common interview questions offered as one-click starting points. */
export const PINNED_SUGGESTIONS: string[] = [
  "Tell me about yourself.",
  "Why are you interested in this role?",
  "What is your greatest strength?",
  "Tell me about a challenging project you worked on.",
  "Where do you see yourself in five years?",
  "Why should we hire you?",
  "Describe a time you handled a conflict on a team.",
  "Walk me through a technical problem you solved recently.",
];

/** Unified overlay geometry snapshot for the attached pinned wing and transcript. */
export interface OverlayLayout {
  wing_open: boolean;
  right_open: boolean;
  placement: "outer" | "inward";
  wing_width: number;
  right_width: number;
  card_width: number;
  card_height: number;
  collapsed: boolean;
  preset: string;
  origin_x: number;
  origin_y: number;
}

export const defaultOverlayLayout: OverlayLayout = {
  wing_open: false,
  right_open: false,
  placement: "outer",
  wing_width: 0,
  right_width: 0,
  card_width: 540,
  card_height: 330,
  collapsed: false,
  preset: "m",
  origin_x: 0,
  origin_y: 0,
};

export interface SttStatus {
  engine: string; // "local" | "groq"
  model: string;
  language?: SttLanguage; // Active speech language
  state: string; // "off" | "loading" | "ready" | "needs_model" | "error"
  detail: string;
  warm_ms: number;
  vad_ready: boolean;
  vad_detail: string;
}

export interface AppState {
  profile: Profile;
  settings: Settings;
  is_listening?: boolean;
  is_paused?: boolean;
}

export interface Mode {
  id: string;
  label: string;
  icon: string;
  prompt: string;
  visible: boolean;
}

/** Mirrors the backend defaults (general / interview / coding / meeting). */
export const DEFAULT_MODES: Mode[] = [
  {
    id: "general",
    label: "General",
    icon: "sparkles",
    prompt: "natural, helpful, and brief.",
    visible: true,
  },
  {
    id: "interview",
    label: "Interview",
    icon: "briefcase",
    prompt: "interview answer; use first person and the STAR method only for personal or behavioral questions about the candidate's own experience; answer technical or theoretical questions directly in a neutral voice.",
    visible: true,
  },
  {
    id: "coding",
    label: "Coding",
    icon: "code",
    prompt: "code-first and technically precise; name concrete APIs, data structures, and trade-offs. Keep any code snippet very short.",
    visible: true,
  },
  {
    id: "meeting",
    label: "Meeting",
    icon: "users",
    prompt: "concise professional meeting reply focused on outcomes, numbers, and next steps. Anchor on specifics instead of generic filler.",
    visible: true,
  },
];

export interface Shortcuts {
  toggle_copilot: string;
  audio_mic: string;
  audio_system: string;
  audio_both: string;
  toggle_pause: string;
  toggle_listening: string;
  switch_language: string;
}

export const DEFAULT_SHORTCUTS: Shortcuts = {
  toggle_copilot: "Alt+R",
  audio_mic: "Alt+1",
  audio_system: "Alt+2",
  audio_both: "Alt+3",
  toggle_pause: "Alt+P",
  toggle_listening: "Alt+S",
  switch_language: "Alt+L",
};

export interface TranscriptAnswer {
  answer: string;
  source: string;
}

export interface TranscriptEntry {
  id: string;
  text: string;
  created_at: string;
  is_question: boolean;
  answer: TranscriptAnswer | null;
}

/** Event payload emitted by the backend whenever overlay state changes. */
export interface OverlaySettingsMsg {
  opacity: number;
  preset: string;
  click_through: boolean;
  always_on_top?: boolean;
  mode?: string;
  size?: string;
  default_view?: OverlayView;
  audio_source?: AudioSource;
}

/** Event payload for `stt-availability` (overlay/main STT menu options). */
export interface SttAvailabilityMsg {
  has_groq_key: boolean;
  local_ready: Record<string, boolean>;
  active_language?: SttLanguage;
  local_model_en?: string;
  local_model_fr?: string;
  auto_detect_language?: boolean;
}

/** Event payload for `language-changed`. */
export interface LanguageChangedMsg {
  language: SttLanguage;
  auto_detect_language: boolean;
  local_model: string;
  local_model_en: string;
  local_model_fr: string;
}

/** Event payload for `copilot-transcript` (emitted before an answer exists). */
export interface TranscriptLineMsg {
  id: string;
  text: string;
  created_at: string;
  is_question: boolean;
}

export const emptyProfile: Profile = {
  full_name: "",
  target_role: "",
  target_company: "",
  tone: "confident",
  years_experience: "",
  location: "",
  education: "",
  work_experience: "",
  projects: "",
  skills: "",
  summary: "",
  custom_notes: "",
  resume_text: "",
  resume_name: "",
};

export const defaultSettings: Settings = {
  groq_api_key: "",
  gemini_api_key: "",
  openrouter_api_key: "",
  has_groq_key: false,
  has_gemini_key: false,
  has_openrouter_key: false,
  groq_key_hint: "",
  gemini_key_hint: "",
  openrouter_key_hint: "",
  llm_model: "openai/gpt-oss-120b",
  llm_provider: "groq",
  fallback_provider: "",
  fallback_model: "",
  overlay_mode: "interview",
  overlay_size: "m",
  overlay_default_view: "listen",
  audio_source: "both",
  hide_main_from_capture: false,
  hide_overlay_from_capture: false,
  context_enabled: true,
  context_budget: "balanced",
  context_include_typed: true,
  context_include_drafts: true,
  stt_model: "whisper-large-v3-turbo",
  overlay_opacity: 80,
  overlay_preset: "semi",
  always_on_top: true,
  click_through: false,
  auto_answer: true,
  stt_engine: "local",
  local_model: "ggml-tiny.en-q5_1.bin",
  local_model_en: "ggml-tiny.en-q5_1.bin",
  local_model_fr: "ggml-base-q5_1.bin",
  active_language: "en",
  auto_detect_language: false,
  whisper_threads: 4,
  local_model_ready: false,
  local_model_size: 0,
  whisper_cli_ready: false,
  overlay_x: null,
  overlay_y: null,
};
