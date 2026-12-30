import { invoke } from "@tauri-apps/api/core";
import type { AnswerResult, AppState, AudioSource, CapturedImage, Mode, ModelStatus, OverlayLayout, PinnedAnswerDraft, PinnedQuestion, Profile, ProviderTestResult, QaEntry, SessionContextPreview, Settings, Shortcuts, SttStatus, TranscriptEntry } from "./types";

export const api = {
  loadState: () => invoke<AppState>("load_state"),
  saveProfile: (profile: Profile) => invoke<void>("save_profile", { profile }),
  saveSettings: (settings: Settings) => invoke<void>("save_settings", { settings }),
  clearKey: (provider: string) => invoke<void>("clear_key", { provider }),
  importResume: (dataBase64: string, filename: string) =>
    invoke<string>("import_resume", { dataBase64, filename }),
  generateAnswer: (question: string) =>
    invoke<AnswerResult>("generate_answer", { question }),
  askQuestion: (question: string, attachments: Array<{ name: string; kind: string; mime: string; data_base64: string }>) =>
    invoke<AnswerResult>("ask_question", { question, attachments }),
  captureScreen: () => invoke<CapturedImage>("capture_screen"),
  getPinnedQuestions: () => invoke<PinnedQuestion[]>("get_pinned_questions"),
  savePinnedQuestion: (question: PinnedQuestion) =>
    invoke<PinnedQuestion[]>("save_pinned_question", { question }),
  deletePinnedQuestion: (id: string) =>
    invoke<PinnedQuestion[]>("delete_pinned_question", { id }),
  reorderPinnedQuestions: (ids: string[]) =>
    invoke<PinnedQuestion[]>("reorder_pinned_questions", { ids }),
  generatePinnedAnswer: (question: string) =>
    invoke<PinnedAnswerDraft>("generate_pinned_answer", { question }),
  setOverlayWing: (open: boolean) =>
    invoke<OverlayLayout>("set_overlay_wing", { open }),
  setOverlayRightPanel: (open: boolean) =>
    invoke<OverlayLayout>("set_overlay_right_panel", { open }),
  setOverlayCollapsed: (collapsed: boolean) =>
    invoke<OverlayLayout>("set_overlay_collapsed", { collapsed }),
  getOverlayLayout: () => invoke<OverlayLayout>("get_overlay_layout"),
  syncOverlayLayout: () => invoke<OverlayLayout>("sync_overlay_layout"),
  hideOverlay: () => invoke<void>("hide_overlay"),
  startListening: (source: string) => invoke<void>("start_listening", { source }),
  stopListening: () => invoke<void>("stop_listening"),
  togglePause: () => invoke<boolean>("toggle_pause"),
  setAudioSource: (source: AudioSource) => invoke<void>("set_audio_source", { source }),
  setOverlayOpacity: (opacity: number, preset: string) =>
    invoke<void>("set_overlay_opacity", { opacity, preset }),
  saveOverlayPosition: (x: number, y: number) =>
    invoke<void>("save_overlay_position", { x, y }),
  setOverlayFlags: (alwaysOnTop: boolean, clickThrough: boolean) =>
    invoke<void>("set_overlay_flags", { alwaysOnTop, clickThrough }),
  setCapturePrivacy: (hideMain: boolean, hideOverlay: boolean) =>
    invoke<void>("set_capture_privacy", { hideMain, hideOverlay }),
  toggleOverlay: () => invoke<boolean>("toggle_overlay"),
  showOverlay: () => invoke<void>("show_overlay"),
  getModelStatus: (filename: string) => invoke<ModelStatus>("get_model_status", { filename }),
  getSttStatus: () => invoke<SttStatus>("get_stt_status"),
  prewarmStt: () => invoke<void>("prewarm_stt"),
  switchStt: (engine: string, localModel: string, sttModel: string) =>
    invoke<SttStatus>("switch_stt", { engine, localModel, sttModel }),
  setLanguage: (language: string) => invoke<SttStatus>("set_language", { language }),
  cycleLanguage: () => invoke<SttStatus>("cycle_language"),
  retryStt: () => invoke<SttStatus>("retry_stt"),
  quitApp: () => invoke<void>("quit_app"),
  deleteWhisperModel: (filename: string) => invoke<void>("delete_whisper_model", { filename }),
  downloadWhisperModel: (filename: string) =>
    invoke<ModelStatus>("download_whisper_model", { filename }),
  testProvider: (provider: string, model: string) =>
    invoke<ProviderTestResult>("test_provider", { provider, model }),
  getHistory: () => invoke<QaEntry[]>("get_history"),
  clearHistory: () => invoke<void>("clear_history"),
  getModes: () => invoke<Mode[]>("get_modes"),
  saveModes: (modes: Mode[]) => invoke<Mode[]>("save_modes", { modes }),
  getShortcuts: () => invoke<Shortcuts>("get_shortcuts"),
  saveShortcuts: (shortcuts: Shortcuts) => invoke<Shortcuts>("save_shortcuts", { shortcuts }),
  getTranscript: () => invoke<TranscriptEntry[]>("get_transcript"),
  clearTranscript: () => invoke<void>("clear_transcript"),
  getSessionContext: () => invoke<SessionContextPreview>("get_session_context"),
};

export function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("Could not read that file."));
    reader.onload = () => {
      const result = String(reader.result || "");
      resolve(result.includes(",") ? result.split(",")[1] : result);
    };
    reader.readAsDataURL(file);
  });
}

export function formatTime(iso: string): string {
  const d = new Date(iso);
  return isNaN(d.getTime()) ? iso : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}
