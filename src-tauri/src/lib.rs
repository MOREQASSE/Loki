mod context;
mod geometry;
mod pinned;
mod vad;
#[cfg(test)]
mod stt_bench;

use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, Manager, State, WebviewWindow};
use tauri_plugin_global_shortcut::{
    Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutEvent, ShortcutState,
};
use vad::{
    level_from_rms, normalize_utterance, LiveVadPipeline, VAD_FRAME_SAMPLES, VAD_SAMPLE_RATE,
};

/// Spawn helper processes without a visible console window on Windows.
/// Without `CREATE_NO_WINDOW`, release builds flash a `whisper-server.exe` /
/// `loki-vad.exe` console window in front of the app whenever capture starts.
pub(crate) trait NoWindowExt {
    fn no_window(&mut self) -> &mut Self;
}

#[cfg(windows)]
impl NoWindowExt for std::process::Command {
    fn no_window(&mut self) -> &mut Self {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        self.creation_flags(CREATE_NO_WINDOW)
    }
}

#[cfg(not(windows))]
impl NoWindowExt for std::process::Command {
    fn no_window(&mut self) -> &mut Self {
        self
    }
}

// ---------------------------------------------------------------------------
// Data model (persisted as JSON in the app-data dir, on this machine only)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    pub full_name: String,
    pub target_role: String,
    pub target_company: String,
    pub tone: String,
    pub years_experience: String,
    pub location: String,
    pub education: String,
    pub work_experience: String,
    pub projects: String,
    pub skills: String,
    pub summary: String,
    pub custom_notes: String,
    pub resume_text: String,
    pub resume_name: String,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            full_name: String::new(),
            target_role: String::new(),
            target_company: String::new(),
            tone: "confident".into(),
            years_experience: String::new(),
            location: String::new(),
            education: String::new(),
            work_experience: String::new(),
            projects: String::new(),
            skills: String::new(),
            summary: String::new(),
            custom_notes: String::new(),
            resume_text: String::new(),
            resume_name: String::new(),
        }
    }
}

fn default_llm_provider() -> String {
    "groq".into()
}
fn default_stt_engine() -> String {
    "local".into()
}
fn default_local_model() -> String {
    // Tiny is the live default: Whisper's encoder cost is ~fixed per
    // segment, and on 2-core CPUs base adds ~5s/segment vs tiny's ~2.5s.
    "ggml-tiny.en-q5_1.bin".into()
}
fn default_local_model_fr() -> String {
    // French uses official multilingual q5_1 models. Base is the responsive
    // default (tiny multilingual has ~41% FLEURS WER); Small is the accuracy
    // option. English keeps its .en models so quality/speed do not regress.
    "ggml-base-q5_1.bin".into()
}
fn default_active_language() -> String {
    "en".into()
}

pub fn normalize_language(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "fr" | "fr-fr" | "french" | "français" | "francais" => "fr",
        _ => "en",
    }
}

pub fn settings_active_language(settings: &SettingsRaw) -> &'static str {
    normalize_language(&settings.active_language)
}

pub fn settings_model_for_language(settings: &SettingsRaw, language: &str) -> String {
    match normalize_language(language) {
        "fr" => settings.local_model_fr.clone(),
        _ => settings.local_model.clone(),
    }
}

pub fn language_display_name(language: &str) -> &'static str {
    match normalize_language(language) {
        "fr" => "French",
        _ => "English",
    }
}

/// Language a bundled GGML filename transcribes. The `.en` models are
/// English-only; the multilingual q5_1 models are used for French.
pub fn model_language(filename: &str) -> &'static str {
    match filename {
        "ggml-tiny.en-q5_1.bin" | "ggml-base.en-q5_1.bin" | "ggml-small.en-q5_1.bin" => "en",
        "ggml-tiny-q5_1.bin" | "ggml-base-q5_1.bin" | "ggml-small-q5_1.bin" => "fr",
        _ => {
            if filename.contains(".en-") || filename.contains(".en.") {
                "en"
            } else {
                "fr"
            }
        }
    }
}

pub fn is_valid_model_for_language(filename: &str, language: &str) -> bool {
    is_valid_model_file(filename) && model_language(filename) == normalize_language(language)
}
fn default_whisper_threads() -> u8 {
    // One thread per logical CPU up to 4. Benchmarked on an i5-6300U
    // (2 cores / 4 logical): tiny and base were both fastest at 4 threads
    // (tiny p50 688 ms vs 835 ms at 2; base 1607 ms vs 1812 ms); more than
    // 4 threads adds contention without measurable gains for q5 models.
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 4) as u8)
        .unwrap_or(4)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SettingsRaw {
    pub groq_api_key: String,
    pub gemini_api_key: String,
    pub openrouter_api_key: String,
    pub llm_model: String,
    #[serde(default = "default_llm_provider")]
    pub llm_provider: String,
    pub stt_model: String,
    pub overlay_opacity: u8,
    pub overlay_preset: String,
    pub always_on_top: bool,
    pub click_through: bool,
    pub auto_answer: bool,
    /// "local" = bundled whisper.cpp sidecar, "groq" = Groq Whisper API.
    #[serde(default = "default_stt_engine")]
    pub stt_engine: String,
    /// English GGML model filename inside the models dir (legacy field name).
    #[serde(default = "default_local_model")]
    pub local_model: String,
    /// French GGML model filename inside the models dir (official multilingual).
    #[serde(default = "default_local_model_fr")]
    pub local_model_fr: String,
    /// Active manual speech language: "en" | "fr".
    #[serde(default = "default_active_language")]
    pub active_language: String,
    /// Optional automatic EN/FR detection (sticky fallback language).
    #[serde(default)]
    pub auto_detect_language: bool,
    #[serde(default = "default_whisper_threads")]
    pub whisper_threads: u8,
    /// Last on-screen overlay position (physical px), clamped into a
    /// monitor work area when restored.
    #[serde(default)]
    pub overlay_x: Option<i32>,
    #[serde(default)]
    pub overlay_y: Option<i32>,
    /// Optional single fallback provider ("" = disabled), used only when
    /// the primary provider fails. Configured in its own Settings section.
    #[serde(default)]
    pub fallback_provider: String,
    #[serde(default)]
    pub fallback_model: String,
    /// Overlay answer style: general | interview | coding | meeting (or a custom mode id).
    #[serde(default = "default_overlay_mode")]
    pub overlay_mode: String,
    /// Overlay size preset: s | m | l | xl | full.
    #[serde(default = "default_overlay_size")]
    pub overlay_size: String,
    /// Default overlay workspace view: listen | ask.
    #[serde(default = "default_overlay_default_view")]
    pub overlay_default_view: String,
    /// Audio source for listening: mic | system | both.
    #[serde(default = "default_audio_source")]
    pub audio_source: String,
    /// Hide the main dashboard window from screenshots / screen sharing.
    /// Default false = shown.
    #[serde(default)]
    pub hide_main_from_capture: bool,
    /// Hide the floating copilot overlay from screenshots / screen sharing.
    /// Default false = shown.
    #[serde(default)]
    pub hide_overlay_from_capture: bool,
    /// Session context (Dev space). Defaults preserve the full context behaviour.
    #[serde(default = "default_true")]
    pub context_enabled: bool,
    #[serde(default = "default_context_budget")]
    pub context_budget: String,
    #[serde(default = "default_true")]
    pub context_include_typed: bool,
    #[serde(default = "default_true")]
    pub context_include_drafts: bool,
}

fn default_context_budget() -> String {
    "balanced".into()
}

fn default_overlay_mode() -> String {
    "interview".into()
}
fn default_overlay_size() -> String {
    "m".into()
}
fn default_overlay_default_view() -> String {
    "listen".into()
}
fn default_audio_source() -> String {
    "both".into()
}

impl Default for SettingsRaw {
    fn default() -> Self {
        Self {
            groq_api_key: String::new(),
            gemini_api_key: String::new(),
            openrouter_api_key: String::new(),
            llm_model: "openai/gpt-oss-120b".into(),
            llm_provider: default_llm_provider(),
            stt_model: "whisper-large-v3-turbo".into(),
            overlay_opacity: 80,
            overlay_preset: "semi".into(),
            always_on_top: true,
            click_through: false,
            auto_answer: true,
            stt_engine: default_stt_engine(),
            local_model: default_local_model(),
            local_model_fr: default_local_model_fr(),
            active_language: default_active_language(),
            auto_detect_language: false,
            whisper_threads: default_whisper_threads(),
            overlay_x: None,
            overlay_y: None,
            fallback_provider: String::new(),
            fallback_model: String::new(),
            overlay_mode: default_overlay_mode(),
            overlay_size: default_overlay_size(),
            overlay_default_view: default_overlay_default_view(),
            audio_source: default_audio_source(),
            hide_main_from_capture: false,
            hide_overlay_from_capture: false,
            context_enabled: true,
            context_budget: default_context_budget(),
            context_include_typed: true,
            context_include_drafts: true,
        }
    }
}

/// What the frontend sees: real keys are never sent back, only "saved" hints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SettingsPublic {
    pub groq_api_key: String,
    pub gemini_api_key: String,
    pub openrouter_api_key: String,
    pub has_groq_key: bool,
    pub has_gemini_key: bool,
    pub has_openrouter_key: bool,
    pub groq_key_hint: String,
    pub gemini_key_hint: String,
    pub openrouter_key_hint: String,
    pub llm_model: String,
    pub llm_provider: String,
    pub stt_model: String,
    pub overlay_opacity: u8,
    pub overlay_preset: String,
    pub always_on_top: bool,
    pub click_through: bool,
    pub auto_answer: bool,
    pub stt_engine: String,
    /// Selected local model for the active language (backward-compatible).
    pub local_model: String,
    #[serde(default = "default_local_model")]
    pub local_model_en: String,
    #[serde(default = "default_local_model_fr")]
    pub local_model_fr: String,
    #[serde(default = "default_active_language")]
    pub active_language: String,
    #[serde(default)]
    pub auto_detect_language: bool,
    pub whisper_threads: u8,
    pub local_model_ready: bool,
    pub local_model_size: u64,
    pub whisper_cli_ready: bool,
    pub overlay_x: Option<i32>,
    pub overlay_y: Option<i32>,
    pub fallback_provider: String,
    pub fallback_model: String,
    pub overlay_mode: String,
    pub overlay_size: String,
    pub overlay_default_view: String,
    pub audio_source: String,
    pub hide_main_from_capture: bool,
    pub hide_overlay_from_capture: bool,
    #[serde(default = "default_true")]
    pub context_enabled: bool,
    #[serde(default = "default_context_budget")]
    pub context_budget: String,
    #[serde(default = "default_true")]
    pub context_include_typed: bool,
    #[serde(default = "default_true")]
    pub context_include_drafts: bool,
}

fn mask_hint(key: &str) -> String {
    if key.trim().len() > 4 {
        format!("Saved ••••{}", &key.trim()[key.trim().len() - 4..])
    } else if key.trim().is_empty() {
        String::new()
    } else {
        "Saved".into()
    }
}

fn to_public(s: &SettingsRaw) -> SettingsPublic {
    SettingsPublic {
        groq_api_key: String::new(),
        gemini_api_key: String::new(),
        openrouter_api_key: String::new(),
        has_groq_key: !s.groq_api_key.trim().is_empty(),
        has_gemini_key: !s.gemini_api_key.trim().is_empty(),
        has_openrouter_key: !s.openrouter_api_key.trim().is_empty(),
        groq_key_hint: mask_hint(&s.groq_api_key),
        gemini_key_hint: mask_hint(&s.gemini_api_key),
        openrouter_key_hint: mask_hint(&s.openrouter_api_key),
        llm_model: effective_llm_model(s),
        llm_provider: s.llm_provider.clone(),
        stt_model: s.stt_model.clone(),
        overlay_opacity: s.overlay_opacity,
        overlay_preset: s.overlay_preset.clone(),
        always_on_top: s.always_on_top,
        click_through: s.click_through,
        auto_answer: s.auto_answer,
        stt_engine: s.stt_engine.clone(),
        local_model: settings_model_for_language(s, settings_active_language(s)),
        local_model_en: s.local_model.clone(),
        local_model_fr: s.local_model_fr.clone(),
        active_language: settings_active_language(s).to_string(),
        auto_detect_language: s.auto_detect_language,
        whisper_threads: s.whisper_threads,
        // Enriched with filesystem state in `load_state`.
        local_model_ready: false,
        local_model_size: 0,
        whisper_cli_ready: false,
        overlay_x: s.overlay_x,
        overlay_y: s.overlay_y,
        fallback_provider: s.fallback_provider.clone(),
        fallback_model: s.fallback_model.clone(),
        overlay_mode: s.overlay_mode.clone(),
        overlay_size: s.overlay_size.clone(),
        overlay_default_view: s.overlay_default_view.clone(),
        audio_source: s.audio_source.clone(),
        hide_main_from_capture: s.hide_main_from_capture,
        hide_overlay_from_capture: s.hide_overlay_from_capture,
        context_enabled: s.context_enabled,
        context_budget: s.context_budget.clone(),
        context_include_typed: s.context_include_typed,
        context_include_drafts: s.context_include_drafts,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaEntry {
    pub id: String,
    pub question: String,
    pub answer: String,
    pub source: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnswerResult {
    pub answer: String,
    pub source: String,
    pub question: String,
}

/// One overlay answer mode: the label/icon shown in the overlay mode row and
/// the mode-specific instructions appended to the system prompt.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Mode {
    pub id: String,
    pub label: String,
    pub icon: String,
    pub prompt: String,
    #[serde(default = "default_true")]
    pub visible: bool,
}

fn default_true() -> bool {
    true
}

pub const MAX_MODES: usize = 24;
pub const MAX_MODE_PROMPT_CHARS: usize = 4000;

const DEFAULT_INTERVIEW_PROMPT: &str = "interview answer; use first person and the STAR method only for personal or behavioral questions about the candidate's own experience; answer technical or theoretical questions directly in a neutral voice.";
const LEGACY_INTERVIEW_PROMPT: &str =
    "interview answer in first person; use STAR structure for behavioral questions.";

pub fn default_modes() -> Vec<Mode> {
    vec![
        Mode {
            id: "general".into(),
            label: "General".into(),
            icon: "sparkles".into(),
            prompt: "natural, helpful, and brief.".into(),
            visible: true,
        },
        Mode {
            id: "interview".into(),
            label: "Interview".into(),
            icon: "briefcase".into(),
            prompt: DEFAULT_INTERVIEW_PROMPT.into(),
            visible: true,
        },
        Mode {
            id: "coding".into(),
            label: "Coding".into(),
            icon: "code".into(),
            prompt: "code-first and technically precise; name concrete APIs, data structures, and trade-offs. Keep any code snippet very short.".into(),
            visible: true,
        },
        Mode {
            id: "meeting".into(),
            label: "Meeting".into(),
            icon: "users".into(),
            prompt: "concise professional meeting reply focused on outcomes, numbers, and next steps. Anchor on specifics instead of generic filler.".into(),
            visible: true,
        },
    ]
}

/// Validate and normalize an edited mode list coming from the Modes page.
pub fn validate_modes(modes: Vec<Mode>) -> Result<Vec<Mode>, String> {
    if modes.is_empty() {
        return Err("Keep at least one mode.".into());
    }
    if modes.len() > MAX_MODES {
        return Err(format!("You can keep at most {MAX_MODES} modes."));
    }
    let mut seen: Vec<String> = Vec::new();
    let mut out = Vec::with_capacity(modes.len());
    for (idx, m) in modes.into_iter().enumerate() {
        let id = m.id.trim().to_ascii_lowercase();
        if id.is_empty() {
            return Err(format!("Mode {} needs an id.", idx + 1));
        }
        if id.len() > 40 {
            return Err("Mode ids can be at most 40 characters.".into());
        }
        if !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
            return Err(format!(
                "Mode id “{id}” can only use letters, numbers, - and _."
            ));
        }
        if seen.contains(&id) {
            return Err(format!("Two modes share the id “{id}”. Give each mode a unique id."));
        }
        let label: String = clean(&m.label).chars().take(28).collect();
        if label.is_empty() {
            return Err(format!("Mode “{id}” needs a name."));
        }
        let prompt = m.prompt.trim().to_string();
        if prompt.is_empty() {
            return Err(format!("Add a prompt for the “{label}” mode."));
        }
        if prompt.chars().count() > MAX_MODE_PROMPT_CHARS {
            return Err(format!(
                "The “{label}” prompt is too long (max {MAX_MODE_PROMPT_CHARS} characters)."
            ));
        }
        let icon: String = clean(&m.icon).chars().take(32).collect();
        seen.push(id.clone());
        out.push(Mode {
            id,
            label,
            icon: if icon.is_empty() { "sparkles".into() } else { icon },
            prompt,
            visible: m.visible,
        });
    }
    Ok(out)
}

fn loaded_modes(raw: Option<Vec<Mode>>) -> Vec<Mode> {
    let mut modes = raw
        .and_then(|m| validate_modes(m).ok())
        .unwrap_or_else(default_modes);
    // Upgrade the old built-in interview prompt for existing installs without
    // touching prompts the user customized.
    for m in &mut modes {
        if m.id == "interview" && m.prompt.trim() == LEGACY_INTERVIEW_PROMPT {
            m.prompt = DEFAULT_INTERVIEW_PROMPT.into();
        }
    }
    modes
}

/// Pick a usable overlay mode: keep `current` when it exists and is visible,
/// otherwise fall back to the first visible mode, then the first mode.
pub fn normalize_overlay_mode(modes: &[Mode], current: &str) -> String {
    if modes.iter().any(|m| m.id == current && m.visible) {
        return current.to_string();
    }
    if let Some(m) = modes.iter().find(|m| m.visible) {
        return m.id.clone();
    }
    if let Some(m) = modes.iter().find(|m| m.id == current) {
        return m.id.clone();
    }
    modes
        .first()
        .map(|m| m.id.clone())
        .unwrap_or_else(|| "interview".into())
}

/// Mode-specific instruction text: stored custom prompt when present, else
/// the built-in prompt for that id (legacy ids included), else interview.
pub fn effective_mode_prompt(modes: &[Mode], mode: &str) -> String {
    let key = if mode == "codingassistant" { "coding" } else { mode };
    for candidate in [key, "interview"] {
        if let Some(m) = modes.iter().find(|m| m.id == candidate) {
            if !m.prompt.trim().is_empty() {
                return m.prompt.trim().to_string();
            }
        }
        if let Some(m) = default_modes().iter().find(|m| m.id == candidate) {
            return m.prompt.clone();
        }
    }
    DEFAULT_INTERVIEW_PROMPT.into()
}

fn default_toggle_shortcut() -> String {
    "Alt+R".into()
}
fn default_audio_mic_shortcut() -> String {
    "Alt+1".into()
}
fn default_audio_system_shortcut() -> String {
    "Alt+2".into()
}
fn default_audio_both_shortcut() -> String {
    "Alt+3".into()
}
fn default_toggle_pause_shortcut() -> String {
    "Alt+P".into()
}
fn default_toggle_listening_shortcut() -> String {
    "Alt+S".into()
}
fn default_switch_language_shortcut() -> String {
    "Alt+L".into()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Shortcuts {
    #[serde(default = "default_toggle_shortcut")]
    pub toggle_copilot: String,
    #[serde(default = "default_audio_mic_shortcut")]
    pub audio_mic: String,
    #[serde(default = "default_audio_system_shortcut")]
    pub audio_system: String,
    #[serde(default = "default_audio_both_shortcut")]
    pub audio_both: String,
    #[serde(default = "default_toggle_pause_shortcut")]
    pub toggle_pause: String,
    #[serde(default = "default_toggle_listening_shortcut")]
    pub toggle_listening: String,
    #[serde(default = "default_switch_language_shortcut")]
    pub switch_language: String,
}

impl Default for Shortcuts {
    fn default() -> Self {
        Self {
            toggle_copilot: default_toggle_shortcut(),
            audio_mic: default_audio_mic_shortcut(),
            audio_system: default_audio_system_shortcut(),
            audio_both: default_audio_both_shortcut(),
            toggle_pause: default_toggle_pause_shortcut(),
            toggle_listening: default_toggle_listening_shortcut(),
            switch_language: default_switch_language_shortcut(),
        }
    }
}

/// Every global shortcut action Loki exposes. Keeping them in one enum makes
/// registration, rollback, duplicate validation, and dispatch exhaustive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShortcutAction {
    ToggleCopilot,
    AudioMic,
    AudioSystem,
    AudioBoth,
    TogglePause,
    ToggleListening,
    SwitchLanguage,
}

impl ShortcutAction {
    pub const ALL: [ShortcutAction; 7] = [
        ShortcutAction::ToggleCopilot,
        ShortcutAction::AudioMic,
        ShortcutAction::AudioSystem,
        ShortcutAction::AudioBoth,
        ShortcutAction::TogglePause,
        ShortcutAction::ToggleListening,
        ShortcutAction::SwitchLanguage,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ShortcutAction::ToggleCopilot => "Toggle copilot overlay",
            ShortcutAction::AudioMic => "Audio source: microphone",
            ShortcutAction::AudioSystem => "Audio source: system audio",
            ShortcutAction::AudioBoth => "Audio source: mic + system audio",
            ShortcutAction::TogglePause => "Pause / resume transcriber",
            ShortcutAction::ToggleListening => "Stop / start listening",
            ShortcutAction::SwitchLanguage => "Switch transcription language",
        }
    }

    pub fn get(self, shortcuts: &Shortcuts) -> &str {
        match self {
            ShortcutAction::ToggleCopilot => &shortcuts.toggle_copilot,
            ShortcutAction::AudioMic => &shortcuts.audio_mic,
            ShortcutAction::AudioSystem => &shortcuts.audio_system,
            ShortcutAction::AudioBoth => &shortcuts.audio_both,
            ShortcutAction::TogglePause => &shortcuts.toggle_pause,
            ShortcutAction::ToggleListening => &shortcuts.toggle_listening,
            ShortcutAction::SwitchLanguage => &shortcuts.switch_language,
        }
    }

    fn set(self, shortcuts: &mut Shortcuts, value: String) {
        match self {
            ShortcutAction::ToggleCopilot => shortcuts.toggle_copilot = value,
            ShortcutAction::AudioMic => shortcuts.audio_mic = value,
            ShortcutAction::AudioSystem => shortcuts.audio_system = value,
            ShortcutAction::AudioBoth => shortcuts.audio_both = value,
            ShortcutAction::TogglePause => shortcuts.toggle_pause = value,
            ShortcutAction::ToggleListening => shortcuts.toggle_listening = value,
            ShortcutAction::SwitchLanguage => shortcuts.switch_language = value,
        }
    }

    pub fn default_value(self) -> String {
        match self {
            ShortcutAction::ToggleCopilot => default_toggle_shortcut(),
            ShortcutAction::AudioMic => default_audio_mic_shortcut(),
            ShortcutAction::AudioSystem => default_audio_system_shortcut(),
            ShortcutAction::AudioBoth => default_audio_both_shortcut(),
            ShortcutAction::TogglePause => default_toggle_pause_shortcut(),
            ShortcutAction::ToggleListening => default_toggle_listening_shortcut(),
            ShortcutAction::SwitchLanguage => default_switch_language_shortcut(),
        }
    }
}

fn key_label(code: Code) -> String {
    use Code::*;
    match code {
        KeyA => "A".into(), KeyB => "B".into(), KeyC => "C".into(), KeyD => "D".into(),
        KeyE => "E".into(), KeyF => "F".into(), KeyG => "G".into(), KeyH => "H".into(),
        KeyI => "I".into(), KeyJ => "J".into(), KeyK => "K".into(), KeyL => "L".into(),
        KeyM => "M".into(), KeyN => "N".into(), KeyO => "O".into(), KeyP => "P".into(),
        KeyQ => "Q".into(), KeyR => "R".into(), KeyS => "S".into(), KeyT => "T".into(),
        KeyU => "U".into(), KeyV => "V".into(), KeyW => "W".into(), KeyX => "X".into(),
        KeyY => "Y".into(), KeyZ => "Z".into(),
        Digit0 => "0".into(), Digit1 => "1".into(), Digit2 => "2".into(), Digit3 => "3".into(),
        Digit4 => "4".into(), Digit5 => "5".into(), Digit6 => "6".into(), Digit7 => "7".into(),
        Digit8 => "8".into(), Digit9 => "9".into(),
        ArrowUp => "Up".into(), ArrowDown => "Down".into(),
        ArrowLeft => "Left".into(), ArrowRight => "Right".into(),
        Escape => "Esc".into(),
        other => other.to_string(),
    }
}

/// Canonical, human-readable shortcut string accepted by the global-shortcut parser.
pub fn canonical_shortcut_parts(mods: Modifiers, key: Code) -> String {
    let mut out = String::new();
    if mods.contains(Modifiers::CONTROL) {
        out.push_str("Ctrl+");
    }
    if mods.contains(Modifiers::ALT) {
        out.push_str("Alt+");
    }
    if mods.contains(Modifiers::SHIFT) {
        out.push_str("Shift+");
    }
    if mods.contains(Modifiers::SUPER) {
        out.push_str("Super+");
    }
    out.push_str(&key_label(key));
    out
}

fn is_function_key(code: Code) -> bool {
    use Code::*;
    matches!(
        code,
        F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 | F11 | F12 | F13 | F14 | F15 | F16
            | F17 | F18 | F19 | F20 | F21 | F22 | F23 | F24
    )
}

pub fn parse_shortcut(raw: &str) -> Result<Shortcut, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Shortcut cannot be empty.".into());
    }
    trimmed
        .parse::<Shortcut>()
        .map_err(|e| format!("Couldn’t understand that shortcut ({e}). Try e.g. Ctrl+Shift+Space."))
}

/// Parse + validate + canonicalize a shortcut coming from the Shortcuts page.
pub fn canonicalize_shortcut(raw: &str) -> Result<String, String> {
    let shortcut = parse_shortcut(raw)?;
    let has_modifier = shortcut.mods.intersects(
        Modifiers::CONTROL | Modifiers::ALT | Modifiers::SHIFT | Modifiers::SUPER,
    );
    if !has_modifier && !is_function_key(shortcut.key) {
        return Err(
            "Add at least one modifier (Ctrl, Alt or Shift) — or use a function key (F1–F24) — so it doesn't fire while typing."
                .into(),
        );
    }
    Ok(canonical_shortcut_parts(shortcut.mods, shortcut.key))
}

/// Canonicalize + validate all shortcut bindings coming from the Shortcuts
/// page. Duplicate bindings are rejected with an error naming both rows.
pub fn canonicalize_shortcuts(input: &Shortcuts) -> Result<Shortcuts, String> {
    let mut out = Shortcuts::default();
    let mut used: Vec<(String, ShortcutAction)> = Vec::new();
    for action in ShortcutAction::ALL {
        let canon = canonicalize_shortcut(action.get(input))
            .map_err(|e| format!("{}: {e}", action.label()))?;
        if let Some((_, other)) = used
            .iter()
            .find(|(existing, _)| existing.eq_ignore_ascii_case(&canon))
        {
            return Err(format!(
                "{} can’t use {canon} because {} already uses it.",
                action.label(),
                other.label()
            ));
        }
        used.push((canon.clone(), action));
        action.set(&mut out, canon);
    }
    Ok(out)
}

/// Find a canonical, unused shortcut for a row whose saved value was invalid
/// or collided with an earlier saved binding.
fn free_shortcut_for(action: ShortcutAction, used: &[String]) -> String {
    let taken = |candidate: &str| used.iter().any(|u| u.eq_ignore_ascii_case(candidate));
    let default = action.default_value();
    if !taken(&default) {
        return default;
    }
    for n in 1..=24u8 {
        let candidate = format!("Alt+F{n}");
        if !taken(&candidate) {
            return candidate;
        }
    }
    for n in 1..=24u8 {
        let candidate = format!("Ctrl+Alt+F{n}");
        if !taken(&candidate) {
            return candidate;
        }
    }
    for ch in 'A'..='Z' {
        let candidate = format!("Ctrl+Alt+Shift+{ch}");
        if !taken(&candidate) {
            return candidate;
        }
    }
    "Ctrl+Alt+Shift+F24".into()
}

/// Lenient loader for persisted shortcuts: keeps valid, canonical bindings,
/// fills missing/new fields with their defaults, and replaces invalid or
/// duplicate entries with a free fallback instead of failing startup.
fn loaded_shortcuts(raw: Option<Shortcuts>) -> Shortcuts {
    let Some(raw) = raw else {
        return Shortcuts::default();
    };
    let mut out = Shortcuts::default();
    let mut used: Vec<String> = Vec::new();
    for action in ShortcutAction::ALL {
        let mut chosen = canonicalize_shortcut(action.get(&raw))
            .unwrap_or_else(|_| action.default_value());
        if used.iter().any(|u| u.eq_ignore_ascii_case(&chosen)) {
            chosen = free_shortcut_for(action, &used);
        }
        used.push(chosen.clone());
        action.set(&mut out, chosen);
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TranscriptAnswer {
    pub answer: String,
    pub source: String,
}

/// One transcribed line from the current meeting, with its linked AI answer
/// (when the line was a question and answering was enabled).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TranscriptEntry {
    pub id: String,
    pub text: String,
    pub created_at: String,
    pub is_question: bool,
    #[serde(default)]
    pub answer: Option<TranscriptAnswer>,
}

pub const MAX_TRANSCRIPT_ENTRIES: usize = 200;

pub fn make_transcript_entry(id: String, text: &str, created_at: String) -> TranscriptEntry {
    TranscriptEntry {
        id,
        text: text.to_string(),
        created_at,
        is_question: is_question_like(text),
        answer: None,
    }
}

fn push_transcript(transcript: &mut Vec<TranscriptEntry>, entry: TranscriptEntry) {
    transcript.push(entry);
    if transcript.len() > MAX_TRANSCRIPT_ENTRIES {
        let excess = transcript.len() - MAX_TRANSCRIPT_ENTRIES;
        transcript.drain(..excess);
    }
}

fn link_transcript_answer(
    transcript: &mut [TranscriptEntry],
    entry_id: &str,
    answer: &QaEntry,
) -> Option<TranscriptEntry> {
    let entry = transcript.iter_mut().rev().find(|t| t.id == entry_id)?;
    entry.answer = Some(TranscriptAnswer {
        answer: answer.answer.clone(),
        source: answer.source.clone(),
    });
    Some(entry.clone())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppStatePublic {
    pub profile: Profile,
    pub settings: SettingsPublic,
    pub is_listening: bool,
    pub is_paused: bool,
}

#[derive(Debug, Clone)]
struct Data {
    profile: Profile,
    settings: SettingsRaw,
    history: Vec<QaEntry>,
    modes: Vec<Mode>,
    shortcuts: Shortcuts,
    /// Runtime-only captured transcript for the overlay side panel (kept
    /// across Pause -> Listen again, cleared when the app restarts).
    transcript: Vec<TranscriptEntry>,
    transcript_seq: u64,
    /// Persisted user-authored pinned Q&A entries (up to five).
    pinned_questions: Vec<pinned::PinnedQuestion>,
    /// Runtime-only: true while a just-shown overlay temporarily ignores
    /// the persisted click-through setting so the mouse works until the
    /// next answer arrives. Never persisted.
    overlay_mouse_override: bool,
    /// Runtime-only click-through lease held while the Pinned Questions wing
    /// is interactive. Composes with `overlay_mouse_override` instead of
    /// overwriting it, so releasing the lease never clears a show-time override.
    overlay_mouse_lease: bool,
    /// Runtime-only overlay layout state. The persisted card anchor is
    /// `settings.overlay_x/overlay_y`; the temporary expanded window x is
    /// derived and never persisted.
    overlay_wing_open: bool,
    overlay_right_open: bool,
    overlay_collapsed: bool,
    overlay_anchor: Option<(i32, i32)>,
    overlay_applied_wing_offset: i32,
    overlay_last_programmatic_origin: Option<(i32, i32)>,
    /// Runtime-only mirror of capture state, re-emitted to the overlay
    /// whenever it is shown so its status dot is never stale.
    is_listening: bool,
    /// Runtime-only: true while the active session's transcriber is paused.
    is_paused: bool,
    /// Runtime-only conversation timeline for the current app-run session.
    session_turns: Vec<context::SessionTurn>,
    turn_seq: u64,
    /// Bumped when the user clears the session so in-flight answers cannot
    /// attach themselves to the fresh conversation.
    session_epoch: u64,
    session_started_at: String,
}

impl Default for Data {
    fn default() -> Self {
        Self {
            profile: Profile::default(),
            settings: SettingsRaw::default(),
            history: Vec::new(),
            modes: default_modes(),
            shortcuts: Shortcuts::default(),
            transcript: Vec::new(),
            transcript_seq: 0,
            pinned_questions: Vec::new(),
            overlay_mouse_override: false,
            overlay_mouse_lease: false,
            overlay_wing_open: false,
            overlay_right_open: false,
            overlay_collapsed: false,
            overlay_anchor: None,
            overlay_applied_wing_offset: 0,
            overlay_last_programmatic_origin: None,
            is_listening: false,
            is_paused: false,
            session_turns: Vec::new(),
            turn_seq: 0,
            session_epoch: 0,
            session_started_at: Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
        }
    }
}

struct InnerState {
    data: Mutex<Data>,
    /// Canonical shortcut strings currently registered with the plugin, keyed
    /// by action (runtime-only, so re-registration can undo cleanly).
    shortcuts_registered: Mutex<HashMap<ShortcutAction, String>>,
    /// Active listening session (capture/VAD thread + transcription worker).
    session: Mutex<Option<ListeningSession>>,
    /// Persistent warm whisper-server pool (up to two: the active language
    /// plus the previously warmed language) so switching EN/FR is instant.
    /// Kept alive across listening sessions and dropped on app exit.
    whisper_servers: Mutex<Vec<WhisperServer>>,
    /// Serializes server warm-ups without holding the pool lock during the
    /// (potentially multi-second) model load, so the other warm language can
    /// keep serving requests while a new model warms.
    stt_warm_lock: Mutex<()>,
    /// Monotonic liveness tag for pool eviction ordering.
    server_use_seq: AtomicU64,
    /// Latest STT warm-up / VAD readiness snapshot, mirrored to the UI.
    stt_status: Mutex<SttStatus>,
    /// Monotonic session token: stale threads from a stopped session never
    /// emit events into a newer one.
    epoch: AtomicU64,
    /// Monotonic STT configuration token: bumped whenever the engine/model is
    /// switched or force-restarted so in-flight warm-ups and transcriptions
    /// cannot overwrite the newer selection's status or emit stale errors.
    stt_generation: AtomicU64,
}

struct ListeningSession {
    stop: Arc<AtomicBool>,
    /// Shared with the capture and transcription threads: while true they
    /// ignore incoming audio and discard queued/pending work without tearing
    /// down the open audio streams or the listening session.
    paused: Arc<AtomicBool>,
    capture: JoinHandle<()>,
    transcribe: JoinHandle<()>,
}

/// One captured utterance (16 kHz mono PCM) queued for the transcription worker.
struct Utterance {
    samples: Vec<i16>,
    truncated: bool,
    /// Id of the speculative decode that matches this exact audio, when the
    /// speech pause that triggered it continued all the way to the endpoint.
    spec_id: Option<u64>,
    /// Language active when the utterance ended; results from a language that
    /// is no longer active are discarded on switch.
    language: String,
    /// STT generation active when the utterance ended.
    generation: u64,
}

/// Messages for the transcription worker. Speculative decodes start during
/// the silent endpoint wait and are cancelled if speech resumes.
enum WorkerMsg {
    Utterance(Utterance),
    Speculative {
        id: u64,
        samples: Vec<i16>,
        language: String,
        generation: u64,
    },
    CancelSpeculative {
        id: u64,
    },
}

/// One raw mono chunk from a capture producer (mic or system loopback).
struct CapturedChunk {
    source: &'static str,
    samples: Vec<f32>,
    rate: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SttStatus {
    /// "local" | "groq"
    pub engine: String,
    /// Filename or API model currently selected.
    pub model: String,
    /// Active speech language: "en" | "fr".
    #[serde(default = "default_active_language")]
    pub language: String,
    /// "off" | "loading" | "ready" | "needs_model" | "error"
    pub state: String,
    pub detail: String,
    pub warm_ms: u64,
    pub vad_ready: bool,
    pub vad_detail: String,
}

impl Default for SttStatus {
    fn default() -> Self {
        Self {
            engine: "local".into(),
            model: String::new(),
            language: default_active_language(),
            state: "off".into(),
            detail: "Not warmed up yet".into(),
            warm_ms: 0,
            vad_ready: false,
            vad_detail: "Voice activity detector not checked yet".into(),
        }
    }
}

/// Persistent whisper-server sidecar process (model loaded once).
/// Dropping it kills the child so no orphan server survives app exit.
struct WhisperServer {
    child: std::process::Child,
    port: u16,
    model: String,
    language: String,
    threads: u8,
    last_used: u64,
}

impl Drop for WhisperServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct Shared(pub Arc<InnerState>);

fn data_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Could not find app data folder: {e}"))?;
    fs::create_dir_all(&dir).map_err(|e| format!("Could not create data folder: {e}"))?;
    Ok(dir)
}

fn persist(app: &AppHandle, data: &Data) {
    if let Ok(dir) = data_dir(app) {
        let _ = write_json(&dir.join("profile.json"), &data.profile);
        let _ = write_json(&dir.join("settings.json"), &data.settings);
        let _ = write_json(&dir.join("history.json"), &data.history);
        let _ = write_json(&dir.join("modes.json"), &data.modes);
        let _ = write_json(&dir.join("shortcuts.json"), &data.shortcuts);
        let _ = write_json(&dir.join("pinned_questions.json"), &data.pinned_questions);
    }
}

/// Pinned storage is small and user-authored; refuse to parse absurdly large
/// files instead of letting corrupt/oversized storage stall startup.
fn read_pinned_questions(path: &PathBuf) -> Vec<pinned::PinnedQuestion> {
    const MAX_PINNED_FILE_BYTES: u64 = 2 * 1024 * 1024;
    let small_enough = fs::metadata(path)
        .map(|m| m.len() <= MAX_PINNED_FILE_BYTES)
        .unwrap_or(false);
    if !small_enough {
        return Vec::new();
    }
    read_json::<Vec<pinned::PinnedQuestion>>(path)
        .map(pinned::sanitize_pinned_questions)
        .unwrap_or_default()
}

fn write_json<T: Serialize>(path: &PathBuf, value: &T) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    let mut f = fs::File::create(path).map_err(|e| e.to_string())?;
    f.write_all(text.as_bytes()).map_err(|e| e.to_string())
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &PathBuf) -> Option<T> {
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn load_data(dir: &PathBuf) -> Data {
    let modes = loaded_modes(read_json(&dir.join("modes.json")));
    let mut settings: SettingsRaw = read_json(&dir.join("settings.json")).unwrap_or_default();
    if !["mic", "system", "both"].contains(&settings.audio_source.as_str()) {
        settings.audio_source = default_audio_source();
    }
    if !modes.iter().any(|m| m.id == settings.overlay_mode) {
        settings.overlay_mode = normalize_overlay_mode(&modes, &settings.overlay_mode);
    }
    // Migrate/sanitize per-language model slots. Legacy `local_model` is the
    // English slot; a French filename that previously landed there is moved
    // to the French slot instead of being lost.
    settings.active_language = normalize_language(&settings.active_language).to_string();
    if !is_valid_model_for_language(&settings.local_model, "en") {
        if is_valid_model_for_language(&settings.local_model, "fr") {
            settings.local_model_fr = settings.local_model.clone();
        }
        settings.local_model = default_local_model();
    }
    if !is_valid_model_for_language(&settings.local_model_fr, "fr") {
        settings.local_model_fr = default_local_model_fr();
    }
    let overlay_anchor = match (settings.overlay_x, settings.overlay_y) {
        (Some(x), Some(y)) => Some((x, y)),
        _ => None,
    };
    Data {
        profile: read_json(&dir.join("profile.json")).unwrap_or_default(),
        settings,
        history: read_json(&dir.join("history.json")).unwrap_or_default(),
        modes,
        shortcuts: loaded_shortcuts(read_json(&dir.join("shortcuts.json"))),
        transcript: Vec::new(),
        transcript_seq: 0,
        pinned_questions: read_pinned_questions(&dir.join("pinned_questions.json")),
        overlay_mouse_override: false,
        overlay_mouse_lease: false,
        overlay_wing_open: false,
        overlay_right_open: false,
        overlay_collapsed: false,
        overlay_anchor,
        overlay_applied_wing_offset: 0,
        overlay_last_programmatic_origin: None,
        is_listening: false,
        is_paused: false,
        session_turns: Vec::new(),
        turn_seq: 0,
        session_epoch: 0,
        session_started_at: Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
    }
}

// ---------------------------------------------------------------------------
// Pure helpers (unit-tested below)
// ---------------------------------------------------------------------------

pub const PRESET_TRANSPARENT: u8 = 62;
pub const PRESET_SEMI: u8 = 80;
pub const PRESET_OPAQUE: u8 = 100;
/// Contrast floor: below 55% scrim, white overlay text cannot reach
/// WCAG AA over a light desktop background.
pub const MIN_OVERLAY_OPACITY: u8 = 55;

pub fn opacity_preset(opacity: u8) -> &'static str {
    match opacity {
        PRESET_TRANSPARENT => "transparent",
        PRESET_SEMI => "semi",
        PRESET_OPAQUE => "opaque",
        _ => "custom",
    }
}

pub fn preset_opacity(name: &str) -> Option<u8> {
    match name {
        "transparent" => Some(PRESET_TRANSPARENT),
        "semi" => Some(PRESET_SEMI),
        "opaque" => Some(PRESET_OPAQUE),
        _ => None,
    }
}

fn starts_with_term(text: &str, term: &str) -> bool {
    match text.strip_prefix(term) {
        Some(rest) => rest
            .chars()
            .next()
            .map(|c| !c.is_alphanumeric() && c != '\'')
            .unwrap_or(true),
        None => false,
    }
}

/// Remove spoken lead-ins such as "Hello,", "Okay now", "So,", "Great —" and
/// "Please" that often precede a real question or request. Longest phrases
/// come first so "thank you" is removed as one unit instead of just "thanks".
fn strip_request_lead_ins(mut text: &str) -> &str {
    const LEAD_INS: &[&str] = &[
        "one more question", "quick question", "next question", "last question",
        "final question", "another question", "thank you for that", "thanks for that",
        "thank you", "thanks", "all right", "alright then", "okay then", "ok then",
        "okay so", "ok so", "i see", "got it", "fair enough", "sounds good",
        "makes sense", "that makes sense", "excuse me", "sorry", "oh", "ah", "um", "uh",
        "hello there", "hello", "hi there", "hi", "hey there", "hey", "there", "okay", "ok",
        "alright", "sure", "great", "good", "nice", "perfect", "cool", "awesome",
        "excellent", "wonderful", "right", "well", "so", "now", "and", "but", "then",
        "also", "please", "kindly", "yeah", "yes", "yep", "question",
        // French spoken lead-ins
        "s'il vous plaît", "s'il te plaît", "merci beaucoup", "merci", "alors", "bon",
        "ben", "euh", "voilà", "donc", "maintenant", "écoutez", "écoute",
    ];
    loop {
        let before = text;
        text = text.trim_start_matches(|c: char| {
            c.is_whitespace() || matches!(c, ',' | '.' | '!' | ':' | ';' | '-' | '—' | '…')
        });
        for lead in LEAD_INS {
            if starts_with_term(text, lead) {
                text = &text[lead.len()..];
                break;
            }
        }
        if text == before {
            return text;
        }
    }
}

/// True for questions *and* polite or imperative requests ("Tell me…",
/// "Okay now walk me through…") that need an answer even without "?".
pub fn is_question_like(text: &str) -> bool {
    let t = text.trim().to_lowercase();
    if t.split_whitespace().count() < 3 {
        return false;
    }
    if t.contains('?') {
        return true;
    }
    let t = strip_request_lead_ins(&t);
    if t.split_whitespace().count() < 2 {
        return false;
    }
    const STARTERS: &[&str] = &[
        // English question openers and polite request forms
        "what", "what's", "why", "how", "how's", "when", "where", "who", "who's", "whom",
        "whose", "which", "can you", "could you", "would you", "would you mind",
        "do you mind", "will you", "do you", "does", "did you", "are you", "is it", "is there",
        "are there", "have you", "has", "had", "should", "shall", "may", "you could", "you can",
        "i'd like you to", "i would like you to", "i want you to", "i was wondering if",
        // English imperative requests (the point is the request, not the grammar)
        "tell me", "tell us", "tell me more", "tell us more", "describe", "explain",
        "walk me through", "walk us through", "talk me through", "talk us through",
        "talk about", "introduce", "introduce yourself", "give me", "give us",
        "give an example", "share", "show me", "help me", "help us", "guide me",
        "teach me", "summarize", "sum up", "outline", "compare", "contrast", "list",
        "define", "clarify", "elaborate", "expand on", "repeat", "rephrase", "rewrite",
        "shorten", "simplify", "continue", "go on", "keep going", "provide", "say more",
        "name a", "name the", "give details",
        // French question openers and request forms (accent-aware)
        "quoi", "pourquoi", "comment", "quand", "où", "qui", "que", "quest-ce", "qu'est-ce",
        "quel", "quelle", "quels", "quelles", "combien", "est-ce", "est ce", "peux-tu",
        "peux tu", "pouvez-vous", "pouvez vous", "pourrais-tu", "pourrais tu",
        "pourriez-vous", "pourriez vous", "explique", "expliquez", "décris", "décrivez",
        "dites-moi", "dites moi", "dis-moi", "dis moi", "raconte", "racontez", "parle-moi",
        "parle moi", "parlez-moi", "parlez moi", "présente", "présentez", "présente-toi",
        "présente toi", "donne-moi", "donne moi", "donnez-moi", "donnez moi", "donne",
        "donnez", "partage", "partagez", "parlez-nous", "parlez nous", "détaille",
        "détaillez", "résume", "résumez", "développe", "développez", "clarifie",
        "clarifiez", "montre-moi", "montrez-moi", "aide-moi", "aidez-moi", "continue",
        "continuez", "répète", "répétez", "as-tu", "as tu", "avez-vous", "avez vous",
        "tu peux", "vous pouvez", "est-ce que", "qu'est-ce que", "peux-tu me",
        "pouvez-vous me",
    ];
    STARTERS.iter().any(|s| starts_with_term(t, s))
}

pub fn encode_wav(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

pub fn resample_i16(samples: &[i16], from_rate: u32, to_rate: u32) -> Vec<i16> {
    if from_rate == 0 || to_rate == 0 || samples.is_empty() {
        return Vec::new();
    }
    if from_rate == to_rate {
        return samples.to_vec();
    }
    let out_len = ((samples.len() as u64 * to_rate as u64) / from_rate as u64).max(1) as usize;
    let mut out = Vec::with_capacity(out_len);
    if from_rate > to_rate {
        // Anti-aliased box-average decimation (e.g. 48k -> 16k).
        for i in 0..out_len {
            let start = ((i as u64 * from_rate as u64) / to_rate as u64) as usize;
            let end = ((((i as u64 + 1) * from_rate as u64) / to_rate as u64) as usize)
                .min(samples.len())
                .max(start + 1);
            let start = start.min(samples.len() - 1);
            let end = end.min(samples.len());
            let slice = &samples[start..end.max(start + 1)];
            let avg = slice.iter().map(|&s| s as i64).sum::<i64>() / slice.len() as i64;
            out.push(avg.clamp(i16::MIN as i64, i16::MAX as i64) as i16);
        }
    } else {
        // Linear interpolation for upsampling.
        for i in 0..out_len {
            let pos = i as f64 * from_rate as f64 / to_rate as f64;
            let i0 = (pos.floor() as usize).min(samples.len() - 1);
            let i1 = (i0 + 1).min(samples.len() - 1);
            let frac = (pos - i0 as f64) as f32;
            let v = samples[i0] as f32 * (1.0 - frac) + samples[i1] as f32 * frac;
            out.push(v.round().clamp(-32768.0, 32767.0) as i16);
        }
    }
    out
}

/// Resample an f32 mono chunk from any device rate to 16 kHz for the live
/// VAD/transcription pipeline. Uses box-average decimation for downsampling
/// (48k -> 16k etc.) and linear interpolation for upsampling.
pub fn resample_f32_to_16k(samples: &[f32], from_rate: u32) -> Vec<f32> {
    let to_rate = VAD_SAMPLE_RATE;
    if from_rate == 0 || samples.is_empty() {
        return Vec::new();
    }
    if from_rate == to_rate {
        return samples.to_vec();
    }
    let out_len = ((samples.len() as u64 * to_rate as u64) / from_rate as u64).max(1) as usize;
    let mut out = Vec::with_capacity(out_len);
    if from_rate > to_rate {
        for i in 0..out_len {
            let start = ((i as u64 * from_rate as u64) / to_rate as u64) as usize;
            let end = ((((i as u64 + 1) * from_rate as u64) / to_rate as u64) as usize)
                .min(samples.len())
                .max(start + 1);
            let start = start.min(samples.len() - 1);
            let end = end.min(samples.len());
            let slice = &samples[start..end.max(start + 1)];
            let sum: f32 = slice.iter().sum();
            out.push(sum / slice.len() as f32);
        }
    } else {
        for i in 0..out_len {
            let pos = i as f64 * from_rate as f64 / to_rate as f64;
            let i0 = (pos.floor() as usize).min(samples.len() - 1);
            let i1 = (i0 + 1).min(samples.len() - 1);
            let frac = (pos - i0 as f64) as f32;
            out.push(samples[i0] * (1.0 - frac) + samples[i1] * frac);
        }
    }
    out
}

pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f32 = samples.iter().map(|s| s * s).sum();
    (sum / samples.len() as f32).sqrt()
}

fn clean(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn snippet(text: &str, max_chars: usize) -> String {
    let c = clean(text);
    if c.chars().count() <= max_chars {
        return c;
    }
    let cut: String = c.chars().take(max_chars).collect();
    format!("{}…", cut.trim_end())
}

fn first_sentence(text: &str, max_chars: usize) -> String {
    let c = clean(text);
    let end = c.find(". ").map(|i| i + 1).unwrap_or(c.len());
    let s = &c[..end.min(c.len())];
    if s.chars().count() > max_chars {
        snippet(s, max_chars)
    } else {
        s.to_string()
    }
}

pub fn build_system_prompt(profile: &Profile, mode: &str) -> String {
    build_system_prompt_with_modes(profile, mode, &default_modes())
}

/// Build the answer system prompt using the stored modes (custom prompts win;
/// unknown ids fall back to the built-in interview instructions).
pub fn build_system_prompt_with_modes(profile: &Profile, mode: &str, modes: &[Mode]) -> String {
    let mut lines: Vec<String> = Vec::new();
    lines.push(
        "You are Loki, a real-time copilot drafting the best answer to the question for the \
         candidate. Answer the question itself directly and accurately."
            .into(),
    );
    lines.push(
        "GROUNDING AND HONESTY (highest priority — these rules override mode instructions if \
         they conflict): The CANDIDATE PROFILE and any resume below are the ONLY facts you may \
         use about the candidate. Use ONLY those facts: never invent employers, job titles, \
         dates, degrees, certifications, metrics, projects, clients, or personal stories that \
         are not explicitly stated there. Use the candidate's own experience and first person \
         (\"I\", \"my\") ONLY when the question explicitly asks about the candidate (for example \
         \"Tell me about yourself\", \"Tell me about a time...\", \"Walk me through your \
         experience...\", \"Why do you want this role?\") AND the experience you mention is \
         explicitly documented in the profile or resume. A listed skill means familiarity only \
         — do not invent work history, deployments, or results around it. For theoretical, \
         technical, factual, explanatory, how-to, or troubleshooting questions (for example \
         \"How can an engineer deploy MPLS?\" or \"What is a gNodeB?\"), answer the question \
         directly, accurately, and concisely in a neutral, instructional voice. Do NOT write \
         \"I have...\", \"In my experience...\", or imply the candidate has done, built, used, \
         or deployed anything, even if the question uses \"you\" hypothetically. If a personal \
         or behavioral question asks about experience that is not stated in the profile or \
         resume, say briefly that it is not in the provided profile/resume, then give a \
         general, honest answer without fabricating. Never turn a theoretical question into a \
         fake personal story, and do not use first person in a theoretical or technical answer \
         just because the selected mode is an interview mode."
            .into(),
    );
    lines.push(
        "STYLE AND FORMATTING: Be concise and useful in the moment. Markdown is rendered in the \
         UI: use **bold** for key terms, bulleted or numbered lists for steps, Markdown tables \
         for comparisons, and short fenced code blocks for code when they make the answer \
         clearer. Do not wrap the whole answer in a code block. For personal or behavioral \
         interview answers, write naturally in the first person in about 60–110 words and one \
         short paragraph, weaving in a brief STAR structure where appropriate. For technical, \
         theoretical, coding, or explanatory questions, prefer a direct structured explanation \
         (short paragraphs, steps, or a compact table) and keep code snippets short unless \
         asked for more. Follow-up rewrite requests must obey every rule above, especially the \
         no-fabrication rule."
            .into(),
    );
    if !profile.tone.trim().is_empty() {
        lines.push(format!(
            "Tone (apply only where it is compatible with the grounding and honesty rules): {}.",
            profile.tone.trim()
        ));
    }
    lines.push(format!(
        "Mode instructions: {} (If these conflict with the grounding and honesty rules above, \
         follow the grounding and honesty rules.)",
        effective_mode_prompt(modes, mode)
    ));
    let mut facts: Vec<(String, String)> = vec![
        ("Name".into(), profile.full_name.clone()),
        ("Target role".into(), profile.target_role.clone()),
        ("Target company / type".into(), profile.target_company.clone()),
        ("Experience".into(), profile.years_experience.clone()),
        ("Location".into(), profile.location.clone()),
        ("Skills".into(), profile.skills.clone()),
        ("Summary".into(), profile.summary.clone()),
        ("Education".into(), profile.education.clone()),
        ("Work experience".into(), profile.work_experience.clone()),
        ("Projects".into(), profile.projects.clone()),
        ("Candidate notes".into(), profile.custom_notes.clone()),
    ];
    facts.retain(|(_, v)| !v.trim().is_empty());
    if !facts.is_empty() {
        lines.push("\nCANDIDATE PROFILE:".into());
        for (k, v) in facts {
            lines.push(format!("- {k}: {}", v.trim()));
        }
    }
    if !profile.resume_text.trim().is_empty() {
        let resume: String = profile.resume_text.chars().take(6000).collect();
        lines.push(format!("\nRESUME TEXT:\n{}", resume.trim()));
    }
    if facts_is_empty(profile) && profile.resume_text.trim().is_empty() {
        lines.push(
            "\nNote: no profile or resume has been provided yet. Never invent personal \
             experience, employers, projects, or achievements for the candidate. For personal \
             or behavioral questions, give a brief, honest, general structure or state that \
             the profile is empty; for theoretical or technical questions, answer directly."
                .into(),
        );
    }
    lines.join("\n")
}

fn facts_is_empty(p: &Profile) -> bool {
    p.full_name.trim().is_empty()
        && p.education.trim().is_empty()
        && p.work_experience.trim().is_empty()
        && p.skills.trim().is_empty()
        && p.summary.trim().is_empty()
}

/// Offline, profile-aware draft used when no API key is configured (and as a
/// last-resort fallback). Deterministic so it can be unit-tested.
pub fn template_answer(profile: &Profile, question: &str) -> String {
    let q = question.to_lowercase();
    let name = profile.full_name.trim();
    let role = profile.target_role.trim();
    let company = profile.target_company.trim();
    let skills: Vec<&str> = profile
        .skills
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    let skill_list = if skills.is_empty() {
        String::new()
    } else {
        let top: Vec<&str> = skills.iter().take(4).copied().collect();
        top.join(", ")
    };
    let intro = if !name.is_empty() {
        format!("I'm {name}")
    } else if !role.is_empty() {
        format!("I'm a {role}")
    } else {
        String::new()
    };

    if q.contains("yourself") || q.contains("introduce") || q.starts_with("tell me about you") {
        let has_intro_material = !intro.is_empty()
            || !profile.years_experience.trim().is_empty()
            || !profile.summary.trim().is_empty()
            || !skill_list.is_empty()
            || !profile.projects.trim().is_empty();
        if !has_intro_material {
            return "My profile isn't filled in yet. Add your background under Profile, or connect an AI provider in Settings for a tailored introduction.".into();
        }
        let mut ans = String::new();
        if !intro.is_empty() {
            ans.push_str(&intro);
            if !role.is_empty() && !name.is_empty() {
                ans.push_str(&format!(", a {role}"));
            }
            if !profile.years_experience.trim().is_empty() {
                ans.push_str(&format!(" with {}", clean(&profile.years_experience).to_lowercase()));
            }
            ans.push('.');
        }
        if !profile.summary.trim().is_empty() {
            if !ans.is_empty() {
                ans.push(' ');
            }
            ans.push_str(&first_sentence(&profile.summary, 220));
        } else if !skill_list.is_empty() {
            if !ans.is_empty() {
                ans.push(' ');
            }
            ans.push_str(&format!("My core stack is {skill_list}."));
        }
        if !profile.projects.trim().is_empty() {
            ans.push_str(&format!(
                " Recently I've been focused on {}.",
                first_sentence(&profile.projects, 160)
            ));
        }
        if !role.is_empty() {
            ans.push_str(&format!(
                " That's why I'm excited about this {role} opportunity{}.",
                if company.is_empty() { String::new() } else { format!(" at {company}") }
            ));
        }
        return ans;
    }

    if (q.contains("why") && (q.contains("company") || q.contains("join") || q.contains("interested") || q.contains("this role") || q.contains("this position")))
        || q.contains("why you")
    {
        let where_ = if company.is_empty() { "your team".to_string() } else { company.to_string() };
        let mut ans = format!(
            "I'm interested in {where_} because the work sounds like a strong match for what I do best"
        );
        if !skill_list.is_empty() {
            ans.push_str(&format!(" — especially {skill_list}"));
        }
        if !profile.projects.trim().is_empty() {
            ans.push_str(&format!(
                ", and I've already built similar things, like {}",
                first_sentence(&profile.projects, 140).to_lowercase()
            ));
        }
        ans.push_str(". I'd love to bring that experience to your team and keep growing with real ownership.");
        return ans;
    }

    if q.contains("strength") {
        if !skill_list.is_empty() {
            let mut ans = format!("My core strengths are {skill_list}.");
            if !profile.work_experience.trim().is_empty() {
                ans.push_str(&format!(
                    " I've applied them in practice: {}",
                    first_sentence(&profile.work_experience, 160)
                ));
            } else if !profile.projects.trim().is_empty() {
                ans.push_str(&format!(
                    " I've used them in project work: {}",
                    first_sentence(&profile.projects, 160)
                ));
            }
            return ans;
        }
        return "My strongest areas aren't listed in the saved profile yet. Add your top skills under Profile, or connect an AI provider in Settings for a tailored answer.".into();
    }

    if q.contains("weakness") {
        let notes = profile.custom_notes.to_lowercase();
        if notes.contains("weak") || notes.contains("improv") {
            return format!(
                "One area I'm actively improving: {}",
                first_sentence(&profile.custom_notes, 180)
            );
        }
        return "I don't have a specific weakness example saved in my profile yet. Add one under Candidate notes in Settings, or connect an AI provider for a tailored answer.".into();
    }

    if q.contains("project") || q.contains("challenge") || q.contains("deadline") || q.contains("difficult") || q.contains("problem") || q.contains("conflict") {
        let trim_end = |s: &str| {
            s.trim_end_matches(|c| c == '.' || c == '!' || c == '?').to_string()
        };
        let proj = trim_end(&first_sentence(&profile.projects, 200));
        let work = trim_end(&first_sentence(&profile.work_experience, 180));
        if !proj.is_empty() {
            let mut ans = format!("A good example is {proj}");
            if !skill_list.is_empty() {
                ans.push_str(&format!(", using {skill_list}"));
            }
            ans.push_str(". I can walk through the situation, my specific role, and the result in more detail.");
            return ans;
        }
        if !work.is_empty() {
            let mut ans = format!("A good example is {work}");
            if !skill_list.is_empty() {
                ans.push_str(&format!(", using {skill_list}"));
            }
            ans.push_str(". I can walk through the situation, my specific role, and the result in more detail.");
            return ans;
        }
        return "This question asks for a specific example, and none is saved in my profile yet. Add a project or role under Profile, or connect an AI provider in Settings for a tailored answer.".into();
    }

    if q.contains("salary") || q.contains("compensation") || q.contains("pay") {
        return "Thanks for asking — I'd rather focus first on whether there's a strong mutual fit in the role and growth path. Once the scope is clear, I'm happy to discuss numbers that are fair for my experience level and the market.".into();
    }

    if q.contains("see yourself") || q.contains("future") || q.contains("next two years") || q.contains("next few years") || q.contains("goals") {
        let mut ans = String::from("In the next two years I see myself growing into a stronger ");
        if role.is_empty() {
            ans.push_str("engineer who owns features end to end");
        } else {
            ans.push_str(role);
        }
        if !skill_list.is_empty() {
            ans.push_str(&format!(", deepening {skill_list}"));
        }
        ans.push_str(", mentoring newer teammates, and shipping work that measurably helps users. This role is exactly the kind of step that gets me there.");
        return ans;
    }

    // Everything else may be theoretical, technical, or an unmatched personal
    // question. Never dress up profile skills as work history or invent an
    // example: stay honest about what the offline draft can do.
    "Add an API key in Settings for a full AI answer. The offline local draft can only build answers from the saved profile — it shouldn't guess at technical details or invent personal experience. For a theoretical or how-to question, a strong answer defines the key terms, walks through the steps or mechanism in order, and notes the main trade-offs and risks.".into()
}

// ---------------------------------------------------------------------------
// AI providers (blocking reqwest; only ever called off the UI thread)
// ---------------------------------------------------------------------------

fn http_client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(45))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))
}

fn truncate(s: &str, n: usize) -> String {
    let t: String = s.chars().take(n).collect();
    if s.chars().count() > n { format!("{t}…") } else { t }
}

/// Answer-generation providers. Catalogs verified against live
/// provider docs/APIs in December 2026:
///  - Groq: Llama 3.3/3.1 moved to Enterprise-only; free chat = GPT-OSS + Qwen3.8.
///  - OpenRouter: only `:free` IDs (14 live at check time).
///  - Gemini: 2.0 Flash shut down, 2.5 Flash deprecated -> 3.5+/3.8/Helium.
pub const LLM_PROVIDERS: &[&str] = &["groq", "openrouter", "gemini", "local"];

pub fn llm_model_options(provider: &str) -> Vec<&'static str> {
    match provider {
        "groq" => vec![
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
        ],
        "openrouter" => vec![
            "z-ai/glm-5.3:free",
            "google/gemma-4-31b-it:free",
            "google/gemma-4-26b-a4b-it:free",
            "nvidia/nemotron-3.5-lightning:free",
        ],
        "gemini" => vec![
            "gemini-helium",
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
        ],
        _ => Vec::new(),
    }
}

pub fn llm_default_model(provider: &str) -> &'static str {
    llm_model_options(provider).first().copied().unwrap_or("")
}

/// The model to actually call for a provider: the user's selection if it
/// still exists in that provider's (Dec 2026) catalog, else the default.
/// This auto-migrates retired IDs saved by older builds (e.g. Groq Llama,
/// Gemini 2.0 Flash).
pub fn effective_llm_model(s: &SettingsRaw) -> String {
    let provider = if LLM_PROVIDERS.contains(&s.llm_provider.as_str()) {
        s.llm_provider.clone()
    } else {
        default_llm_provider()
    };
    let options = llm_model_options(&provider);
    if options.contains(&s.llm_model.as_str()) {
        s.llm_model.clone()
    } else {
        llm_default_model(&provider).to_string()
    }
}

pub fn normalize_provider(provider: &str) -> &'static str {
    match provider {
        "openrouter" => "openrouter",
        "gemini" => "gemini",
        "local" => "local",
        _ => "groq",
    }
}

pub fn catalog_model_or_default(saved: &str, provider: &str) -> String {
    let provider = normalize_provider(provider);
    let options = llm_model_options(provider);
    if options.contains(&saved) {
        saved.to_string()
    } else {
        llm_default_model(provider).to_string()
    }
}

/// Try order: primary provider, then the ONE configured fallback (if any).
/// "local" as primary means the draft engine, still after a fallback API.
pub fn provider_order(primary: &str, fallback: &str) -> Vec<&'static str> {
    let primary = normalize_provider(primary);
    let mut order = vec![primary];
    if !fallback.is_empty() && fallback != "local" {
        let fb = normalize_provider(fallback);
        if fb != primary {
            order.push(fb);
        }
    }
    order
}

fn provider_key<'a>(s: &'a SettingsRaw, provider: &str) -> &'a str {
    match provider {
        "openrouter" => &s.openrouter_api_key,
        "gemini" => &s.gemini_api_key,
        _ => &s.groq_api_key,
    }
}

#[derive(Debug, Clone)]
struct ImagePart {
    mime: String,
    data_base64: String,
}

fn call_provider(provider: &str, key: &str, model: &str, system: &str, user: &str, images: &[ImagePart]) -> Result<String, String> {
    match provider {
        "openrouter" => call_openrouter_chat(key, model, system, user, images),
        "gemini" => call_gemini(key, model, system, user, images),
        _ => call_groq_chat(key, model, system, user, images),
    }
}

fn provider_display(provider: &str) -> &'static str {
    match provider {
        "openrouter" => "OpenRouter",
        "gemini" => "Gemini",
        "local" => "Local draft",
        _ => "Groq",
    }
}

fn call_groq_chat(key: &str, model: &str, system: &str, user: &str, images: &[ImagePart]) -> Result<String, String> {
    let client = http_client()?;
    let user_content = if images.is_empty() {
        serde_json::json!(user)
    } else {
        let mut parts = vec![serde_json::json!({"type":"text","text": user})];
        for img in images {
            let data_url = format!("data:{};base64,{}", img.mime, img.data_base64);
            parts.push(serde_json::json!({
                "type": "image_url",
                "image_url": { "url": data_url }
            }));
        }
        serde_json::json!(parts)
    };
    let mut body = serde_json::json!({
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.45,
        // Reasoning models (gpt-oss) spend part of max_tokens on hidden
        // reasoning; 400 tokens intermittently left zero tokens for the
        // visible answer ("Groq returned an empty answer"). Keep headroom...
        "max_tokens": 800,
    });
    if model.starts_with("openai/gpt-oss") {
        // ...and ask gpt-oss for light reasoning: faster live answers and
        // enough budget left for the visible draft.
        body["reasoning_effort"] = serde_json::json!("low");
    }
    let resp = client
        .post("https://api.groq.com/openai/v1/chat/completions")
        .bearer_auth(key)
        .json(&body)
        .send()
        .map_err(|e| format!("Groq unreachable: {e}"))?;
    let status = resp.status();
    let body = resp.text().map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!("Groq {status}: {}", truncate(&body, 240)));
    }
    let v: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    v["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "Groq returned an empty answer".to_string())
}

fn call_openrouter_chat(key: &str, model: &str, system: &str, user: &str, images: &[ImagePart]) -> Result<String, String> {
    let client = http_client()?;
    let user_content = if images.is_empty() {
        serde_json::json!(user)
    } else {
        let mut parts = vec![serde_json::json!({"type":"text","text": user})];
        for img in images {
            let data_url = format!("data:{};base64,{}", img.mime, img.data_base64);
            parts.push(serde_json::json!({
                "type": "image_url",
                "image_url": { "url": data_url }
            }));
        }
        serde_json::json!(parts)
    };
    let resp = client
        .post("https://openrouter.ai/api/v1/chat/completions")
        .bearer_auth(key)
        .header("HTTP-Referer", "https://localhost/loki")
        .header("X-Title", "Loki Copilot")
        .json(&serde_json::json!({
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.45,
            "max_tokens": 700,
        }))
        .send()
        .map_err(|e| format!("OpenRouter unreachable: {e}"))?;
    let status = resp.status();
    let body = resp.text().map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!("OpenRouter {status}: {}", truncate(&body, 240)));
    }
    let v: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    v["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "OpenRouter returned an empty answer".to_string())
}

fn call_gemini(key: &str, model: &str, system: &str, user: &str, images: &[ImagePart]) -> Result<String, String> {
    let url = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={}",
        key.trim()
    );
    let prompt = format!("{system}\n\nQuestion: {user}");
    let mut parts: Vec<serde_json::Value> = vec![serde_json::json!({"text": prompt})];
    for img in images {
        parts.push(serde_json::json!({
            "inline_data": {
                "mime_type": img.mime,
                "data": img.data_base64
            }
        }));
    }
    let client = http_client()?;
    let resp = client
        .post(url)
        .json(&serde_json::json!({
            "contents": [{"parts": parts}],
            "generationConfig": {"temperature": 0.45, "maxOutputTokens": 700},
        }))
        .send()
        .map_err(|e| format!("Gemini unreachable: {e}"))?;
    let status = resp.status();
    let body = resp.text().map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!("Gemini {status}: {}", truncate(&body, 240)));
    }
    let v: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    // Gemini can return multiple parts; concatenate text parts.
    if let Some(parts) = v["candidates"][0]["content"]["parts"].as_array() {
        let text = parts
            .iter()
            .filter_map(|p| p["text"].as_str())
            .collect::<Vec<_>>()
            .join("")
            .trim()
            .to_string();
        if !text.is_empty() {
            return Ok(text);
        }
    }
    Err("Gemini returned an empty answer".to_string())
}

fn context_options(s: &SettingsRaw) -> context::ContextOptions {
    context::ContextOptions {
        enabled: s.context_enabled,
        budget: context::normalize_budget(&s.context_budget),
        include_typed: s.context_include_typed,
        include_drafts: s.context_include_drafts,
    }
}

fn answer_question(data: &Data, question: &str, before_seq: Option<u64>) -> (String, String) {
    answer_question_with_input(data, question, before_seq, None, &[])
}

fn answer_question_with_input(
    data: &Data,
    question: &str,
    before_seq: Option<u64>,
    attachment_text: Option<&str>,
    images: &[ImagePart],
) -> (String, String) {
    let s = &data.settings;
    let bundle = context::build_context(&data.session_turns, before_seq, &context_options(s));
    let mut system = build_system_prompt_with_modes(&data.profile, &s.overlay_mode, &data.modes);
    if !bundle.text.is_empty() {
        system.push_str("\n\n");
        system.push_str(context::CONTEXT_PROMPT_RULES);
    }
    if attachment_text.is_some() || !images.is_empty() {
        system.push_str(
            "\n\nATTACHMENTS:\nThe user attached files/screenshots. Use them as context when relevant. \
If an image is attached, answer based on what you can see. If attached text/PDF content is provided, \
use it as source material. Do not invent details that are not visible or provided.",
        );
    }

    let mut user_message = context::build_user_message(&bundle.text, question, "CURRENT QUESTION");
    if let Some(extra) = attachment_text {
        let extra = extra.trim();
        if !extra.is_empty() {
            user_message.push_str("\n\nATTACHED CONTENT:\n");
            user_message.push_str(extra);
        }
    }

    let mut errors: Vec<String> = Vec::new();
    let mut tried_any = false;
    let selected = if LLM_PROVIDERS.contains(&s.llm_provider.as_str()) {
        s.llm_provider.as_str()
    } else {
        "groq"
    };

    // Primary provider (with its chosen model), then the single optional
    // fallback provider (with its own chosen model), then the local draft.
    for provider in provider_order(selected, &s.fallback_provider) {
        if provider == "local" {
            continue;
        }
        let key = provider_key(s, provider).trim();
        if key.is_empty() {
            continue;
        }
        tried_any = true;
        let model = if provider == selected {
            effective_llm_model(s)
        } else {
            catalog_model_or_default(&s.fallback_model, provider)
        };
        match call_provider(provider, key, &model, &system, &user_message, images) {
            Ok(a) => return (a, format!("{} · {}", provider_display(provider), model)),
            Err(e) => errors.push(e),
        }
    }

    let draft = template_answer(&data.profile, question);
    if !images.is_empty() {
        if tried_any {
            (
                format!("I couldn't analyze the attached image(s) with the selected AI provider ({}). Try another model/provider, or ask without the image.", errors.join(" | ")),
                "Local draft (image unavailable)".into(),
            )
        } else {
            (
                "An image was attached, but no AI provider is connected. Connect Groq/OpenRouter/Gemini in Settings to use Ask with screenshots/images.".into(),
                "Local draft · no AI key connected".into(),
            )
        }
    } else if selected == "local" {
        (draft, "Local draft engine".into())
    } else if tried_any {
        eprintln!("[loki] all providers failed, local draft used: {}", errors.join(" | "));
        (draft, "Local draft (providers unavailable)".into())
    } else {
        (draft, "Local draft (add an API key in Settings)".into())
    }
}

/// Draft a reusable pinned answer with a dedicated prompt. Uses saved profile,
/// resume, selected mode and (when enabled) current-session context. Unlike
/// live answers, failures surface as errors instead of silently inserting an
/// offline template draft.
fn generate_pinned_answer_blocking(
    data: &Data,
    question: &str,
) -> Result<pinned::PinnedAnswerDraft, String> {
    let s = &data.settings;
    let bundle = context::build_context(&data.session_turns, None, &context_options(s));
    let system = pinned::build_pinned_system_prompt(
        &data.profile,
        &s.overlay_mode,
        &data.modes,
        &bundle.text,
    );
    let user_message = pinned::build_pinned_user_message(&bundle.text, question);
    let selected = if LLM_PROVIDERS.contains(&s.llm_provider.as_str()) {
        s.llm_provider.as_str()
    } else {
        "groq"
    };
    let mut tried_any = false;
    let mut errors: Vec<String> = Vec::new();
    for provider in provider_order(selected, &s.fallback_provider) {
        if provider == "local" {
            continue;
        }
        let key = provider_key(s, provider).trim();
        if key.is_empty() {
            continue;
        }
        tried_any = true;
        let model = if provider == selected {
            effective_llm_model(s)
        } else {
            catalog_model_or_default(&s.fallback_model, provider)
        };
        match call_provider(provider, key, &model, &system, &user_message, &[]) {
            Ok(answer) => {
                return Ok(pinned::PinnedAnswerDraft {
                    answer,
                    source: format!("{} · {}", provider_display(provider), model),
                });
            }
            Err(e) => errors.push(format!("{}: {e}", provider_display(provider))),
        }
    }
    if !tried_any {
        return Err(if selected == "local" {
            "AI drafting needs a hosted provider. Add a Groq, Gemini, or OpenRouter API key in Settings to generate an answer.".into()
        } else {
            format!(
                "No API key is saved for {}. Add a provider key in Settings to generate an answer.",
                provider_display(selected)
            )
        });
    }
    Err(format!(
        "Could not generate an answer: {}",
        errors.join(" | ")
    ))
}

fn transcribe_blocking(
    key: &str,
    model: &str,
    wav: Vec<u8>,
    language: &str,
) -> Result<String, String> {
    let client = http_client()?;
    let file = reqwest::blocking::multipart::Part::bytes(wav)
        .file_name("chunk.wav")
        .mime_str("audio/wav")
        .map_err(|e| e.to_string())?;
    let form = reqwest::blocking::multipart::Form::new()
        .part("file", file)
        .text("model", model.to_string())
        .text("response_format", "json".to_string())
        .text("language", normalize_language(language).to_string());
    let resp = client
        .post("https://api.groq.com/openai/v1/audio/transcriptions")
        .bearer_auth(key.trim())
        .multipart(form)
        .send()
        .map_err(|e| format!("Groq transcription unreachable: {e}"))?;
    let status = resp.status();
    let body = resp.text().map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!("Groq {status}: {}", truncate(&body, 240)));
    }
    let v: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    Ok(v["text"].as_str().unwrap_or("").trim().to_string())
}

const MAX_SESSION_TURNS: usize = 500;

/// Append a turn to the current app-run session and return (seq, session_epoch).
fn record_session_turn(data: &mut Data, kind: &str, text: &str, is_question: bool) -> (u64, u64) {
    let seq = data.turn_seq + 1;
    data.turn_seq = seq;
    let created_at = Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
    data.session_turns.push(context::SessionTurn {
        seq,
        kind: kind.into(),
        text: text.to_string(),
        created_at,
        is_question,
        answer: None,
        answer_source: None,
    });
    context::trim_turns(&mut data.session_turns, MAX_SESSION_TURNS);
    (seq, data.session_epoch)
}

fn attach_turn_answer(
    data: &mut Data,
    seq: u64,
    epoch: u64,
    answer: &str,
    source: &str,
) -> bool {
    if data.session_epoch != epoch {
        return false;
    }
    match data.session_turns.iter_mut().find(|t| t.seq == seq) {
        Some(turn) => {
            turn.answer = Some(answer.to_string());
            turn.answer_source = Some(source.to_string());
            true
        }
        None => false,
    }
}

/// Generate and persist an answer. When `existing_turn` is provided (a spoken
/// transcript turn already recorded by `flush_turn`), its answer is linked
/// back to that turn; otherwise a new typed turn is recorded in the session.
fn generate_and_store(
    inner: &Arc<InnerState>,
    app: &AppHandle,
    question: &str,
    existing_turn: Option<(u64, u64)>,
) -> Result<QaEntry, String> {
    let q = question.trim();
    if q.is_empty() {
        return Err("Question is empty.".into());
    }
    // Record typed asks before snapshotting so they belong to the timeline,
    // and build the prompt from one consistent snapshot of prior turns.
    let (seq, epoch, snapshot) = {
        let mut data = inner.data.lock().map_err(|e| e.to_string())?;
        let (seq, epoch) = match existing_turn {
            Some(pair) => pair,
            None => record_session_turn(&mut data, context::KIND_TYPED, q, true),
        };
        (seq, epoch, data.clone())
    };
    let (answer, source) = answer_question(&snapshot, q, Some(seq));
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let entry = QaEntry {
        id: format!("{millis}-{}", q.len()),
        question: q.to_string(),
        answer: answer.clone(),
        source: source.clone(),
        created_at: Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
    };
    {
        let mut data = inner.data.lock().map_err(|e| e.to_string())?;
        if attach_turn_answer(&mut data, seq, epoch, &answer, &source) {
            // The session may have been cleared while the provider was
            // responding; the answer still belongs in History, but never in
            // the fresh conversation's context.
        }
        data.history.insert(0, entry.clone());
        data.history.truncate(200);
        persist(app, &data);
    }
    Ok(entry)
}

// ---------------------------------------------------------------------------
// Audio capture (cpal) + VAD segmentation
// ---------------------------------------------------------------------------

trait ToF32: Copy {
    fn to_f32(self) -> f32;
}
impl ToF32 for f32 {
    fn to_f32(self) -> f32 { self }
}
impl ToF32 for i16 {
    fn to_f32(self) -> f32 { self as f32 / i16::MAX as f32 }
}
impl ToF32 for u16 {
    fn to_f32(self) -> f32 { (self as i32 - 32768) as f32 / 32768.0 }
}

fn mono_vec<T: ToF32>(data: &[T], channels: usize) -> Vec<f32> {
    let ch = channels.max(1);
    let mut out = Vec::with_capacity(data.len() / ch);
    for frame in data.chunks_exact(ch) {
        out.push(frame.iter().map(|s| s.to_f32()).sum::<f32>() / ch as f32);
    }
    out
}

// ---------------------------------------------------------------------------
// Local STT: bundled whisper.cpp sidecar + downloadable GGML models.
// No API key, no rate limit, works offline. Benchmarked on an i5-6300U
// (2 cores): base q5 greedy ~0.31x realtime, tiny q5 ~0.10x, small q8 ~0.80x.
// ---------------------------------------------------------------------------

pub const MODEL_FILES: &[&str] = &[
    "ggml-tiny.en-q5_1.bin",
    "ggml-base.en-q5_1.bin",
    "ggml-small.en-q5_1.bin",
    "ggml-tiny-q5_1.bin",
    "ggml-base-q5_1.bin",
    "ggml-small-q5_1.bin",
];

pub fn model_url(filename: &str) -> Option<&'static str> {
    match filename {
        "ggml-tiny.en-q5_1.bin" => Some(
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q5_1.bin",
        ),
        "ggml-base.en-q5_1.bin" => Some(
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en-q5_1.bin",
        ),
        "ggml-small.en-q5_1.bin" => Some(
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en-q5_1.bin",
        ),
        "ggml-tiny-q5_1.bin" => Some(
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny-q5_1.bin",
        ),
        "ggml-base-q5_1.bin" => Some(
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q5_1.bin",
        ),
        "ggml-small-q5_1.bin" => Some(
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin",
        ),
        _ => None,
    }
}

pub fn is_valid_model_file(filename: &str) -> bool {
    MODEL_FILES.contains(&filename)
}

/// Whisper occasionally emits bracketed non-speech captions such as
/// `[BLANK_AUDIO]`, `[MUSIC]`, `(silence)` or `[INAUDIBLE]`. They are model
/// control markers, not speech, and must never reach the UI or the answer
/// engine. Real parenthetical speech is preserved.
fn is_non_speech_cue(inner: &str) -> bool {
    let t = inner
        .trim()
        .trim_matches(|c: char| c == '*' || c == '_' || c == ' ' || c == '♪')
        .to_lowercase();
    if t.is_empty() {
        return true;
    }
    const CUES: &[&str] = &[
        "blank_audio",
        "blank audio",
        "silence",
        "no speech",
        "inaudible",
        "music",
        "music playing",
        "upbeat music",
        "soft music",
        "dramatic music",
        "music fades",
        "applause",
        "laughter",
        "laughs",
        "laughing",
        "coughing",
        "coughs",
        "sigh",
        "sighs",
        "sighing",
        "noise",
        "background noise",
        "static",
        "beep",
        "beeping",
        "clicking",
        "typing",
        "door",
        "door closes",
        "door opens",
        "footsteps",
        "clears throat",
        "crosstalk",
        "indistinct chatter",
        "sound",
        "whooshing",
        "wind",
        "buzzing",
        "ringing",
        "bell",
        "chime",
        "snoring",
        "groaning",
        "gasps",
        "cheering",
        "clapping",
        "end of audio",
        // French non-speech cues emitted by multilingual Whisper models.
        "musique",
        "musique douce",
        "musique de fond",
        "musique entraînante",
        "musique triste",
        "musique s'estompe",
        "applaudissements",
        "applaudissement",
        "rires",
        "rire",
        "rires de la foule",
        "toux",
        "tousse",
        "soupir",
        "soupirs",
        "soupire",
        "bruit",
        "bruit de fond",
        "bruits",
        "brouhaha",
        "bavardages confus",
        "bavardage",
        "silence",
        "pas de parole",
        "aucune parole",
        "aucun discours",
        "fin de l'audio",
        "fin de l’audio",
        "sonnerie",
        "cloche",
        "carillon",
        "vent",
        "grésillement",
        "bourdonnement",
        "respiration",
        "respire",
        "bâillement",
        "cliquetis",
        "clics",
        "frappe",
        "clavier",
        "porte",
        "porte se ferme",
        "porte s'ouvre",
        "porte s’ouvre",
        "pas",
        "bruit de pas",
        "acclamations",
        "vivats",
        "sifflets",
        "toux et raclement de gorge",
        "racle sa gorge",
    ];
    CUES.contains(&t.as_str())
        || t.ends_with(" music")
        || t.starts_with("music ")
        || t.ends_with(" musique")
        || t.starts_with("musique ")
        || t.contains("applause")
        || t.contains("applaudissement")
        || t.contains("blank audio")
        || t.contains("background noise")
        || t.contains("bruit de fond")
        || t.contains("brouhaha")
}

/// Lowercase alphanumeric-only form of one word, for fuzzy comparisons.
fn normalize_word(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

/// Collapse Whisper decoder loops such as "I build web apps. I build web
/// apps. I build web apps." or "you you you you." Works on consecutive
/// repeated word n-grams (punctuation/case-insensitive), keeping one copy.
fn collapse_repetitions(text: &str) -> String {
    let mut tokens: Vec<String> = text.split_whitespace().map(|s| s.to_string()).collect();
    if tokens.len() < 2 {
        return text.trim().to_string();
    }
    let mut norm: Vec<String> = tokens.iter().map(|t| normalize_word(t)).collect();
    let mut changed = true;
    let mut guard = 0usize;
    while changed && guard < 64 {
        changed = false;
        guard += 1;
        let n = tokens.len();
        let max_phrase = 16usize.min(n / 2);
        'outer: for p in 1..=max_phrase {
            // A single repeated word needs 3 copies ("no no" can be real
            // emphasis); multi-word phrases collapse from 2 copies.
            let min_reps = if p == 1 { 3 } else { 2 };
            let mut i = 0usize;
            while i + p * min_reps <= n {
                let has_content = norm[i..i + p].iter().any(|w| !w.is_empty());
                if !has_content {
                    i += 1;
                    continue;
                }
                let mut reps = 1usize;
                while i + (reps + 1) * p <= n
                    && (0..p).all(|k| norm[i + k] == norm[i + reps * p + k])
                {
                    reps += 1;
                }
                if reps >= min_reps {
                    let start = i + p;
                    let end = i + reps * p;
                    tokens.drain(start..end);
                    norm.drain(start..end);
                    changed = true;
                    break 'outer;
                }
                i += 1;
            }
        }
    }
    tokens.join(" ")
}

/// Tokenise text for phrase matching (lowercase, keeps apostrophes).
fn phrase_tokens(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}

/// Stock phrases Whisper is known to hallucinate on near-silence / noise.
/// Unambiguous multi-word stock lines that a live conversation would not
/// include. Bare "Thank you." / "Bye." are intentionally left to the
/// confidence gate so a real reply is never dropped.
pub fn is_known_hallucination(text: &str) -> bool {
    const PHRASES: &[&str] = &[
        "thank you for watching",
        "thanks for watching",
        "thank you so much for watching",
        "thanks so much for watching",
        "please subscribe",
        "like and subscribe",
        "subscribe to my channel",
        "subscribe to our channel",
        "don't forget to subscribe",
        "dont forget to subscribe",
        "see you in the next video",
        "i'll see you in the next video",
        "ill see you in the next video",
        "this video is sponsored by",
        "sponsored by",
        "transcribed by",
        "transcription by",
        "subtitles by",
        "subtitles provided by",
        "amara org",
        "amaraorg",
        "www amara org",
        // French stock hallucinations from multilingual Whisper models.
        "merci d'avoir regardé",
        "merci d'avoir regardé cette vidéo",
        "merci d'avoir regardé la vidéo",
        "merci beaucoup d'avoir regardé",
        "merci d'avoir regardé et à bientôt",
        "abonnez-vous",
        "abonnez vous",
        "n'oubliez pas de vous abonner",
        "n'oubliez pas de vous abonner à la chaîne",
        "n'oubliez pas de vous abonner a la chaine",
        "likez et abonnez-vous",
        "likez et abonnez vous",
        "sous-titres réalisés par",
        "sous-titres realises par",
        "sous-titres par",
        "sous-titrage réalisé par",
        "sous-titrage realise par",
        "sous-titrage par",
        "sous-titres fournis par",
        "sous-titres français",
        "sous-titres français par",
        "à bientôt dans la prochaine vidéo",
        "a bientot dans la prochaine video",
        "dans la prochaine vidéo",
        "cette vidéo est sponsorisée par",
        "cette video est sponsorisee par",
        "sponsorisé par",
        "sponsorise par",
        "transcrit par",
        "transcription par",
        "amara org",
        "amaraorg",
        "www amara org",
        "merci d'avoir regardé cette vidéo et à bientôt",
        "je vous remercie d'avoir regardé",
    ];
    let words = phrase_tokens(text);
    if words.is_empty() {
        return false;
    }
    PHRASES.iter().any(|phrase| {
        let p = phrase_tokens(phrase);
        !p.is_empty() && words.windows(p.len()).any(|w| w == p.as_slice())
    })
}

pub fn clean_transcript(text: &str) -> String {
    let mut out_lines: Vec<String> = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let chars: Vec<char> = line.chars().collect();
        let mut kept = String::new();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if c == '[' || c == '(' {
                let close = if c == '[' { ']' } else { ')' };
                if let Some(rel) = chars[i + 1..].iter().take(60).position(|&x| x == close) {
                    let inner: String = chars[i + 1..i + 1 + rel].iter().collect();
                    if is_non_speech_cue(&inner) {
                        kept.push(' ');
                        i = i + 1 + rel + 1;
                        continue;
                    }
                }
            }
            kept.push(c);
            i += 1;
        }
        let cleaned = kept.split_whitespace().collect::<Vec<_>>().join(" ");
        let cleaned = cleaned
            .trim_matches(|c: char| c.is_whitespace() || c == '-' || c == '–' || c == '—')
            .trim();
        // Drop lines that are only symbols/notes (e.g. "♪").
        if cleaned.is_empty() || !cleaned.chars().any(|c| c.is_alphanumeric()) {
            continue;
        }
        out_lines.push(cleaned.to_string());
    }
    collapse_repetitions(&out_lines.join(" "))
}

/// Clean transcript text and drop known Whisper stock-hallucination lines.
pub fn sanitize_transcript(text: &str) -> String {
    let cleaned = clean_transcript(text);
    if is_known_hallucination(&cleaned) {
        String::new()
    } else {
        cleaned
    }
}

/// Merge a held incomplete transcript with the next utterance's transcript
/// without re-decoding the earlier audio. Overlapping boundary words (Whisper
/// often repeats the last word/phrase of the previous fragment) are deduped.
pub fn merge_transcripts(prev: &str, next: &str) -> String {
    let a = clean_transcript(prev);
    let b = clean_transcript(next);
    if a.is_empty() {
        return b;
    }
    if b.is_empty() {
        return a;
    }
    let aw: Vec<&str> = a.split_whitespace().collect();
    let bw: Vec<&str> = b.split_whitespace().collect();
    let an: Vec<String> = aw.iter().map(|w| normalize_word(w)).collect();
    let bn: Vec<String> = bw.iter().map(|w| normalize_word(w)).collect();
    let max_overlap = aw.len().min(bw.len()).min(8);
    let mut overlap = 0usize;
    for k in (1..=max_overlap).rev() {
        if an[aw.len() - k..] == bn[..k] {
            overlap = k;
            break;
        }
    }
    let mut out = aw.join(" ");
    if overlap < bw.len() {
        let rest = bw[overlap..].join(" ");
        if !rest.is_empty() {
            out.push(' ');
            out.push_str(&rest);
        }
    }
    out
}

fn models_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = data_dir(app)?.join("models");
    fs::create_dir_all(&dir).map_err(|e| format!("Could not create models folder: {e}"))?;
    Ok(dir)
}

fn model_path(app: &AppHandle, filename: &str) -> Option<PathBuf> {
    if !is_valid_model_file(filename) {
        return None;
    }
    models_dir(app).ok().map(|d| d.join(filename))
}

fn model_ready(path: &PathBuf) -> bool {
    fs::metadata(path).map(|m| m.len() > 1_000_000).unwrap_or(false)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStatus {
    pub filename: String,
    pub ready: bool,
    pub size: u64,
    pub path: String,
}

fn model_status(app: &AppHandle, filename: &str) -> ModelStatus {
    match model_path(app, filename) {
        Some(p) => {
            let size = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            ModelStatus {
                filename: filename.to_string(),
                ready: model_ready(&p),
                size,
                path: p.to_string_lossy().to_string(),
            }
        }
        None => ModelStatus {
            filename: filename.to_string(),
            ready: false,
            size: 0,
            path: String::new(),
        },
    }
}

/// Locate a bundled whisper sidecar ("whisper-cli" / "whisper-server")
/// across install layouts: env override (dev), next to the exe
/// (installer/portable), Tauri resource dir, repo binaries folder.
pub fn find_binary(app: &AppHandle, base: &str) -> Option<PathBuf> {
    let env_key = format!("{}_PATH", base.to_uppercase().replace('-', "_"));
    if let Ok(p) = std::env::var(&env_key) {
        let pb = PathBuf::from(&p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let names = [
        format!("{base}.exe"),
        format!("{base}-x86_64-pc-windows-gnu.exe"),
        format!("{base}-x86_64-pc-windows-msvc.exe"),
    ];
    let names: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(parent.to_path_buf());
        }
    }
    if let Ok(res) = app.path().resource_dir() {
        dirs.push(res);
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.join("src-tauri").join("binaries"));
        dirs.push(cwd.join("binaries"));
    }
    for dir in &dirs {
        for name in &names {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

pub fn find_whisper_cli(app: &AppHandle) -> Option<PathBuf> {
    find_binary(app, "whisper-cli")
}

pub fn find_whisper_server(app: &AppHandle) -> Option<PathBuf> {
    find_binary(app, "whisper-server")
}

// ---------------------------------------------------------------------------
// Bundled Silero VAD assets (helper exe + GGML model)
// ---------------------------------------------------------------------------

pub const VAD_MODEL_FILE: &str = "ggml-silero-v6.2.0.bin";
pub const VAD_MODEL_URL: &str =
    "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin";

pub fn find_vad_exe(app: &AppHandle) -> Option<PathBuf> {
    find_binary(app, "loki-vad")
}

/// Locate the bundled Silero VAD model across install layouts and dev trees.
pub fn find_vad_model(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("LOKI_VAD_MODEL") {
        let pb = PathBuf::from(&p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(parent.to_path_buf());
            dirs.push(parent.join("resources"));
            dirs.push(parent.join("models"));
        }
    }
    if let Ok(res) = app.path().resource_dir() {
        dirs.push(res.clone());
        dirs.push(res.join("resources"));
        dirs.push(res.join("models"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.join("src-tauri").join("resources"));
        dirs.push(cwd.join("resources"));
        dirs.push(cwd.join("models"));
        dirs.push(cwd.join("src-tauri").join("models"));
    }
    for dir in dirs {
        let cand = dir.join(VAD_MODEL_FILE);
        if cand.is_file() {
            return Some(cand);
        }
    }
    // Fallback cache written by `ensure_vad_model` in the app data folder.
    if let Ok(dir) = data_dir(app) {
        let cand = dir.join("vad").join(VAD_MODEL_FILE);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Return a usable VAD model path; if the bundled copy is somehow missing,
/// fetch the ~885 KB model once into the app data folder.
pub fn ensure_vad_model(app: &AppHandle) -> Result<PathBuf, String> {
    if let Some(p) = find_vad_model(app) {
        return Ok(p);
    }
    let dir = data_dir(app)?.join("vad");
    fs::create_dir_all(&dir).map_err(|e| format!("Could not create VAD cache folder: {e}"))?;
    let target = dir.join(VAD_MODEL_FILE);
    if fs::metadata(&target).map(|m| m.len() > 500_000).unwrap_or(false) {
        return Ok(target);
    }
    let part = target.with_extension("part");
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(45))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;
    let resp = client
        .get(VAD_MODEL_URL)
        .send()
        .map_err(|e| format!("Could not download VAD model: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Could not download VAD model: HTTP {}", resp.status()));
    }
    let bytes = resp.bytes().map_err(|e| format!("VAD model download failed: {e}"))?;
    if bytes.len() < 500_000 {
        return Err("Downloaded VAD model is unexpectedly small".into());
    }
    fs::write(&part, &bytes).map_err(|e| format!("Could not save VAD model: {e}"))?;
    fs::rename(&part, &target).map_err(|e| format!("Could not save VAD model: {e}"))?;
    Ok(target)
}

fn free_local_port() -> Option<u16> {
    std::net::TcpListener::bind("127.0.0.1:0")
        .ok()
        .and_then(|l| l.local_addr().ok())
        .map(|a| a.port())
}

pub fn wait_for_whisper_health(port: u16, timeout: Duration) -> bool {
    let client = match reqwest::blocking::Client::builder()
        .timeout(Duration::from_millis(600))
        .build()
    {
        Ok(c) => c,
        Err(_) => return false,
    };
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(resp) = client.get(format!("http://127.0.0.1:{port}/health")).send() {
            if resp.status().is_success() {
                return true;
            }
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    false
}

/// Process-aware warm-up wait: polls `/health` until the server responds,
/// fails immediately if the child exits (bad binary/model, port clash), and
/// reports the last health error if the deadline passes so diagnostics are
/// actionable instead of a generic "failed to start".
fn wait_for_whisper_ready(
    port: u16,
    timeout: Duration,
    child: &mut std::process::Child,
    still_wanted: impl Fn() -> bool,
) -> Result<bool, String> {
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_millis(600))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;
    let deadline = Instant::now() + timeout;
    let mut last = String::from("no response yet");
    loop {
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out after {}s waiting for /health ({last})",
                timeout.as_secs()
            ));
        }
        // A model switch / shutdown while loading cancels the warm-up within
        // one poll instead of holding the server lock for the whole timeout.
        if !still_wanted() {
            return Ok(false);
        }
        let process_err = match child.try_wait() {
            Ok(Some(status)) => {
                return Err(format!("whisper-server exited early ({status})"));
            }
            Ok(None) => None,
            Err(e) => Some(format!("could not check server process: {e}")),
        };
        match client.get(format!("http://127.0.0.1:{port}/health")).send() {
            Ok(resp) if resp.status().is_success() => return Ok(still_wanted()),
            Ok(resp) => last = format!("health check returned HTTP {}", resp.status()),
            Err(e) => {
                last = match process_err {
                    Some(pe) => format!("health check failed: {e} (also {pe})"),
                    None => format!("health check failed: {e}"),
                }
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Parse a WAV's duration in seconds from its RIFF chunks. Falls back to the
/// standard 16 kHz mono 16-bit layout Loki itself encodes when a header is
/// truncated/unusual.
pub fn wav_duration_secs(wav: &[u8]) -> f32 {
    let fallback = || {
        let data_bytes = wav.len().saturating_sub(44);
        data_bytes as f32 / (16_000.0 * 2.0)
    };
    if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return fallback();
    }
    let mut pos = 12usize;
    let mut rate = 16_000u32;
    let mut channels = 1u16;
    let mut bits = 16u16;
    let mut data_len: Option<usize> = None;
    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let size = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = pos + 8;
        if id == b"fmt " && body + 16 <= wav.len() {
            channels = u16::from_le_bytes(wav[body + 2..body + 4].try_into().unwrap());
            rate = u32::from_le_bytes(wav[body + 4..body + 8].try_into().unwrap());
            bits = u16::from_le_bytes(wav[body + 14..body + 16].try_into().unwrap());
        } else if id == b"data" {
            data_len = Some(size.min(wav.len().saturating_sub(body)));
            break;
        }
        pos = body.saturating_add(size).saturating_add(size & 1);
    }
    let bytes_per_sample = (bits as usize / 8).max(1);
    let frame_bytes = bytes_per_sample * (channels as usize).max(1);
    let data_len = data_len.unwrap_or(wav.len().saturating_sub(44));
    if rate == 0 || frame_bytes == 0 {
        return fallback();
    }
    data_len as f32 / (rate as f32 * frame_bytes as f32)
}

/// Raw decoder-loop detector used before `clean_transcript` collapses
/// repetitions. Returns true for consecutive repeated word n-grams such as
/// "I build web apps. I build web apps." or "you you you you".
pub(crate) fn has_raw_repetition(raw: &str) -> bool {
    let words: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_lowercase())
        .collect();
    let n = words.len();
    if n < 4 {
        return false;
    }
    for p in 1..=16usize.min(n / 2) {
        let min_reps = if p == 1 { 3 } else { 2 };
        let mut i = 0usize;
        while i + p * min_reps <= n {
            let mut reps = 1usize;
            while i + (reps + 1) * p <= n
                && (0..p).all(|k| words[i + k] == words[i + reps * p + k])
            {
                reps += 1;
            }
            if reps >= min_reps {
                return true;
            }
            i += 1;
        }
    }
    false
}

/// Dynamic Whisper encoder window: 50 positions per second (20 ms each),
/// plus trailing context. Empirically the encoder needs a generous margin
/// after the last speech frame: 1.5 s caused deterministic repetition loops
/// on several clips, 5.0 s still looped on one tiny.en clip, while 5.5 s
/// decoded cleanly across the benchmark corpus for both tiny.en and base.en.
/// Production also retries once with a wider window if a raw repetition loop
/// slips through, so a tighter default stays safe on unseen audio while
/// saving encoder work on every normal request.
const CTX_PER_SEC: f32 = 50.0;
const CTX_PAD_SECS: f32 = 5.5;
const CTX_MIN: u32 = 325; // 6.5 s, rounded up to 326 below
const CTX_MAX: u32 = 1500; // 30 s ceiling
const CTX_RETRY_PAD_SECS: f32 = 8.0;
const CTX_RETRY_MIN: u32 = 450;

fn audio_ctx_for_pad(wav_bytes: &[u8], pad_secs: f32, min_ctx: u32) -> u32 {
    let secs = wav_duration_secs(wav_bytes);
    // The Q5_1 x Q8_1 AVX2 kernels tile 2 rows over token columns; ggml
    // only engages them when the token count is even. Rounding one 20 ms
    // encoder position up unlocks the ~25% faster kernel and costs far less
    // than falling back to the slower path for the whole encoder.
    let mut ctx = ((secs + pad_secs) * CTX_PER_SEC).ceil() as u32;
    ctx = ctx.clamp(min_ctx, CTX_MAX);
    if ctx < CTX_MAX && ctx % 2 != 0 {
        ctx += 1;
    }
    ctx
}

pub fn audio_ctx_for_wav(wav_bytes: &[u8]) -> u32 {
    audio_ctx_for_pad(wav_bytes, CTX_PAD_SECS, CTX_MIN)
}

fn whisper_http_client() -> Result<reqwest::blocking::Client, String> {
    // Reuse one connection pool across utterances (the persistent server
    // keeps the local TCP connection alive), avoiding per-request setup.
    static CLIENT: std::sync::OnceLock<reqwest::blocking::Client> = std::sync::OnceLock::new();
    if let Some(c) = CLIENT.get() {
        return Ok(c.clone());
    }
    let c = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_millis(1_500))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;
    let _ = CLIENT.set(c);
    Ok(CLIENT
        .get()
        .cloned()
        .ok_or_else(|| "HTTP client unavailable".to_string())?)
}

/// Confidence metadata extracted from whisper.cpp's `verbose_json` response.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranscriptMeta {
    pub avg_logprob: Option<f32>,
    pub no_speech_prob: Option<f32>,
    pub avg_word_prob: Option<f32>,
    pub max_temperature: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct RawWhisperResponse {
    pub text: String,
    pub meta: TranscriptMeta,
}

/// One transcription plus the metadata / gate decision behind it.
#[derive(Debug, Clone)]
pub struct TranscriptOutcome {
    /// Final text after cleaning + confidence/hallucination gating (empty if
    /// rejected as junk).
    pub text: String,
    /// Cleaned text before gating, for logs / benchmarks.
    pub raw_text: String,
    pub meta: TranscriptMeta,
    pub rejected: Option<&'static str>,
}

/// Parse whisper.cpp's `verbose_json` response into text + aggregated
/// confidence stats. Segments are weighted by word count so a long speech
/// segment dominates a short one; per-word probabilities come from `words[]`.
pub fn parse_verbose_json(body: &str) -> Result<RawWhisperResponse, String> {
    let v: serde_json::Value = serde_json::from_str(body).map_err(|e| e.to_string())?;
    let mut raw_text = v["text"].as_str().unwrap_or("").to_string();
    let mut seg_texts: Vec<String> = Vec::new();
    let mut lp_sum = 0.0f32;
    let mut lp_weight = 0.0f32;
    let mut ns_sum = 0.0f32;
    let mut ns_weight = 0.0f32;
    let mut word_probs: Vec<f32> = Vec::new();
    let mut max_temp: Option<f32> = None;
    if let Some(segments) = v["segments"].as_array() {
        for seg in segments {
            let text = seg["text"].as_str().unwrap_or("");
            if !text.trim().is_empty() {
                seg_texts.push(text.trim().to_string());
            }
            let w = text.split_whitespace().count().max(1) as f32;
            if let Some(lp) = seg["avg_logprob"].as_f64() {
                if lp.is_finite() {
                    lp_sum += lp as f32 * w;
                    lp_weight += w;
                }
            }
            if let Some(ns) = seg["no_speech_prob"].as_f64() {
                if ns.is_finite() {
                    ns_sum += ns as f32 * w;
                    ns_weight += w;
                }
            }
            if let Some(t) = seg["temperature"].as_f64() {
                if t.is_finite() {
                    max_temp = Some(max_temp.map_or(t as f32, |m| m.max(t as f32)));
                }
            }
            if let Some(words) = seg["words"].as_array() {
                for word in words {
                    if let Some(p) = word["probability"].as_f64() {
                        if p.is_finite() {
                            word_probs.push(p as f32);
                        }
                    }
                }
            }
        }
    }
    if raw_text.trim().is_empty() && !seg_texts.is_empty() {
        raw_text = seg_texts.join(" ");
    }
    let avg_word_prob = if word_probs.is_empty() {
        None
    } else {
        Some(word_probs.iter().sum::<f32>() / word_probs.len() as f32)
    };
    Ok(RawWhisperResponse {
        text: raw_text,
        meta: TranscriptMeta {
            avg_logprob: (lp_weight > 0.0).then_some(lp_sum / lp_weight),
            no_speech_prob: (ns_weight > 0.0).then_some(ns_sum / ns_weight),
            avg_word_prob,
            max_temperature: max_temp,
        },
    })
}

/// Decide whether confident transcription metadata supports showing `text`.
/// Returns a short rejection reason for junk / hallucinated output.
///
/// `no_speech_prob` comes from Whisper's encoder on the 30 s window and can
/// be very high even on perfectly decoded speech that starts after a pause
/// (observed 0.98 with `avg_logprob = -0.02` and 0.97 word probability on a
/// clean 11-word clip). It is therefore only trusted when the decode itself
/// is not overwhelmingly confident.
pub fn confidence_rejection(text: &str, meta: &TranscriptMeta) -> Option<&'static str> {
    let words: Vec<&str> = text
        .split_whitespace()
        .filter(|w| w.chars().any(|c| c.is_alphanumeric()))
        .collect();
    let word_count = words.len();
    if word_count == 0 {
        return Some("empty");
    }
    if is_known_hallucination(text) {
        return Some("known_hallucination");
    }
    if meta.avg_logprob.map(|v| !v.is_finite()).unwrap_or(false)
        || meta.no_speech_prob.map(|v| !v.is_finite()).unwrap_or(false)
        || meta.avg_word_prob.map(|v| !v.is_finite()).unwrap_or(false)
    {
        return Some("invalid_metadata");
    }
    let lp = meta.avg_logprob;
    let ns = meta.no_speech_prob;
    let wp = meta.avg_word_prob;
    if lp.map(|v| v < -1.0).unwrap_or(false) {
        return Some("low_avg_logprob");
    }
    if wp.map(|v| v < 0.15).unwrap_or(false) {
        return Some("low_word_prob");
    }
    if word_count <= 4 && wp.map(|v| v < 0.30).unwrap_or(false) {
        return Some("low_word_prob_short");
    }
    let decode_confident = lp.map(|v| v > -0.35).unwrap_or(false)
        && wp.map(|v| v > 0.70).unwrap_or(false);
    if let Some(ns) = ns {
        if ns >= 0.85 && !decode_confident {
            return Some("no_speech");
        }
        if ns >= 0.65 && lp.map(|v| v < -0.45).unwrap_or(false) && !decode_confident {
            return Some("no_speech_low_logprob");
        }
    }
    // Classic tiny.en material: a lone pronoun/filler ("you") on silence or
    // background noise. Even a borderline-confident decode of a bare pronoun
    // is not a meaningful utterance, so always reject it.
    if word_count == 1 {
        let w = normalize_word(words[0]);
        const BARE_FILLERS: &[&str] = &[
            "you", "the", "a", "an", "and", "i", "it", "is", "to", "of", "in", "that", "this",
            "uh", "um", "hmm", "mm",
            // French function words / bare fillers from multilingual models.
            "le", "la", "les", "un", "une", "des", "du", "de", "et", "ou", "je", "tu", "il",
            "elle", "on", "nous", "vous", "ils", "elles", "ce", "cet", "cette", "ces", "ça",
            "ca", "cela", "est", "sont", "était", "etaient", "que", "qui", "quoi", "dans",
            "pour", "avec", "sur", "sous", "pas", "ne", "se", "sa", "son", "ses", "mon", "ma",
            "mes", "ton", "ta", "tes", "au", "aux", "en", "y", "à", "euh", "ben", "bah", "hein",
        ];
        if BARE_FILLERS.contains(&w.as_str()) {
            return Some("filler_word");
        }
    }
    None
}

/// Apply cleaning + confidence/hallucination gating to a raw server response.
pub fn build_transcript_outcome(raw: RawWhisperResponse) -> TranscriptOutcome {
    let raw_text = clean_transcript(&raw.text);
    let rejected = confidence_rejection(&raw_text, &raw.meta);
    let text = if rejected.is_none() {
        raw_text.clone()
    } else {
        String::new()
    };
    TranscriptOutcome {
        text,
        raw_text,
        meta: raw.meta,
        rejected,
    }
}

/// Low-level POST to a running whisper-server; parses `verbose_json` into
/// text + metadata. `audio_ctx_override` is used by the benchmark sweep;
/// production passes `None` for the dynamic policy.
pub fn whisper_server_request(
    port: u16,
    wav_bytes: &[u8],
    audio_ctx_override: Option<u32>,
    language: &str,
) -> Result<RawWhisperResponse, String> {
    let client = whisper_http_client()?;
    let secs = wav_duration_secs(wav_bytes);
    let audio_ctx = audio_ctx_override.unwrap_or_else(|| audio_ctx_for_wav(wav_bytes));
    let timeout_secs = (secs * 2.0 + 10.0).clamp(12.0, 45.0);
    let file = reqwest::blocking::multipart::Part::bytes(wav_bytes.to_vec())
        .file_name("segment.wav")
        .mime_str("audio/wav")
        .map_err(|e| e.to_string())?;
    let form = reqwest::blocking::multipart::Form::new()
        .part("file", file)
        .text("language", normalize_language(language).to_string())
        .text("response_format", "verbose_json")
        // verbose_json otherwise runs whisper_lang_auto_detect over the
        // decoder for every request (~320 ms measured on tiny.en). Each
        // request is pinned to the active language (English `.en` models or
        // French multilingual models), so skip the unused probabilities.
        .text("no_language_probabilities", "true")
        .text("temperature", "0")
        .text("beam_size", "1")
        .text("best_of", "1")
        .text("audio_ctx", audio_ctx.to_string());
    let resp = client
        .post(format!("http://127.0.0.1:{port}/inference"))
        .timeout(Duration::from_secs_f32(timeout_secs))
        .multipart(form)
        .send()
        .map_err(|e| format!("Local Whisper server unreachable: {e}"))?;
    let status = resp.status();
    let body = resp.text().map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!("Local Whisper server {status}: {}", truncate(&body, 240)));
    }
    parse_verbose_json(&body)
}

/// Request transcription with automatic context widening if the raw decoder
/// output contains a repetition loop. Returns the response and the number of
/// attempts made (1 normally, 2+ after a retry).
pub fn whisper_server_request_repaired(
    port: u16,
    wav_bytes: &[u8],
    language: &str,
) -> Result<(RawWhisperResponse, u8), String> {
    let initial_ctx = audio_ctx_for_wav(wav_bytes);
    let first = whisper_server_request(port, wav_bytes, None, language)?;
    if !has_raw_repetition(&first.text) {
        return Ok((first, 1));
    }
    let mut attempts = 1u8;
    let mut last_ctx = initial_ctx;
    let mut last = first;
    for ctx in [
        audio_ctx_for_pad(wav_bytes, CTX_RETRY_PAD_SECS, CTX_RETRY_MIN),
        CTX_MAX,
    ] {
        if ctx <= last_ctx {
            continue;
        }
        last_ctx = ctx;
        attempts += 1;
        match whisper_server_request(port, wav_bytes, Some(ctx), language) {
            Ok(raw) => {
                let recovered = !has_raw_repetition(&raw.text);
                last = raw;
                if recovered {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    Ok((last, attempts))
}

/// POST one WAV segment to a running whisper-server; returns transcript text
/// after cleaning and confidence / hallucination gating.
pub fn whisper_server_transcribe_detailed(
    port: u16,
    wav_bytes: &[u8],
    language: &str,
) -> Result<TranscriptOutcome, String> {
    let (raw, _) = whisper_server_request_repaired(port, wav_bytes, language)?;
    Ok(build_transcript_outcome(raw))
}

pub fn whisper_server_transcribe(
    port: u16,
    wav_bytes: &[u8],
    language: &str,
) -> Result<String, String> {
    whisper_server_transcribe_detailed(port, wav_bytes, language).map(|o| o.text)
}

/// Arguments for the persistent whisper-server sidecar. Shared by warm-up
/// and integration tests:
///  - `-nf`  disable temperature fallback (measured 10–15 s stalls on
///           silence/quiet segments without it)
///  - `-sns` suppress non-speech tokens ([BLANK_AUDIO], [MUSIC], ...)
///  - `-nt`  no timestamps in output
///  - `-bo 1 -bs 1` pure greedy decoding (fastest; measured ~2.5x faster
///           than beam search on low-core CPUs)
///  - `-mc 0` no cross-request text context carry-over, so every question is
///           decoded independently and never slows down / drifts from the
///           previous utterance's prompt
pub fn whisper_server_args(model: &PathBuf, threads: u8, port: u16) -> Vec<String> {
    vec![
        "-m".into(),
        model.to_string_lossy().to_string(),
        "-t".into(),
        threads.max(1).to_string(),
        "-nf".into(),
        "-sns".into(),
        "-nt".into(),
        "-bo".into(),
        "1".into(),
        "-bs".into(),
        "1".into(),
        "-mc".into(),
        "0".into(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
    ]
}

/// Result of bringing the local whisper-server in line with current settings.
#[derive(Debug, Clone)]
pub enum WarmOutcome {
    Off,
    NeedsModel(String),
    Ready {
        port: u16,
        model: String,
        already_warm: bool,
        load_ms: u64,
    },
}

/// Make sure the persistent server is running with the *currently selected*
/// model/threads, returning its port. Settings are re-read while holding the
/// server mutex so concurrent warm-up requests (launch prewarm, settings
/// change, first utterance) always converge on the latest selection.
pub fn warm_local_server(
    app: &AppHandle,
    inner: &Arc<InnerState>,
    generation: u64,
    language: &str,
) -> Result<WarmOutcome, String> {
    let wanted_language = normalize_language(language).to_string();
    let stale = || inner.stt_generation.load(Ordering::SeqCst) != generation;
    if stale() {
        // Superseded before touching the server pool: the newer selection
        // owns the status and may already be warming a replacement model.
        return Ok(WarmOutcome::Off);
    }
    let first = inner.data.lock().map_err(|e| e.to_string())?.settings.clone();
    if first.stt_engine != "local" {
        return Ok(WarmOutcome::Off);
    }
    // Serialize warm-ups, but keep the pool lock free while the model loads
    // so the other warm language keeps serving requests in the meantime.
    let _warm_guard = inner.stt_warm_lock.lock().map_err(|e| e.to_string())?;
    if stale() {
        return Ok(WarmOutcome::Off);
    }
    let s = inner.data.lock().map_err(|e| e.to_string())?.settings.clone();
    if s.stt_engine != "local" {
        return Ok(WarmOutcome::Off);
    }
    if settings_active_language(&s) != wanted_language {
        // The active language moved on while this request was starting.
        return Ok(WarmOutcome::Off);
    }
    let model_name = settings_model_for_language(&s, &wanted_language);
    let model = match resolve_local_model(app, &s, &wanted_language) {
        Ok(m) => m,
        Err(e) => {
            // Drop only a stale server for this language; keep the other
            // language warm.
            stop_whisper_servers_for_language(inner, &wanted_language);
            return Ok(WarmOutcome::NeedsModel(e));
        }
    };
    let threads = s.whisper_threads.max(1);
    {
        let mut pool = inner.whisper_servers.lock().map_err(|e| e.to_string())?;
        let mut dead: Vec<usize> = Vec::new();
        let mut found: Option<(u16, String)> = None;
        for (i, server) in pool.iter_mut().enumerate() {
            if !matches!(server.child.try_wait(), Ok(None)) {
                dead.push(i);
                continue;
            }
            if server.model == model_name && server.threads == threads {
                server.last_used = inner.server_use_seq.fetch_add(1, Ordering::SeqCst) + 1;
                found = Some((server.port, server.model.clone()));
                break;
            }
        }
        for i in dead.into_iter().rev() {
            pool.remove(i); // Drop kills the dead child.
        }
        if let Some((port, model)) = found {
            return Ok(WarmOutcome::Ready {
                port,
                model,
                already_warm: true,
                load_ms: 0,
            });
        }
    }
    let bin = find_whisper_server(app).ok_or_else(|| {
        "Local Whisper server (whisper-server) not found next to the app — reinstall Loki via Loki-Setup.exe.".to_string()
    })?;
    let port = free_local_port().ok_or("Could not find a free local port for Whisper server")?;
    let log_path = std::env::temp_dir().join(format!(
        "loki-whisper-server-{}.log",
        wanted_language
    ));
    let log_file = fs::File::create(&log_path).map_err(|e| format!("Could not create server log: {e}"))?;
    let started = Instant::now();
    let args = whisper_server_args(&model, threads, port);
    let mut child = std::process::Command::new(&bin)
        .no_window()
        .args(&args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::from(log_file))
        .spawn()
        .map_err(|e| format!("Could not start local Whisper server ({}): {e}", bin.display()))?;
    let wanted_model = model_name.clone();
    let still_wanted = || {
        inner.stt_generation.load(Ordering::SeqCst) == generation
            && inner
                .data
                .lock()
                .map(|d| {
                    d.settings.stt_engine == "local"
                        && settings_active_language(&d.settings) == wanted_language
                        && settings_model_for_language(&d.settings, &wanted_language) == wanted_model
                        && d.settings.whisper_threads.max(1) == threads
                })
                .unwrap_or(false)
    };
    match wait_for_whisper_ready(port, Duration::from_secs(60), &mut child, &still_wanted) {
        Ok(true) => {}
        Ok(false) => {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(WarmOutcome::Off);
        }
        Err(reason) => {
            let _ = child.kill();
            let _ = child.wait();
            let tail = fs::read_to_string(&log_path).unwrap_or_default();
            let detail = truncate(tail.trim(), 400);
            return Err(format!(
                "Local Whisper server could not load {} ({reason}){}",
                model_name,
                if detail.is_empty() { String::new() } else { format!(". Log: {detail}") }
            ));
        }
    }
    if !still_wanted() {
        // Selection changed while the final /health request was in flight:
        // never store a server the user no longer wants.
        let _ = child.kill();
        let _ = child.wait();
        return Ok(WarmOutcome::Off);
    }
    // Prime the encoder/decoder graphs with a tiny silent inference so the
    // first real utterance does not pay the lazy first-request allocation
    // cost. Output is discarded and failures are non-fatal (/health passed).
    let warmup_wav = encode_wav(&vec![0i16; 8_000], 16_000);
    let _ = whisper_server_request(port, &warmup_wav, Some(128), &wanted_language);
    if !still_wanted() {
        let _ = child.kill();
        let _ = child.wait();
        return Ok(WarmOutcome::Off);
    }
    let load_ms = started.elapsed().as_millis() as u64;
    let use_id = inner.server_use_seq.fetch_add(1, Ordering::SeqCst) + 1;
    {
        let mut pool = inner.whisper_servers.lock().map_err(|e| e.to_string())?;
        // Evict dead servers and older models for this same language; keep
        // the other language's warm server alive for instant switching.
        pool.retain_mut(|server| {
            let alive = matches!(server.child.try_wait(), Ok(None));
            alive && !(server.language == wanted_language && server.model != wanted_model)
        });
        pool.push(WhisperServer {
            child,
            port,
            model: model_name.clone(),
            language: wanted_language.clone(),
            threads,
            last_used: use_id,
        });
        // Cap the pool at two servers: evict the least recently used one.
        while pool.len() > 2 {
            let oldest = pool
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used)
                .map(|(i, _)| i)
                .unwrap_or(0);
            pool.remove(oldest);
        }
    }
    Ok(WarmOutcome::Ready {
        port,
        model: model_name,
        already_warm: false,
        load_ms,
    })
}

fn stop_whisper_server(inner: &Arc<InnerState>) {
    if let Ok(mut guard) = inner.whisper_servers.lock() {
        guard.clear(); // Drop kills every child process.
    }
}

fn stop_whisper_servers_for_language(inner: &Arc<InnerState>, language: &str) {
    let lang = normalize_language(language);
    if let Ok(mut guard) = inner.whisper_servers.lock() {
        guard.retain(|server| server.language != lang);
    }
}

fn stop_whisper_servers_for_model(inner: &Arc<InnerState>, model: &str) {
    if let Ok(mut guard) = inner.whisper_servers.lock() {
        guard.retain(|server| server.model != model);
    }
}

pub fn model_display_name(filename: &str) -> &'static str {
    match filename {
        "ggml-tiny.en-q5_1.bin" => "Whisper Tiny (English)",
        "ggml-base.en-q5_1.bin" => "Whisper Base (English)",
        "ggml-small.en-q5_1.bin" => "Whisper Small (English)",
        "ggml-tiny-q5_1.bin" => "Whisper Tiny (French)",
        "ggml-base-q5_1.bin" => "Whisper Base (French)",
        "ggml-small-q5_1.bin" => "Whisper Small (French)",
        _ => "Whisper model",
    }
}

fn update_stt_status(
    app: &AppHandle,
    inner: &Arc<InnerState>,
    f: impl FnOnce(&mut SttStatus),
) -> SttStatus {
    let status = {
        let mut st = inner.stt_status.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut st);
        st.clone()
    };
    let _ = app.emit("stt-status", status.clone());
    status
}

/// Update the STT status only if `generation` is still the active config and
/// `(engine, model)` is still selected. Background warm-ups and in-flight
/// transcriptions use this so a quick emergency switch is never overwritten.
fn update_stt_status_if(
    app: &AppHandle,
    inner: &Arc<InnerState>,
    generation: u64,
    engine: &str,
    model: &str,
    f: impl FnOnce(&mut SttStatus),
) -> Option<SttStatus> {
    let status = {
        let mut st = inner.stt_status.lock().unwrap_or_else(|e| e.into_inner());
        if inner.stt_generation.load(Ordering::SeqCst) != generation
            || !stt_selection_current(inner, engine, model)
        {
            return None;
        }
        f(&mut st);
        st.clone()
    };
    let _ = app.emit("stt-status", status.clone());
    Some(status)
}

/// Availability snapshot for the overlay's emergency switcher: whether a
/// Groq key exists and which local models are downloaded. Emitted whenever
/// any of those inputs can change so the switcher never shows stale options.
fn emit_stt_availability(app: &AppHandle, inner: &Arc<InnerState>) {
    let (has_key, active_language, local_model_en, local_model_fr, auto_detect) = inner
        .data
        .lock()
        .map(|d| {
            (
                !d.settings.groq_api_key.trim().is_empty(),
                settings_active_language(&d.settings).to_string(),
                d.settings.local_model.clone(),
                d.settings.local_model_fr.clone(),
                d.settings.auto_detect_language,
            )
        })
        .unwrap_or_else(|_| (false, "en".into(), default_local_model(), default_local_model_fr(), false));
    let local_ready: serde_json::Map<String, serde_json::Value> = MODEL_FILES
        .iter()
        .map(|filename| {
            let ready = model_path(app, filename)
                .map(|p| model_ready(&p))
                .unwrap_or(false);
            (filename.to_string(), serde_json::Value::Bool(ready))
        })
        .collect();
    let _ = app.emit(
        "stt-availability",
        serde_json::json!({
            "has_groq_key": has_key,
            "local_ready": local_ready,
            "active_language": active_language,
            "local_model_en": local_model_en,
            "local_model_fr": local_model_fr,
            "auto_detect_language": auto_detect,
        }),
    );
}

fn probe_vad_assets(app: &AppHandle, inner: &Arc<InnerState>) {
    let result = (|| -> Result<String, String> {
        let exe = find_vad_exe(app)
            .ok_or_else(|| "VAD helper (loki-vad.exe) missing next to the app".to_string())?;
        let model = ensure_vad_model(app)?;
        let prob = vad::probe_vad(&exe, &model, 1)?;
        Ok(format!(
            "Silero VAD v6.2 ready — silence probability {:.2}",
            prob
        ))
    })();
    let (ready, detail) = match result {
        Ok(d) => (true, d),
        Err(e) => (false, e),
    };
    update_stt_status(app, inner, |st| {
        st.vad_ready = ready;
        st.vad_detail = detail;
    });
}

/// Warm the local STT stack in the background (never blocks launch or the
/// UI). Safe to call repeatedly: duplicate warm-ups for the same ready model
/// are skipped, and settings changes converge inside `warm_local_server`.
pub fn schedule_stt_prewarm(app: AppHandle, inner: Arc<InnerState>, force: bool) {
    let snap = match inner.data.lock() {
        Ok(d) => d.settings.clone(),
        Err(_) => return,
    };
    if force {
        inner.stt_generation.fetch_add(1, Ordering::SeqCst);
    }
    let generation = inner.stt_generation.load(Ordering::SeqCst);
    let language = settings_active_language(&snap).to_string();
    if snap.stt_engine != "local" {
        let has_key = !snap.groq_api_key.trim().is_empty();
        let want_state = if has_key { "ready" } else { "error" };
        let cur = inner.stt_status.lock().map(|s| s.clone()).unwrap_or_default();
        if force
            || cur.engine != "groq"
            || cur.model != snap.stt_model
            || cur.language != language
            || !(cur.state == "ready" || cur.state == "error")
        {
            update_stt_status_if(&app, &inner, generation, "groq", &snap.stt_model, |st| {
                st.engine = "groq".into();
                st.model = snap.stt_model.clone();
                st.language = language.clone();
                st.state = want_state.into();
                st.detail = if has_key {
                    format!(
                        "Groq {} API ready — no local model to load",
                        snap.stt_model
                    )
                } else {
                    "Groq STT is selected but no Groq API key is saved — add one in Settings, or switch STT to Local Whisper.".into()
                };
                st.warm_ms = 0;
            });
        }
        // Stop local servers synchronously; any in-flight warm-up was
        // invalidated by the generation bump above and aborts within ~100 ms.
        stop_whisper_server(&inner);
        return;
    }
    let model_name = settings_model_for_language(&snap, &language);
    let ready = model_path(&app, &model_name)
        .map(|p| model_ready(&p))
        .unwrap_or(false);
    if !ready {
        let cur = inner.stt_status.lock().map(|s| s.clone()).unwrap_or_default();
        if force
            || cur.state != "needs_model"
            || cur.model != model_name
            || cur.language != language
        {
            update_stt_status_if(&app, &inner, generation, "local", &model_name, |st| {
                st.engine = "local".into();
                st.model = model_name.clone();
                st.language = language.clone();
                st.state = "needs_model".into();
                st.detail = format!(
                    "{} is not downloaded yet — download it in Settings to enable local transcription",
                    model_name
                );
                st.warm_ms = 0;
            });
        }
        // Stop only servers for this language; keep the other language warm
        // so switching back remains instant.
        stop_whisper_servers_for_language(&inner, &language);
        return;
    }
    {
        let cur = inner.stt_status.lock().map(|s| s.clone()).unwrap_or_default();
        if !force
            && cur.engine == "local"
            && cur.model == model_name
            && cur.language == language
            && (cur.state == "ready" || cur.state == "loading")
        {
            return;
        }
    }
    update_stt_status_if(&app, &inner, generation, "local", &model_name, |st| {
        st.engine = "local".into();
        st.model = model_name.clone();
        st.language = language.clone();
        st.state = "loading".into();
        st.detail = format!("Loading {} into memory…", model_display_name(&model_name));
        st.warm_ms = 0;
    });
    let bg_inner = inner.clone();
    let bg_app = app.clone();
    std::thread::spawn(move || {
        match warm_local_server(&bg_app, &bg_inner, generation, &language) {
            Ok(WarmOutcome::Off) => {
                // Superseded mid-warm-up: the newer selection owns the status,
                // so never mark it `off` here.
                update_stt_status_if(&bg_app, &bg_inner, generation, "local", &model_name, |st| {
                    st.state = "off".into();
                    st.detail = "Using Groq Whisper API — no local model loaded".into();
                    st.warm_ms = 0;
                });
            }
            Ok(WarmOutcome::NeedsModel(msg)) => {
                update_stt_status_if(&bg_app, &bg_inner, generation, "local", &model_name, |st| {
                    st.engine = "local".into();
                    st.model = model_name.clone();
                    st.language = language.clone();
                    st.state = "needs_model".into();
                    st.detail = msg;
                    st.warm_ms = 0;
                });
            }
            Ok(WarmOutcome::Ready {
                port: _,
                model,
                already_warm,
                load_ms,
            }) => {
                update_stt_status_if(&bg_app, &bg_inner, generation, "local", &model_name, |st| {
                    st.engine = "local".into();
                    st.model = model.clone();
                    st.language = language.clone();
                    st.state = "ready".into();
                    st.warm_ms = if already_warm { st.warm_ms } else { load_ms };
                    st.detail = if already_warm {
                        "Model is warm in memory — transcription starts instantly".into()
                    } else {
                        format!(
                            "{} loaded in {:.2}s — warm and ready",
                            model_display_name(&model),
                            load_ms as f64 / 1000.0
                        )
                    };
                });
            }
            Err(e) => {
                update_stt_status_if(&bg_app, &bg_inner, generation, "local", &model_name, |st| {
                    let needs_model = e.contains("not downloaded");
                    st.engine = "local".into();
                    st.model = model_name.clone();
                    st.language = language.clone();
                    st.state = if needs_model { "needs_model".into() } else { "error".into() };
                    st.detail = e.clone();
                    st.warm_ms = 0;
                });
            }
        }
    });
}

/// Run the sidecar on one WAV file and return the transcript text.
pub fn run_whisper_cli(
    cli: &PathBuf,
    model: &PathBuf,
    wav_path: &PathBuf,
    threads: u8,
    language: &str,
) -> Result<String, String> {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let prefix = std::env::temp_dir().join(format!("loki-whisper-{millis}"));
    let prefix_str = prefix.to_string_lossy().to_string();
    let output = std::process::Command::new(cli)
        .no_window()
        .args([
            "-m",
            &model.to_string_lossy(),
            "-f",
            &wav_path.to_string_lossy(),
            "-l",
            normalize_language(language),
            "-t",
            &threads.to_string(),
            // Greedy decoding: measured ~2.5x faster than beam search on
            // low-core CPUs with negligible accuracy loss on clear speech.
            "-bs",
            "1",
            "-bo",
            "1",
            "-mc",
            "0",
            // No temperature fallback (prevents 10-15 s silence stalls) and
            // suppress non-speech tokens ([BLANK_AUDIO], [MUSIC], ...).
            "-nf",
            "-sns",
            "-nt",
            "-np",
            "-otxt",
            "-of",
            &prefix_str,
        ])
        .output()
        .map_err(|e| format!("Could not run local Whisper ({}): {e}", cli.display()))?;
    let txt_path = PathBuf::from(format!("{prefix_str}.txt"));
    let text = fs::read_to_string(&txt_path)
        .map(|t| clean_transcript(&t))
        .unwrap_or_else(|_| clean_transcript(&String::from_utf8_lossy(&output.stdout)));
    let _ = fs::remove_file(&txt_path);
    if !output.status.success() && text.is_empty() {
        let err = String::from_utf8_lossy(&output.stderr).to_string();
        return Err(format!("Local Whisper failed: {}", truncate(&err, 300)));
    }
    Ok(text)
}

fn resolve_local_model(
    app: &AppHandle,
    settings: &SettingsRaw,
    language: &str,
) -> Result<PathBuf, String> {
    let filename = settings_model_for_language(settings, language);
    model_path(app, &filename)
        .filter(|p| model_ready(p))
        .ok_or_else(|| {
            format!(
                "Whisper model {} is not downloaded yet — open Settings & Overlay and press Download.",
                filename
            )
        })
}

fn transcribe_via_cli(
    app: &AppHandle,
    settings: &SettingsRaw,
    wav_bytes: &[u8],
    model: &PathBuf,
    language: &str,
) -> Result<String, String> {
    let cli = find_whisper_cli(app).ok_or_else(|| {
        "Local Whisper engine not found (whisper-cli/whisper-server missing next to the app). Reinstall Loki via Loki-Setup.exe.".to_string()
    })?;
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let wav_path = std::env::temp_dir().join(format!("loki-segment-{millis}.wav"));
    fs::write(&wav_path, wav_bytes).map_err(|e| format!("Could not write audio segment: {e}"))?;
    let result = run_whisper_cli(
        &cli,
        model,
        &wav_path,
        settings.whisper_threads.max(1),
        language,
    );
    let _ = fs::remove_file(&wav_path);
    result
}

/// Local transcription: persistent whisper-server first (model stays loaded,
/// no per-segment startup cost), one-shot whisper-cli as fallback.
fn transcribe_local(
    app: &AppHandle,
    inner: &Arc<InnerState>,
    wav_bytes: &[u8],
    language: &str,
) -> Result<String, String> {
    let lang = normalize_language(language);
    let settings = inner.data.lock().map_err(|e| e.to_string())?.settings.clone();
    let model_name = settings_model_for_language(&settings, lang);
    let model = resolve_local_model(app, &settings, lang)?;
    let generation = inner.stt_generation.load(Ordering::SeqCst);
    match warm_local_server(app, inner, generation, lang).and_then(|outcome| match outcome {
        WarmOutcome::Ready { port, .. } => whisper_server_transcribe(port, wav_bytes, lang),
        WarmOutcome::NeedsModel(e) => Err(e),
        WarmOutcome::Off => Err("Local STT is not selected".into()),
    }) {
        Ok(text) => Ok(text),
        Err(server_err) => {
            if server_err.contains("not downloaded")
                || server_err.contains("not found")
                || server_err.contains("not selected")
            {
                return Err(server_err);
            }
            if inner.stt_generation.load(Ordering::SeqCst) != generation {
                // A switch/retry superseded this request; the new selection
                // owns the server pool, so never stop or fall back on its
                // behalf.
                return Err("Local STT selection changed".into());
            }
            eprintln!("[loki] whisper-server path failed ({server_err}); falling back to whisper-cli");
            stop_whisper_servers_for_model(inner, &model_name);
            match transcribe_via_cli(app, &settings, wav_bytes, &model, lang) {
                Ok(text) => Ok(text),
                Err(cli_err) => Err(format!(
                    "Local Whisper server failed ({server_err}); CLI fallback failed ({cli_err})"
                )),
            }
        }
    }
}

/// Heuristic endpointing: does this transcript sound like a finished
/// thought? Whisper usually punctuates, so sentence-final punctuation is
/// the strongest signal. Text ending in a dangling connector/preposition
/// ("...difference between", "...and", "...the") means the speaker is
/// mid-sentence — wait for the continuation instead of answering a fragment.
pub fn looks_complete(text: &str) -> bool {
    let t = text.trim();
    if t.split_whitespace().count() < 4 {
        return false;
    }
    if t.ends_with('.') || t.ends_with('?') || t.ends_with('!') {
        return true;
    }
    const DANGLING: &[&str] = &[
        "the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "for", "with", "about",
        "between", "because", "if", "when", "while", "is", "are", "was", "were", "do", "does",
        "did", "can", "could", "you", "your", "my", "me", "it", "this", "that", "than",
        "difference", "differences",
        // French dangling connectors / prepositions / auxiliaries.
        "le", "la", "les", "un", "une", "des", "du", "de", "et", "ou", "mais", "donc", "or",
        "ni", "car", "à", "au", "aux", "en", "dans", "sur", "sous", "avec", "sans", "pour",
        "par", "entre", "parce", "si", "quand", "lorsque", "pendant", "que", "qui", "quoi",
        "est", "sont", "était", "étaient", "suis", "es", "sommes", "êtes", "peux", "peut",
        "pouvez", "pourrais", "pourrait", "pourriez", "veux", "veut", "voulez", "dois", "doit",
        "devez", "fais", "fait", "faites", "mon", "ma", "mes", "ton", "ta", "tes", "son", "sa",
        "ses", "notre", "votre", "leur", "leurs", "ce", "cet", "cette", "ces", "différence",
        "différences", "comme", "plus", "moins", "très", "bien",
    ];
    let last = t
        .split_whitespace()
        .last()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase();
    !DANGLING.contains(&last.as_str())
}

/// A transcribed-but-possibly-unfinished utterance held for continuation.
struct PendingTurn {
    text: String,
    since: Instant,
}

/// True while `epoch` is still the current listening session.
fn session_active(inner: &InnerState, epoch: u64) -> bool {
    inner.epoch.load(Ordering::SeqCst) == epoch
}

/// True if `(engine, model)` is still the STT selection currently saved.
/// Health updates from a just-finished transcription must never overwrite a
/// newer emergency switch that happened while it was in flight.
fn stt_selection_current(inner: &Arc<InnerState>, engine: &str, model: &str) -> bool {
    match inner.data.lock() {
        Ok(d) => {
            if engine == "groq" {
                d.settings.stt_engine == "groq" && d.settings.stt_model == model
            } else {
                let active = settings_active_language(&d.settings);
                d.settings.stt_engine != "groq"
                    && settings_model_for_language(&d.settings, active) == model
            }
        }
        Err(_) => false,
    }
}

/// Transcribe buffered utterance audio with the configured engine. Audio is
/// RMS-normalised first so quiet speech transcribes reliably and loud /
/// clipped speech is tamed for Whisper.
fn transcribe_audio(
    app: &AppHandle,
    inner: &Arc<InnerState>,
    samples_16k: &[i16],
    language: &str,
) -> Result<String, String> {
    let lang = normalize_language(language);
    let snapshot = inner.data.lock().map_err(|e| e.to_string())?.clone();
    let generation = inner.stt_generation.load(Ordering::SeqCst);
    let normalized = normalize_utterance(samples_16k);
    let wav = encode_wav(&normalized, 16_000);
    let is_groq = snapshot.settings.stt_engine == "groq";
    let (engine, model) = if is_groq {
        ("groq".to_string(), snapshot.settings.stt_model.clone())
    } else {
        (
            "local".to_string(),
            settings_model_for_language(&snapshot.settings, lang),
        )
    };
    let result = if is_groq {
        if snapshot.settings.groq_api_key.trim().is_empty() {
            Err("Groq STT selected but no Groq API key is saved — add one in Settings, or switch STT to Local Whisper.".into())
        } else {
            transcribe_blocking(
                &snapshot.settings.groq_api_key,
                &snapshot.settings.stt_model,
                wav,
                lang,
            )
        }
    } else {
        transcribe_local(app, inner, &wav, lang)
    };
    let status_language = lang.to_string();
    // Keep the UI's STT status honest: any failure (local server crash,
    // missing model, bad/rate-limited API key, network down) marks the
    // selected engine as errored so the overlay can flag it; a successful
    // transcription clears the error again. Guarded by the STT generation so
    // an in-flight request finishing after an emergency switch or retry can
    // never overwrite the newer status.
    match &result {
        Ok(_) => {
            let healthy_detail = if engine == "groq" {
                format!("Groq {} responded — transcription healthy", model)
            } else {
                format!("{} warm — transcription healthy", model_display_name(&model))
            };
            update_stt_status_if(app, inner, generation, &engine, &model, |st| {
                st.engine = engine.clone();
                st.model = model.clone();
                st.language = status_language.clone();
                st.state = "ready".into();
                st.detail = healthy_detail;
                if engine == "groq" {
                    st.warm_ms = 0;
                }
            });
        }
        Err(e) => {
            eprintln!("[loki] STT ({engine}/{model}) failed: {e}");
            let detail = if engine == "groq" {
                format!("Groq STT failed: {e}")
            } else {
                format!("Local Whisper stopped working: {e}")
            };
            update_stt_status_if(app, inner, generation, &engine, &model, |st| {
                st.engine = engine.clone();
                st.model = model.clone();
                st.language = status_language.clone();
                st.state = "error".into();
                st.detail = detail;
                st.warm_ms = 0;
            });
        }
    }
    result
}

/// How long an incomplete-sounding thought waits for a continuation before
/// it is flushed on its own. Lowered from 3.5 s now that continuations are
/// merged per utterance instead of re-decoding accumulated audio.
const PENDING_HOLD: Duration = Duration::from_millis(2_000);
/// Utterances shorter than ~0.25 s are not worth sending to Whisper.
const MIN_UTTERANCE_SAMPLES: usize = 4_000;

struct TurnState {
    /// Transcribed-but-possibly-unfinished utterance held for continuation.
    pending: Option<PendingTurn>,
}

/// A speculative decode running on its own thread while the endpoint wait
/// finishes. Dropping it detaches the thread and discards the result.
struct SpecJob {
    id: u64,
    generation: u64,
    language: String,
    handle: JoinHandle<Result<String, String>>,
}

fn current_stt_language(inner: &InnerState) -> String {
    inner
        .data
        .lock()
        .map(|d| settings_active_language(&d.settings).to_string())
        .unwrap_or_else(|_| "en".into())
}

fn current_stt_tag(inner: &Arc<InnerState>) -> (String, u64) {
    let language = current_stt_language(inner);
    let generation = inner.stt_generation.load(Ordering::SeqCst);
    (language, generation)
}

/// Send one finished utterance to the UI + (optionally) the answer engine.
/// Answer generation runs on its own thread so the transcription worker can
/// transcribe the next utterance immediately.
fn flush_turn(app: &AppHandle, inner: &Arc<InnerState>, epoch: u64, text: String) {
    if !session_active(inner, epoch) {
        return;
    }
    let text = sanitize_transcript(&text);
    if text.is_empty() {
        return;
    }
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let created_at = Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
    let (auto_answer, entry_id, is_question, turn_ref) = match inner.data.lock() {
        Ok(mut data) => {
            let auto_answer = data.settings.auto_answer;
            let seq = data.transcript_seq + 1;
            data.transcript_seq = seq;
            let id = format!("t{millis}-{seq}");
            let entry = make_transcript_entry(id.clone(), &text, created_at.clone());
            let is_question = entry.is_question;
            push_transcript(&mut data.transcript, entry);
            // Every finalized spoken line enters the session timeline,
            // whether or not it is a question or auto-answer is enabled.
            let (turn_seq, turn_epoch) =
                record_session_turn(&mut data, context::KIND_SPOKEN, &text, is_question);
            (auto_answer, id, is_question, Some((turn_seq, turn_epoch)))
        }
        Err(_) => (
            true,
            format!("t{millis}-0"),
            is_question_like(&text),
            None,
        ),
    };
    let _ = app.emit(
        "copilot-transcript",
        serde_json::json!({
            "id": entry_id,
            "text": text,
            "created_at": created_at,
            "is_question": is_question,
        }),
    );
    if auto_answer && is_question {
        let app = app.clone();
        let inner = inner.clone();
        std::thread::spawn(move || {
            if !session_active(&inner, epoch) {
                return;
            }
            match generate_and_store(&inner, &app, &text, turn_ref) {
                Ok(entry) => {
                    if !session_active(&inner, epoch) {
                        return;
                    }
                    reapply_click_through_after_answer(&app, &inner);
                    // Attach the answer to its transcript line (if still present).
                    let updated = match inner.data.lock() {
                        Ok(mut data) => link_transcript_answer(&mut data.transcript, &entry_id, &entry),
                        Err(_) => None,
                    };
                    if let Some(updated) = updated {
                        let _ = app.emit("copilot-transcript-updated", updated);
                    }
                    let _ = app.emit("copilot-answer", entry);
                }
                Err(e) => {
                    if session_active(&inner, epoch) {
                        let _ = app.emit("copilot-error", e);
                    }
                }
            }
        });
    }
}

/// Feed one utterance's transcription into the turn state. Fresh text is
/// flushed immediately when complete (or forced); incomplete text is held
/// and a continuation is merged with overlap dedupe instead of re-decoding
/// the earlier audio.
fn apply_transcript_result(
    app: &AppHandle,
    inner: &Arc<InnerState>,
    epoch: u64,
    turn: &mut TurnState,
    force: bool,
    generation: u64,
    result: Result<String, String>,
) {
    if !session_active(inner, epoch) {
        return;
    }
    let text = match result {
        Ok(t) => sanitize_transcript(&t),
        Err(e) => {
            // A failure from a transcription started before an emergency
            // switch/retry is stale; the new selection's status owns errors.
            if inner.stt_generation.load(Ordering::SeqCst) == generation {
                let _ = app.emit("copilot-error", format!("Transcription failed: {e}"));
            }
            turn.pending = None;
            return;
        }
    };
    let continuation = turn.pending.is_some();
    if text.is_empty() {
        // Keep a held thought alive if the continuation audio produced
        // nothing (e.g. a cough); it will still flush on timeout.
        if !continuation {
            turn.pending = None;
        }
        return;
    }
    let (merged, started_at) = match turn.pending.take() {
        Some(p) => (merge_transcripts(&p.text, &text), p.since),
        None => (text, Instant::now()),
    };
    let merged = sanitize_transcript(&merged);
    if merged.is_empty() {
        return;
    }
    let _ = app.emit("copilot-partial", serde_json::json!({ "text": merged }));
    if force || started_at.elapsed() > PENDING_HOLD || looks_complete(&merged) {
        flush_turn(app, inner, epoch, merged);
    } else {
        turn.pending = Some(PendingTurn {
            text: merged,
            since: started_at,
        });
    }
}

fn spawn_speculative(
    app: &AppHandle,
    inner: &Arc<InnerState>,
    id: u64,
    samples: Vec<i16>,
    language: String,
    generation: u64,
) -> SpecJob {
    let app2 = app.clone();
    let inner2 = inner.clone();
    let lang2 = language.clone();
    let handle = std::thread::spawn(move || transcribe_audio(&app2, &inner2, &samples, &lang2));
    SpecJob {
        id,
        generation,
        language,
        handle,
    }
}

/// Transcription worker: consumes VAD-delimited utterances from the bounded
/// channel, transcribing each off the capture thread. Held incomplete
/// thoughts flush after `PENDING_HOLD` even while no new speech arrives.
/// Speculative decodes run on helper threads; a matching finished utterance
/// reuses the result, while resumed speech cancels and discards it.
fn run_transcription_worker(
    app: AppHandle,
    inner: Arc<InnerState>,
    epoch: u64,
    rx: mpsc::Receiver<WorkerMsg>,
    paused: Arc<AtomicBool>,
) {
    let mut turn = TurnState { pending: None };
    let mut spec: Option<SpecJob> = None;
    let mut was_paused = false;
    let mut worker_language = current_stt_language(&inner);
    loop {
        // A language switch mid-session must discard any held partial and
        // speculative work from the previous language without restarting
        // capture, VAD or pause state.
        let language_now = current_stt_language(&inner);
        if language_now != worker_language {
            worker_language = language_now;
            turn.pending = None;
            spec = None;
            if session_active(&inner, epoch) {
                let _ = app.emit("stt-busy", false);
            }
        }
        if paused.load(Ordering::SeqCst) {
            if !was_paused {
                was_paused = true;
                // Pause discards any held partial and speculative work so
                // audio from before the pause can never leak out afterwards.
                turn.pending = None;
                spec = None;
                if session_active(&inner, epoch) {
                    let _ = app.emit("stt-busy", false);
                }
            }
            // Drain utterances queued just before pause took effect.
            while rx.try_recv().is_ok() {}
            if !session_active(&inner, epoch) {
                break;
            }
            std::thread::sleep(Duration::from_millis(30));
            continue;
        }
        if was_paused {
            was_paused = false;
            turn.pending = None;
            spec = None;
        }
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(WorkerMsg::Speculative {
                id,
                samples,
                language,
                generation,
            }) => {
                if !session_active(&inner, epoch) {
                    break;
                }
                if paused.load(Ordering::SeqCst) {
                    continue;
                }
                if generation != inner.stt_generation.load(Ordering::SeqCst)
                    || language != current_stt_language(&inner)
                {
                    // Stale speculation from before a language/model switch.
                    continue;
                }
                // Replace any older speculation (dropping detaches it).
                spec = Some(spawn_speculative(
                    &app, &inner, id, samples, language, generation,
                ));
            }
            Ok(WorkerMsg::CancelSpeculative { id }) => {
                if spec.as_ref().map(|s| s.id == id).unwrap_or(false) {
                    spec = None;
                }
            }
            Ok(WorkerMsg::Utterance(utt)) => {
                if !session_active(&inner, epoch) {
                    break;
                }
                if paused.load(Ordering::SeqCst) {
                    continue;
                }
                // Flush an expired held thought before treating this as new.
                if turn
                    .pending
                    .as_ref()
                    .map(|p| p.since.elapsed() > PENDING_HOLD)
                    .unwrap_or(false)
                {
                    if let Some(done) = turn.pending.take() {
                        flush_turn(&app, &inner, epoch, done.text);
                    }
                }
                if !session_active(&inner, epoch) {
                    break;
                }
                // Discard utterances captured under a superseded language /
                // model generation before spending a decode on them.
                if utt.generation != inner.stt_generation.load(Ordering::SeqCst)
                    || utt.language != current_stt_language(&inner)
                {
                    if utt.spec_id.is_some() {
                        spec = None;
                    }
                    continue;
                }
                let matched = match (utt.spec_id, spec.take()) {
                    (Some(want), Some(job))
                        if job.id == want
                            && job.language == utt.language
                            && job.generation == utt.generation =>
                    {
                        Some(job)
                    }
                    (_, other) => {
                        // Stale / previous-language speculation: detach;
                        // result is discarded.
                        drop(other);
                        None
                    }
                };
                let (generation, result) = if let Some(job) = matched {
                    let _ = app.emit("stt-busy", true);
                    let r = job
                        .handle
                        .join()
                        .unwrap_or_else(|_| Err("Speculative transcription thread failed".into()));
                    if session_active(&inner, epoch) {
                        let _ = app.emit("stt-busy", false);
                    }
                    (job.generation, r)
                } else {
                    if utt.samples.len() < MIN_UTTERANCE_SAMPLES {
                        continue;
                    }
                    let generation = inner.stt_generation.load(Ordering::SeqCst);
                    let _ = app.emit("stt-busy", true);
                    let r = transcribe_audio(&app, &inner, &utt.samples, &utt.language);
                    if session_active(&inner, epoch) {
                        let _ = app.emit("stt-busy", false);
                    }
                    (generation, r)
                };
                if !session_active(&inner, epoch) {
                    break;
                }
                // A transcription that was in flight when Pause was pressed
                // is discarded: paused means nothing from that audio leaks out.
                if paused.load(Ordering::SeqCst) {
                    continue;
                }
                // Results from before a language switch / retry are stale and
                // must never be emitted or merged into the new language's turn.
                if generation != inner.stt_generation.load(Ordering::SeqCst)
                    || utt.language != current_stt_language(&inner)
                {
                    continue;
                }
                apply_transcript_result(
                    &app,
                    &inner,
                    epoch,
                    &mut turn,
                    utt.truncated,
                    generation,
                    result,
                );
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if !session_active(&inner, epoch) {
                    break;
                }
                if paused.load(Ordering::SeqCst) {
                    continue;
                }
                if let Some(p) = turn.pending.as_ref() {
                    if p.since.elapsed() > PENDING_HOLD {
                        if let Some(done) = turn.pending.take() {
                            flush_turn(&app, &inner, epoch, done.text);
                        }
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    if session_active(&inner, epoch) {
        let _ = app.emit("stt-busy", false);
    }
}

// ---------------------------------------------------------------------------
// Tauri commands
// ---------------------------------------------------------------------------

#[tauri::command]
fn load_state(app: AppHandle, state: State<'_, Shared>) -> AppStatePublic {
    // Safety net: re-assert screenshot/screen-share visibility whenever a
    // window's frontend loads (idempotent, cheap).
    if let Err(e) = apply_capture_privacy(&app, &state) {
        eprintln!("[loki] capture privacy on load_state: {e}");
    }
    let data = state.0.data.lock().map(|d| d.clone()).unwrap_or_default();
    let mut settings = to_public(&data.settings);
    let active_model = settings_model_for_language(&data.settings, settings_active_language(&data.settings));
    let status = model_status(&app, &active_model);
    settings.local_model_ready = status.ready;
    settings.local_model_size = status.size;
    settings.whisper_cli_ready =
        find_whisper_cli(&app).is_some() || find_whisper_server(&app).is_some();
    AppStatePublic {
        profile: data.profile,
        settings,
        is_listening: data.is_listening,
        is_paused: data.is_paused,
    }
}

#[tauri::command]
fn get_model_status(app: AppHandle, filename: String) -> ModelStatus {
    model_status(&app, &filename)
}

#[tauri::command]
fn get_stt_status(state: State<'_, Shared>) -> SttStatus {
    state
        .0
        .stt_status
        .lock()
        .map(|s| s.clone())
        .unwrap_or_default()
}

#[tauri::command]
fn prewarm_stt(app: AppHandle, state: State<'_, Shared>) -> Result<(), String> {
    schedule_stt_prewarm(app, state.0.clone(), true);
    Ok(())
}

fn emit_language_changed(app: &AppHandle, inner: &Arc<InnerState>) {
    if let Ok(d) = inner.data.lock() {
        let language = settings_active_language(&d.settings).to_string();
        let model = settings_model_for_language(&d.settings, &language);
        let _ = app.emit(
            "language-changed",
            serde_json::json!({
                "language": language,
                "auto_detect_language": d.settings.auto_detect_language,
                "local_model": model,
                "local_model_en": d.settings.local_model,
                "local_model_fr": d.settings.local_model_fr,
            }),
        );
    }
}

/// Select the active transcription language (EN/FR). Persists the choice,
/// emits language/status events and immediately warms that language's saved
/// model. Capture, VAD and pause state are untouched; in-flight results from
/// the previous language are invalidated via `stt_generation`.
fn set_language_with(
    app: &AppHandle,
    inner: &Arc<InnerState>,
    language: &str,
) -> Result<SttStatus, String> {
    let lang = normalize_language(language).to_string();
    {
        let mut d = inner.data.lock().map_err(|e| e.to_string())?;
        d.settings.active_language = lang.clone();
        persist(app, &d);
    }
    emit_language_changed(app, inner);
    schedule_stt_prewarm(app.clone(), inner.clone(), true);
    emit_stt_availability(app, inner);
    let st = app.state::<Shared>();
    emit_overlay_settings(app, &st);
    Ok(inner
        .stt_status
        .lock()
        .map(|s| s.clone())
        .unwrap_or_default())
}

#[tauri::command]
fn set_language(
    app: AppHandle,
    state: State<'_, Shared>,
    language: String,
) -> Result<SttStatus, String> {
    set_language_with(&app, &state.0, &language)
}

#[tauri::command]
fn cycle_language(app: AppHandle, state: State<'_, Shared>) -> Result<SttStatus, String> {
    let current = state
        .0
        .data
        .lock()
        .map(|d| settings_active_language(&d.settings).to_string())
        .unwrap_or_else(|_| "en".into());
    let next = if current == "en" { "fr" } else { "en" };
    set_language_with(&app, &state.0, next)
}

fn shortcut_cycle_language(app: &AppHandle, inner: &Arc<InnerState>) {
    let current = inner
        .data
        .lock()
        .map(|d| settings_active_language(&d.settings).to_string())
        .unwrap_or_else(|_| "en".into());
    let next = if current == "en" { "fr" } else { "en" };
    match set_language_with(app, inner, next) {
        Ok(st) => {
            let label = language_display_name(next);
            if st.engine == "local" && st.state == "needs_model" {
                emit_loki_toast(
                    app,
                    format!(
                        "Transcription language: {label} — download its model in Settings."
                    ),
                    true,
                );
            } else {
                emit_loki_toast(app, format!("Transcription language: {label}."), false);
            }
        }
        Err(e) => emit_loki_toast(app, e, true),
    }
}

/// Emergency STT switch from the overlay (or anywhere): persists the chosen
/// engine/model, then synchronously updates the status to `loading` and
/// warms the local whisper-server in the background so the next question is
/// transcribed with no cold-start delay. Choosing a local model also selects
/// that model's language so the overlay menus and routing stay consistent.
/// Switching to Groq validates the saved key up front so the UI gets an
/// immediate, actionable error instead of silently selecting an engine that
/// cannot work.
#[tauri::command]
fn switch_stt(
    app: AppHandle,
    state: State<'_, Shared>,
    engine: String,
    local_model: String,
    stt_model: String,
) -> Result<SttStatus, String> {
    let inner = state.0.clone();
    let mut d = inner.data.lock().map_err(|e| e.to_string())?;
    let previous_language = settings_active_language(&d.settings).to_string();
    match engine.as_str() {
        "local" => {
            let active_lang = settings_active_language(&d.settings);
            let lm = if local_model.trim().is_empty() {
                settings_model_for_language(&d.settings, active_lang)
            } else {
                local_model.trim().to_string()
            };
            if !is_valid_model_file(&lm) {
                return Err(format!("Unknown local Whisper model: {lm}"));
            }
            let ready = model_path(&app, &lm)
                .map(|p| model_ready(&p))
                .unwrap_or(false);
            if !ready {
                return Err(format!(
                    "{} is not downloaded yet — download it in Settings first.",
                    lm
                ));
            }
            let lang = model_language(&lm).to_string();
            d.settings.stt_engine = "local".into();
            if lang == "fr" {
                d.settings.local_model_fr = lm;
            } else {
                d.settings.local_model = lm;
            }
            d.settings.active_language = lang;
        }
        "groq" => {
            if d.settings.groq_api_key.trim().is_empty() {
                return Err(
                    "No Groq API key saved — add one in Settings before switching to Groq STT."
                        .into(),
                );
            }
            let sm = if stt_model.trim().is_empty() {
                d.settings.stt_model.clone()
            } else {
                stt_model.trim().to_string()
            };
            if sm != "whisper-large-v3-turbo" && sm != "whisper-large-v3" {
                return Err(format!("Unknown Groq STT model: {sm}"));
            }
            d.settings.stt_engine = "groq".into();
            d.settings.stt_model = sm;
        }
        other => return Err(format!("Unknown STT engine: {other}")),
    }
    let language_changed = previous_language != settings_active_language(&d.settings);
    persist(&app, &d);
    let active_lang = settings_active_language(&d.settings).to_string();
    let (engine, model) = if d.settings.stt_engine == "groq" {
        ("groq".to_string(), d.settings.stt_model.clone())
    } else {
        (
            "local".to_string(),
            settings_model_for_language(&d.settings, &active_lang),
        )
    };
    drop(d);
    if language_changed {
        emit_language_changed(&app, &inner);
    }
    let already_ready = inner
        .stt_status
        .lock()
        .map(|st| {
            st.engine == engine
                && st.model == model
                && st.language == active_lang
                && st.state == "ready"
        })
        .unwrap_or(false);
    if already_ready {
        emit_stt_availability(&app, &inner);
        let st = app.state::<Shared>();
        emit_overlay_settings(&app, &st);
        return Ok(inner
            .stt_status
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default());
    }
    schedule_stt_prewarm(app.clone(), inner.clone(), true);
    emit_stt_availability(&app, &inner);
    let st = app.state::<Shared>();
    emit_overlay_settings(&app, &st);
    Ok(inner
        .stt_status
        .lock()
        .map(|s| s.clone())
        .unwrap_or_default())
}

/// Retry the current STT selection. Local Whisper is force-restarted (the
/// persistent server is dropped and re-warmed) so a crashed or wedged
/// sidecar is replaced instead of being reported as "already warm".
#[tauri::command]
fn retry_stt(app: AppHandle, state: State<'_, Shared>) -> Result<SttStatus, String> {
    let inner = state.0.clone();
    let is_local = inner
        .data
        .lock()
        .map(|d| d.settings.stt_engine != "groq")
        .unwrap_or(true);
    if is_local {
        // Invalidate in-flight warm-ups/transcriptions before waiting on the
        // server lock, so a mid-load warm-up aborts quickly instead of
        // blocking Retry for its whole health timeout.
        inner.stt_generation.fetch_add(1, Ordering::SeqCst);
        stop_whisper_server(&inner);
    }
    schedule_stt_prewarm(app, inner.clone(), true);
    Ok(inner
        .stt_status
        .lock()
        .map(|s| s.clone())
        .unwrap_or_default())
}

/// Cleanly stop the listening session + local sidecars, then exit the app.
fn shutdown_runtime(inner: &Arc<InnerState>) {
    inner.epoch.fetch_add(1, Ordering::SeqCst);
    inner.stt_generation.fetch_add(1, Ordering::SeqCst);
    let sess = inner.session.lock().ok().and_then(|mut g| g.take());
    if let Some(sess) = sess {
        sess.stop.store(true, Ordering::SeqCst);
        // The capture loop wakes within one 32 ms frame, drops the VAD
        // pipeline (killing loki-vad.exe) and exits.
        let _ = sess.capture.join();
    }
    stop_whisper_server(inner);
}

#[tauri::command]
fn quit_app(app: AppHandle, state: State<'_, Shared>) {
    shutdown_runtime(&state.0);
    app.exit(0);
}

#[tauri::command]
fn delete_whisper_model(app: AppHandle, state: State<'_, Shared>, filename: String) -> Result<(), String> {
    let path = model_path(&app, &filename).ok_or("Unknown model file")?;
    // Stop any server holding the model so Windows releases the file lock.
    stop_whisper_servers_for_model(&state.0, &filename);
    if path.exists() {
        fs::remove_file(&path).map_err(|e| format!("Could not delete model: {e}"))?;
    }
    let affected = state
        .0
        .data
        .lock()
        .map(|d| {
            let lang = settings_active_language(&d.settings);
            d.settings.stt_engine == "local"
                && settings_model_for_language(&d.settings, lang) == filename
        })
        .unwrap_or(false);
    if affected {
        schedule_stt_prewarm(app.clone(), state.0.clone(), true);
    }
    emit_stt_availability(&app, &state.0);
    Ok(())
}

/// Download a GGML Whisper model (once) into the app-data models folder,
/// emitting `model-download-progress` {filename, downloaded, total}.
#[tauri::command]
async fn download_whisper_model(app: AppHandle, filename: String) -> Result<ModelStatus, String> {
    let url = model_url(&filename).ok_or_else(|| format!("Unknown model: {filename}"))?;
    if let Some(ready) = model_path(&app, &filename).filter(|p| model_ready(p)) {
        let _ = ready;
        return Ok(model_status(&app, &filename));
    }
    let target = model_path(&app, &filename).ok_or("Unknown model file")?;
    let part = target.with_extension("part");
    let inner = app.state::<Shared>().0.clone();
    let app2 = app.clone();
    let filename_dl = filename.clone();
    let result = tauri::async_runtime::spawn_blocking(move || -> Result<(), String> {
        use std::io::{Read, Write};
        let mut resp = reqwest::blocking::get(url).map_err(|e| format!("Download failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("Download failed with HTTP {}", resp.status()));
        }
        let total = resp.content_length().unwrap_or(0);
        let mut file = fs::File::create(&part).map_err(|e| e.to_string())?;
        let mut buf = [0u8; 65_536];
        let mut downloaded: u64 = 0;
        let mut last_emit = Instant::now();
        loop {
            let n = resp.read(&mut buf).map_err(|e| format!("Download error: {e}"))?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n]).map_err(|e| e.to_string())?;
            downloaded += n as u64;
            if last_emit.elapsed() > Duration::from_millis(200) {
                let _ = app2.emit(
                    "model-download-progress",
                    serde_json::json!({"filename": filename_dl, "downloaded": downloaded, "total": total}),
                );
                last_emit = Instant::now();
            }
        }
        file.flush().map_err(|e| e.to_string())?;
        drop(file);
        fs::rename(&part, &target).map_err(|e| format!("Could not save model: {e}"))?;
        let _ = app2.emit(
            "model-download-progress",
            serde_json::json!({"filename": filename_dl, "downloaded": downloaded, "total": total}),
        );
        Ok(())
    })
    .await
    .map_err(|e| format!("Download task failed: {e}"))?;
    result?;
    let selected = inner
        .data
        .lock()
        .map(|d| {
            let lang = settings_active_language(&d.settings);
            d.settings.stt_engine == "local"
                && settings_model_for_language(&d.settings, lang) == filename
        })
        .unwrap_or(false);
    if selected {
        schedule_stt_prewarm(app.clone(), inner.clone(), true);
    }
    emit_stt_availability(&app, &inner);
    Ok(model_status(&app, &filename))
}

#[tauri::command]
fn save_profile(app: AppHandle, state: State<'_, Shared>, profile: Profile) -> Result<(), String> {
    let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
    data.profile = profile;
    persist(&app, &data);
    Ok(())
}

#[tauri::command]
fn save_settings(app: AppHandle, state: State<'_, Shared>, settings: SettingsPublic) -> Result<(), String> {
    let (before, geometry_changed) = {
        let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
        let incoming_mode_exists = data
            .modes
            .iter()
            .any(|m| m.id == settings.overlay_mode);
        let old_overlay_size = data.settings.overlay_size.clone();
        let s = &mut data.settings;
        // Snapshot the STT-relevant values BEFORE mutating so the comparison
        // below actually detects model/engine/language/thread changes and prewarms.
        let before_snap = (
            s.stt_engine.clone(),
            s.local_model.clone(),
            s.local_model_fr.clone(),
            settings_active_language(s).to_string(),
            s.whisper_threads,
            s.stt_model.clone(),
            !s.groq_api_key.trim().is_empty(),
            s.auto_detect_language,
        );
        // Empty key field from the UI means "keep the saved key".
        if !settings.groq_api_key.trim().is_empty() {
            s.groq_api_key = settings.groq_api_key.trim().to_string();
        }
        if !settings.gemini_api_key.trim().is_empty() {
            s.gemini_api_key = settings.gemini_api_key.trim().to_string();
        }
        if !settings.openrouter_api_key.trim().is_empty() {
            s.openrouter_api_key = settings.openrouter_api_key.trim().to_string();
        }
        s.llm_model = settings.llm_model;
        if LLM_PROVIDERS.contains(&settings.llm_provider.as_str()) {
            s.llm_provider = settings.llm_provider;
        }
        if settings.fallback_provider.is_empty()
            || LLM_PROVIDERS.contains(&settings.fallback_provider.as_str())
        {
            s.fallback_provider = settings.fallback_provider;
        }
        s.fallback_model = settings.fallback_model;
        if incoming_mode_exists {
            s.overlay_mode = settings.overlay_mode;
        }
        if ["s", "m", "l", "xl", "full"].contains(&settings.overlay_size.as_str()) {
            s.overlay_size = settings.overlay_size;
        }
        if ["listen", "ask"].contains(&settings.overlay_default_view.as_str()) {
            s.overlay_default_view = settings.overlay_default_view;
        }
        if ["mic", "system", "both"].contains(&settings.audio_source.as_str()) {
            s.audio_source = settings.audio_source;
        }
        s.hide_main_from_capture = settings.hide_main_from_capture;
        s.hide_overlay_from_capture = settings.hide_overlay_from_capture;
        s.context_enabled = settings.context_enabled;
        s.context_budget = context::normalize_budget(&settings.context_budget);
        s.context_include_typed = settings.context_include_typed;
        s.context_include_drafts = settings.context_include_drafts;
        s.stt_model = settings.stt_model;
        s.overlay_opacity = settings.overlay_opacity.min(100);
        s.overlay_preset = settings.overlay_preset;
        s.always_on_top = settings.always_on_top;
        s.click_through = settings.click_through;
        s.auto_answer = settings.auto_answer;
        if settings.stt_engine == "groq" || settings.stt_engine == "local" {
            s.stt_engine = settings.stt_engine;
        }
        // Per-language model slots with legacy `local_model` compatibility:
        // an older payload only carries `local_model`, which applies to the
        // matching language slot when the new fields are still at defaults.
        let en_default = default_local_model();
        let fr_default = default_local_model_fr();
        let legacy_payload = settings.local_model_en == en_default
            && settings.local_model_fr == fr_default;
        if legacy_payload
            && settings.local_model != en_default
            && settings.local_model != settings.local_model_en
        {
            if is_valid_model_for_language(&settings.local_model, "en") {
                s.local_model = settings.local_model.clone();
            } else if is_valid_model_for_language(&settings.local_model, "fr") {
                s.local_model_fr = settings.local_model.clone();
            }
        } else {
            if is_valid_model_for_language(&settings.local_model_en, "en") {
                s.local_model = settings.local_model_en.clone();
            } else if is_valid_model_for_language(&settings.local_model, "en")
                && settings.local_model != en_default
            {
                s.local_model = settings.local_model.clone();
            }
            if is_valid_model_for_language(&settings.local_model_fr, "fr") {
                s.local_model_fr = settings.local_model_fr.clone();
            }
        }
        s.active_language = normalize_language(&settings.active_language).to_string();
        s.auto_detect_language = settings.auto_detect_language;
        s.whisper_threads = settings.whisper_threads.clamp(1, 16);
        // overlay_x / overlay_y are owned by save_overlay_position; ignoring
        // the dashboard's possibly-stale snapshot avoids overwriting a drag.
        let geometry_changed = data.settings.overlay_size != old_overlay_size;
        persist(&app, &data);
        (before_snap, geometry_changed)
    };
    apply_overlay_flags(&app, &state);
    if geometry_changed {
        // Preset changes (including Full ↔ normal and collapsed state) go
        // through the unified layout controller so an open wing is preserved
        // in the new placement instead of leaving a stale native window size.
        let _ = apply_overlay_layout(&app, &state.0);
    }
    // Keep capture visibility in sync when the whole settings form is saved.
    if let Err(e) = apply_capture_privacy(&app, &state) {
        eprintln!("[loki] capture privacy: {e}");
    }
    let after = {
        let d = state.0.data.lock().map_err(|e| e.to_string())?;
        (
            d.settings.stt_engine.clone(),
            d.settings.local_model.clone(),
            d.settings.local_model_fr.clone(),
            settings_active_language(&d.settings).to_string(),
            d.settings.whisper_threads,
            d.settings.stt_model.clone(),
            !d.settings.groq_api_key.trim().is_empty(),
            d.settings.auto_detect_language,
        )
    };
    // Engine, model, language, thread count or Groq STT model changed: align
    // the warm whisper-server pool / status indicator in the background.
    if before != after {
        schedule_stt_prewarm(app.clone(), state.0.clone(), true);
    }
    if before.3 != after.3 {
        emit_language_changed(&app, &state.0);
    }
    emit_stt_availability(&app, &state.0);
    // Keep the overlay + main window in sync with saved audio source / mode.
    emit_overlay_settings(&app, &state);
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderTestResult {
    pub ok: bool,
    pub message: String,
    pub latency_ms: u64,
    pub provider: String,
    pub model: String,
}

/// Test the saved API key + selected model for a provider with a tiny
/// request and report latency. Returns ok=false (not Err) for expected
/// failures like a missing/invalid key so the UI can show them inline.
#[tauri::command]
async fn test_provider(
    state: State<'_, Shared>,
    provider: String,
    model: String,
) -> Result<ProviderTestResult, String> {
    let (settings, selected_model) = {
        let data = state.0.data.lock().map_err(|e| e.to_string())?;
        (data.settings.clone(), effective_llm_model(&data.settings))
    };
    let provider = if LLM_PROVIDERS.contains(&provider.as_str()) {
        provider.clone()
    } else {
        settings.llm_provider.clone()
    };
    if provider == "local" {
        return Ok(ProviderTestResult {
            ok: true,
            message: "Local draft engine is ready — no API key or connection needed.".into(),
            latency_ms: 0,
            provider,
            model: "builtin".into(),
        });
    }
    let key = provider_key(&settings, &provider).trim().to_string();
    // Explicit model from the UI wins (primary or fallback section);
    // otherwise the saved selection for that provider.
    let model = if !model.is_empty() && llm_model_options(&provider).contains(&model.as_str()) {
        model
    } else if provider == settings.llm_provider {
        selected_model
    } else if provider == settings.fallback_provider {
        catalog_model_or_default(&settings.fallback_model, &provider)
    } else {
        llm_default_model(&provider).to_string()
    };
    if key.is_empty() {
        return Ok(ProviderTestResult {
            ok: false,
            message: format!(
                "No {} API key saved. Paste one below and press Test again (it saves first).",
                provider_display(&provider)
            ),
            latency_ms: 0,
            provider,
            model,
        });
    }
    let started = Instant::now();
    let provider_call = provider.clone();
    let model_call = model.clone();
    let result = tauri::async_runtime::spawn_blocking(move || {
        call_provider(
            &provider_call,
            &key,
            &model_call,
            "You are verifying an API connection. Answer very briefly.",
            "Reply with exactly: OK",
            &[],
        )
    })
    .await
    .map_err(|e| format!("Test task failed: {e}"))?;
    let latency_ms = started.elapsed().as_millis() as u64;
    match result {
        Ok(reply) => Ok(ProviderTestResult {
            ok: true,
            message: format!("Connected — replied in {latency_ms} ms: “{}”", truncate(reply.trim(), 40)),
            latency_ms,
            provider,
            model,
        }),
        Err(e) => Ok(ProviderTestResult {
            ok: false,
            message: format!("Failed: {e}"),
            latency_ms,
            provider,
            model,
        }),
    }
}

#[tauri::command]
fn clear_key(app: AppHandle, state: State<'_, Shared>, provider: String) -> Result<(), String> {
    let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
    match provider.as_str() {
        "groq" => data.settings.groq_api_key.clear(),
        "gemini" => data.settings.gemini_api_key.clear(),
        "openrouter" => data.settings.openrouter_api_key.clear(),
        _ => return Err(format!("Unknown provider: {provider}")),
    }
    persist(&app, &data);
    let stt_affected = provider == "groq" && data.settings.stt_engine == "groq";
    let groq_changed = provider == "groq";
    drop(data);
    if stt_affected {
        schedule_stt_prewarm(app.clone(), state.0.clone(), true);
    }
    if groq_changed {
        emit_stt_availability(&app, &state.0);
    }
    Ok(())
}

#[tauri::command]
fn import_resume(data_base64: String, filename: String) -> Result<String, String> {
    let bytes = BASE64
        .decode(data_base64.trim())
        .map_err(|e| format!("Could not decode file: {e}"))?;
    let lower = filename.to_lowercase();
    let text = if lower.ends_with(".pdf") {
        pdf_extract::extract_text_from_mem(&bytes)
            .map_err(|e| format!("Could not read PDF text: {e}"))?
    } else {
        String::from_utf8_lossy(&bytes).to_string()
    };
    let trimmed = text.trim().to_string();
    if trimmed.is_empty() {
        return Err("No text could be extracted from that file. For scanned/image PDFs, paste the text into the Resume tab instead.".into());
    }
    // Cap stored resume context at ~100k chars to keep prompts fast.
    Ok(trimmed.chars().take(100_000).collect())
}

#[derive(Serialize)]
struct CapturedImage {
    name: String,
    mime: String,
    data_base64: String,
    width: u32,
    height: u32,
}

#[tauri::command]
fn capture_screen(app: AppHandle, _state: State<'_, Shared>) -> Result<CapturedImage, String> {
    use std::time::{SystemTime, UNIX_EPOCH};

    let overlay = overlay_window(&app);
    let was_visible = overlay
        .as_ref()
        .and_then(|w| w.is_visible().ok())
        .unwrap_or(false);
    if was_visible {
        if let Some(win) = overlay.as_ref() {
            let _ = win.hide();
        }
        std::thread::sleep(std::time::Duration::from_millis(180));
    }

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let filename = format!("loki-screen-{ts}.png");
    let temp_path = std::env::temp_dir().join(&filename);
    let path_str = temp_path.to_string_lossy().to_string();

    // Windows-only screen capture via .NET (no extra crate dependency).
    let script = format!(
        "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; \
         $b=[System.Windows.Forms.Screen]::PrimaryScreen.Bounds; \
         $bmp=New-Object System.Drawing.Bitmap $b.Width,$b.Height; \
         $g=[System.Drawing.Graphics]::FromImage($bmp); \
         $g.CopyFromScreen($b.Location,[System.Drawing.Point]::Empty,$b.Size); \
         $bmp.Save('{}',[System.Drawing.Imaging.ImageFormat]::Png); \
         $g.Dispose(); $bmp.Dispose(); \
         Write-Output ($b.Width.ToString() + 'x' + $b.Height.ToString())",
        path_str.replace("'", "''")
    );

    let output = {
        let mut cmd = std::process::Command::new("powershell");
        cmd.args(["-NoProfile", "-NonInteractive", "-Command", &script]);
        #[cfg(target_os = "windows")]
        cmd.no_window();
        cmd.output()
    };

    // Restore overlay first (best effort)
    if was_visible {
        if let Some(win) = overlay.as_ref() {
            let _ = win.show();
            let _ = win.set_focus();
        }
    }

    let output = output.map_err(|e| format!("Screen capture failed to start: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let msg = if !stderr.is_empty() { stderr } else { stdout };
        return Err(format!("Screen capture failed: {}", if msg.is_empty() { "unknown error".into() } else { msg }));
    }

    let dims = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let (width, height) = dims
        .split_once('x')
        .and_then(|(w, h)| Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?)))
        .unwrap_or((0, 0));

    let bytes = std::fs::read(&temp_path).map_err(|e| format!("Screen capture file missing: {e}"))?;
    let _ = std::fs::remove_file(&temp_path);
    if bytes.is_empty() {
        return Err("Screen capture produced an empty image.".into());
    }

    Ok(CapturedImage {
        name: filename,
        mime: "image/png".to_string(),
        data_base64: BASE64.encode(bytes),
        width,
        height,
    })
}

#[derive(Debug, Clone, Deserialize)]
struct AskAttachmentInput {
    name: String,
    kind: String,   // "image" | "pdf" | "text"
    mime: String,
    data_base64: String,
}

fn decode_base64_bytes(raw: &str) -> Result<Vec<u8>, String> {
    BASE64
        .decode(raw.trim())
        .map_err(|e| format!("Could not decode attachment: {e}"))
}

fn extract_attachment_text(att: &AskAttachmentInput, bytes: &[u8]) -> Result<String, String> {
    let name = att.name.to_lowercase();
    let mime = att.mime.to_lowercase();
    let is_pdf = att.kind == "pdf" || mime == "application/pdf" || name.ends_with(".pdf");
    if is_pdf {
        let text = pdf_extract::extract_text_from_mem(bytes)
            .map_err(|e| format!("Could not read PDF '{}': {e}", att.name))?;
        return Ok(text.trim().to_string());
    }
    // Treat as text (txt/md/json/csv/etc.)
    let text = String::from_utf8_lossy(bytes).to_string();
    Ok(text.trim().to_string())
}

#[tauri::command]
async fn ask_question(
    app: AppHandle,
    state: State<'_, Shared>,
    question: String,
    attachments: Option<Vec<AskAttachmentInput>>,
) -> Result<AnswerResult, String> {
    let q = question.trim().to_string();
    let attachments = attachments.unwrap_or_default();
    if q.is_empty() && attachments.is_empty() {
        return Err("Type a question or attach something first.".into());
    }

    if attachments.len() > 4 {
        return Err("You can attach up to 4 files at a time.".into());
    }

    let mut images: Vec<ImagePart> = Vec::new();
    let mut text_parts: Vec<String> = Vec::new();
    let mut attachment_labels: Vec<String> = Vec::new();

    for att in &attachments {
        let bytes = decode_base64_bytes(&att.data_base64)?;
        if bytes.is_empty() {
            continue;
        }
        // basic size guard (8 MB per attachment)
        if bytes.len() > 8 * 1024 * 1024 {
            return Err(format!("'{}' is too large (max 8 MB).", att.name));
        }
        attachment_labels.push(att.name.clone());

        let is_image = att.kind == "image" || att.mime.to_lowercase().starts_with("image/");
        if is_image {
            let mime = if att.mime.trim().is_empty() { "image/png".to_string() } else { att.mime.clone() };
            images.push(ImagePart { mime, data_base64: att.data_base64.trim().to_string() });
        } else {
            let extracted = extract_attachment_text(att, &bytes)?;
            if !extracted.is_empty() {
                // Cap each attachment's text to avoid giant prompts.
                let mut clipped = extracted.chars().take(12000).collect::<String>();
                if extracted.chars().count() > 12000 {
                    clipped.push_str("\n\n[Attachment truncated for length]");
                }
                text_parts.push(format!("--- {} ---\n{}", att.name, clipped));
            } else {
                text_parts.push(format!("--- {} ---\n(No readable text extracted)", att.name));
            }
        }
    }

    let attachment_text = if text_parts.is_empty() { None } else { Some(text_parts.join("\n\n")) };
    let display_question = if q.is_empty() {
        if attachment_labels.is_empty() {
            "Attached content".to_string()
        } else {
            format!("Please analyze the attached file(s): {}", attachment_labels.join(", "))
        }
    } else {
        q.clone()
    };

    let inner = state.0.clone();
    let inner2 = inner.clone();
    let app2 = app.clone();
    let question_for_store = if attachment_labels.is_empty() {
        display_question.clone()
    } else {
        format!("{} [attachments: {}]", display_question, attachment_labels.join(", "))
    };

    let entry = tauri::async_runtime::spawn_blocking(move || {
        let q_store = question_for_store.trim().to_string();
        if q_store.is_empty() {
            return Err("Question is empty.".into());
        }
        let (seq, epoch, snapshot) = {
            let mut data = inner.data.lock().map_err(|e| e.to_string())?;
            let (seq, epoch) = record_session_turn(&mut data, context::KIND_TYPED, &q_store, true);
            (seq, epoch, data.clone())
        };
        let (answer, source) = answer_question_with_input(&snapshot, &display_question, Some(seq), attachment_text.as_deref(), &images);
        let millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let entry = QaEntry {
            id: format!("{millis}-{}", q_store.len()),
            question: q_store,
            answer: answer.clone(),
            source: source.clone(),
            created_at: Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
        };
        {
            let mut data = inner.data.lock().map_err(|e| e.to_string())?;
            let _ = attach_turn_answer(&mut data, seq, epoch, &answer, &source);
            data.history.insert(0, entry.clone());
            data.history.truncate(200);
            persist(&app2, &data);
        }
        Ok::<QaEntry, String>(entry)
    })
    .await
    .map_err(|e| format!("Ask task failed: {e}"))??;

    reapply_click_through_after_answer(&app, &inner2);
    let _ = app.emit("copilot-answer", entry.clone());
    Ok(AnswerResult {
        answer: entry.answer,
        source: entry.source,
        question: entry.question,
    })
}

#[tauri::command]
async fn generate_answer(
    app: AppHandle,
    state: State<'_, Shared>,
    question: String,
) -> Result<AnswerResult, String> {
    if question.trim().is_empty() {
        return Err("Type or dictate a question first.".into());
    }
    let inner = state.0.clone();
    let inner2 = inner.clone();
    let app2 = app.clone();
    let q = question.clone();
    let entry = tauri::async_runtime::spawn_blocking(move || generate_and_store(&inner, &app2, &q, None))
        .await
        .map_err(|e| format!("Answer task failed: {e}"))??;
    reapply_click_through_after_answer(&app, &inner2);
    let _ = app.emit("copilot-answer", entry.clone());
    Ok(AnswerResult {
        answer: entry.answer,
        source: entry.source,
        question: entry.question,
    })
}

// ---------------------------------------------------------------------------
// Pinned Questions commands
// ---------------------------------------------------------------------------

fn emit_pinned_questions_changed(app: &AppHandle, questions: &[pinned::PinnedQuestion]) {
    let _ = app.emit(
        "pinned-questions-changed",
        serde_json::json!({ "questions": questions }),
    );
}

#[tauri::command]
fn get_pinned_questions(state: State<'_, Shared>) -> Vec<pinned::PinnedQuestion> {
    state
        .0
        .data
        .lock()
        .map(|d| d.pinned_questions.clone())
        .unwrap_or_default()
}

#[tauri::command]
fn save_pinned_question(
    app: AppHandle,
    state: State<'_, Shared>,
    question: pinned::PinnedQuestion,
) -> Result<Vec<pinned::PinnedQuestion>, String> {
    let next = {
        let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let next = pinned::upsert_pinned(&data.pinned_questions, question, seed)?;
        data.pinned_questions = next.clone();
        persist(&app, &data);
        next
    };
    emit_pinned_questions_changed(&app, &next);
    Ok(next)
}

#[tauri::command]
fn delete_pinned_question(
    app: AppHandle,
    state: State<'_, Shared>,
    id: String,
) -> Result<Vec<pinned::PinnedQuestion>, String> {
    let next = {
        let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
        let next = pinned::delete_pinned(&data.pinned_questions, &id);
        data.pinned_questions = next.clone();
        persist(&app, &data);
        next
    };
    emit_pinned_questions_changed(&app, &next);
    Ok(next)
}

#[tauri::command]
fn reorder_pinned_questions(
    app: AppHandle,
    state: State<'_, Shared>,
    ids: Vec<String>,
) -> Result<Vec<pinned::PinnedQuestion>, String> {
    let next = {
        let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
        let next = pinned::reorder_pinned(&data.pinned_questions, &ids)?;
        data.pinned_questions = next.clone();
        persist(&app, &data);
        next
    };
    emit_pinned_questions_changed(&app, &next);
    Ok(next)
}

#[tauri::command]
async fn generate_pinned_answer(
    state: State<'_, Shared>,
    question: String,
) -> Result<pinned::PinnedAnswerDraft, String> {
    let q = question.split_whitespace().collect::<Vec<_>>().join(" ");
    if q.is_empty() {
        return Err("Write a question first.".into());
    }
    if q.chars().count() > pinned::MAX_PINNED_QUESTION_CHARS {
        return Err(format!(
            "Keep the question under {} characters.",
            pinned::MAX_PINNED_QUESTION_CHARS
        ));
    }
    let snapshot = {
        let data = state.0.data.lock().map_err(|e| e.to_string())?;
        data.clone()
    };
    tauri::async_runtime::spawn_blocking(move || {
        generate_pinned_answer_blocking(&snapshot, &q)
    })
    .await
    .map_err(|e| format!("Pinned answer task failed: {e}"))?
}

#[tauri::command]
fn get_history(state: State<'_, Shared>) -> Vec<QaEntry> {
    state
        .0
        .data
        .lock()
        .map(|d| d.history.clone())
        .unwrap_or_default()
}

#[tauri::command]
fn clear_history(app: AppHandle, state: State<'_, Shared>) -> Result<(), String> {
    let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
    data.history.clear();
    persist(&app, &data);
    Ok(())
}

#[tauri::command]
fn get_modes(state: State<'_, Shared>) -> Vec<Mode> {
    state
        .0
        .data
        .lock()
        .map(|d| d.modes.clone())
        .unwrap_or_else(|_| default_modes())
}

/// Save the full (ordered) mode list. If the active overlay mode was deleted
/// or hidden, fall back to the first visible mode and sync the overlay.
#[tauri::command]
fn save_modes(
    app: AppHandle,
    state: State<'_, Shared>,
    modes: Vec<Mode>,
) -> Result<Vec<Mode>, String> {
    let normalized = validate_modes(modes)?;
    let saved = {
        let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
        data.modes = normalized;
        let current = data.settings.overlay_mode.clone();
        if !data.modes.iter().any(|m| m.id == current && m.visible) {
            data.settings.overlay_mode = normalize_overlay_mode(&data.modes, &current);
        }
        let saved = data.modes.clone();
        persist(&app, &data);
        saved
    };
    let _ = app.emit("modes-changed", serde_json::json!({ "modes": saved }));
    emit_overlay_settings(&app, &state);
    Ok(saved)
}

#[tauri::command]
fn get_shortcuts(state: State<'_, Shared>) -> Shortcuts {
    state
        .0
        .data
        .lock()
        .map(|d| d.shortcuts.clone())
        .unwrap_or_default()
}

#[tauri::command]
fn save_shortcuts(
    app: AppHandle,
    state: State<'_, Shared>,
    shortcuts: Shortcuts,
) -> Result<Shortcuts, String> {
    let next = canonicalize_shortcuts(&shortcuts)?;
    // Register with the OS first; register_shortcuts restores the previous
    // bindings if any new combo is rejected (reserved / owned by another app).
    register_shortcuts(&app, &state.0, &next)?;
    {
        let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
        data.shortcuts = next.clone();
        persist(&app, &data);
    }
    let _ = app.emit(
        "shortcuts-changed",
        serde_json::json!({ "shortcuts": next.clone() }),
    );
    Ok(next)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionContextPreview {
    pub session_started_at: String,
    pub total_turns: usize,
    pub included_turns: usize,
    pub omitted_turns: usize,
    pub text: String,
    pub enabled: bool,
    pub budget: String,
    pub budget_label: String,
    pub budget_chars: usize,
}

#[tauri::command]
fn get_session_context(state: State<'_, Shared>) -> SessionContextPreview {
    let data = match state.0.data.lock() {
        Ok(d) => d.clone(),
        Err(_) => return SessionContextPreview {
            session_started_at: String::new(),
            total_turns: 0,
            included_turns: 0,
            omitted_turns: 0,
            text: String::new(),
            enabled: true,
            budget: "balanced".into(),
            budget_label: "Balanced".into(),
            budget_chars: context::BUDGET_BALANCED,
        },
    };
    let options = context_options(&data.settings);
    let bundle = context::build_context(&data.session_turns, None, &options);
    SessionContextPreview {
        session_started_at: data.session_started_at.clone(),
        total_turns: data.session_turns.len(),
        included_turns: bundle.included_turns,
        omitted_turns: bundle.omitted_turns,
        text: bundle.text,
        enabled: options.enabled,
        budget_label: context::budget_label(&options.budget).into(),
        budget_chars: context::budget_chars(&options.budget),
        budget: options.budget,
    }
}

#[tauri::command]
fn get_transcript(state: State<'_, Shared>) -> Vec<TranscriptEntry> {
    state
        .0
        .data
        .lock()
        .map(|d| d.transcript.clone())
        .unwrap_or_default()
}

#[tauri::command]
fn clear_transcript(app: AppHandle, state: State<'_, Shared>) -> Result<(), String> {
    {
        let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
        data.transcript.clear();
        data.session_turns.clear();
        data.turn_seq = 0;
        data.session_epoch = data.session_epoch.wrapping_add(1);
        data.session_started_at = Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
    }
    let _ = app.emit("transcript-cleared", serde_json::json!({}));
    Ok(())
}

fn overlay_window(app: &AppHandle) -> Option<WebviewWindow> {
    app.get_webview_window("overlay")
}

fn effective_click_through(data: &Data) -> bool {
    data.settings.click_through && !data.overlay_mouse_override && !data.overlay_mouse_lease
}

/// Layout snapshot sent to the overlay webview. Widths are logical CSS pixels.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OverlayLayout {
    pub wing_open: bool,
    pub right_open: bool,
    /// "outer" (window = wing + card, card right edge fixed) or "inward"
    /// (no native resize; wing is an inward drawer over the left of the card).
    pub placement: String,
    pub wing_width: f64,
    pub right_width: f64,
    pub card_width: f64,
    pub card_height: f64,
    pub collapsed: bool,
    pub preset: String,
    /// Native window origin (physical px) after this layout was applied. The
    /// overlay uses it to suppress `onMoved` saves for programmatic moves.
    pub origin_x: i32,
    pub origin_y: i32,
}

impl Default for OverlayLayout {
    fn default() -> Self {
        Self {
            wing_open: false,
            right_open: false,
            placement: "outer".into(),
            wing_width: 0.0,
            right_width: 0.0,
            card_width: 540.0,
            card_height: 330.0,
            collapsed: false,
            preset: "m".into(),
            origin_x: 0,
            origin_y: 0,
        }
    }
}

struct WindowMetrics {
    monitors: Vec<geometry::MonitorInfo>,
    primary: Option<geometry::WorkArea>,
    fallback_scale: f64,
    os_maximized: bool,
}

fn overlay_metrics(win: &WebviewWindow) -> WindowMetrics {
    let scale = win.scale_factor().unwrap_or(1.0);
    let fallback_scale = if scale > 0.1 { scale } else { 1.0 };
    let monitors: Vec<geometry::MonitorInfo> = win
        .available_monitors()
        .unwrap_or_default()
        .iter()
        .map(|m| {
            let wa = m.work_area();
            let ms = m.scale_factor();
            geometry::MonitorInfo {
                work: (wa.position.x, wa.position.y, wa.size.width, wa.size.height),
                scale: if ms > 0.1 { ms } else { fallback_scale },
            }
        })
        .collect();
    let primary = win.primary_monitor().ok().flatten().map(|m| {
        let wa = m.work_area();
        (wa.position.x, wa.position.y, wa.size.width, wa.size.height)
    });
    WindowMetrics {
        monitors,
        primary,
        fallback_scale,
        os_maximized: win.is_maximized().unwrap_or(false),
    }
}

fn layout_request_for(
    data: &Data,
    metrics: &WindowMetrics,
    current_pos: (i32, i32),
) -> geometry::LayoutRequest {
    let anchor = data
        .overlay_anchor
        .or_else(|| match (data.settings.overlay_x, data.settings.overlay_y) {
            (Some(x), Some(y)) => Some((x, y)),
            _ => None,
        })
        .unwrap_or(current_pos);
    geometry::LayoutRequest {
        preset: data.settings.overlay_size.clone(),
        collapsed: data.overlay_collapsed,
        wing_open: data.overlay_wing_open,
        right_open: data.overlay_right_open,
        os_maximized: metrics.os_maximized,
        anchor,
        monitors: metrics.monitors.clone(),
        primary: metrics.primary,
        fallback_scale: metrics.fallback_scale,
    }
}

fn preview_geometry(
    data: &Data,
    metrics: &WindowMetrics,
    current_pos: (i32, i32),
) -> geometry::ComputedGeometry {
    geometry::compute_layout(&layout_request_for(data, metrics, current_pos))
}

fn layout_snapshot(data: &Data, geom: &geometry::ComputedGeometry) -> OverlayLayout {
    OverlayLayout {
        wing_open: data.overlay_wing_open && !data.overlay_collapsed,
        right_open: data.overlay_right_open && !data.overlay_collapsed,
        placement: geom.placement.as_str().to_string(),
        wing_width: geom.wing_w,
        right_width: geom.right_w,
        card_width: geom.card_w,
        card_height: geom.card_h,
        collapsed: data.overlay_collapsed,
        preset: data.settings.overlay_size.clone(),
        origin_x: geom.window_rect.0,
        origin_y: geom.window_rect.1,
    }
}

fn animate_window_rect(win: &tauri::WebviewWindow, from: (i32, i32, u32, u32), to: (i32, i32, u32, u32)) {
    if from == to {
        return;
    }
    // Animate only the wing expand/shrink case: same top/height and same right edge.
    // Everything else (collapse, preset change, monitor clamp) snaps atomically.
    let same_h = from.3 == to.3;
    let same_y = from.1 == to.1;
    let from_right = from.0 as i64 + from.2 as i64;
    let to_right = to.0 as i64 + to.2 as i64;
    let same_right_edge = (from_right - to_right).abs() <= 2;
    let width_changed = from.2 != to.2 || from.0 != to.0;
    if !(same_h && same_y && same_right_edge && width_changed) {
        let _ = win.set_size(tauri::PhysicalSize::new(to.2.max(1), to.3.max(1)));
        let _ = win.set_position(tauri::PhysicalPosition::new(to.0, to.1));
        return;
    }

    let duration = std::time::Duration::from_millis(180);
    let start = std::time::Instant::now();
    let frame = std::time::Duration::from_millis(16);
    loop {
        let elapsed = start.elapsed();
        let t = if duration.is_zero() {
            1.0
        } else {
            (elapsed.as_secs_f64() / duration.as_secs_f64()).min(1.0)
        };
        // Ease-out cubic: fast start, smooth settle (Apple-like).
        let e = 1.0 - (1.0 - t).powi(3);
        let x = from.0 as f64 + (to.0 as f64 - from.0 as f64) * e;
        let w = from.2 as f64 + (to.2 as f64 - from.2 as f64) * e;
        let xi = x.round() as i32;
        let wi = (w.round() as i32).max(1) as u32;
        let _ = win.set_size(tauri::PhysicalSize::new(wi, to.3.max(1)));
        let _ = win.set_position(tauri::PhysicalPosition::new(xi, to.1));
        if t >= 1.0 {
            break;
        }
        std::thread::sleep(frame);
    }
    // Ensure exact final rect.
    let _ = win.set_size(tauri::PhysicalSize::new(to.2.max(1), to.3.max(1)));
    let _ = win.set_position(tauri::PhysicalPosition::new(to.0, to.1));
}

/// Compute the unified layout, apply the native window size/position
/// (animated for wing expand/shrink), keep the runtime anchor / derived
/// card anchor in sync, re-apply click-through, and emit `overlay-geometry`.
/// Programmatic moves are recorded so their `onMoved` events are not saved as
/// a new anchor.
fn apply_overlay_layout(app: &AppHandle, inner: &Arc<InnerState>) -> Option<OverlayLayout> {
    let win = overlay_window(app)?;
    let metrics = overlay_metrics(&win);
    let current_pos = win
        .outer_position()
        .map(|p| (p.x, p.y))
        .unwrap_or((40, 40));
    let (layout, geom) = {
        let mut data = match inner.data.lock() {
            Ok(d) => d,
            Err(_) => return None,
        };
        if data.overlay_collapsed {
            data.overlay_wing_open = false;
            data.overlay_mouse_lease = false;
            data.overlay_right_open = false;
        }
        let geom = preview_geometry(&data, &metrics, current_pos);
        let saved_before = (data.settings.overlay_x, data.settings.overlay_y);
        data.overlay_anchor = Some(geom.anchor);
        data.overlay_applied_wing_offset = geom.wing_offset;
        data.overlay_last_programmatic_origin = Some((geom.window_rect.0, geom.window_rect.1));
        // Persist a corrected saved anchor once (display change / edge clamp).
        if let (Some(ox), Some(oy)) = saved_before {
            if ox != geom.anchor.0 || oy != geom.anchor.1 {
                data.settings.overlay_x = Some(geom.anchor.0);
                data.settings.overlay_y = Some(geom.anchor.1);
                persist(app, &data);
            }
        }
        let layout = layout_snapshot(&data, &geom);
        (layout, geom)
    };
    let (x, y, w, h) = geom.window_rect;
    let current_size = win.outer_size().ok().map(|s| (s.width, s.height));
    let from = current_size
        .map(|(cw, ch)| (current_pos.0, current_pos.1, cw, ch))
        .unwrap_or((x, y, w, h));
    let visible = win.is_visible().unwrap_or(false);
    if visible {
        animate_window_rect(&win, from, (x, y, w, h));
    } else {
        let _ = win.set_size(tauri::PhysicalSize::new(w.max(1), h.max(1)));
        let _ = win.set_position(tauri::PhysicalPosition::new(x, y));
    }
    let ignore = inner
        .data
        .lock()
        .map(|d| effective_click_through(&d))
        .unwrap_or(false);
    let _ = win.set_ignore_cursor_events(ignore);
    let _ = app.emit("overlay-geometry", layout.clone());
    Some(layout)
}

/// Physical-pixel rectangle `(x, y, width, height)` used for monitor work
/// areas while clamping the overlay position.
type WorkAreaRect = (i32, i32, u32, u32);

fn intersect_area(a: WorkAreaRect, b: WorkAreaRect) -> i64 {
    let ax2 = a.0 as i64 + a.2 as i64;
    let ay2 = a.1 as i64 + a.3 as i64;
    let bx2 = b.0 as i64 + b.2 as i64;
    let by2 = b.1 as i64 + b.3 as i64;
    let w = (ax2.min(bx2) - (a.0 as i64).max(b.0 as i64)).max(0);
    let h = (ay2.min(by2) - (a.1 as i64).max(b.1 as i64)).max(0);
    w * h
}

/// Clamp an overlay position (physical pixels) so the window fits entirely
/// inside a monitor work area. Picks the work area the saved window rectangle
/// overlaps most; if it overlaps none (e.g. the position came from a larger
/// or disconnected display), falls back to the primary monitor. Returns
/// `None` only when there is no saved position (keep the configured default).
#[allow(dead_code)]
fn clamp_overlay_position(
    saved: Option<(i32, i32)>,
    win_w: u32,
    win_h: u32,
    work_areas: &[WorkAreaRect],
    primary: Option<WorkAreaRect>,
) -> Option<(i32, i32)> {
    let (sx, sy) = saved?;
    let win_w = win_w.max(1);
    let win_h = win_h.max(1);
    let win_rect = (sx, sy, win_w, win_h);
    let chosen = work_areas
        .iter()
        .copied()
        .filter(|area| intersect_area(win_rect, *area) > 0)
        .max_by_key(|area| intersect_area(win_rect, *area))
        .or(primary)
        .or_else(|| work_areas.first().copied());
    let Some(area) = chosen else {
        // No monitor information (rare/headless): return a safe on-screen
        // default instead of leaving the overlay off-screen.
        return Some((40, 40));
    };
    let min_x = area.0 as i64;
    let min_y = area.1 as i64;
    let max_x = min_x + (area.2 as i64 - win_w as i64).max(0);
    let max_y = min_y + (area.3 as i64 - win_h as i64).max(0);
    let x = (sx as i64).clamp(min_x, max_x) as i32;
    let y = (sy as i64).clamp(min_y, max_y) as i32;
    Some((x, y))
}

/// Before showing: close any lingering wing/right panel, restore the card
/// anchor (physical px, clamped into a visible monitor work area) and
/// temporarily re-enable the mouse even if click-through is on (until the next
/// answer arrives), so the overlay can always be dragged/closed right after
/// the toggle shortcut.
fn prepare_overlay_show(app: &AppHandle, inner: &Arc<InnerState>) {
    {
        let mut data = match inner.data.lock() {
            Ok(d) => d,
            Err(_) => return,
        };
        if data.settings.click_through {
            data.overlay_mouse_override = true;
        }
        data.overlay_wing_open = false;
        data.overlay_mouse_lease = false;
        data.overlay_right_open = false;
    }
    if let Some(win) = overlay_window(app) {
        let _ = apply_overlay_layout(app, inner);
        let _ = win.set_ignore_cursor_events(false);
    }
    let st = app.state::<Shared>();
    emit_overlay_settings(app, &st);
    emit_stt_availability(app, inner);
    // Re-sync listening/pause state (the one-time events may predate this show).
    let (listening, paused) = inner
        .data
        .lock()
        .map(|d| (d.is_listening, d.is_paused))
        .unwrap_or((false, false));
    let _ = app.emit("listening-changed", listening);
    let _ = app.emit("paused-changed", paused);
    // Re-assert capture visibility right before showing (covers startup
    // ordering and any DWM reset).
    if let Err(e) = apply_capture_privacy(app, &st) {
        eprintln!("[loki] capture privacy before overlay show: {e}");
    }
}

/// After an answer is delivered, re-apply click-through if it was
/// temporarily overridden when the overlay was shown.
fn reapply_click_through_after_answer(app: &AppHandle, inner: &Arc<InnerState>) {
    let click_through = {
        let mut data = match inner.data.lock() {
            Ok(d) => d,
            Err(_) => return,
        };
        if !data.overlay_mouse_override {
            return;
        }
        data.overlay_mouse_override = false;
        effective_click_through(&data)
    };
    if let Some(win) = overlay_window(app) {
        let _ = win.set_ignore_cursor_events(click_through);
    }
    let st = app.state::<Shared>();
    emit_overlay_settings(app, &st);
}

fn overlay_settings_payload(data: &Data) -> serde_json::Value {
    serde_json::json!({
        "opacity": data.settings.overlay_opacity,
        "preset": data.settings.overlay_preset,
        "click_through": effective_click_through(data),
        "always_on_top": data.settings.always_on_top,
        "mode": data.settings.overlay_mode,
        "size": data.settings.overlay_size,
        "default_view": data.settings.overlay_default_view,
        "audio_source": data.settings.audio_source,
    })
}

fn emit_overlay_settings_inner(app: &AppHandle, inner: &Arc<InnerState>) {
    if let Ok(data) = inner.data.lock() {
        let _ = app.emit("overlay-settings", overlay_settings_payload(&data));
    }
}

fn emit_overlay_settings(app: &AppHandle, state: &State<'_, Shared>) {
    emit_overlay_settings_inner(app, &state.0);
}

fn apply_overlay_flags(app: &AppHandle, state: &State<'_, Shared>) {
    if let (Some(win), Ok(data)) = (overlay_window(app), state.0.data.lock()) {
        let _ = win.set_always_on_top(data.settings.always_on_top);
        let _ = win.set_ignore_cursor_events(effective_click_through(&data));
    }
}

/// Exclude (or re-include) a top-level window from screenshots, screen
/// recordings and screen shares via the documented Win32 display-affinity
/// API. `WDA_EXCLUDEFROMCAPTURE` (Windows 10 2004+) makes the window
/// disappear from capture while staying visible on the local screen; older
/// builds fall back to `WDA_MONITOR` (window renders black in captures).
#[cfg(windows)]
fn set_window_capture_hidden(win: &WebviewWindow, hidden: bool) -> Result<(), String> {
    #[link(name = "user32")]
    extern "system" {
        fn SetWindowDisplayAffinity(hwnd: *mut std::ffi::c_void, affinity: u32) -> i32;
    }
    const WDA_NONE: u32 = 0x0000_0000;
    const WDA_MONITOR: u32 = 0x0000_0001;
    const WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;

    let hwnd = win
        .hwnd()
        .map_err(|e| format!("window handle unavailable: {e}"))?;
    let raw = hwnd.0 as *mut std::ffi::c_void;
    if !hidden {
        let ok = unsafe { SetWindowDisplayAffinity(raw, WDA_NONE) };
        if ok == 0 {
            return Err(format!(
                "Could not show this window in captures: {}",
                std::io::Error::last_os_error()
            ));
        }
        return Ok(());
    }
    let ok = unsafe { SetWindowDisplayAffinity(raw, WDA_EXCLUDEFROMCAPTURE) };
    if ok != 0 {
        return Ok(());
    }
    let first_err = std::io::Error::last_os_error();
    // Windows 10 builds before 2004 do not know WDA_EXCLUDEFROMCAPTURE.
    let ok = unsafe { SetWindowDisplayAffinity(raw, WDA_MONITOR) };
    if ok != 0 {
        return Ok(());
    }
    Err(format!(
        "Windows refused to hide this window from capture ({first_err}). Requires Windows 10 version 2004 or newer."
    ))
}

#[cfg(not(windows))]
fn set_window_capture_hidden(_win: &WebviewWindow, _hidden: bool) -> Result<(), String> {
    Err("Hiding windows from screen capture is only supported on Windows.".into())
}

/// Apply the saved screenshot / screen-share visibility to both windows.
fn apply_capture_privacy(app: &AppHandle, state: &State<'_, Shared>) -> Result<(), String> {
    let (hide_main, hide_overlay) = match state.0.data.lock() {
        Ok(d) => (
            d.settings.hide_main_from_capture,
            d.settings.hide_overlay_from_capture,
        ),
        Err(e) => return Err(e.to_string()),
    };
    let mut errors: Vec<String> = Vec::new();
    if let Some(win) = app.get_webview_window("main") {
        if let Err(e) = set_window_capture_hidden(&win, hide_main) {
            errors.push(format!("main window: {e}"));
        }
    }
    if let Some(win) = overlay_window(app) {
        if let Err(e) = set_window_capture_hidden(&win, hide_overlay) {
            errors.push(format!("overlay: {e}"));
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("; "))
    }
}

/// Two independent settings: hide the dashboard and/or hide the overlay in
/// screenshots and screen sharing. Shown (false) is the default.
#[tauri::command]
fn set_capture_privacy(
    app: AppHandle,
    state: State<'_, Shared>,
    hide_main: bool,
    hide_overlay: bool,
) -> Result<(), String> {
    let prev = {
        let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
        let prev = (
            data.settings.hide_main_from_capture,
            data.settings.hide_overlay_from_capture,
        );
        data.settings.hide_main_from_capture = hide_main;
        data.settings.hide_overlay_from_capture = hide_overlay;
        prev
    };
    if let Err(e) = apply_capture_privacy(&app, &state) {
        // Roll back so the saved settings always match what Windows allows.
        if let Ok(mut data) = state.0.data.lock() {
            data.settings.hide_main_from_capture = prev.0;
            data.settings.hide_overlay_from_capture = prev.1;
            persist(&app, &data);
        }
        let _ = apply_capture_privacy(&app, &state);
        return Err(e);
    }
    if let Ok(data) = state.0.data.lock() {
        persist(&app, &data);
    }
    Ok(())
}

#[tauri::command]
fn set_overlay_opacity(
    app: AppHandle,
    state: State<'_, Shared>,
    opacity: u8,
    preset: String,
) -> Result<(), String> {
    let value = opacity.clamp(MIN_OVERLAY_OPACITY, 100);
    let resolved = if preset == "custom" {
        opacity_preset(value).to_string()
    } else if preset_opacity(&preset).is_some() {
        preset.clone()
    } else {
        "custom".to_string()
    };
    {
        let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
        data.settings.overlay_opacity = value;
        data.settings.overlay_preset = resolved;
        persist(&app, &data);
    }
    emit_overlay_settings(&app, &state);
    Ok(())
}

#[tauri::command]
fn set_overlay_flags(
    app: AppHandle,
    state: State<'_, Shared>,
    always_on_top: bool,
    click_through: bool,
) -> Result<(), String> {
    {
        let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
        data.settings.always_on_top = always_on_top;
        data.settings.click_through = click_through;
        persist(&app, &data);
    }
    apply_overlay_flags(&app, &state);
    emit_overlay_settings(&app, &state);
    Ok(())
}

/// Open/close the Pinned Questions wing. In outer placement the native window
/// expands left; in Full/maximized placement it only changes the inward drawer.
/// Acquires/releases the wing's mouse lease while composing with
/// `overlay_mouse_override`.
#[tauri::command]
fn set_overlay_wing(
    app: AppHandle,
    state: State<'_, Shared>,
    open: bool,
) -> Result<OverlayLayout, String> {
    let win = overlay_window(&app).ok_or("Overlay window not found")?;
    let metrics = overlay_metrics(&win);
    let current_pos = win
        .outer_position()
        .map(|p| (p.x, p.y))
        .unwrap_or((40, 40));
    {
        let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
        if open {
            if data.overlay_collapsed {
                data.overlay_wing_open = false;
                data.overlay_mouse_lease = false;
            } else {
                data.overlay_wing_open = true;
                data.overlay_mouse_lease = true;
            }
        } else {
            data.overlay_wing_open = false;
            data.overlay_mouse_lease = false;
        }
    }
    let layout = apply_overlay_layout(&app, &state.0).ok_or("Overlay window not found")?;
    emit_overlay_settings_inner(&app, &state.0);
    Ok(layout)
}

/// Notify the layout controller whether the pinned right transcript panel is
/// open. Hover-peek never calls this and therefore never changes geometry.
#[tauri::command]
fn set_overlay_right_panel(
    app: AppHandle,
    state: State<'_, Shared>,
    open: bool,
) -> Result<OverlayLayout, String> {
    let win = overlay_window(&app).ok_or("Overlay window not found")?;
    let metrics = overlay_metrics(&win);
    let current_pos = win
        .outer_position()
        .map(|p| (p.x, p.y))
        .unwrap_or((40, 40));
    {
        let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
        if open {
            if data.overlay_collapsed {
                data.overlay_right_open = false;
            } else {
                data.overlay_right_open = true;
            }
        } else {
            data.overlay_right_open = false;
        }
    }
    let layout = apply_overlay_layout(&app, &state.0).ok_or("Overlay window not found")?;
    emit_overlay_settings_inner(&app, &state.0);
    Ok(layout)
}

#[tauri::command]
fn set_overlay_collapsed(
    app: AppHandle,
    state: State<'_, Shared>,
    collapsed: bool,
) -> Result<OverlayLayout, String> {
    {
        let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
        data.overlay_collapsed = collapsed;
        if collapsed {
            data.overlay_wing_open = false;
            data.overlay_mouse_lease = false;
            data.overlay_right_open = false;
        }
    }
    let layout = apply_overlay_layout(&app, &state.0).ok_or("Overlay window not found")?;
    emit_overlay_settings_inner(&app, &state.0);
    Ok(layout)
}

#[tauri::command]
fn get_overlay_layout(app: AppHandle, state: State<'_, Shared>) -> OverlayLayout {
    let Some(win) = overlay_window(&app) else {
        return OverlayLayout::default();
    };
    let metrics = overlay_metrics(&win);
    let current_pos = win
        .outer_position()
        .map(|p| (p.x, p.y))
        .unwrap_or((40, 40));
    let Ok(data) = state.0.data.lock() else {
        return OverlayLayout::default();
    };
    let geom = preview_geometry(&data, &metrics, current_pos);
    layout_snapshot(&data, &geom)
}

/// Recompute and apply the unified layout (used when the overlay webview
/// boots or needs to re-sync after a display/preset change).
#[tauri::command]
fn sync_overlay_layout(app: AppHandle, state: State<'_, Shared>) -> Result<OverlayLayout, String> {
    apply_overlay_layout(&app, &state.0).ok_or_else(|| "Overlay window not found".into())
}

fn hide_overlay_with(app: &AppHandle, inner: &Arc<InnerState>) -> Result<(), String> {
    let win = overlay_window(app).ok_or("Overlay window not found")?;
    // Capture a drag whose debounced position save has not arrived yet.
    let pos = win.outer_position().ok().map(|p| (p.x, p.y));
    {
        let mut data = inner.data.lock().map_err(|e| e.to_string())?;
        if let Some((x, y)) = pos {
            if data.overlay_last_programmatic_origin != Some((x, y)) {
                let anchor = (x + data.overlay_applied_wing_offset, y);
                if data.overlay_anchor != Some(anchor) {
                    data.overlay_anchor = Some(anchor);
                    data.settings.overlay_x = Some(anchor.0);
                    data.settings.overlay_y = Some(anchor.1);
                    data.overlay_last_programmatic_origin = None;
                    persist(app, &data);
                }
            }
        }
        data.overlay_wing_open = false;
        data.overlay_mouse_lease = false;
        data.overlay_right_open = false;
    }
    // Hide first: `prepare_overlay_show` restores the collapsed card geometry
    // before the next show, so the window never flashes resized.
    win.hide().map_err(|e| e.to_string())?;
    emit_overlay_settings_inner(app, inner);
    Ok(())
}

#[tauri::command]
fn hide_overlay(app: AppHandle, state: State<'_, Shared>) -> Result<(), String> {
    hide_overlay_with(&app, &state.0)
}

/// Persist the copilot card anchor. The overlay reports its native window
/// origin (physical pixels) from `onMoved`; while the outer wing is open that
/// origin is the wing's left edge, so the applied wing offset is added back to
/// recover the card anchor. Programmatic geometry events are ignored.
#[tauri::command]
fn save_overlay_position(
    app: AppHandle,
    state: State<'_, Shared>,
    x: i32,
    y: i32,
) -> Result<(), String> {
    let mut data = state.0.data.lock().map_err(|e| e.to_string())?;
    if data.overlay_last_programmatic_origin == Some((x, y)) {
        return Ok(());
    }
    let anchor = (x + data.overlay_applied_wing_offset, y);
    if data.overlay_anchor == Some(anchor)
        && data.settings.overlay_x == Some(anchor.0)
        && data.settings.overlay_y == Some(anchor.1)
    {
        data.overlay_last_programmatic_origin = None;
        return Ok(());
    }
    data.overlay_anchor = Some(anchor);
    data.settings.overlay_x = Some(anchor.0);
    data.settings.overlay_y = Some(anchor.1);
    data.overlay_last_programmatic_origin = None;
    persist(&app, &data);
    Ok(())
}

fn toggle_overlay_with(app: &AppHandle) -> Result<bool, String> {
    let win = overlay_window(app).ok_or("Overlay window not found")?;
    let visible = win.is_visible().map_err(|e| e.to_string())?;
    if visible {
        let st = app.state::<Shared>();
        hide_overlay_with(app, &st.0)?;
        Ok(false)
    } else {
        let st = app.state::<Shared>();
        prepare_overlay_show(app, &st.0);
        win.show().map_err(|e| e.to_string())?;
        let _ = win.set_focus();
        Ok(true)
    }
}

fn emit_loki_toast(app: &AppHandle, message: impl Into<String>, error: bool) {
    let message = message.into();
    if error {
        // The dashboard already renders copilot-error as an error toast; the
        // overlay uses the structured loki-toast payload instead.
        let _ = app.emit("copilot-error", message.clone());
    }
    let _ = app.emit(
        "loki-toast",
        serde_json::json!({ "message": message, "error": error }),
    );
}

fn audio_source_start_message(source: &str) -> &'static str {
    match source {
        "mic" => "Listening to your microphone…",
        "system" => "Listening to system audio only…",
        _ => "Listening to microphone + system audio…",
    }
}

fn audio_source_title(source: &str) -> &'static str {
    match source {
        "mic" => "Microphone",
        "system" => "System audio",
        _ => "Mic + system audio",
    }
}

fn valid_audio_source(source: &str) -> bool {
    matches!(source, "mic" | "system" | "both")
}

fn shortcut_audio_source(app: &AppHandle, inner: &Arc<InnerState>, source: &str) {
    match set_audio_source_with(app, inner, source) {
        Ok(()) => emit_loki_toast(
            app,
            format!("Audio source: {}.", audio_source_title(source)),
            false,
        ),
        Err(e) => emit_loki_toast(app, e, true),
    }
}

/// Global-shortcut dispatcher: fires from the hotkey thread and updates the
/// backend state + UI events for every bound action.
fn handle_global_shortcut(app: &AppHandle, action: ShortcutAction) {
    match action {
        ShortcutAction::ToggleCopilot => match toggle_overlay_with(app) {
            Ok(visible) => {
                let _ = app.emit("overlay-toggled", serde_json::json!({ "visible": visible }));
            }
            Err(e) => eprintln!("[loki] global shortcut toggle failed: {e}"),
        },
        ShortcutAction::TogglePause => {
            let st = app.state::<Shared>();
            let inner = st.0.clone();
            match toggle_pause_with(app, &inner) {
                Ok(true) => emit_loki_toast(app, "Transcriber paused.", false),
                Ok(false) => emit_loki_toast(app, "Transcriber resumed.", false),
                Err(e) => emit_loki_toast(app, e, true),
            }
        }
        ShortcutAction::SwitchLanguage => {
            let st = app.state::<Shared>();
            let inner = st.0.clone();
            shortcut_cycle_language(app, &inner);
        }
        ShortcutAction::AudioMic
        | ShortcutAction::AudioSystem
        | ShortcutAction::AudioBoth
        | ShortcutAction::ToggleListening => {
            // Starting/stopping capture can wait for audio devices, so run it
            // off the global-hotkey callback thread to keep shortcuts snappy.
            let app = app.clone();
            std::thread::spawn(move || {
                let st = app.state::<Shared>();
                let inner = st.0.clone();
                match action {
                    ShortcutAction::AudioMic => shortcut_audio_source(&app, &inner, "mic"),
                    ShortcutAction::AudioSystem => shortcut_audio_source(&app, &inner, "system"),
                    ShortcutAction::AudioBoth => shortcut_audio_source(&app, &inner, "both"),
                    ShortcutAction::ToggleListening => {
                        let has_session = inner
                            .session
                            .lock()
                            .map(|g| g.is_some())
                            .unwrap_or(false);
                        if has_session {
                            stop_listening_with(&app, &inner);
                            emit_loki_toast(&app, "Listening stopped.", false);
                        } else {
                            let source = inner
                                .data
                                .lock()
                                .map(|d| d.settings.audio_source.clone())
                                .unwrap_or_else(|_| default_audio_source());
                            let source = if valid_audio_source(&source) {
                                source
                            } else {
                                default_audio_source()
                            };
                            match start_listening_with(&app, &inner, &source, false) {
                                Ok(()) => emit_loki_toast(
                                    &app,
                                    audio_source_start_message(&source),
                                    false,
                                ),
                                Err(e) => emit_loki_toast(&app, e, true),
                            }
                        }
                    }
                    _ => {}
                }
            });
        }
    }
}

fn shortcut_handler(
    action: ShortcutAction,
) -> impl Fn(&AppHandle, &Shortcut, ShortcutEvent) + Send + Sync + 'static {
    move |app, _shortcut, event| {
        if event.state() != ShortcutState::Pressed {
            return;
        }
        handle_global_shortcut(app, action);
    }
}

/// First-run registration: register each binding independently so one combo
/// owned by another app doesn't disable all the rest. Failures are logged and
/// remain rebindable on the Shortcuts page.
fn register_shortcuts_on_startup(app: &AppHandle, inner: &Arc<InnerState>, shortcuts: &Shortcuts) {
    let gs = app.global_shortcut();
    let mut registered: HashMap<ShortcutAction, String> = HashMap::new();
    for action in ShortcutAction::ALL {
        let combo = action.get(shortcuts).to_string();
        match gs.on_shortcut(combo.as_str(), shortcut_handler(action)) {
            Ok(()) => {
                registered.insert(action, combo);
            }
            Err(e) => eprintln!(
                "[loki] global shortcut {} ({combo}) on startup: {e}",
                action.label()
            ),
        }
    }
    if let Ok(mut g) = inner.shortcuts_registered.lock() {
        *g = registered;
    }
}

/// (Re)register all global shortcuts transactionally. On failure every newly
/// registered combo is unregistered and the previously registered bindings
/// are restored, so saving a bad combo never leaves the user without working
/// hotkeys.
fn register_shortcuts(
    app: &AppHandle,
    inner: &Arc<InnerState>,
    shortcuts: &Shortcuts,
) -> Result<(), String> {
    let gs = app.global_shortcut();
    let previous: HashMap<ShortcutAction, String> = inner
        .shortcuts_registered
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    for combo in previous.values() {
        let _ = gs.unregister(combo.as_str());
    }
    let mut registered: Vec<(ShortcutAction, String)> = Vec::new();
    for action in ShortcutAction::ALL {
        let combo = action.get(shortcuts).to_string();
        match gs.on_shortcut(combo.as_str(), shortcut_handler(action)) {
            Ok(()) => registered.push((action, combo)),
            Err(e) => {
                for (_, done) in &registered {
                    let _ = gs.unregister(done.as_str());
                }
                let mut restored: HashMap<ShortcutAction, String> = HashMap::new();
                for old_action in ShortcutAction::ALL {
                    if let Some(prev) = previous.get(&old_action) {
                        if gs
                            .on_shortcut(prev.as_str(), shortcut_handler(old_action))
                            .is_ok()
                        {
                            restored.insert(old_action, prev.clone());
                        }
                    }
                }
                if let Ok(mut g) = inner.shortcuts_registered.lock() {
                    *g = restored;
                }
                return Err(format!(
                    "Could not register {} ({combo}): {e}",
                    action.label()
                ));
            }
        }
    }
    if let Ok(mut g) = inner.shortcuts_registered.lock() {
        *g = registered.into_iter().collect();
    }
    Ok(())
}

#[tauri::command]
fn toggle_overlay(app: AppHandle) -> Result<bool, String> {
    let visible = toggle_overlay_with(&app)?;
    let _ = app.emit("overlay-toggled", serde_json::json!({ "visible": visible }));
    Ok(visible)
}

#[tauri::command]
fn show_overlay(app: AppHandle) -> Result<(), String> {
    let win = overlay_window(&app).ok_or("Overlay window not found")?;
    let st = app.state::<Shared>();
    prepare_overlay_show(&app, &st.0);
    win.show().map_err(|e| e.to_string())?;
    let _ = win.set_focus();
    Ok(())
}

fn start_listening_with(
    app: &AppHandle,
    inner: &Arc<InnerState>,
    source: &str,
    start_paused: bool,
) -> Result<(), String> {
    if !valid_audio_source(source) {
        return Err(format!("Unknown audio source: {source}"));
    }
    {
        let guard = inner.session.lock().map_err(|e| e.to_string())?;
        if guard.is_some() {
            return Err("Already listening. Stop first.".into());
        }
    }
    let stop = Arc::new(AtomicBool::new(false));
    let paused = Arc::new(AtomicBool::new(start_paused));
    let epoch = inner.epoch.fetch_add(1, Ordering::SeqCst) + 1;
    let (utt_tx, utt_rx) = mpsc::sync_channel::<WorkerMsg>(16);
    let inner_worker = inner.clone();
    let app_worker = app.clone();
    let paused_worker = paused.clone();
    let transcribe = std::thread::spawn(move || {
        run_transcription_worker(app_worker, inner_worker, epoch, utt_rx, paused_worker);
    });
    let inner_cap = inner.clone();
    let app_cap = app.clone();
    let stop_cap = stop.clone();
    let paused_cap = paused.clone();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
    let src = source.to_string();
    let capture = std::thread::spawn(move || {
        run_capture(
            app_cap, inner_cap, src, stop_cap, paused_cap, utt_tx, epoch, ready_tx,
        );
    });
    {
        let mut guard = inner.session.lock().map_err(|e| e.to_string())?;
        *guard = Some(ListeningSession {
            stop: stop.clone(),
            paused,
            capture,
            transcribe,
        });
    }
    match ready_rx.recv_timeout(Duration::from_secs(6)) {
        Ok(Ok(())) => {
            // Make sure the local model is warm for this session (no-op when
            // the launch prewarm already finished).
            schedule_stt_prewarm(app.clone(), inner.clone(), false);
            if let Ok(mut d) = inner.data.lock() {
                d.is_listening = true;
                d.is_paused = start_paused;
            }
            let _ = app.emit("paused-changed", start_paused);
            Ok(())
        }
        other => {
            // Startup failed or timed out: tear the session down and make
            // sure no stale events/processes leak.
            stop.store(true, Ordering::SeqCst);
            inner.epoch.fetch_add(1, Ordering::SeqCst);
            let sess = inner.session.lock().ok().and_then(|mut g| g.take());
            if let Some(sess) = sess {
                std::thread::spawn(move || {
                    let _ = sess.capture.join();
                    let _ = sess.transcribe.join();
                });
            }
            if let Ok(mut d) = inner.data.lock() {
                d.is_listening = false;
                d.is_paused = false;
            }
            let _ = app.emit("listening-changed", false);
            let _ = app.emit("paused-changed", false);
            let _ = app.emit("audio-level", 0.0f32);
            let _ = app.emit("vad-state", serde_json::json!({ "speech": false, "prob": 0.0 }));
            let _ = app.emit("stt-busy", false);
            Err(match other {
                Ok(Err(e)) => e,
                _ => format!(
                    "Audio device did not start ({}). Check your permissions / default device, then try again.",
                    audio_source_label(source)
                ),
            })
        }
    }
}

fn stop_listening_with(app: &AppHandle, inner: &Arc<InnerState>) {
    // Invalidate the running session first so stale capture/worker events are
    // suppressed before the new idle state is emitted.
    inner.epoch.fetch_add(1, Ordering::SeqCst);
    let sess = inner.session.lock().ok().and_then(|mut g| g.take());
    if let Some(sess) = sess {
        sess.stop.store(true, Ordering::SeqCst);
        // Join off-thread so a final in-flight transcription can't freeze the UI.
        std::thread::spawn(move || {
            let _ = sess.capture.join();
            let _ = sess.transcribe.join();
        });
    }
    // Keep whisper-server warm for the next session: the loaded model stays
    // in memory, so there is no cold-start cost when listening resumes.
    if let Ok(mut d) = inner.data.lock() {
        d.is_listening = false;
        d.is_paused = false;
    }
    let _ = app.emit("listening-changed", false);
    let _ = app.emit("paused-changed", false);
    let _ = app.emit("audio-level", 0.0f32);
    let _ = app.emit("vad-state", serde_json::json!({ "speech": false, "prob": 0.0 }));
    let _ = app.emit("stt-busy", false);
}

fn session_paused_flag(inner: &Arc<InnerState>) -> Result<Arc<AtomicBool>, String> {
    let guard = inner.session.lock().map_err(|e| e.to_string())?;
    match guard.as_ref() {
        Some(sess) => Ok(sess.paused.clone()),
        None => Err("Not listening. Start listening first.".into()),
    }
}

/// Set (and emit) the transcriber pause state for the active listening
/// session. Pausing keeps the capture streams and session alive; it only
/// discards audio/transcription work until resumed.
fn set_paused_with(
    app: &AppHandle,
    inner: &Arc<InnerState>,
    value: bool,
) -> Result<bool, String> {
    let paused = session_paused_flag(inner)?;
    paused.store(value, Ordering::SeqCst);
    if let Ok(mut d) = inner.data.lock() {
        d.is_paused = value;
    }
    let _ = app.emit("paused-changed", value);
    if value {
        let _ = app.emit("audio-level", 0.0f32);
        let _ = app.emit("vad-state", serde_json::json!({ "speech": false, "prob": 0.0 }));
        let _ = app.emit("stt-busy", false);
    }
    Ok(value)
}

fn toggle_pause_with(app: &AppHandle, inner: &Arc<InnerState>) -> Result<bool, String> {
    let paused = session_paused_flag(inner)?;
    let next = !paused.load(Ordering::SeqCst);
    set_paused_with(app, inner, next)
}

/// Persist the audio source and, when a session is active, restart capture on
/// the new source while preserving the paused state. Rolls back to the
/// previous source (and tries to resume it) if the new device fails to start.
fn set_audio_source_with(
    app: &AppHandle,
    inner: &Arc<InnerState>,
    source: &str,
) -> Result<(), String> {
    if !valid_audio_source(source) {
        return Err(format!("Unknown audio source: {source}"));
    }
    let prev = {
        let mut data = inner.data.lock().map_err(|e| e.to_string())?;
        if data.settings.audio_source == source {
            return Ok(());
        }
        let prev = data.settings.audio_source.clone();
        data.settings.audio_source = source.to_string();
        persist(app, &data);
        prev
    };
    let st = app.state::<Shared>();
    emit_overlay_settings(app, &st);
    let has_session = inner
        .session
        .lock()
        .map(|g| g.is_some())
        .unwrap_or(false);
    if has_session {
        let was_paused = inner.data.lock().map(|d| d.is_paused).unwrap_or(false);
        stop_listening_with(app, inner);
        if let Err(e) = start_listening_with(app, inner, source, was_paused) {
            if let Ok(mut data) = inner.data.lock() {
                data.settings.audio_source = prev.clone();
                persist(app, &data);
            }
            emit_overlay_settings(app, &st);
            let _ = start_listening_with(app, inner, &prev, was_paused);
            return Err(e);
        }
    }
    Ok(())
}

#[tauri::command]
fn start_listening(app: AppHandle, state: State<'_, Shared>, source: String) -> Result<(), String> {
    start_listening_with(&app, &state.0, &source, false)
}

#[tauri::command]
fn stop_listening(app: AppHandle, state: State<'_, Shared>) -> Result<(), String> {
    stop_listening_with(&app, &state.0);
    Ok(())
}

#[tauri::command]
fn toggle_pause(app: AppHandle, state: State<'_, Shared>) -> Result<bool, String> {
    toggle_pause_with(&app, &state.0)
}

#[tauri::command]
fn set_audio_source(
    app: AppHandle,
    state: State<'_, Shared>,
    source: String,
) -> Result<(), String> {
    set_audio_source_with(&app, &state.0, &source)
}

/// One capture producer thread: owns a cpal stream (mic input, or the
/// default output device opened as a WASAPI loopback input for "system"),
/// forwards mono chunks + its sample rate to the shared channel, and
/// reports its live level separately so the UI can show per-source meters.
fn spawn_capture_producer(
    kind: &'static str,
    tx: mpsc::SyncSender<CapturedChunk>,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    app: AppHandle,
    ready: mpsc::Sender<(String, Result<(), String>)>,
) {
    std::thread::spawn(move || {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

        let host = cpal::default_host();
        let device_opt = if kind == "system" {
            host.default_output_device()
        } else {
            host.default_input_device()
        };
        let device = match device_opt {
            Some(d) => d,
            None => {
                let msg = if kind == "system" {
                    "No output device found for system-audio capture.".to_string()
                } else {
                    "No microphone found. Connect/select a mic in Windows Sound settings, or use Paste/Demo mode.".to_string()
                };
                let _ = ready.send((kind.to_string(), Err(msg)));
                return;
            }
        };
        let supported = if kind == "system" {
            device.default_output_config()
        } else {
            device.default_input_config()
        };
        let supported = match supported {
            Ok(c) => c,
            Err(e) => {
                let _ = ready.send((
                    kind.to_string(),
                    Err(format!("Could not read audio config ({kind}): {e}")),
                ));
                return;
            }
        };
        let channels = supported.channels() as usize;
        let rate = supported.sample_rate().0;
        let stream_config = supported.config();
        let format = supported.sample_format();

        let (ltx, lrx) = mpsc::channel::<Vec<f32>>();
        let err_fn = move |e: cpal::StreamError| eprintln!("[loki] audio stream error: {e}");
        let stream_result: Result<cpal::Stream, String> = match format {
            cpal::SampleFormat::F32 => {
                let t = ltx.clone();
                device
                    .build_input_stream(
                        &stream_config,
                        move |d: &[f32], _| {
                            let _ = t.send(mono_vec(d, channels));
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| e.to_string())
            }
            cpal::SampleFormat::I16 => {
                let t = ltx.clone();
                device
                    .build_input_stream(
                        &stream_config,
                        move |d: &[i16], _| {
                            let _ = t.send(mono_vec(d, channels));
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| e.to_string())
            }
            cpal::SampleFormat::U16 => {
                let t = ltx.clone();
                device
                    .build_input_stream(
                        &stream_config,
                        move |d: &[u16], _| {
                            let _ = t.send(mono_vec(d, channels));
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| e.to_string())
            }
            other => Err(format!("Unsupported audio format: {other:?}")),
        };
        let stream = match stream_result {
            Ok(s) => s,
            Err(e) => {
                let msg = if kind == "system" {
                    format!("System-audio (loopback) capture isn't available on this device ({e}).")
                } else {
                    format!("Could not open microphone: {e}")
                };
                let _ = ready.send((kind.to_string(), Err(msg)));
                return;
            }
        };
        if let Err(e) = stream.play() {
            let _ = ready.send((kind.to_string(), Err(format!("Could not start audio stream: {e}"))));
            return;
        }
        let _ = ready.send((kind.to_string(), Ok(())));
        let mut last_emit = Instant::now() - Duration::from_secs(1);
        while !stop.load(Ordering::SeqCst) {
            match lrx.recv_timeout(Duration::from_millis(150)) {
                Ok(mono) => {
                    if paused.load(Ordering::SeqCst) {
                        continue;
                    }
                    let level = level_from_rms(rms(&mono));
                    if last_emit.elapsed() > Duration::from_millis(120) {
                        let _ = app.emit(
                            "audio-source-level",
                            serde_json::json!({ "source": kind, "level": level }),
                        );
                        last_emit = Instant::now();
                    }
                    // try_send: never block the audio callback thread if the
                    // mixer is briefly behind; drop the chunk instead.
                    match tx.try_send(CapturedChunk {
                        source: kind,
                        samples: mono,
                        rate,
                    }) {
                        Ok(()) => {}
                        Err(mpsc::TrySendError::Full(_)) => {}
                        Err(mpsc::TrySendError::Disconnected(_)) => break,
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        drop(stream);
    });
}

/// Push 16 kHz samples into a per-source FIFO, trimming the oldest audio if a
/// producer ever runs far ahead so mixing latency stays bounded.
fn push_16k_queue(q: &mut VecDeque<f32>, samples: &[f32], cap: usize) {
    q.extend(samples.iter().copied());
    if q.len() > cap {
        let excess = q.len() - cap;
        q.drain(..excess);
    }
}

/// Resample one producer chunk to 16 kHz and append it to its source queue.
fn ingest_captured_chunk(
    chunk: CapturedChunk,
    mic_q: &mut VecDeque<f32>,
    sys_q: &mut VecDeque<f32>,
    cap: usize,
) {
    let samples16 = resample_f32_to_16k(&chunk.samples, chunk.rate);
    match chunk.source {
        "system" => push_16k_queue(sys_q, &samples16, cap),
        _ => push_16k_queue(mic_q, &samples16, cap),
    }
}

/// Human label for the capture error text.
pub fn audio_source_label(source: &str) -> &'static str {
    match source {
        "mic" => "microphone",
        "system" => "system audio",
        _ => "microphone / system audio",
    }
}

/// Capture producers for each listening mode: mic-only, system-audio-only
/// (transcribe the other party, not the user), or both mixed.
pub fn capture_kinds(source: &str) -> Vec<&'static str> {
    match source {
        "mic" => vec!["mic"],
        "system" => vec!["system"],
        _ => vec!["mic", "system"],
    }
}

fn run_capture(
    app: AppHandle,
    inner: Arc<InnerState>,
    source: String,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    utt_tx: mpsc::SyncSender<WorkerMsg>,
    epoch: u64,
    ready_tx: mpsc::Sender<Result<(), String>>,
) {
    let (cap_tx, cap_rx) = mpsc::sync_channel::<CapturedChunk>(64);
    let kinds: Vec<&'static str> = capture_kinds(&source);
    let (p_ready_tx, p_ready_rx) = mpsc::channel::<(String, Result<(), String>)>();
    for kind in &kinds {
        spawn_capture_producer(
            kind,
            cap_tx.clone(),
            stop.clone(),
            paused.clone(),
            app.clone(),
            p_ready_tx.clone(),
        );
    }
    drop(cap_tx);
    drop(p_ready_tx);
    let mut results: Vec<(String, Result<(), String>)> = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(6);
    while results.len() < kinds.len() && Instant::now() < deadline {
        match p_ready_rx.recv_timeout(Duration::from_millis(250)) {
            Ok(r) => results.push(r),
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let any_ok = results.iter().any(|(_, r)| r.is_ok());
    if !any_ok {
        let msg = results
            .iter()
            .find_map(|(_, r)| r.as_ref().err().cloned())
            .unwrap_or_else(|| {
                format!(
                    "Audio device did not start ({}). Check your permissions / default devices, then try again.",
                    audio_source_label(&source)
                )
            });
        let _ = ready_tx.send(Err(msg));
        if session_active(&inner, epoch) {
            let _ = app.emit("listening-changed", false);
        }
        return;
    }
    for (kind, res) in &results {
        if let Err(e) = res {
            let _ = app.emit("copilot-error", format!("{kind} audio unavailable: {e}"));
        }
    }

    // Real VAD: Silero v6.2 via the bundled sidecar. If it cannot start or
    // dies mid-session, degrade to the acoustic fallback so listening keeps
    // working rather than silently breaking. The VAD helper is always pinned
    // to 1 thread inside VadProcess::spawn (extra ggml threads spin and cause
    // latency spikes that starve capture/UI); Whisper keeps its own setting.
    let mut pipeline = match (find_vad_exe(&app), ensure_vad_model(&app)) {
        (Some(exe), Ok(model)) => match LiveVadPipeline::new(&exe, &model, 1) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[loki] Silero VAD unavailable ({e}); using acoustic fallback");
                let _ = app.emit(
                    "copilot-error",
                    "Voice activity detector unavailable — using fallback speech detection.",
                );
                update_stt_status(&app, &inner, |st| {
                    st.vad_ready = false;
                    st.vad_detail = e.clone();
                });
                LiveVadPipeline::energy_fallback()
            }
        },
        (exe, model_res) => {
            let msg = match (exe, model_res) {
                (None, _) => "VAD helper (loki-vad.exe) missing next to the app".to_string(),
                (_, Err(e)) => e,
                _ => "VAD assets unavailable".to_string(),
            };
            eprintln!("[loki] Silero VAD unavailable ({msg}); using acoustic fallback");
            let _ = app.emit(
                "copilot-error",
                "Voice activity detector unavailable — using fallback speech detection.",
            );
            update_stt_status(&app, &inner, |st| {
                st.vad_ready = false;
                st.vad_detail = msg.clone();
            });
            LiveVadPipeline::energy_fallback()
        }
    };

    let _ = ready_tx.send(Ok(()));
    if session_active(&inner, epoch) {
        let _ = app.emit("listening-changed", true);
    }

    // Mixer: align whatever streams are active into fixed 32 ms / 512-sample
    // 16 kHz frames on a steady clock, so mic + system stay time-aligned
    // instead of being concatenated sequentially.
    const TICK: Duration = Duration::from_millis(32);
    // Keep at most 1 s of unmixed audio per source so a stalled/bursty
    // producer can never add seconds of latency to live transcription.
    const QUEUE_CAP: usize = 16_000; // 1 s max per source
    let mut mic_q: VecDeque<f32> = VecDeque::new();
    let mut sys_q: VecDeque<f32> = VecDeque::new();
    let mut next_tick = Instant::now() + TICK;
    let mut last_level_emit = Instant::now() - Duration::from_secs(1);
    let mut last_vad_emit = Instant::now() - Duration::from_secs(1);
    let mut vad_speech = false;
    // Speculative decode tracking for the utterance currently in progress:
    // (spec id, still valid). Invalidated as soon as speech resumes.
    let mut spec_seq: u64 = 0;
    let mut active_spec: Option<(u64, bool)> = None;
    let mut frame_f32 = vec![0f32; VAD_FRAME_SAMPLES];
    let mut frame_i16 = vec![0i16; VAD_FRAME_SAMPLES];
    let mut was_paused = false;

    while !stop.load(Ordering::SeqCst) {
        if paused.load(Ordering::SeqCst) {
            if !was_paused {
                was_paused = true;
                // Pause: cancel speculation, drop buffered audio, and reset
                // the VAD/endpoint so nothing before the pause leaks into the
                // utterance built after Resume. Streams stay open.
                if let Some((id, valid)) = active_spec.take() {
                    if valid {
                        let _ = utt_tx.try_send(WorkerMsg::CancelSpeculative { id });
                    }
                }
                mic_q.clear();
                sys_q.clear();
                vad_speech = false;
                pipeline.reset_session();
                if session_active(&inner, epoch) {
                    let _ = app.emit("audio-level", 0.0f32);
                    let _ = app.emit("vad-state", serde_json::json!({ "speech": false, "prob": 0.0 }));
                }
            }
            // Keep draining captured chunks so producers never block while paused.
            while cap_rx.try_recv().is_ok() {}
            if !session_active(&inner, epoch) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
            continue;
        }
        if was_paused {
            was_paused = false;
            // Drop anything that raced into the channel right at unpause so
            // resumed capture starts from fresh audio only.
            while cap_rx.try_recv().is_ok() {}
            mic_q.clear();
            sys_q.clear();
            pipeline.reset_session();
            active_spec = None;
            vad_speech = false;
            next_tick = Instant::now() + TICK;
        }
        let now = Instant::now();
        let mut ticks = 0usize;
        while now >= next_tick && ticks < 4 {
            if paused.load(Ordering::SeqCst) {
                break;
            }
            next_tick += TICK;
            ticks += 1;

            // Sum 512 samples from every active source queue; a source that
            // is momentarily empty (e.g. silent WASAPI loopback) contributes
            // zeros without stalling the other source.
            frame_f32.iter_mut().for_each(|s| *s = 0.0);
            for q in [&mut mic_q, &mut sys_q] {
                let take = q.len().min(VAD_FRAME_SAMPLES);
                for (dst, src) in frame_f32.iter_mut().zip(q.drain(..take)) {
                    *dst += src;
                }
            }
            for (dst, src) in frame_i16.iter_mut().zip(frame_f32.iter()) {
                *dst = (src.clamp(-1.0, 1.0) * 32767.0) as i16;
            }
            let level = level_from_rms(vad::rms_f32(&frame_f32));

            let outcome = match pipeline.process_frame_detailed(&frame_i16) {
                Ok((out, finished)) => Some((out, finished)),
                Err(e) => {
                    if pipeline.uses_silero() {
                        eprintln!("[loki] VAD sidecar error ({e}); switching to fallback detector");
                        let _ = app.emit(
                            "copilot-error",
                            "Voice activity detector stopped — switched to fallback speech detection.",
                        );
                        update_stt_status(&app, &inner, |st| {
                            st.vad_ready = false;
                            st.vad_detail = format!("Silero VAD stopped: {e}");
                        });
                        pipeline.degrade_to_energy_fallback();
                    }
                    if let Some((id, valid)) = active_spec.take() {
                        if valid {
                            let _ = utt_tx.try_send(WorkerMsg::CancelSpeculative { id });
                        }
                    }
                    None
                }
            };

            if session_active(&inner, epoch) {
                if last_level_emit.elapsed() > Duration::from_millis(90) {
                    let _ = app.emit("audio-level", level);
                    last_level_emit = Instant::now();
                }
                if let Some((out, finished)) = outcome {
                    if out.speech_active != vad_speech
                        || last_vad_emit.elapsed() > Duration::from_millis(250)
                    {
                        vad_speech = out.speech_active;
                        let _ = app.emit(
                            "vad-state",
                            serde_json::json!({ "speech": vad_speech, "prob": out.prob }),
                        );
                        last_vad_emit = Instant::now();
                    }
                    // Start a speculative decode halfway through the silent
                    // endpoint wait. It decodes the exact audio the final
                    // utterance will have if the speaker stays quiet.
                    // (A previous invalidated speculation may still be
                    // tracked; it was cancelled, so a later pause can start
                    // a fresh one.)
                    let spec_available = match active_spec {
                        None => true,
                        Some((_, valid)) => !valid,
                    };
                    if out.speculative_end && spec_available {
                        if let Some(prov) = pipeline.provisional_utterance() {
                            if prov.quality.worth_transcribing()
                                && prov.samples.len() >= MIN_UTTERANCE_SAMPLES
                            {
                                spec_seq += 1;
                                let id = spec_seq;
                                let (language, generation) = current_stt_tag(&inner);
                                match utt_tx.try_send(WorkerMsg::Speculative {
                                    id,
                                    samples: prov.samples,
                                    language,
                                    generation,
                                }) {
                                    Ok(()) => active_spec = Some((id, true)),
                                    Err(mpsc::TrySendError::Full(_)) => {}
                                    Err(mpsc::TrySendError::Disconnected(_)) => {}
                                }
                            }
                        }
                    }
                    // Speech resumed before the real endpoint: discard the
                    // speculative result and keep accumulating audio.
                    if let Some((id, valid)) = active_spec.as_mut() {
                        if *valid && out.speech_active && out.prob >= 0.35 {
                            *valid = false;
                            let _ = utt_tx.try_send(WorkerMsg::CancelSpeculative { id: *id });
                        }
                    }
                    if let Some(fin) = finished {
                        let duration_ms = fin.samples.len() as u64 * 1000 / VAD_SAMPLE_RATE as u64;
                        let accepted = fin.quality.worth_transcribing()
                            && fin.samples.len() >= MIN_UTTERANCE_SAMPLES;
                        let _ = app.emit(
                            "vad-utterance",
                            serde_json::json!({
                                "duration_ms": duration_ms,
                                "truncated": out.truncated,
                                "gated": !accepted,
                                "speech_frames": fin.quality.speech_frames,
                                "peak_prob": fin.quality.peak_prob,
                                "rms": fin.quality.rms,
                            }),
                        );
                        let spec = active_spec.take();
                        if !accepted {
                            // Junk audio (clicks, noise burst, silence):
                            // never spend a Whisper decode on it.
                            if let Some((id, valid)) = spec {
                                if valid {
                                    let _ = utt_tx
                                        .try_send(WorkerMsg::CancelSpeculative { id });
                                }
                            }
                        } else {
                            let spec_id = spec.and_then(|(id, valid)| valid.then_some(id));
                            let (language, generation) = current_stt_tag(&inner);
                            match utt_tx.try_send(WorkerMsg::Utterance(Utterance {
                                samples: fin.samples,
                                truncated: out.truncated,
                                spec_id,
                                language,
                                generation,
                            })) {
                                Ok(()) => {}
                                Err(mpsc::TrySendError::Full(_)) => {
                                    let _ = app.emit(
                                        "copilot-error",
                                        "Transcription is busy — an utterance was skipped.",
                                    );
                                }
                                Err(mpsc::TrySendError::Disconnected(_)) => {}
                            }
                        }
                    }
                }
            }
            if !session_active(&inner, epoch) {
                break;
            }
        }
        if !session_active(&inner, epoch) {
            break;
        }
        let wait = next_tick
            .saturating_duration_since(Instant::now())
            .min(Duration::from_millis(32))
            .max(Duration::from_millis(1));
        match cap_rx.recv_timeout(wait) {
            Ok(chunk) => {
                ingest_captured_chunk(chunk, &mut mic_q, &mut sys_q, QUEUE_CAP);
                // Drain any backlog queued while we were mixing so capture
                // never accumulates latency behind the mixer.
                let mut drained = 1usize;
                while drained < 16 {
                    match cap_rx.try_recv() {
                        Ok(chunk) => {
                            ingest_captured_chunk(chunk, &mut mic_q, &mut sys_q, QUEUE_CAP);
                            drained += 1;
                        }
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => break,
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    // Dropping the pipeline kills the bundled VAD helper (no orphan sidecar).
    drop(pipeline);
    if session_active(&inner, epoch) {
        let _ = app.emit("listening-changed", false);
        let _ = app.emit("audio-level", 0.0f32);
        let _ = app.emit("vad-state", serde_json::json!({ "speech": false, "prob": 0.0 }));
    }
    // Producer threads own their streams and exit on the stop flag.
}

// ---------------------------------------------------------------------------
// App entry
// ---------------------------------------------------------------------------

pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .setup(|app| {
            let dir = app
                .path()
                .app_data_dir()
                .map_err(|e| format!("app data dir: {e}"))?;
            let _ = fs::create_dir_all(&dir);
            let data = load_data(&dir);
            app.manage(Shared(Arc::new(InnerState {
                data: Mutex::new(data),
                shortcuts_registered: Mutex::new(HashMap::new()),
                session: Mutex::new(None),
                whisper_servers: Mutex::new(Vec::new()),
                stt_warm_lock: Mutex::new(()),
                server_use_seq: AtomicU64::new(0),
                stt_status: Mutex::new(SttStatus::default()),
                epoch: AtomicU64::new(0),
                stt_generation: AtomicU64::new(0),
            })));
            // Apply saved screenshot / screen-share visibility on launch.
            let handle = app.handle().clone();
            let st = app.state::<Shared>();
            if let Err(e) = apply_capture_privacy(&handle, &st) {
                eprintln!("[loki] capture privacy on startup: {e}");
            }
            // Register all global shortcuts (they work even when neither Loki
            // window is focused). A failure here (e.g. a combo is owned by
            // another app) is logged; Shortcuts can rebind it.
            let initial_shortcuts = st
                .0
                .data
                .lock()
                .map(|d| d.shortcuts.clone())
                .unwrap_or_default();
            register_shortcuts_on_startup(&handle, &st.0, &initial_shortcuts);
            // Non-blocking launch prewarm: probe the bundled Silero VAD and
            // load the selected local Whisper model while the UI opens, so the
            // first utterance is transcribed with no cold-start delay.
            let probe_app = handle.clone();
            let probe_inner = st.0.clone();
            std::thread::spawn(move || probe_vad_assets(&probe_app, &probe_inner));
            let warm_app = handle.clone();
            let warm_inner = st.0.clone();
            std::thread::spawn(move || schedule_stt_prewarm(warm_app, warm_inner, false));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            load_state,
            save_profile,
            save_settings,
            clear_key,
            import_resume,
            generate_answer,
            ask_question,
            capture_screen,
            get_pinned_questions,
            save_pinned_question,
            delete_pinned_question,
            reorder_pinned_questions,
            generate_pinned_answer,
            get_history,
            clear_history,
            get_modes,
            save_modes,
            get_shortcuts,
            save_shortcuts,
            get_transcript,
            clear_transcript,
            get_session_context,
            set_overlay_opacity,
            set_overlay_flags,
            set_overlay_wing,
            set_overlay_right_panel,
            set_overlay_collapsed,
            get_overlay_layout,
            sync_overlay_layout,
            hide_overlay,
            set_capture_privacy,
            toggle_overlay,
            show_overlay,
            start_listening,
            stop_listening,
            toggle_pause,
            set_audio_source,
            get_model_status,
            delete_whisper_model,
            download_whisper_model,
            save_overlay_position,
            test_provider,
            get_stt_status,
            prewarm_stt,
            switch_stt,
            set_language,
            cycle_language,
            retry_stt,
            quit_app,
        ])
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { .. } = event {
                if window.label() == "main" {
                    // The hidden overlay window stays alive, so Tauri's
                    // default "exit when every window closes" never fires.
                    // Closing the main window must quit Loki so capture,
                    // the VAD helper and the warm Whisper server all stop.
                    let app = window.app_handle().clone();
                    {
                        let st = app.state::<Shared>();
                        shutdown_runtime(&st.0);
                    }
                    app.exit(0);
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building Loki");
    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            let inner = app_handle.state::<Shared>().0.clone();
            inner.epoch.fetch_add(1, Ordering::SeqCst);
            inner.stt_generation.fetch_add(1, Ordering::SeqCst);
            let sess = inner.session.lock().ok().and_then(|mut g| g.take());
            if let Some(sess) = sess {
                sess.stop.store(true, Ordering::SeqCst);
                // Capture exits within one 32 ms tick and drops the VAD
                // helper. The worker is detached: a mid-flight request fails
                // quickly once the warm server below is killed.
                let _ = sess.capture.join();
                drop(sess.transcribe);
            }
            {
                let mut guard = inner
                    .whisper_servers
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                guard.clear(); // Drop kills every warm server child.
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_profile() -> Profile {
        Profile {
            full_name: "Alex Rahman".into(),
            target_role: "Frontend Developer Intern".into(),
            target_company: "Nimbus Labs".into(),
            tone: "confident".into(),
            years_experience: "2 years".into(),
            location: "Dhaka".into(),
            education: "BSc CSE, State University (2022–2026)".into(),
            work_experience: "Freelance web apps for local clients, 2023–present.".into(),
            projects: "Built ShopSphere, a React + PostgreSQL storefront that loads in under a second.".into(),
            skills: "React, TypeScript, Rust, PostgreSQL".into(),
            summary: "I build fast, accessible web apps and care about clean APIs.".into(),
            custom_notes: String::new(),
            resume_text: String::new(),
            resume_name: String::new(),
        }
    }

    #[test]
    fn question_detection() {
        assert!(is_question_like("Tell me about yourself?"));
        assert!(is_question_like("What is your greatest strength"));
        assert!(is_question_like("Walk me through a recent project"));
        assert!(is_question_like("can you explain your experience with Rust"));
        assert!(!is_question_like("Thanks, that sounds good"));
        assert!(!is_question_like("Okay"));
        assert!(!is_question_like(""));
        // Genuine requests are not always grammatical questions: greetings,
        // fillers and imperatives must still trigger an answer.
        assert!(is_question_like("Hello, tell me more about your last year's internship."));
        assert!(is_question_like("Okay now tell me the solution."));
        assert!(is_question_like("Okay and what was the solution"));
        assert!(is_question_like("So, walk me through your project"));
        assert!(is_question_like("Please describe your role"));
        assert!(is_question_like("Thank you. Can you elaborate on that"));
        assert!(is_question_like("Tell me, what was the hardest part"));
        assert!(is_question_like("Could you please give an example"));
        // Statements and reported speech must not trigger auto-answers.
        assert!(!is_question_like("I want to tell you about my project"));
        assert!(!is_question_like("Let me tell you about our stack"));
        assert!(!is_question_like("We can tell the client tomorrow"));
        assert!(!is_question_like("She asked me to describe the process"));
        assert!(!is_question_like("Yes, we use Rust"));
        // French questions (with and without a question mark).
        assert!(is_question_like("Pouvez-vous me décrire votre expérience avec React"));
        assert!(is_question_like("Expliquez-moi la différence entre un processus et un thread"));
        assert!(is_question_like("Quelle est votre plus grande force"));
        assert!(is_question_like("Parlez-moi de vous"));
        assert!(!is_question_like("Merci beaucoup"));
        assert!(!is_question_like("D'accord"));
        assert!(is_question_like("Alors, racontez-moi votre parcours"));
        assert!(is_question_like("Bon, expliquez-moi ce projet"));
        assert!(is_question_like("Merci. Pouvez-vous donner un exemple"));
        assert!(!is_question_like("Je peux vous raconter ce projet"));
    }

    #[test]
    fn wav_header_is_valid() {
        let samples = vec![0i16, 1000, -1000, 32767];
        let wav = encode_wav(&samples, 16_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + 8);
        let data_len = u32::from_le_bytes(wav[40..44].try_into().unwrap());
        assert_eq!(data_len, 8);
    }

    #[test]
    fn resample_halves_and_doubles() {
        let v: Vec<i16> = (0..100).collect();
        assert_eq!(resample_i16(&v, 32_000, 16_000).len(), 50);
        assert_eq!(resample_i16(&v, 8_000, 16_000).len(), 200);
        assert_eq!(resample_i16(&v, 16_000, 16_000), v);
        assert!(resample_i16(&[], 16_000, 16_000).is_empty());
    }

    #[test]
    fn transparency_presets_round_trip() {
        assert_eq!(preset_opacity("transparent"), Some(62));
        assert_eq!(preset_opacity("semi"), Some(80));
        assert_eq!(preset_opacity("opaque"), Some(100));
        assert_eq!(preset_opacity("custom"), None);
        assert_eq!(opacity_preset(62), "transparent");
        assert_eq!(opacity_preset(80), "semi");
        assert_eq!(opacity_preset(100), "opaque");
        assert_eq!(opacity_preset(50), "custom");
        assert_eq!(opacity_preset(0), "custom");
        // Every preset respects the contrast floor.
        for p in ["transparent", "semi", "opaque"] {
            assert!(preset_opacity(p).unwrap() >= MIN_OVERLAY_OPACITY, "{p}");
        }
    }

    #[test]
    fn system_prompt_uses_profile_and_resume_only_when_present() {
        let p = sample_profile();
        let prompt = build_system_prompt(&p, "interview");
        assert!(prompt.contains("Alex Rahman"));
        assert!(prompt.contains("Frontend Developer Intern"));
        assert!(prompt.contains("React"));
        assert!(prompt.contains("never invent"));
        assert!(!prompt.contains("RESUME TEXT"));

        let mut p2 = sample_profile();
        p2.resume_text = "ShopSphere — increased conversion by 12%.".into();
        assert!(build_system_prompt(&p2, "coding").contains("increased conversion by 12%"));
        assert!(build_system_prompt(&p, "coding").contains("code-first"));
        assert!(build_system_prompt(&p, "meeting").contains("next steps"));
    }

    #[test]
    fn system_prompt_answers_theoretical_questions_without_fabricating_experience() {
        let prompt = build_system_prompt(&sample_profile(), "interview");
        // Grounding rules are highest priority and cover theoretical questions.
        assert!(prompt.contains("GROUNDING AND HONESTY"));
        assert!(prompt.contains("How can an engineer deploy MPLS?"));
        assert!(prompt.contains("What is a gNodeB?"));
        assert!(prompt.contains("neutral, instructional voice"));
        assert!(prompt.contains("Do NOT write"));
        assert!(prompt.contains("In my experience..."));
        assert!(prompt.contains("even if the question uses \"you\" hypothetically"));
        assert!(prompt.contains("not in the provided profile/resume"));
        assert!(prompt.contains("do not use first person in a theoretical or technical answer"));
        assert!(prompt.contains("no-fabrication rule"));
        // The prompt tells the model Markdown is rendered by the UI.
        assert!(prompt.contains("Markdown is rendered in the UI"));
        assert!(prompt.contains("**bold**"));
    }

    #[test]
    fn legacy_interview_prompt_is_migrated_but_custom_prompts_are_kept() {
        let mut legacy = default_modes();
        legacy[1].prompt = LEGACY_INTERVIEW_PROMPT.into();
        let loaded = loaded_modes(Some(legacy));
        assert_eq!(loaded[1].prompt, DEFAULT_INTERVIEW_PROMPT);

        let mut custom = default_modes();
        custom[1].prompt = "Answer in French.".into();
        let loaded = loaded_modes(Some(custom));
        assert_eq!(loaded[1].prompt, "Answer in French.");
    }

    #[test]
    fn template_introduce_uses_name_role_and_skills() {
        let a = template_answer(&sample_profile(), "Tell me about yourself");
        assert!(a.contains("Alex Rahman"), "got: {a}");
        assert!(a.contains("Frontend Developer Intern"));
        assert!(a.contains("React"));
        assert!(a.contains("Nimbus Labs"));
    }

    #[test]
    fn template_why_company_uses_company() {
        let a = template_answer(&sample_profile(), "Why do you want to join our company?");
        assert!(a.contains("Nimbus Labs"), "got: {a}");
    }

    #[test]
    fn template_project_uses_project() {
        let a = template_answer(&sample_profile(), "Walk me through a challenging project");
        assert!(a.contains("ShopSphere"), "got: {a}");
    }

    #[test]
    fn template_without_profile_still_answers() {
        let a = template_answer(&Profile::default(), "Tell me about yourself");
        assert!(!a.trim().is_empty());
        assert!(!a.contains("I'm ,"));
        assert!(!a.contains("I'm a developer"), "got: {a}");
    }

    #[test]
    fn template_theoretical_question_never_claims_personal_experience() {
        let a = template_answer(&sample_profile(), "How can an engineer deploy MPLS?");
        assert!(!a.trim().is_empty());
        for phrase in ["In my work", "I've", "I have", "my project", "my work"] {
            assert!(!a.contains(phrase), "unexpected personal claim {phrase:?}: {a}");
        }
        assert!(!a.contains("ShopSphere"), "got: {a}");
        assert!(!a.contains("React"), "got: {a}");
    }

    #[test]
    fn template_behavioral_question_without_profile_does_not_invent_a_story() {
        let a = template_answer(&Profile::default(), "Walk me through a challenging project");
        assert!(!a.contains("A good example is a piece of work"), "got: {a}");
        assert!(!a.contains("shipped on time"), "got: {a}");
        let w = template_answer(&Profile::default(), "What is your greatest weakness?");
        assert!(!w.contains("For example"), "got: {w}");
        assert!(!w.contains("mentors"), "got: {w}");
    }

    #[test]
    fn mask_hint_never_shows_full_key() {
        assert_eq!(mask_hint(""), "");
        assert_eq!(mask_hint("gsk_secretvalue1234"), "Saved ••••1234");
        assert!(!mask_hint("gsk_secretvalue1234").contains("secretvalue"));
    }

    #[test]
    fn rms_of_silence_is_zero() {
        assert_eq!(rms(&[0.0, 0.0, 0.0]), 0.0);
        assert!(rms(&[0.5, -0.5]).approx_eq(0.5));
    }

    #[test]
    fn local_stt_defaults_are_local_tiny() {
        let s = SettingsRaw::default();
        assert_eq!(s.stt_engine, "local");
        assert_eq!(s.local_model, "ggml-tiny.en-q5_1.bin");
        assert_eq!(s.local_model_fr, "ggml-base-q5_1.bin");
        assert_eq!(s.active_language, "en");
        assert!(!s.auto_detect_language);
        assert!((1..=4).contains(&s.whisper_threads));
        assert_eq!(
            s.whisper_threads,
            std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 4) as u8)
                .unwrap_or(4)
        );
    }

    #[test]
    fn model_catalog_urls_and_validation() {
        for f in [
            "ggml-tiny.en-q5_1.bin",
            "ggml-base.en-q5_1.bin",
            "ggml-small.en-q5_1.bin",
            "ggml-tiny-q5_1.bin",
            "ggml-base-q5_1.bin",
            "ggml-small-q5_1.bin",
        ] {
            assert!(is_valid_model_file(f), "{f}");
            assert!(model_url(f).unwrap().contains("huggingface.co"), "{f}");
        }
        assert!(!is_valid_model_file("ggml-large-v3.bin"));
        assert!(!is_valid_model_file("../evil.bin"));
        assert!(model_url("nope.bin").is_none());
        // Language routing: `.en` files are English-only, the official
        // multilingual q5_1 files are used for French.
        assert!(is_valid_model_for_language("ggml-tiny.en-q5_1.bin", "en"));
        assert!(!is_valid_model_for_language("ggml-tiny-q5_1.bin", "en"));
        assert!(is_valid_model_for_language("ggml-base-q5_1.bin", "fr"));
        assert!(!is_valid_model_for_language("ggml-base.en-q5_1.bin", "fr"));
        assert!(is_valid_model_for_language("ggml-small-q5_1.bin", "FR"));
        for f in MODEL_FILES {
            let lang = model_language(f);
            assert!(is_valid_model_for_language(f, lang), "{f}");
            assert!(language_display_name(lang) == "English" || language_display_name(lang) == "French");
            assert!(model_display_name(f).contains(language_display_name(lang)));
        }
    }

    #[test]
    fn language_normalization_and_settings_lookup() {
        assert_eq!(normalize_language("EN"), "en");
        assert_eq!(normalize_language("fr-FR"), "fr");
        assert_eq!(normalize_language("french"), "fr");
        assert_eq!(normalize_language("klingon"), "en");
        let mut s = SettingsRaw::default();
        s.local_model = "ggml-small.en-q5_1.bin".into();
        s.local_model_fr = "ggml-small-q5_1.bin".into();
        s.active_language = "fr".into();
        assert_eq!(settings_active_language(&s), "fr");
        assert_eq!(settings_model_for_language(&s, "en"), "ggml-small.en-q5_1.bin");
        assert_eq!(settings_model_for_language(&s, "fr"), "ggml-small-q5_1.bin");
    }

    #[test]
    fn load_data_migrates_and_sanitizes_language_model_slots() {
        fn load_with(settings_json: Option<&str>) -> Data {
            let dir = std::env::temp_dir().join(format!(
                "loki-settings-migration-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&dir).unwrap();
            if let Some(json) = settings_json {
                fs::write(dir.join("settings.json"), json).unwrap();
            }
            let data = load_data(&dir);
            let _ = fs::remove_dir_all(&dir);
            data
        }

        // Legacy settings with no language fields: EN defaults, FR default
        // multilingual base, manual EN.
        let legacy = load_with(Some(
            r#"{"groq_api_key":"","gemini_api_key":"","openrouter_api_key":"",
                "llm_model":"x","stt_model":"whisper-large-v3-turbo",
                "overlay_opacity":80,"overlay_preset":"semi","always_on_top":true,
                "click_through":false,"auto_answer":true,"stt_engine":"local",
                "local_model":"ggml-tiny.en-q5_1.bin"}"#,
        ));
        assert_eq!(legacy.settings.local_model, "ggml-tiny.en-q5_1.bin");
        assert_eq!(legacy.settings.local_model_fr, "ggml-base-q5_1.bin");
        assert_eq!(legacy.settings.active_language, "en");
        assert!(!legacy.settings.auto_detect_language);

        // A French filename mistakenly stored in the legacy English slot is
        // moved to the French slot and the English slot falls back to default.
        let moved = load_with(Some(
            r#"{"groq_api_key":"","gemini_api_key":"","openrouter_api_key":"",
                "llm_model":"x","stt_model":"whisper-large-v3-turbo",
                "overlay_opacity":80,"overlay_preset":"semi","always_on_top":true,
                "click_through":false,"auto_answer":true,"stt_engine":"local",
                "local_model":"ggml-small-q5_1.bin","local_model_fr":"ggml-base-q5_1.bin",
                "active_language":"FR","auto_detect_language":true}"#,
        ));
        assert_eq!(moved.settings.local_model, "ggml-tiny.en-q5_1.bin");
        assert_eq!(moved.settings.local_model_fr, "ggml-small-q5_1.bin");
        assert_eq!(moved.settings.active_language, "fr");
        assert!(moved.settings.auto_detect_language);

        // Invalid values are sanitized back to safe defaults.
        let invalid = load_with(Some(
            r#"{"groq_api_key":"","gemini_api_key":"","openrouter_api_key":"",
                "llm_model":"x","stt_model":"whisper-large-v3-turbo",
                "overlay_opacity":80,"overlay_preset":"semi","always_on_top":true,
                "click_through":false,"auto_answer":true,"stt_engine":"local",
                "local_model":"../evil.bin","local_model_fr":"ggml-base.en-q5_1.bin",
                "active_language":"klingon"}"#,
        ));
        assert_eq!(invalid.settings.local_model, "ggml-tiny.en-q5_1.bin");
        assert_eq!(invalid.settings.local_model_fr, "ggml-base-q5_1.bin");
        assert_eq!(invalid.settings.active_language, "en");
    }

    #[test]
    fn audio_ctx_scales_with_clip_duration_and_stays_bounded() {
        let make = |secs: usize| encode_wav(&vec![0i16; 16_000 * secs], 16_000);
        let one = make(1);
        assert!((wav_duration_secs(&one) - 1.0).abs() < 0.01);
        // (1 s + 5.5 s pad) * 50 = 325 -> floor 325 rounded up to even 326.
        assert_eq!(audio_ctx_for_wav(&one), 326);
        // Odd token counts round up so the AVX2 tile kernels stay engaged.
        assert_eq!(audio_ctx_for_wav(&make(4)), 476);
        assert_eq!(audio_ctx_for_wav(&make(6)), 576);
        assert_eq!(audio_ctx_for_wav(&make(30)), 1500);
    }

    #[test]
    fn raw_repetition_detector_flags_loops_but_not_emphasis() {
        assert!(has_raw_repetition("I build web apps. I build web apps."));
        assert!(has_raw_repetition("you you you you"));
        assert!(has_raw_repetition("no no no that is wrong"));
        assert!(!has_raw_repetition("no no that is wrong"));
        assert!(!has_raw_repetition("Thank you."));
        assert!(!has_raw_repetition(""));
    }

    fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
        hay.windows(needle.len()).position(|w| w == needle)
    }

    fn read_more(stream: &mut std::net::TcpStream, buf: &mut Vec<u8>) {
        use std::io::Read;
        let mut tmp = [0u8; 8192];
        let n = stream.read(&mut tmp).unwrap();
        assert!(n > 0, "mock HTTP client closed early");
        buf.extend_from_slice(&tmp[..n]);
    }

    /// Minimal HTTP/1.1 mock for whisper-server: returns canned JSON bodies in
    /// order and yields `(audio_ctx, language, no_language_probabilities)` form
    /// fields of each request.
    fn mock_whisper_server(
        replies: Vec<String>,
    ) -> (u16, std::sync::mpsc::Receiver<(String, String, String)>) {
        use std::io::Write;
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for reply in replies {
                let (mut stream, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let head_end = loop {
                    read_more(&mut stream, &mut raw);
                    if let Some(pos) = find_subslice(&raw, b"\r\n\r\n") {
                        break pos + 4;
                    }
                };
                let head = String::from_utf8_lossy(&raw[..head_end]).to_ascii_lowercase();
                let mut body = raw[head_end..].to_vec();
                if let Some(cl_line) = head.lines().find(|l| l.starts_with("content-length:")) {
                    let cl: usize = cl_line.split(':').nth(1).unwrap().trim().parse().unwrap();
                    while body.len() < cl {
                        read_more(&mut stream, &mut body);
                    }
                    body.truncate(cl);
                } else if head.contains("transfer-encoding:") && head.contains("chunked") {
                    let mut decoded = Vec::new();
                    let mut pos = 0usize;
                    loop {
                        let line_end = loop {
                            if let Some(i) = find_subslice(&body[pos..], b"\r\n") {
                                break pos + i;
                            }
                            read_more(&mut stream, &mut body);
                        };
                        let size_str = String::from_utf8_lossy(&body[pos..line_end]);
                        let size = usize::from_str_radix(
                            size_str.trim().split(';').next().unwrap_or(""),
                            16,
                        )
                        .unwrap();
                        pos = line_end + 2;
                        while body.len() < pos + size + 2 {
                            read_more(&mut stream, &mut body);
                        }
                        decoded.extend_from_slice(&body[pos..pos + size]);
                        pos += size + 2;
                        if size == 0 {
                            break;
                        }
                    }
                    body = decoded;
                }
                let body_text = String::from_utf8_lossy(&body);
                let mut field = |name: &str| -> String {
                    let marker = format!("name=\"{name}\"");
                    let Some(i) = body_text.find(&marker) else {
                        return String::new();
                    };
                    let rest = &body_text[i..];
                    let Some(j) = rest.find("\r\n\r\n") else {
                        return String::new();
                    };
                    rest[j + 4..]
                        .chars()
                        .take_while(|c| !c.is_control() && *c != '-')
                        .take(24)
                        .collect()
                };
                let audio_ctx = field("audio_ctx")
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect::<String>();
                let language = field("language");
                let no_lang_probs = field("no_language_probabilities");
                tx.send((audio_ctx, language, no_lang_probs)).unwrap();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    reply.len(),
                    reply
                );
                stream.write_all(resp.as_bytes()).unwrap();
                stream.flush().unwrap();
            }
        });
        (port, rx)
    }

    fn mock_reply(text: &str) -> String {
        format!(
            r#"{{"text":"{text}","segments":[{{"text":"{text}","avg_logprob":-0.1,"no_speech_prob":0.01,"temperature":0,"words":[{{"probability":0.9}}]}}]}}"#
        )
    }

    #[test]
    fn repair_retries_with_wider_ctx_on_raw_repetition() {
        let looped = mock_reply("I build web apps. I build web apps.");
        let clean = mock_reply("Tell me about yourself.");
        let wav = encode_wav(&vec![0i16; 16_000], 16_000);
        let (port, rx) = mock_whisper_server(vec![looped, clean]);
        let (raw, attempts) = whisper_server_request_repaired(port, &wav, "en").unwrap();
        assert_eq!(attempts, 2);
        assert_eq!(raw.text, "Tell me about yourself.");
        let (ctx, lang, nlp) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(ctx, "326");
        assert_eq!(lang, "en");
        assert_eq!(nlp, "true");
        let (ctx2, _, _) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(ctx2, "450");
    }

    #[test]
    fn repair_skips_retry_when_raw_text_is_clean() {
        let clean = mock_reply("Tell me about yourself.");
        let wav = encode_wav(&vec![0i16; 16_000], 16_000);
        let (port, rx) = mock_whisper_server(vec![clean]);
        let (raw, attempts) = whisper_server_request_repaired(port, &wav, "en").unwrap();
        assert_eq!(attempts, 1);
        assert_eq!(raw.text, "Tell me about yourself.");
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap().0, "326");
    }

    #[test]
    fn whisper_request_forwards_french_language_and_gates_french_hallucinations() {
        let clean = mock_reply("Bonjour, je m'appelle Alex.");
        let wav = encode_wav(&vec![0i16; 16_000], 16_000);
        let (port, rx) = mock_whisper_server(vec![clean]);
        let raw = whisper_server_request(port, &wav, None, "FR").unwrap();
        assert_eq!(raw.text, "Bonjour, je m'appelle Alex.");
        let (_, lang, nlp) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(lang, "fr");
        assert_eq!(nlp, "true");
        // French stock hallucinations and non-speech cues are dropped.
        assert!(is_known_hallucination("Merci d'avoir regardé cette vidéo"));
        assert!(is_known_hallucination("Sous-titres réalisés par Amara.org"));
        assert!(is_non_speech_cue("Musique douce"));
        assert!(is_non_speech_cue("applaudissements"));
        assert!(is_non_speech_cue("rires"));
        assert_eq!(sanitize_transcript("Merci d'avoir regardé cette vidéo."), "");
        assert_eq!(
            sanitize_transcript("Bonjour, je m'appelle Alex."),
            "Bonjour, je m'appelle Alex."
        );
        assert_eq!(
            clean_transcript("[Musique] Bonjour à tous. [Applaudissements]"),
            "Bonjour à tous."
        );
    }

    #[test]
    fn clean_transcript_collapses_whisper_repetition_loops() {
        assert_eq!(
            clean_transcript("I build fast web apps. I build fast web apps. I build fast web apps."),
            "I build fast web apps."
        );
        assert_eq!(
            clean_transcript("Thank you. Thank you. Thank you."),
            "Thank you."
        );
        assert_eq!(
            clean_transcript("Can you tell me the difference between the difference between the difference between 4G and 5G?"),
            "Can you tell me the difference between 4G and 5G?"
        );
        assert_eq!(clean_transcript("you you you you"), "you");
        // Two repeated words can be real emphasis; keep them.
        assert_eq!(clean_transcript("no no that is wrong"), "no no that is wrong");
    }

    #[test]
    fn known_hallucinations_are_dropped_but_real_short_replies_survive() {
        assert!(is_known_hallucination("Thanks for watching!"));
        assert!(is_known_hallucination("Please like and subscribe to my channel."));
        assert!(is_known_hallucination("Subtitles by Amara.org"));
        assert!(!is_known_hallucination("Thank you."));
        assert!(!is_known_hallucination("Bye."));
        assert_eq!(sanitize_transcript("Thank you for watching."), "");
        assert_eq!(sanitize_transcript("Thank you."), "Thank you.");
        assert_eq!(sanitize_transcript("I built it with React."), "I built it with React.");
    }

    #[test]
    fn merge_transcripts_dedupes_overlap_and_joins_fragments() {
        assert_eq!(
            merge_transcripts("Can you tell me the difference between", "a process and a thread?"),
            "Can you tell me the difference between a process and a thread?"
        );
        assert_eq!(
            merge_transcripts("Can you tell me the difference between", "between a process and a thread?"),
            "Can you tell me the difference between a process and a thread?"
        );
        assert_eq!(
            merge_transcripts("Can you tell me the difference", "the difference between 4G and 5G?"),
            "Can you tell me the difference between 4G and 5G?"
        );
        assert_eq!(merge_transcripts("", "hello"), "hello");
        assert_eq!(merge_transcripts("hello", ""), "hello");
    }

    #[test]
    fn verbose_json_confidence_gating_rejects_silence_hallucinations() {
        // Shape returned by whisper-server on 2 s silence at ctx 300.
        let silence = r#"{
            "text": "you",
            "segments": [{
                "id": 0, "text": " you", "start": 0.0, "end": 2.0,
                "avg_logprob": -0.604, "no_speech_prob": 0.9815, "temperature": 0.0,
                "words": [{"word": " you", "probability": 0.299}]
            }]
        }"#;
        let raw = parse_verbose_json(silence).unwrap();
        let out = build_transcript_outcome(raw);
        assert_eq!(out.text, "");
        assert!(matches!(
            out.rejected,
            Some("low_word_prob_short") | Some("no_speech")
        ));
        assert_eq!(out.meta.avg_word_prob, Some(0.299));

        // Normal speech output passes.
        let speech = r#"{
            "text": "What is your greatest strength?",
            "segments": [{
                "id": 0, "text": "What is your greatest strength?", "start": 0.0, "end": 2.5,
                "avg_logprob": -0.25, "no_speech_prob": 0.05, "temperature": 0.0,
                "words": [
                    {"word": "What", "probability": 0.92},
                    {"word": " is", "probability": 0.88}
                ]
            }]
        }"#;
        let out2 = build_transcript_outcome(parse_verbose_json(speech).unwrap());
        assert_eq!(out2.text, "What is your greatest strength?");
        assert!(out2.rejected.is_none());

        // Low word probability on a short hallucination is rejected even
        // when no_speech_prob is not extreme.
        let meta = TranscriptMeta {
            avg_logprob: Some(-0.5),
            no_speech_prob: Some(0.2),
            avg_word_prob: Some(0.22),
            max_temperature: Some(0.0),
        };
        assert_eq!(confidence_rejection("you", &meta), Some("low_word_prob_short"));
        assert_eq!(
            confidence_rejection("Thanks for watching.", &meta),
            Some("known_hallucination")
        );

        // tiny.en's silence_2s artifact: "you" with no_speech ~0 and a
        // moderately confident word score is still a bare filler word.
        let tiny_you = TranscriptMeta {
            avg_logprob: Some(-0.579),
            no_speech_prob: Some(0.005),
            avg_word_prob: Some(0.314),
            max_temperature: Some(0.0),
        };
        assert_eq!(confidence_rejection("you", &tiny_you), Some("filler_word"));

        // Quiet background noise can produce a borderline-confident bare
        // "You" (tiny: lp -0.25 / wp 0.61, base: lp -0.21 / wp 0.66). Bare
        // filler words are rejected regardless of confidence.
        let noise_you = TranscriptMeta {
            avg_logprob: Some(-0.25),
            no_speech_prob: Some(0.000065),
            avg_word_prob: Some(0.61),
            max_temperature: Some(0.0),
        };
        assert_eq!(confidence_rejection("You", &noise_you), Some("filler_word"));

        // A perfect transcript can carry a very high no_speech_prob from
        // leading silence in the encoder window — strong decode confidence
        // must win. (01_self_intro on tiny/base.)
        let perfect_with_ns = TranscriptMeta {
            avg_logprob: Some(-0.025),
            no_speech_prob: Some(0.982),
            avg_word_prob: Some(0.974),
            max_temperature: Some(0.0),
        };
        assert_eq!(
            confidence_rejection(
                "Tell me about yourself and why you want to join our team.",
                &perfect_with_ns
            ),
            None
        );

        // Legit short answers from the guardrail corpus must pass even with
        // modest word probability.
        for (text, lp, wp) in [("Okay.", -0.398f32, 0.451f32), ("Yes.", -0.171, 0.778), ("No.", -0.268, 0.677)] {
            let m = TranscriptMeta {
                avg_logprob: Some(lp),
                no_speech_prob: Some(0.15),
                avg_word_prob: Some(wp),
                max_temperature: Some(0.0),
            };
            assert_eq!(confidence_rejection(text, &m), None, "{text}");
        }
    }

    #[test]
    fn whisper_server_args_request_fast_greedy_decoding() {
        let args = whisper_server_args(&PathBuf::from("model.bin"), 4, 1234);
        let has_pair = |flag: &str, value: &str| {
            args.windows(2).any(|w| w[0] == flag && w[1] == value)
        };
        assert!(args.iter().any(|a| a == "-nt"));
        assert!(args.iter().any(|a| a == "-nf"));
        assert!(args.iter().any(|a| a == "-sns"));
        assert!(has_pair("-bo", "1"));
        assert!(has_pair("-bs", "1"));
        assert!(has_pair("-mc", "0"));
        assert!(has_pair("--port", "1234"));
    }

    #[test]
    fn clean_transcript_joins_nonempty_lines() {
        assert_eq!(
            clean_transcript("  Hello there. \n\nI built it with React.\n"),
            "Hello there. I built it with React."
        );
        assert_eq!(clean_transcript("   \n\n"), "");
    }

    #[test]
    fn clean_transcript_strips_non_speech_cues_but_keeps_real_speech() {
        assert_eq!(clean_transcript("[BLANK_AUDIO]"), "");
        assert_eq!(clean_transcript("[MUSIC] Hello there. [BLANK_AUDIO]"), "Hello there.");
        assert_eq!(
            clean_transcript("(silence)\n♪\nWhat is your greatest strength?"),
            "What is your greatest strength?"
        );
        assert_eq!(
            clean_transcript("I built it (in 2024) with React."),
            "I built it (in 2024) with React."
        );
        assert_eq!(clean_transcript("(upbeat music)\nThank you."), "Thank you.");
    }

    #[test]
    fn resample_f32_to_16k_decimates_and_interpolates() {
        let signal = vec![0.5f32; 4_800]; // 100 ms @ 48 kHz
        let down = resample_f32_to_16k(&signal, 48_000);
        assert_eq!(down.len(), 1_600);
        assert!(down.iter().all(|&v| (v - 0.5).abs() < 1e-4));
        let up = resample_f32_to_16k(&vec![0.25f32; 800], 8_000);
        assert_eq!(up.len(), 1_600);
        assert!(up.iter().all(|&v| (v - 0.25).abs() < 1e-4));
        assert_eq!(resample_f32_to_16k(&signal, 16_000).len(), 4_800);
        assert!(resample_f32_to_16k(&[], 48_000).is_empty());
    }

    #[test]
    fn old_settings_json_without_stt_fields_still_loads() {
        // Settings saved by older builds have no stt_* fields.
        let json = r#"{
            "groq_api_key": "gsk_test", "gemini_api_key": "", "openrouter_api_key": "",
            "llm_model": "llama-3.3-70b-versatile", "stt_model": "whisper-large-v3-turbo",
            "overlay_opacity": 62, "overlay_preset": "semi",
            "always_on_top": true, "click_through": false, "auto_answer": true
        }"#;
        let s: SettingsRaw = serde_json::from_str(json).expect("old settings should parse");
        assert_eq!(s.stt_engine, "local");
        assert_eq!(s.local_model, "ggml-tiny.en-q5_1.bin");
        assert_eq!(s.local_model_fr, "ggml-base-q5_1.bin");
        assert_eq!(s.active_language, "en");
        assert!(!s.auto_detect_language);
        assert_eq!(s.groq_api_key, "gsk_test");
        // Capture visibility defaults to "shown" for both windows.
        assert!(!s.hide_main_from_capture);
        assert!(!s.hide_overlay_from_capture);
        let d = SettingsRaw::default();
        assert!(!d.hide_main_from_capture);
        assert!(!d.hide_overlay_from_capture);
    }

    /// Manual STT benchmark harness (not run in CI). See `stt_bench.rs` for
    /// environment overrides and output paths.
    #[test]
    #[ignore]
    fn stt_benchmark() {
        crate::stt_bench::run();
    }

    /// Manual integration check (not run in CI): point the env vars at the
    /// built sidecar, a GGML model and a 16 kHz WAV, then run with --ignored.
    #[test]
    #[ignore]
    fn local_transcribe_integration() {
        let cli = PathBuf::from(std::env::var("LOKI_TEST_CLI").expect("LOKI_TEST_CLI"));
        let model = PathBuf::from(std::env::var("LOKI_TEST_MODEL").expect("LOKI_TEST_MODEL"));
        let wav = PathBuf::from(std::env::var("LOKI_TEST_WAV").expect("LOKI_TEST_WAV"));
        let text =
            run_whisper_cli(&cli, &model, &wav, 4, "en").expect("whisper-cli should succeed");
        let lower = text.to_lowercase();
        assert!(lower.contains("react"), "expected React in transcript, got: {text}");
        assert!(lower.contains("final"), "got: {text}");
    }

    /// Manual integration check for the persistent server path: spawns
    /// whisper-server from env-pointed paths, transcribes via HTTP using the
    /// exact production args (`-nf -sns`).
    #[test]
    #[ignore]
    fn local_server_transcribe_integration() {
        let bin = std::env::var("LOKI_TEST_SERVER_BIN").expect("LOKI_TEST_SERVER_BIN");
        let model = PathBuf::from(std::env::var("LOKI_TEST_MODEL").expect("LOKI_TEST_MODEL"));
        let wav = std::env::var("LOKI_TEST_WAV").expect("LOKI_TEST_WAV");
        let wav_bytes = fs::read(&wav).expect("test wav should be readable");
        let port = free_local_port().expect("free port");
        let args = whisper_server_args(&model, 4, port);
        let mut child = std::process::Command::new(&bin)
            .no_window()
            .args(&args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("server should spawn");
        assert!(wait_for_whisper_health(port, Duration::from_secs(20)), "server health");
        let started = Instant::now();
        let result = whisper_server_transcribe(port, &wav_bytes, "en");
        let elapsed = started.elapsed();
        // Silence must return quickly (no temperature-fallback stall).
        let silence_wav = encode_wav(&vec![0i16; 16_000 * 3], 16_000);
        let t0 = Instant::now();
        let silence_result = whisper_server_transcribe(port, &silence_wav, "en");
        let silence_elapsed = t0.elapsed();
        let _ = child.kill();
        let _ = child.wait();
        let text = result.expect("server transcribe");
        let lower = text.to_lowercase();
        assert!(lower.contains("react"), "expected React in transcript, got: {text}");
        assert!(!text.contains("[BLANK"), "non-speech cue leaked: {text}");
        eprintln!("[test] server speech {} bytes in {:?}", wav_bytes.len(), elapsed);
        let stext = silence_result.expect("silence transcribe");
        eprintln!("[test] server 3s silence -> {stext:?} in {:?}", silence_elapsed);
        // Whisper may hallucinate a short word on raw silence; the app's VAD
        // prevents silence from ever reaching Whisper. What matters here is
        // that `-nf` prevents the old 10-15 s temperature-fallback stall and
        // that non-speech cues are stripped.
        assert!(!stext.contains("[BLANK"), "non-speech cue leaked: {stext}");
        assert!(silence_elapsed < Duration::from_secs(6), "silence stall: {:?}", silence_elapsed);
    }

    /// Full local pipeline check: Silero VAD + endpointing splits the test
    /// recording into utterances, then each utterance (normalised, as the app
    /// does) is transcribed by the persistent whisper-server with production
    /// args. Repeats at quiet (0.05x) and loud (2x) levels and verifies pure
    /// silence / noise never produce an utterance or a server stall.
    #[test]
    #[ignore]
    fn vad_to_whisper_pipeline_integration() {
        use vad::test_support::*;
        let bin = std::env::var("LOKI_TEST_SERVER_BIN").expect("LOKI_TEST_SERVER_BIN");
        let model = PathBuf::from(std::env::var("LOKI_TEST_MODEL").expect("LOKI_TEST_MODEL"));
        let vad_exe = PathBuf::from(std::env::var("LOKI_TEST_VAD_EXE").expect("LOKI_TEST_VAD_EXE"));
        let vad_model = PathBuf::from(
            std::env::var("LOKI_TEST_VAD_MODEL").expect("LOKI_TEST_VAD_MODEL"),
        );
        let wav = PathBuf::from(std::env::var("LOKI_TEST_WAV").expect("LOKI_TEST_WAV"));
        let full = read_wav_16k_mono(&wav).expect("test wav readable");
        // Use a 12 s excerpt (speech starts ~1.5 s) with a trailing silence
        // tail so the VAD closes the final utterance cleanly.
        let excerpt = &full[..(16_000 * 12).min(full.len())];
        let base = concat(&[excerpt, &silence(1.5)]);
        let port = free_local_port().expect("free port");
        let args = whisper_server_args(&model, 4, port);
        let mut child = std::process::Command::new(&bin)
            .no_window()
            .args(&args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("server should spawn");
        assert!(wait_for_whisper_health(port, Duration::from_secs(20)), "server health");

        let cases: Vec<(&str, Vec<i16>)> = vec![
            ("normal", base.clone()),
            ("quiet_0.05", scale(&base, 0.05)),
            ("loud_2.0", scale(&base, 2.0)),
            ("quiet+noise", add_noise(&scale(&base, 0.1), 0.006, 11)),
        ];
        for (name, signal) in cases {
            let mut pipe = LiveVadPipeline::new(&vad_exe, &vad_model, 2).expect("VAD start");
            let mut utterances: Vec<Vec<i16>> = Vec::new();
            for frame in signal.chunks(VAD_FRAME_SAMPLES) {
                let (_out, done) = pipe.process_frame(frame).expect("vad frame");
                if let Some(u) = done {
                    utterances.push(u);
                }
            }
            assert!(!utterances.is_empty(), "{name}: no utterances from VAD");
            let mut transcript = String::new();
            let mut total_ms = 0u128;
            for utt in &utterances {
                let normalized = normalize_utterance(utt);
                let wav_bytes = encode_wav(&normalized, 16_000);
                let t0 = Instant::now();
                let text = whisper_server_transcribe(port, &wav_bytes, "en")
                    .unwrap_or_else(|e| panic!("{name}: transcribe failed: {e}"));
                total_ms += t0.elapsed().as_millis();
                assert!(
                    t0.elapsed() < Duration::from_secs(25),
                    "{name}: utterance took {:?}",
                    t0.elapsed()
                );
                if !text.is_empty() {
                    if !transcript.is_empty() {
                        transcript.push(' ');
                    }
                    transcript.push_str(&text);
                }
            }
            let lower = transcript.to_lowercase();
            eprintln!(
                "[test] {name}: {} utterances -> {:.1}s audio, {} ms transcribe, text: {transcript}",
                utterances.len(),
                signal.len() as f32 / 16_000.0,
                total_ms
            );
            assert!(
                lower.contains("react") || lower.contains("final"),
                "{name}: unexpected transcript: {transcript}"
            );
            assert!(!transcript.contains("[BLANK"), "{name}: cue leaked: {transcript}");
        }

        // Pure silence and steady noise: no utterances, nothing sent to Whisper.
        for (name, signal) in [
            ("silence", silence(6.0)),
            ("noise", noise_only(6.0, 0.02, 5)),
        ] {
            let mut pipe = LiveVadPipeline::new(&vad_exe, &vad_model, 2).expect("VAD start");
            let mut count = 0usize;
            for frame in signal.chunks(VAD_FRAME_SAMPLES) {
                let (_out, done) = pipe.process_frame(frame).expect("vad frame");
                if done.is_some() {
                    count += 1;
                }
            }
            assert_eq!(count, 0, "{name}: false utterances: {count}");
        }

        let _ = child.kill();
        let _ = child.wait();
    }

    #[test]
    fn provider_catalogs_are_dec_2026() {
        // Groq: GPT-OSS line + Qwen3.8 preview (Llama left the free plan).
        assert_eq!(llm_default_model("groq"), "openai/gpt-oss-120b");
        assert!(llm_model_options("groq").contains(&"openai/gpt-oss-20b"));
        assert!(llm_model_options("groq").contains(&"qwen/qwen3.8-27b"));
        // OpenRouter: live :free IDs only.
        assert!(llm_model_options("openrouter").iter().all(|m| m.ends_with(":free")));
        assert_eq!(llm_default_model("openrouter"), "z-ai/glm-5.3:free");
        // Gemini: current-gen IDs (2.0 Flash shut down, 2.5 Flash deprecated).
        assert_eq!(llm_default_model("gemini"), "gemini-helium");
        assert!(!llm_model_options("gemini").contains(&"gemini-2.0-flash"));
        assert_eq!(llm_default_model("local"), "");
        assert!(llm_model_options("local").is_empty());
    }

    #[test]
    fn provider_order_primary_then_one_fallback() {
        assert_eq!(provider_order("groq", ""), vec!["groq"]);
        assert_eq!(provider_order("groq", "gemini"), vec!["groq", "gemini"]);
        assert_eq!(provider_order("gemini", "groq"), vec!["gemini", "groq"]);
        assert_eq!(provider_order("groq", "groq"), vec!["groq"]);
        assert_eq!(provider_order("local", ""), vec!["local"]);
        assert_eq!(provider_order("local", "openrouter"), vec!["local", "openrouter"]);
        assert_eq!(provider_order("bogus", ""), vec!["groq"]);
    }

    #[test]
    fn effective_model_migrates_retired_ids() {
        let mut s = SettingsRaw::default();
        s.llm_provider = "groq".into();
        s.llm_model = "llama-3.3-70b-versatile".into(); // retired from free plan
        assert_eq!(effective_llm_model(&s), "openai/gpt-oss-120b");
        s.llm_model = "openai/gpt-oss-20b".into();
        assert_eq!(effective_llm_model(&s), "openai/gpt-oss-20b");
        s.llm_provider = "gemini".into();
        s.llm_model = "gemini-2.0-flash".into(); // shut down
        assert_eq!(effective_llm_model(&s), "gemini-helium");
        s.llm_provider = "bogus".into();
        assert_eq!(effective_llm_model(&s), "openai/gpt-oss-120b");
    }

    #[test]
    fn looks_complete_detects_fragments() {
        // Finished thoughts (Whisper punctuation present).
        assert!(looks_complete("Can you tell me the difference between 4G and 5G?"));
        assert!(looks_complete("Tell me about yourself and your experience."));
        assert!(looks_complete("Walk me through a recent project you shipped!"));
        // Fragments from the bug report: must WAIT, not answer.
        assert!(!looks_complete("Can you tell me the difference between"));
        assert!(!looks_complete("Can you tell me the difference"));
        assert!(!looks_complete("Tell me about the"));
        assert!(!looks_complete("And also I wanted to ask about"));
        assert!(!looks_complete("What is"));
        // No punctuation but a complete final word.
        assert!(looks_complete("Can you tell me the difference between 4G and 5G"));
        assert!(looks_complete("only the difference between 4g and 5g"));
    }

    #[test]
    fn audio_source_kinds_map_to_expected_capture_producers() {
        assert_eq!(capture_kinds("mic"), vec!["mic"]);
        assert_eq!(capture_kinds("system"), vec!["system"]);
        assert_eq!(capture_kinds("both"), vec!["mic", "system"]);
        assert_eq!(capture_kinds("anything-else"), vec!["mic", "system"]);
        assert_eq!(SettingsRaw::default().audio_source, "both");
        let old = r#"{
            "groq_api_key": "", "gemini_api_key": "", "openrouter_api_key": "",
            "llm_model": "m", "stt_model": "s", "overlay_opacity": 80,
            "overlay_preset": "semi", "always_on_top": true, "click_through": false,
            "auto_answer": true
        }"#;
        let s: SettingsRaw = serde_json::from_str(old).unwrap();
        assert_eq!(s.audio_source, "both");
    }

    #[test]
    fn default_modes_keep_the_four_classic_ids() {
        let ids: Vec<_> = default_modes().into_iter().map(|m| m.id).collect();
        assert_eq!(ids, vec!["general", "interview", "coding", "meeting"]);
        assert!(default_modes().iter().all(|m| m.visible));
        assert_eq!(validate_modes(default_modes()).unwrap().len(), 4);
    }

    #[test]
    fn validate_modes_rejects_bad_lists_and_normalizes_good_ones() {
        assert!(validate_modes(vec![]).is_err());
        let mut dup = default_modes();
        let first = dup[0].clone();
        dup.push(first);
        assert!(validate_modes(dup).is_err());
        let mut bad_id = default_modes();
        bad_id[0].id = "bad id!".into();
        assert!(validate_modes(bad_id).is_err());
        let mut no_label = default_modes();
        no_label[0].label = "  ".into();
        assert!(validate_modes(no_label).is_err());
        let mut no_prompt = default_modes();
        no_prompt[0].prompt = " ".into();
        assert!(validate_modes(no_prompt).is_err());
        let custom = Mode {
            id: " Sales-Coach ".into(),
            label: "  Sales coach  ".into(),
            icon: "".into(),
            prompt: "Close with a clear next step.".into(),
            visible: false,
        };
        let out = validate_modes(vec![custom]).unwrap();
        assert_eq!(out[0].id, "sales-coach");
        assert_eq!(out[0].label, "Sales coach");
        assert_eq!(out[0].icon, "sparkles");
        assert!(!out[0].visible);
        let too_many: Vec<Mode> = (0..=MAX_MODES)
            .map(|i| Mode {
                id: format!("m{i}"),
                label: "M".into(),
                icon: "sparkles".into(),
                prompt: "p".into(),
                visible: true,
            })
            .collect();
        assert!(validate_modes(too_many).is_err());
    }

    #[test]
    fn hidden_or_deleted_active_mode_falls_back_to_first_visible() {
        let mut modes = default_modes();
        assert_eq!(normalize_overlay_mode(&modes, "coding"), "coding");
        assert_eq!(normalize_overlay_mode(&modes, "deleted-mode"), "general");
        modes[0].visible = false;
        assert_eq!(normalize_overlay_mode(&modes, "general"), "interview");
        for m in &mut modes {
            m.visible = false;
        }
        assert_eq!(normalize_overlay_mode(&modes, "coding"), "coding");
        assert_eq!(normalize_overlay_mode(&modes, "unknown"), "general");
        modes[2].visible = true;
        assert_eq!(normalize_overlay_mode(&modes, "general"), "coding");
    }

    #[test]
    fn custom_mode_prompt_is_used_in_system_prompt() {
        let p = sample_profile();
        let mut modes = default_modes();
        modes[1].prompt = "Reply in French with one crisp sentence.".into();
        let prompt = build_system_prompt_with_modes(&p, "interview", &modes);
        assert!(prompt.contains("Reply in French with one crisp sentence."));
        assert!(!prompt.contains("STAR structure for behavioral questions."));
        // Unknown ids fall back to the stored interview prompt.
        let fallback = build_system_prompt_with_modes(&p, "nope", &modes);
        assert!(fallback.contains("Reply in French with one crisp sentence."));
        assert_eq!(
            effective_mode_prompt(&modes, "codingassistant"),
            "code-first and technically precise; name concrete APIs, data structures, and trade-offs. Keep any code snippet very short."
        );
        assert_eq!(
            effective_mode_prompt(&modes, "meeting"),
            "concise professional meeting reply focused on outcomes, numbers, and next steps. Anchor on specifics instead of generic filler."
        );
    }

    #[test]
    fn shortcut_canonicalization_and_validation() {
        assert_eq!(Shortcuts::default().toggle_copilot, "Alt+R");
        assert_eq!(canonicalize_shortcut("alt+r").unwrap(), "Alt+R");
        assert_eq!(canonicalize_shortcut("ctrl + shift + space").unwrap(), "Ctrl+Shift+Space");
        assert_eq!(canonicalize_shortcut("Shift+Alt+KeyQ").unwrap(), "Alt+Shift+Q");
        assert_eq!(canonicalize_shortcut("F8").unwrap(), "F8");
        assert_eq!(canonicalize_shortcut("ctrl+digit5").unwrap(), "Ctrl+5");
        assert!(canonicalize_shortcut("").is_err());
        assert!(canonicalize_shortcut("R").is_err()); // bare letter would hijack typing
        assert!(canonicalize_shortcut("Ctrl+Nope").is_err());
        assert!(canonicalize_shortcut("Ctrl+Shift").is_err());
        // Canonical forms must round-trip through the plugin parser.
        for s in ["Alt+R", "Ctrl+Shift+Space", "Alt+Shift+Q", "Ctrl+5", "F8", "Alt+1", "Alt+2", "Alt+3", "Alt+P", "Alt+S", "Alt+L"] {
            assert_eq!(canonicalize_shortcut(s).unwrap(), s);
        }
    }

    #[test]
    fn shortcut_defaults_cover_audio_pause_and_listening() {
        let s = Shortcuts::default();
        assert_eq!(s.toggle_copilot, "Alt+R");
        assert_eq!(s.audio_mic, "Alt+1");
        assert_eq!(s.audio_system, "Alt+2");
        assert_eq!(s.audio_both, "Alt+3");
        assert_eq!(s.toggle_pause, "Alt+P");
        assert_eq!(s.toggle_listening, "Alt+S");
        assert_eq!(s.switch_language, "Alt+L");
        let mut seen: Vec<String> = Vec::new();
        for action in ShortcutAction::ALL {
            let raw = action.get(&s);
            assert_eq!(canonicalize_shortcut(raw).unwrap(), raw);
            assert!(!seen.iter().any(|v| v.eq_ignore_ascii_case(raw)));
            seen.push(raw.to_string());
        }
    }

    #[test]
    fn shortcut_validation_canonicalizes_all_and_rejects_duplicates() {
        let input = Shortcuts {
            toggle_copilot: "alt+r".into(),
            audio_mic: "alt+digit1".into(),
            audio_system: "alt+2".into(),
            audio_both: "ctrl + alt + b".into(),
            toggle_pause: "alt+p".into(),
            toggle_listening: "alt+s".into(),
            switch_language: "alt+l".into(),
        };
        let out = canonicalize_shortcuts(&input).unwrap();
        assert_eq!(out.toggle_copilot, "Alt+R");
        assert_eq!(out.audio_mic, "Alt+1");
        assert_eq!(out.audio_system, "Alt+2");
        assert_eq!(out.audio_both, "Ctrl+Alt+B");
        assert_eq!(out.toggle_pause, "Alt+P");
        assert_eq!(out.toggle_listening, "Alt+S");
        assert_eq!(out.switch_language, "Alt+L");

        let mut dup = Shortcuts::default();
        dup.audio_mic = "Alt+2".into();
        let err = canonicalize_shortcuts(&dup).unwrap_err();
        assert!(err.contains("microphone"), "{err}");
        assert!(err.contains("system audio"), "{err}");

        let mut bad = Shortcuts::default();
        bad.toggle_pause = "P".into();
        assert!(canonicalize_shortcuts(&bad).is_err());
    }

    #[test]
    fn old_shortcuts_json_keeps_saved_toggle_and_defaults_new_bindings() {
        // Legacy file with only toggle_copilot deserializes with defaults.
        let raw: Shortcuts = serde_json::from_str(r#"{"toggle_copilot":"alt+c"}"#).unwrap();
        assert_eq!(raw.audio_mic, "Alt+1");
        let loaded = loaded_shortcuts(Some(raw));
        assert_eq!(loaded.toggle_copilot, "Alt+C");
        assert_eq!(loaded.audio_mic, "Alt+1");
        assert_eq!(loaded.audio_system, "Alt+2");
        assert_eq!(loaded.audio_both, "Alt+3");
        assert_eq!(loaded.toggle_pause, "Alt+P");
        assert_eq!(loaded.toggle_listening, "Alt+S");
        assert_eq!(loaded.switch_language, "Alt+L");

        // Invalid / duplicate persisted entries are replaced with free,
        // canonical bindings instead of breaking startup.
        let messy: Shortcuts = serde_json::from_str(
            r#"{"toggle_copilot":"nonsense","audio_mic":"Alt+2","audio_system":"alt+2"}"#,
        )
        .unwrap();
        let loaded = loaded_shortcuts(Some(messy));
        assert_eq!(loaded.toggle_copilot, "Alt+R");
        assert_eq!(loaded.audio_mic, "Alt+2");
        assert_ne!(loaded.audio_system, "Alt+2");
        assert_eq!(canonicalize_shortcut(&loaded.audio_system).unwrap(), loaded.audio_system);
        let mut seen: Vec<&str> = Vec::new();
        for action in ShortcutAction::ALL {
            let value = action.get(&loaded);
            assert_eq!(canonicalize_shortcut(value).unwrap(), value);
            assert!(!seen.iter().any(|v| v.eq_ignore_ascii_case(value)));
            seen.push(value);
        }
    }

    #[test]
    fn overlay_position_is_clamped_into_monitor_work_area() {
        let area = (0, 0, 1366, 720);
        // Saved on a bigger/disconnected display: pulled fully inside.
        assert_eq!(
            clamp_overlay_position(Some((1633, 46)), 540, 330, &[area], Some(area)),
            Some((826, 46))
        );
        // Partially off the right/bottom edge: shifted in just enough.
        assert_eq!(
            clamp_overlay_position(Some((1300, 700)), 540, 330, &[area], Some(area)),
            Some((826, 390))
        );
        // Negative coordinates: clamped to the work area origin.
        assert_eq!(
            clamp_overlay_position(Some((-200, -50)), 540, 330, &[area], Some(area)),
            Some((0, 0))
        );
        // Window bigger than the work area anchors at its origin.
        assert_eq!(
            clamp_overlay_position(Some((100, 100)), 2000, 1200, &[area], Some(area)),
            Some((0, 0))
        );
        // No saved position: leave the configured default alone.
        assert_eq!(
            clamp_overlay_position(None, 540, 330, &[area], Some(area)),
            None
        );
    }

    #[test]
    fn overlay_position_keeps_overlap_monitor_and_falls_back_to_primary() {
        let primary = (0, 0, 1920, 1040);
        let left = (-1280, 0, 1280, 1000);
        let areas = [primary, left];
        // Mostly on the left monitor: stays there instead of jumping primary.
        assert_eq!(
            clamp_overlay_position(Some((-900, 120)), 540, 330, &areas, Some(primary)),
            Some((-900, 120))
        );
        // Hanging off the left monitor: clamped into that monitor.
        assert_eq!(
            clamp_overlay_position(Some((-1400, 120)), 540, 330, &areas, Some(primary)),
            Some((-1280, 120))
        );
        // Completely off all monitors: restored on the primary work area.
        assert_eq!(
            clamp_overlay_position(Some((5000, 5000)), 540, 330, &areas, Some(primary)),
            Some((1380, 710))
        );
        // No monitor info at all: safe default rather than staying off-screen.
        assert_eq!(
            clamp_overlay_position(Some((5000, 5000)), 540, 330, &[], None),
            Some((40, 40))
        );
    }

    #[test]
    fn transcript_entries_flag_questions_link_answers_and_cap() {
        let q = make_transcript_entry(
            "t1".into(),
            "Tell me about yourself?",
            "2026-01-01T00:00:00Z".into(),
        );
        assert!(q.is_question);
        assert!(q.answer.is_none());
        let s = make_transcript_entry(
            "t2".into(),
            "Sounds good, thanks.",
            "2026-01-01T00:00:05Z".into(),
        );
        assert!(!s.is_question);
        let mut list = vec![q, s];
        let qa = QaEntry {
            id: "a1".into(),
            question: "Tell me about yourself?".into(),
            answer: "I build fast web apps.".into(),
            source: "Local draft".into(),
            created_at: "2026-01-01T00:00:02Z".into(),
        };
        let linked = link_transcript_answer(&mut list, "t1", &qa).expect("linked");
        assert_eq!(linked.answer.as_ref().unwrap().answer, "I build fast web apps.");
        assert!(list[0].answer.is_some());
        assert!(link_transcript_answer(&mut list, "missing", &qa).is_none());
        for i in 0..(MAX_TRANSCRIPT_ENTRIES + 5) {
            push_transcript(
                &mut list,
                make_transcript_entry(format!("x{i}"), "line", "t".into()),
            );
        }
        assert_eq!(list.len(), MAX_TRANSCRIPT_ENTRIES);
        assert_eq!(list[0].id, "x5");
    }

    #[test]
    fn session_timeline_records_ordered_turns_and_isolates_clears() {
        let mut d = Data::default();
        let (seq1, epoch) = record_session_turn(&mut d, context::KIND_SPOKEN, "Tell me about Rust.", true);
        let (seq2, _) = record_session_turn(&mut d, context::KIND_TYPED, "Make it shorter.", true);
        assert_eq!((seq1, seq2), (1, 2));
        assert_eq!(d.session_turns.len(), 2);

        assert!(attach_turn_answer(&mut d, seq1, epoch, "A systems language.", "Groq"));
        assert_eq!(d.session_turns[0].answer.as_deref(), Some("A systems language."));

        // Clearing the session bumps the epoch; an answer generated before the
        // clear must not attach to a fresh turn with the same sequence number.
        d.session_turns.clear();
        d.turn_seq = 0;
        d.session_epoch += 1;
        let (new_seq, _) = record_session_turn(&mut d, context::KIND_TYPED, "New conversation.", true);
        assert_eq!(new_seq, 1);
        assert!(!attach_turn_answer(&mut d, 1, epoch, "stale draft", "Groq"));
        assert!(d.session_turns[0].answer.is_none());

        let opts = context_options(&d.settings);
        assert!(opts.enabled && opts.include_typed && opts.include_drafts);
        assert_eq!(opts.budget, "balanced");
    }

    trait ApproxEq {
        fn approx_eq(self, other: f32) -> bool;
    }
    impl ApproxEq for f32 {
        fn approx_eq(self, other: f32) -> bool { (self - other).abs() < 1e-6 }
    }
}
