//! Real voice-activity detection + endpointing for live capture.
//!
//! Uses Silero VAD v6.2 (GGML) through the bundled `loki-vad` sidecar, which
//! wraps whisper.cpp's streaming VAD API (`whisper_vad_detect_speech_no_reset`).
//! Audio is processed in fixed 32 ms frames (512 samples @ 16 kHz):
//!
//!   mic / system chunk -> resample 16k -> 512-sample frame
//!     -> per-frame AGC (boost-only, so quiet speech reaches the model)
//!     -> Silero VAD probability
//!     -> hysteresis endpoint detector (start / end thresholds, min speech,
//!        min silence, pre-roll, max utterance length)
//!     -> finished utterance handed to the transcription worker
//!
//! A conservative energy-based detector exists only as a fallback when the
//! bundled VAD sidecar cannot be started; the normal path is always Silero.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Duration;

use crate::NoWindowExt;

pub const VAD_SAMPLE_RATE: u32 = 16_000;
pub const VAD_FRAME_SAMPLES: usize = 512;
pub const VAD_FRAME_MS: f32 = 32.0;
/// 10 frames = 320 ms of audio kept before speech onset so the first syllable
/// is never clipped by the detector's minimum-speech window.
pub const PRE_ROLL_FRAMES: usize = 10;
/// Once the endpoint detector closes an utterance it has accumulated
/// `min_silence_frames` of non-speech audio (384 ms with the default config).
/// Whisper only needs a short acoustic tail, so keep 5 frames (160 ms) and
/// drop the rest before transcription — less audio means a smaller dynamic
/// Whisper encoder window and a faster reply.
pub const TAIL_KEEP_FRAMES: usize = 5;

// ---------------------------------------------------------------------------
// Level mapping (dBFS -> 0..1) shared by the UI meters / waveform
// ---------------------------------------------------------------------------

/// Map a linear RMS value to a perceptual 0..1 level using dBFS over a
/// -55 dB .. -3 dB window. Quiet speech stays clearly visible on the meters
/// and waveform while true silence maps to 0.
pub fn level_from_rms(rms: f32) -> f32 {
    if !rms.is_finite() || rms <= 1e-6 {
        return 0.0;
    }
    let db = 20.0 * rms.log10();
    ((db + 55.0) / 52.0).clamp(0.0, 1.0)
}

pub fn rms_i16(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples
        .iter()
        .map(|&s| {
            let v = s as f64 / 32768.0;
            v * v
        })
        .sum();
    (sum / samples.len() as f64).sqrt() as f32
}

pub fn rms_f32(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f32 = samples.iter().map(|s| s * s).sum();
    (sum / samples.len() as f32).sqrt()
}

// ---------------------------------------------------------------------------
// Per-frame AGC for the VAD input
// ---------------------------------------------------------------------------

/// Boost-only automatic gain control. The Silero model was trained on
/// normal-level speech and misses very quiet microphones; lifting each quiet
/// frame toward a comfortable RMS (never attenuating loud speech, never
/// boosting digital silence) makes detection robust across speaking volumes.
/// The gain re-targets every frame: it jumps up immediately for quiet speech
/// and drops immediately on a loud frame so the boosted signal never clips
/// (a lingering high gain would hard-clip a sudden cough/laugh).
#[derive(Debug, Clone)]
pub struct Agc {
    target_rms: f32,
    max_gain: f32,
    gain: f32,
    /// Frames below this RMS are background hiss / near-digital silence.
    /// They must never receive the 30x boost below (~-64 dBFS), otherwise a
    /// quiet laptop mic's noise floor is turned into loud "speech" for the
    /// VAD and energy fallback.
    min_boost_rms: f32,
}

impl Default for Agc {
    fn default() -> Self {
        Self {
            target_rms: 0.08,
            max_gain: 30.0,
            gain: 1.0,
            min_boost_rms: 0.0006,
        }
    }
}

impl Agc {
    pub fn reset(&mut self) {
        self.gain = 1.0;
    }

    pub fn gain(&self) -> f32 {
        self.gain
    }

    fn update_gain(&mut self, rms: f32) {
        let desired = if rms >= self.min_boost_rms {
            (self.target_rms / rms).clamp(1.0, self.max_gain)
        } else {
            // Silence / sub-audible hiss: leave untouched.
            1.0
        };
        self.gain = desired;
    }

    /// Process 16-bit PCM frames; output has the same length as the input.
    pub fn process(&mut self, frame: &[i16]) -> Vec<f32> {
        let rms = rms_i16(frame);
        self.update_gain(rms);
        let g = self.gain;
        frame
            .iter()
            .map(|&s| ((s as f32 / 32768.0) * g).clamp(-1.0, 1.0))
            .collect()
    }

    /// Same as [`Agc::process`] for already-normalised f32 frames.
    pub fn process_f32(&mut self, frame: &[f32]) -> Vec<f32> {
        let rms = rms_f32(frame);
        self.update_gain(rms);
        let g = self.gain;
        frame.iter().map(|&s| (s * g).clamp(-1.0, 1.0)).collect()
    }
}

/// Normalise a completed utterance before sending it to Whisper: lift quiet
/// speech toward ~-22 dBFS and tame overly loud / clipped recordings. Whisper
/// is sensitive to level (quiet audio produces empty or wrong transcripts).
pub fn normalize_utterance(samples: &[i16]) -> Vec<i16> {
    let r = rms_i16(samples);
    if r < 1e-4 {
        return samples.to_vec();
    }
    let target = 0.08;
    let gain = (target / r).clamp(0.25, 12.0);
    if (gain - 1.0).abs() < 0.02 {
        return samples.to_vec();
    }
    samples
        .iter()
        .map(|&s| ((s as f32) * gain).round().clamp(-32768.0, 32767.0) as i16)
        .collect()
}

// ---------------------------------------------------------------------------
// Silero VAD sidecar client
// ---------------------------------------------------------------------------

/// One running `loki-vad.exe` process (binary stdin/stdout IPC).
pub struct VadProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl VadProcess {
    pub fn spawn(exe: &Path, model: &Path, _threads: u8) -> Result<Self, String> {
        if !exe.is_file() {
            return Err(format!("VAD helper not found at {}", exe.display()));
        }
        if !model.is_file() {
            return Err(format!("VAD model not found at {}", model.display()));
        }
        // Silero processes one 512-sample frame in ~1 ms. Every extra ggml
        // worker thread spins while waiting for work: benchmarked on this app,
        // 4 threads burned ~0.7 cores continuously and added 46-133 ms frame
        // latency spikes that starved capture, Whisper and the UI. Pin the
        // helper to 1 thread regardless of the Whisper transcription setting.
        let mut child = Command::new(exe)
            .no_window()
            .arg("--vad-model")
            .arg(model)
            .arg("--threads")
            .arg("1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not start VAD helper ({}): {e}", exe.display()))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "VAD helper stdin unavailable".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "VAD helper stdout unavailable".to_string())?;
        let mut proc = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        };
        let mut line = String::new();
        proc.stdout
            .read_line(&mut line)
            .map_err(|e| format!("VAD helper failed to start: {e}"))?;
        if !line.starts_with("READY") {
            let _ = proc.child.kill();
            let _ = proc.child.wait();
            return Err(format!(
                "VAD helper did not become ready (got '{}')",
                line.trim()
            ));
        }
        Ok(proc)
    }

    /// Classify one 32 ms frame, returning Silero's speech probability.
    pub fn process_frame(&mut self, frame: &[f32; VAD_FRAME_SAMPLES]) -> Result<f32, String> {
        let mut buf = Vec::with_capacity(1 + VAD_FRAME_SAMPLES * 4);
        buf.push(0x01);
        for s in frame.iter() {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        self.stdin
            .write_all(&buf)
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("VAD helper write failed: {e}"))?;
        let mut line = String::new();
        let n = self
            .stdout
            .read_line(&mut line)
            .map_err(|e| format!("VAD helper read failed: {e}"))?;
        if n == 0 {
            return Err("VAD helper exited unexpectedly".into());
        }
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("P ") {
            rest.trim()
                .parse::<f32>()
                .map(|p| p.clamp(0.0, 1.0))
                .map_err(|e| format!("Bad VAD probability '{t}': {e}"))
        } else {
            Err(format!("Unexpected VAD helper reply: '{t}'"))
        }
    }

    /// Reset the model's recurrent state between streams.
    pub fn reset(&mut self) -> Result<(), String> {
        self.stdin
            .write_all(&[0x02])
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("VAD helper reset write failed: {e}"))?;
        let mut line = String::new();
        self.stdout
            .read_line(&mut line)
            .map_err(|e| format!("VAD helper reset read failed: {e}"))?;
        Ok(())
    }
}

impl Drop for VadProcess {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(&[0x03]);
        let _ = self.stdin.flush();
        for _ in 0..15 {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Start the helper, run one silent frame to prove the model loads and
/// responds, then shut it down. Used for startup diagnostics/prewarm.
pub fn probe_vad(exe: &Path, model: &Path, threads: u8) -> Result<f32, String> {
    let mut proc = VadProcess::spawn(exe, model, threads)?;
    let silent = [0f32; VAD_FRAME_SAMPLES];
    // First frame warms the model; a zero frame is effectively a no-op.
    let _ = proc.process_frame(&silent)?;
    proc.reset()?;
    proc.process_frame(&silent)
}

// ---------------------------------------------------------------------------
// Endpoint detection state machine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct EndpointConfig {
    /// Probability needed to begin a speech onset.
    pub start_threshold: f32,
    /// Probability below which a frame counts as non-speech once active
    /// (hysteresis: speech between end/start thresholds continues).
    pub end_threshold: f32,
    /// Consecutive speech frames required before an onset becomes an utterance.
    pub min_speech_frames: usize,
    /// Consecutive non-speech frames that end the utterance.
    pub min_silence_frames: usize,
    /// After this many consecutive non-speech frames (while speech is still
    /// active) signal a provisional endpoint so the worker can start a
    /// speculative transcription early. Must be smaller than
    /// `min_silence_frames`; 0 disables speculation.
    pub speculative_silence_frames: usize,
    /// Hard cap on one utterance; forces a cut so latency stays bounded.
    pub max_utterance_frames: usize,
}

impl Default for EndpointConfig {
    fn default() -> Self {
        Self {
            start_threshold: 0.5,
            end_threshold: 0.35,
            min_speech_frames: 6,      // 192 ms
            // 12 frames = 384 ms. Cut at the first real pause instead of
            // waiting 640 ms; incomplete transcripts are still held and
            // merged by the transcription worker, so nothing is answered
            // in fragments.
            min_silence_frames: 12,
            // 6 frames = 192 ms: start decoding halfway through the silent
            // endpoint wait. If speech resumes, the speculative result is
            // discarded and nothing is shown.
            speculative_silence_frames: 6,
            max_utterance_frames: 625, // 20 s
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EndpointAction {
    pub speech_started: bool,
    pub speech_ended: bool,
    pub truncated: bool,
    pub active: bool,
    /// Speech has paused long enough to start a speculative decode, but the
    /// real endpoint has not fired yet (the speaker may resume).
    pub speculative_end: bool,
}

/// Hysteresis endpoint detector. Works directly on VAD probabilities, so
/// end-of-speech is driven by the model's speech evidence — never by a raw
/// loudness threshold.
#[derive(Debug, Clone)]
pub struct EndpointDetector {
    cfg: EndpointConfig,
    active: bool,
    onset_run: usize,
    silence_run: usize,
    active_frames: usize,
    last_prob: f32,
}

impl EndpointDetector {
    pub fn new(cfg: EndpointConfig) -> Self {
        Self {
            cfg,
            active: false,
            onset_run: 0,
            silence_run: 0,
            active_frames: 0,
            last_prob: 0.0,
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn last_prob(&self) -> f32 {
        self.last_prob
    }

    pub fn config(&self) -> EndpointConfig {
        self.cfg
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.onset_run = 0;
        self.silence_run = 0;
        self.active_frames = 0;
        self.last_prob = 0.0;
    }

    pub fn push(&mut self, prob: f32) -> EndpointAction {
        let prob = prob.clamp(0.0, 1.0);
        self.last_prob = prob;
        let mut action = EndpointAction {
            active: self.active,
            ..Default::default()
        };
        if !self.active {
            // Hysteresis while collecting the onset: need start_threshold
            // to open a candidate, then end_threshold keeps it alive.
            let onset_frame =
                prob >= self.cfg.start_threshold || (self.onset_run > 0 && prob >= self.cfg.end_threshold);
            if onset_frame {
                self.onset_run += 1;
                if self.onset_run >= self.cfg.min_speech_frames {
                    self.active = true;
                    self.onset_run = 0;
                    self.silence_run = 0;
                    self.active_frames = 0;
                    action.speech_started = true;
                    action.active = true;
                }
            } else {
                self.onset_run = 0;
            }
        } else {
            self.active_frames += 1;
            if prob < self.cfg.end_threshold {
                self.silence_run += 1;
                if self.cfg.speculative_silence_frames > 0
                    && self.silence_run == self.cfg.speculative_silence_frames
                    && self.silence_run < self.cfg.min_silence_frames
                {
                    action.speculative_end = true;
                }
            } else {
                self.silence_run = 0;
            }
            if self.silence_run >= self.cfg.min_silence_frames {
                self.active = false;
                action.speech_ended = true;
                action.active = false;
                self.silence_run = 0;
                self.active_frames = 0;
                self.onset_run = 0;
            } else if self.active_frames >= self.cfg.max_utterance_frames {
                self.active = false;
                action.speech_ended = true;
                action.truncated = true;
                action.active = false;
                self.silence_run = 0;
                self.active_frames = 0;
                self.onset_run = 0;
            }
        }
        action
    }
}

// ---------------------------------------------------------------------------
// Fallback acoustic detector (only used if the VAD sidecar cannot run)
// ---------------------------------------------------------------------------

/// Adaptive energy detector with a tracked noise floor. This is a safety net
/// for broken installs, not the normal path.
#[derive(Debug, Clone)]
pub struct EnergyVad {
    noise: f32,
}

impl Default for EnergyVad {
    fn default() -> Self {
        Self { noise: 0.004 }
    }
}

impl EnergyVad {
    pub fn process(&mut self, frame: &[f32]) -> f32 {
        let r = rms_f32(frame);
        if r < self.noise * 2.0 || r < 0.01 {
            self.noise = (self.noise * 0.995 + r * 0.005).clamp(0.0005, 0.05);
        }
        let threshold = (self.noise * 3.2).clamp(0.012, 0.09);
        // Map the margin over threshold into a probability-like score so the
        // same hysteresis endpoint logic applies.
        if r <= threshold * 0.55 {
            0.0
        } else if r >= threshold * 1.6 {
            1.0
        } else {
            ((r - threshold * 0.55) / (threshold * 1.05)).clamp(0.0, 1.0)
        }
    }
}

// ---------------------------------------------------------------------------
// Live pipeline (shared by capture thread and integration tests)
// ---------------------------------------------------------------------------

pub enum VadBackend {
    Silero(VadProcess),
    Energy(EnergyVad),
}

#[derive(Debug, Clone, Copy)]
pub struct FrameOutcome {
    pub prob: f32,
    pub speech_active: bool,
    pub speech_started: bool,
    pub speech_ended: bool,
    pub truncated: bool,
    pub speculative_end: bool,
}

/// How strongly the VAD actually heard speech while assembling an utterance.
/// Used to reject junk (clicks, coughs, digital silence, noise bursts) before
/// paying for a Whisper decode or showing a hallucinated line.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct UtteranceQuality {
    /// Frames in the detector's active region (onsets + trailing silence,
    /// excluding pre-roll) used as the denominator for speech evidence.
    pub active_frames: u32,
    /// Frames with Silero probability at/above the onset threshold.
    pub speech_frames: u32,
    pub peak_prob: f32,
    /// RMS of the final utterance audio (raw, not AGC-boosted).
    pub rms: f32,
}

impl UtteranceQuality {
    pub fn speech_ratio(&self) -> f32 {
        if self.active_frames == 0 {
            0.0
        } else {
            self.speech_frames as f32 / self.active_frames as f32
        }
    }

    /// Gate before transcription: at least ~256 ms of confident speech, a
    /// decent voiced ratio, and above digital-silence level.
    pub fn worth_transcribing(&self) -> bool {
        self.speech_frames >= 8
            && self.peak_prob >= 0.6
            && self.speech_ratio() >= 0.25
            && self.rms >= 0.0002
    }
}

/// A finished utterance plus the evidence needed to gate it.
#[derive(Debug, Clone)]
pub struct FinishedUtterance {
    pub samples: Vec<i16>,
    pub quality: UtteranceQuality,
}

/// End-to-end live processing: AGC -> VAD backend -> endpoint detector ->
/// pre-roll + utterance assembly. Feed it fixed 512-sample frames at 16 kHz.
pub struct LiveVadPipeline {
    backend: VadBackend,
    agc: Agc,
    endpoint: EndpointDetector,
    pre_roll: VecDeque<Vec<i16>>,
    utterance: Vec<i16>,
    in_speech: bool,
    /// Consecutive low-probability frames at the end of the active utterance
    /// (trimmed down to TAIL_KEEP_FRAMES when the endpoint fires).
    silence_tail: usize,
    active_frames: u32,
    speech_frames: u32,
    peak_prob: f32,
}

impl LiveVadPipeline {
    pub fn new(exe: &Path, model: &Path, threads: u8) -> Result<Self, String> {
        let proc = VadProcess::spawn(exe, model, threads)?;
        Ok(Self::with_backend(VadBackend::Silero(proc)))
    }

    pub fn energy_fallback() -> Self {
        Self::with_backend(VadBackend::Energy(EnergyVad::default()))
    }

    fn with_backend(backend: VadBackend) -> Self {
        Self {
            backend,
            agc: Agc::default(),
            endpoint: EndpointDetector::new(EndpointConfig::default()),
            pre_roll: VecDeque::with_capacity(PRE_ROLL_FRAMES),
            utterance: Vec::new(),
            in_speech: false,
            silence_tail: 0,
            active_frames: 0,
            speech_frames: 0,
            peak_prob: 0.0,
        }
    }

    pub fn uses_silero(&self) -> bool {
        matches!(self.backend, VadBackend::Silero(_))
    }

    /// Drop all in-progress utterance/detector state (e.g. when the
    /// transcriber is paused and resumed) without changing the detector
    /// configuration. The Silero helper is reset too so its LSTM state
    /// cannot carry audio across the pause boundary; if that fails we fall
    /// back to the acoustic detector.
    pub fn reset_session(&mut self) {
        if let VadBackend::Silero(proc) = &mut self.backend {
            if let Err(e) = proc.reset() {
                eprintln!("[loki] VAD reset failed ({e}); using acoustic fallback");
                self.degrade_to_energy_fallback();
                return;
            }
        }
        self.endpoint.reset();
        self.pre_roll.clear();
        self.utterance.clear();
        self.in_speech = false;
        self.silence_tail = 0;
        self.active_frames = 0;
        self.speech_frames = 0;
        self.peak_prob = 0.0;
        self.agc.reset();
    }

    /// Replace a failed backend with the acoustic fallback, keeping the
    /// detector configuration; resets detector/utterance state.
    pub fn degrade_to_energy_fallback(&mut self) {
        self.backend = VadBackend::Energy(EnergyVad::default());
        self.endpoint.reset();
        self.pre_roll.clear();
        self.utterance.clear();
        self.in_speech = false;
        self.silence_tail = 0;
        self.active_frames = 0;
        self.speech_frames = 0;
        self.peak_prob = 0.0;
        self.agc.reset();
    }

    fn quality_of(&self, samples: &[i16]) -> UtteranceQuality {
        UtteranceQuality {
            active_frames: self.active_frames,
            speech_frames: self.speech_frames,
            peak_prob: self.peak_prob,
            rms: rms_i16(samples),
        }
    }

    /// Copy the current in-progress utterance, trimmed to the same short
    /// acoustic tail a finished utterance keeps. Called when the endpoint
    /// signals a provisional end so a speculative decode sees byte-identical
    /// audio to the final utterance (same normalized WAV, same audio_ctx).
    pub fn provisional_utterance(&self) -> Option<FinishedUtterance> {
        if !self.in_speech || self.utterance.is_empty() {
            return None;
        }
        let drop_frames = self.silence_tail.saturating_sub(TAIL_KEEP_FRAMES);
        let cut = (drop_frames * VAD_FRAME_SAMPLES).min(self.utterance.len());
        let samples = self.utterance[..self.utterance.len() - cut].to_vec();
        let quality = self.quality_of(&samples);
        Some(FinishedUtterance { samples, quality })
    }

    /// Process one frame (<= 512 samples; shorter frames are zero-padded).
    /// Returns the per-frame outcome and, when an utterance ends, its audio.
    pub fn process_frame(&mut self, frame: &[i16]) -> Result<(FrameOutcome, Option<Vec<i16>>), String> {
        let (out, finished) = self.process_frame_detailed(frame)?;
        Ok((out, finished.map(|f| f.samples)))
    }

    /// Like [`LiveVadPipeline::process_frame`] but also returns VAD quality
    /// evidence for the finished utterance (used to filter junk audio).
    pub fn process_frame_detailed(
        &mut self,
        frame: &[i16],
    ) -> Result<(FrameOutcome, Option<FinishedUtterance>), String> {
        let mut pcm = [0i16; VAD_FRAME_SAMPLES];
        let n = frame.len().min(VAD_FRAME_SAMPLES);
        pcm[..n].copy_from_slice(&frame[..n]);

        let agc_frame = self.agc.process(&pcm);
        let mut f32_frame = [0f32; VAD_FRAME_SAMPLES];
        for (i, v) in agc_frame.iter().enumerate().take(VAD_FRAME_SAMPLES) {
            f32_frame[i] = *v;
        }

        let prob = match &mut self.backend {
            VadBackend::Silero(p) => p.process_frame(&f32_frame)?,
            VadBackend::Energy(e) => e.process(&f32_frame),
        };
        let cfg = self.endpoint.config();
        let act = self.endpoint.push(prob);
        let end_threshold = cfg.end_threshold;
        let mut finished: Option<FinishedUtterance> = None;

        if !self.in_speech {
            self.pre_roll.push_back(pcm.to_vec());
            while self.pre_roll.len() > PRE_ROLL_FRAMES {
                self.pre_roll.pop_front();
            }
            if act.speech_started {
                self.in_speech = true;
                self.silence_tail = 0;
                self.utterance.clear();
                for f in self.pre_roll.drain(..) {
                    self.utterance.extend_from_slice(&f);
                }
                // The onset window's frames were speech by definition (the
                // detector requires min_speech_frames of them), even though
                // they came before the active branch below.
                self.active_frames = cfg.min_speech_frames as u32;
                self.speech_frames = cfg.min_speech_frames as u32;
                self.peak_prob = prob.max(0.0);
            }
        } else {
            self.utterance.extend_from_slice(&pcm);
            self.active_frames += 1;
            if prob >= cfg.start_threshold {
                self.speech_frames += 1;
            }
            if prob > self.peak_prob {
                self.peak_prob = prob;
            }
            if prob < end_threshold {
                self.silence_tail += 1;
            } else {
                self.silence_tail = 0;
            }
            if act.speech_ended {
                // Drop the excess trailing non-speech frames the endpoint
                // waited on; keep a short natural tail for Whisper.
                let drop_frames = self.silence_tail.saturating_sub(TAIL_KEEP_FRAMES);
                if drop_frames > 0 {
                    let cut = (drop_frames * VAD_FRAME_SAMPLES).min(self.utterance.len());
                    self.utterance.truncate(self.utterance.len() - cut);
                }
                self.in_speech = false;
                self.silence_tail = 0;
                let samples = std::mem::take(&mut self.utterance);
                let quality = self.quality_of(&samples);
                self.active_frames = 0;
                self.speech_frames = 0;
                self.peak_prob = 0.0;
                finished = Some(FinishedUtterance { samples, quality });
                self.pre_roll.clear();
            }
        }

        Ok((
            FrameOutcome {
                prob,
                speech_active: act.active,
                speech_started: act.speech_started,
                speech_ended: act.speech_ended,
                truncated: act.truncated,
                speculative_end: act.speculative_end,
            },
            finished,
        ))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub mod test_support {
    use std::fs;
    use std::path::PathBuf;

    /// Minimal 16-bit PCM WAV parser (mono/multi-channel, any rate -> 16k mono).
    pub fn read_wav_16k_mono(path: &PathBuf) -> Result<Vec<i16>, String> {
        let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if raw.len() < 44 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
            return Err("not a RIFF/WAVE file".into());
        }
        let mut pos = 12usize;
        let mut channels = 1u16;
        let mut rate = 16_000u32;
        let mut bits = 16u16;
        let mut data: Option<&[u8]> = None;
        while pos + 8 <= raw.len() {
            let id = &raw[pos..pos + 4];
            let size = u32::from_le_bytes(raw[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body_start = pos + 8;
            let body_end = (body_start + size).min(raw.len());
            if id == b"fmt " && size >= 16 {
                channels = u16::from_le_bytes(raw[body_start + 2..body_start + 4].try_into().unwrap());
                rate = u32::from_le_bytes(raw[body_start + 4..body_start + 8].try_into().unwrap());
                bits = u16::from_le_bytes(raw[body_start + 14..body_start + 16].try_into().unwrap());
            } else if id == b"data" {
                data = Some(&raw[body_start..body_end]);
                break;
            }
            pos = body_start + size + (size & 1);
        }
        let data = data.ok_or("WAV has no data chunk")?;
        if bits != 16 {
            return Err(format!("only 16-bit PCM WAV is supported (got {bits}-bit)"));
        }
        let ch = channels.max(1) as usize;
        let mut mono: Vec<i16> = Vec::with_capacity(data.len() / (2 * ch));
        for frame in data.chunks_exact(2 * ch) {
            let mut sum = 0i32;
            for c in 0..ch {
                let s = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]) as i32;
                sum += s;
            }
            mono.push((sum / ch as i32) as i16);
        }
        if rate == 16_000 {
            return Ok(mono);
        }
        // Box-average decimation / linear interpolation to 16 kHz.
        let from = rate as u64;
        let to = 16_000u64;
        let out_len = ((mono.len() as u64 * to) / from).max(1) as usize;
        let mut out = Vec::with_capacity(out_len);
        if from > to {
            for i in 0..out_len {
                let start = (i as u64 * from / to) as usize;
                let end = (((i as u64 + 1) * from / to) as usize).min(mono.len()).max(start + 1);
                let slice = &mono[start.min(mono.len() - 1)..end.min(mono.len())];
                let avg = slice.iter().map(|&s| s as i64).sum::<i64>() / slice.len().max(1) as i64;
                out.push(avg as i16);
            }
        } else {
            for i in 0..out_len {
                let posf = i as f64 * from as f64 / to as f64;
                let i0 = (posf.floor() as usize).min(mono.len() - 1);
                let i1 = (i0 + 1).min(mono.len() - 1);
                let frac = (posf - i0 as f64) as f32;
                let v = mono[i0] as f32 * (1.0 - frac) + mono[i1] as f32 * frac;
                out.push(v.round() as i16);
            }
        }
        Ok(out)
    }

    pub fn write_wav_16k_mono(path: &PathBuf, samples: &[i16]) -> Result<(), String> {
        let mut out = Vec::with_capacity(44 + samples.len() * 2);
        let data_len = (samples.len() * 2) as u32;
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&16_000u32.to_le_bytes());
        out.extend_from_slice(&32_000u32.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        fs::write(path, out).map_err(|e| format!("write {}: {e}", path.display()))
    }

    /// Deterministic pseudo-noise (uniform sum approximating Gaussian).
    pub fn add_noise(samples: &[i16], sigma: f32, seed: u64) -> Vec<i16> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        samples
            .iter()
            .map(|&s| {
                let g = (next() + next() + next()) / 1.732;
                ((s as f32 / 32768.0 + g * sigma) * 32768.0)
                    .round()
                    .clamp(-32768.0, 32767.0) as i16
            })
            .collect()
    }

    pub fn scale(samples: &[i16], gain: f32) -> Vec<i16> {
        samples
            .iter()
            .map(|&s| ((s as f32) * gain).round().clamp(-32768.0, 32767.0) as i16)
            .collect()
    }

    pub fn silence(seconds: f32) -> Vec<i16> {
        vec![0i16; (seconds * 16_000.0) as usize]
    }

    pub fn noise_only(seconds: f32, sigma: f32, seed: u64) -> Vec<i16> {
        add_noise(&vec![0i16; (seconds * 16_000.0) as usize], sigma, seed)
    }

    pub fn concat(parts: &[&[i16]]) -> Vec<i16> {
        let mut out = Vec::new();
        for p in parts {
            out.extend_from_slice(p);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;
    use std::path::PathBuf;

    fn env_path(key: &str, default: &str) -> PathBuf {
        match std::env::var(key) {
            Ok(v) if !v.trim().is_empty() => PathBuf::from(v),
            _ => PathBuf::from(default),
        }
    }

    fn test_vad_exe() -> PathBuf {
        // cargo test runs with the package root (src-tauri) as cwd.
        env_path(
            "LOKI_TEST_VAD_EXE",
            r"binaries\loki-vad-x86_64-pc-windows-gnu.exe",
        )
    }

    fn test_vad_model() -> PathBuf {
        env_path("LOKI_TEST_VAD_MODEL", r"resources\ggml-silero-v6.2.0.bin")
    }

    fn test_wav() -> PathBuf {
        env_path("LOKI_TEST_WAV", r"C:\Users\hp\AppData\Local\Temp\opencode\stt-test.wav")
    }

    fn frames_of(samples: &[i16]) -> Vec<&[i16]> {
        samples.chunks(VAD_FRAME_SAMPLES).collect()
    }

    /// Run a full waveform through the same LiveVadPipeline the capture thread
    /// uses. Returns (utterances, per-frame probs, active flags).
    pub fn run_pipeline(samples: &[i16]) -> Result<(Vec<(Vec<i16>, bool)>, Vec<f32>, Vec<bool>), String> {
        let mut pipe = LiveVadPipeline::new(&test_vad_exe(), &test_vad_model(), 2)?;
        let mut utterances = Vec::new();
        let mut probs = Vec::new();
        let mut active = Vec::new();
        for frame in samples.chunks(VAD_FRAME_SAMPLES) {
            let (out, done) = pipe.process_frame(frame)?;
            probs.push(out.prob);
            active.push(out.speech_active);
            if let Some(utt) = done {
                utterances.push((utt, out.truncated));
            }
        }
        Ok((utterances, probs, active))
    }

    #[test]
    fn level_mapping_is_db_based_and_bounded() {
        assert_eq!(level_from_rms(0.0), 0.0);
        assert_eq!(level_from_rms(f32::NAN), 0.0);
        let quiet = level_from_rms(0.01);
        let normal = level_from_rms(0.05);
        let loud = level_from_rms(0.3);
        assert!(quiet > 0.2 && quiet < 0.4, "quiet={quiet}");
        assert!(normal > quiet, "normal={normal}");
        assert!(loud > normal && loud <= 1.0, "loud={loud}");
        assert_eq!(level_from_rms(1.0), 1.0);
    }

    #[test]
    fn agc_boosts_quiet_and_leaves_loud_alone() {
        let mut agc = Agc::default();
        // 512 samples of a 1 kHz-ish quiet tone at rms 0.02.
        let quiet: Vec<i16> = (0..VAD_FRAME_SAMPLES)
            .map(|i| {
                let v = ((i as f32) * 0.2).sin() * 0.02 * 32768.0;
                v as i16
            })
            .collect();
        let out = agc.process(&quiet);
        let r_out = rms_f32(&out);
        assert!(r_out > 0.06 && r_out < 0.1, "r_out={r_out}");
        let mut agc2 = Agc::default();
        let loud: Vec<i16> = quiet.iter().map(|&s| (s as f32 * 20.0).clamp(-32768.0, 32767.0) as i16).collect();
        let out2 = agc2.process(&loud);
        assert!((agc2.gain() - 1.0).abs() < 1e-3, "loud gain={}", agc2.gain());
        assert!(rms_f32(&out2) > 0.25, "loud rms={}", rms_f32(&out2));
        // Digital silence is never amplified.
        let mut agc3 = Agc::default();
        let zeros = vec![0i16; VAD_FRAME_SAMPLES];
        let z = agc3.process(&zeros);
        assert_eq!(rms_f32(&z), 0.0);
        assert_eq!(agc3.gain(), 1.0);
    }

    #[test]
    fn agc_drops_gain_immediately_on_loud_frame_without_clipping() {
        let mut agc = Agc::default();
        let quiet: Vec<i16> = vec![600; VAD_FRAME_SAMPLES]; // rms ~0.018 -> ~4.4x
        let _ = agc.process(&quiet);
        let hot = agc.gain();
        assert!(hot > 3.0, "hot={hot}");
        // A loud frame immediately drops the gain, so its boosted output
        // stays unclipped rather than hard-clipping at full scale.
        let loud: Vec<i16> = vec![12000; VAD_FRAME_SAMPLES];
        let out = agc.process(&loud);
        assert!((agc.gain() - 1.0).abs() < 1e-3, "gain={}", agc.gain());
        assert!(rms_f32(&out) > 0.3 && rms_f32(&out) < 0.4, "rms={}", rms_f32(&out));
        // Quiet speech immediately gets boosted again.
        let _ = agc.process(&quiet);
        assert!(agc.gain() > 3.0, "gain={}", agc.gain());
    }

    #[test]
    fn agc_leaves_sub_audible_noise_unboosted() {
        let mut agc = Agc::default();
        // RMS ~0.00018 (-75 dBFS): laptop hiss / quantization floor.
        let quiet_noise: Vec<i16> = (0..VAD_FRAME_SAMPLES)
            .map(|i| if i % 2 == 0 { 4 } else { -4 })
            .collect();
        let out = agc.process(&quiet_noise);
        assert!((agc.gain() - 1.0).abs() < 1e-3, "gain={}", agc.gain());
        assert!(rms_f32(&out) < 0.001, "boosted noise rms={}", rms_f32(&out));
    }

    #[test]
    fn utterance_quality_gate_rejects_brief_or_quiet_junk() {
        let good = UtteranceQuality {
            active_frames: 40,
            speech_frames: 25,
            peak_prob: 0.95,
            rms: 0.02,
        };
        assert!(good.worth_transcribing());
        // A short click that barely opened the onset window.
        assert!(!UtteranceQuality {
            speech_frames: 6,
            ..good
        }
        .worth_transcribing());
        // Weak evidence.
        assert!(!UtteranceQuality {
            peak_prob: 0.55,
            ..good
        }
        .worth_transcribing());
        // Mostly silence with a tiny blip.
        assert!(!UtteranceQuality {
            active_frames: 200,
            speech_frames: 20,
            ..good
        }
        .worth_transcribing());
        // Digital silence.
        assert!(!UtteranceQuality {
            rms: 0.0,
            ..good
        }
        .worth_transcribing());
    }

    #[test]
    fn endpoint_signals_speculative_end_before_real_endpoint() {
        let cfg = EndpointConfig::default();
        assert!(cfg.speculative_silence_frames > 0);
        assert!(cfg.speculative_silence_frames < cfg.min_silence_frames);
        let mut d = EndpointDetector::new(cfg);
        for _ in 0..6 {
            d.push(0.9);
        }
        assert!(d.is_active());
        for i in 1..=cfg.speculative_silence_frames {
            let a = d.push(0.1);
            assert_eq!(a.speculative_end, i == cfg.speculative_silence_frames);
            assert!(!a.speech_ended && a.active);
        }
        // Speech resumes: no real endpoint, silence counter resets.
        let resumed = d.push(0.9);
        assert!(!resumed.speech_ended && !resumed.speculative_end && resumed.active);
        for i in 1..=cfg.min_silence_frames {
            let a = d.push(0.05);
            assert!(!a.speculative_end || i == cfg.speculative_silence_frames);
            if i == cfg.min_silence_frames {
                assert!(a.speech_ended && !a.active);
            } else {
                assert!(!a.speech_ended);
            }
        }
    }

    #[test]
    fn provisional_utterance_matches_final_audio_after_quiet_endpoint() {
        let mut pipe = LiveVadPipeline::energy_fallback();
        // Loud tone long enough to open speech, then silence until the
        // speculative signal fires.
        let mut tone = Vec::new();
        for i in 0..(16_000usize / 2) {
            let v = ((i as f32) * 0.12).sin() * 0.5 * 32767.0;
            tone.push(v as i16);
        }
        for frame in concat(&[&silence(0.2), &tone]).chunks(VAD_FRAME_SAMPLES) {
            let (out, _done) = pipe.process_frame_detailed(frame).unwrap();
            assert!(!out.speculative_end);
        }
        let mut provisional = None;
        let mut final_utt = None;
        for frame in silence(1.5).chunks(VAD_FRAME_SAMPLES) {
            let (out, done) = pipe.process_frame_detailed(frame).unwrap();
            if out.speculative_end && provisional.is_none() {
                provisional = pipe.provisional_utterance();
            }
            if let Some(fin) = done {
                final_utt = Some(fin);
                break;
            }
        }
        let provisional = provisional.expect("speculative end should expose provisional audio");
        let final_utt = final_utt.expect("endpoint should close the utterance");
        assert_eq!(provisional.samples, final_utt.samples);
    }

    #[test]
    fn normalize_utterance_lifts_quiet_and_tames_loud() {
        let base: Vec<i16> = (0..16_000)
            .map(|i| (((i as f32) * 0.05).sin() * 0.03 * 32768.0) as i16)
            .collect();
        let quiet: Vec<i16> = base.iter().map(|&s| s / 4).collect();
        let n = normalize_utterance(&quiet);
        let r = rms_i16(&n);
        assert!(r > 0.06 && r < 0.1, "normalised quiet rms={r}");
        // Loud input is attenuated toward the target.
        let loud: Vec<i16> = base.iter().map(|&s| (s as f32 * 6.0).clamp(-32768.0, 32767.0) as i16).collect();
        let nl = normalize_utterance(&loud);
        let rl = rms_i16(&nl);
        assert!(rl < rms_i16(&loud), "loud rms {rl} should drop");
        // Digital silence is untouched.
        let z = vec![0i16; 512];
        assert_eq!(normalize_utterance(&z), z);
    }

    #[test]
    fn endpoint_starts_after_min_speech_and_resets_on_dip() {
        let mut d = EndpointDetector::new(EndpointConfig::default());
        // A brief blip shorter than min_speech must not start an utterance.
        for _ in 0..(EndpointConfig::default().min_speech_frames - 1) {
            let a = d.push(0.9);
            assert!(!a.speech_started && !a.active);
        }
        let reset = d.push(0.05);
        assert!(!reset.active);
        // Now speak long enough.
        let mut started_at = None;
        for i in 0..6 {
            let a = d.push(0.8);
            if a.speech_started {
                started_at = Some(i);
            }
        }
        assert_eq!(started_at, Some(5), "starts on the 6th consecutive speech frame");
        assert!(d.is_active());
    }

    #[test]
    fn endpoint_hysteresis_continues_between_thresholds() {
        let mut d = EndpointDetector::new(EndpointConfig::default());
        for _ in 0..6 {
            d.push(0.9);
        }
        assert!(d.is_active());
        // Mid-probability frames (between end and start) neither end speech
        // nor reset the silence counter.
        for _ in 0..10 {
            let a = d.push(0.42);
            assert!(!a.speech_ended && a.active);
        }
        // Low frames below end threshold count toward endpoint.
        for _ in 0..(EndpointConfig::default().min_silence_frames - 1) {
            let a = d.push(0.1);
            assert!(!a.speech_ended);
        }
        // A speech frame resets the silence run.
        let a = d.push(0.9);
        assert!(!a.speech_ended && a.active);
        for _ in 0..(EndpointConfig::default().min_silence_frames - 1) {
            let a = d.push(0.0);
            assert!(!a.speech_ended);
        }
        let a = d.push(0.0);
        assert!(a.speech_ended && !a.active && !a.truncated);
        // Detector is ready for the next utterance.
        for _ in 0..6 {
            d.push(0.9);
        }
        assert!(d.is_active());
    }

    #[test]
    fn endpoint_forces_cut_at_max_length() {
        let cfg = EndpointConfig {
            max_utterance_frames: 12,
            ..EndpointConfig::default()
        };
        let mut d = EndpointDetector::new(cfg);
        for _ in 0..6 {
            d.push(0.9);
        }
        // Onset frames bring the detector active; the cap counts active
        // frames after onset, so 12 further speech frames force the cut.
        let mut ended = None;
        for i in 0..12 {
            let a = d.push(0.9);
            if a.speech_ended {
                ended = Some((i, a.truncated));
            }
        }
        assert_eq!(ended, Some((11, true)), "cut after 12 active frames");
        assert!(!d.is_active());
    }

    #[test]
    fn energy_fallback_pipeline_detects_tone_over_silence() {
        let mut pipe = LiveVadPipeline::energy_fallback();
        assert!(!pipe.uses_silero());
        // Silence: no utterance.
        let mut got = Vec::new();
        for frame in silence(1.0).chunks(VAD_FRAME_SAMPLES) {
            let (_, done) = pipe.process_frame(frame).unwrap();
            if let Some(u) = done {
                got.push(u);
            }
        }
        assert!(got.is_empty());
        // Loud modulated tone for 1s then silence: one utterance.
        let mut tone = Vec::new();
        for i in 0..(16_000usize) {
            let env = if (i / 1600) % 2 == 0 { 0.6 } else { 0.2 };
            let v = ((i as f32) * 0.12).sin() * env * 16000.0;
            tone.push(v as i16);
        }
        let signal = concat(&[&silence(0.3), &tone, &silence(1.0)]);
        let mut utts = Vec::new();
        for frame in signal.chunks(VAD_FRAME_SAMPLES) {
            let (_, done) = pipe.process_frame(frame).unwrap();
            if let Some(u) = done {
                utts.push(u);
            }
        }
        assert_eq!(utts.len(), 1, "expected one utterance, got {}", utts.len());
        assert!(utts[0].len() >= 16_000, "utterance too short: {}", utts[0].len());
    }

    #[test]
    #[ignore]
    fn silero_probe_and_speech_levels_integration() {
        let exe = test_vad_exe();
        let model = test_vad_model();
        let prob = probe_vad(&exe, &model, 2).expect("VAD probe should succeed");
        assert!(prob < 0.5, "silence probability should be low, got {prob}");

        let wav = test_wav();
        let base = read_wav_16k_mono(&wav).expect("test wav");
        assert!(base.len() > 16_000 * 10, "test wav too short");

        // Speech at normal, quiet, very quiet, clipped-loud and noisy levels
        // must all produce at least one utterance.
        let quiet_10 = scale(&base, 0.1);
        let quiet_03 = scale(&base, 0.03);
        let loud = scale(&base, 2.5);
        let quiet_noisy = add_noise(&scale(&base, 0.05), 0.008, 42);
        let cases: Vec<(&str, Vec<i16>, bool)> = vec![
            ("normal", base.clone(), true),
            ("quiet_0.1", quiet_10, true),
            ("quiet_0.03", quiet_03, true),
            ("loud_2.5x", loud, true),
            ("quiet+noise", quiet_noisy, true),
            ("silence", silence(4.0), false),
            ("noise_only", noise_only(4.0, 0.02, 7), false),
        ];
        for (name, signal, expect_speech) in cases {
            let (utts, probs, _active) = run_pipeline(&signal).unwrap_or_else(|e| panic!("{name}: {e}"));
            let speech_frames = probs.iter().filter(|&&p| p >= 0.5).count();
            if expect_speech {
                assert!(!utts.is_empty(), "{name}: expected an utterance (speech frames={speech_frames})");
                let total: usize = utts.iter().map(|(u, _)| u.len()).sum();
                assert!(total >= 16_000 * 2, "{name}: utterance too short ({total} samples)");
            } else {
                assert!(utts.is_empty(), "{name}: false speech detected ({} utterances, speech frames={speech_frames})", utts.len());
                let max_p = probs.iter().cloned().fold(0.0f32, f32::max);
                assert!(max_p < 0.5, "{name}: max prob {max_p}");
            }
        }
    }

    #[test]
    #[ignore]
    fn silero_pipeline_splits_turns_on_silence_integration() {
        let wav = test_wav();
        let base = read_wav_16k_mono(&wav).expect("test wav");
        // Take the first ~8 s of speech (starts speaking around 1.5 s), then
        // 1.5 s of silence, then more speech. Expect at least two utterances
        // with the endpoint ending the first inside the silence gap.
        let first = &base[..(16_000 * 9).min(base.len())];
        let second = &base[(16_000 * 12).min(base.len())..(16_000 * 17).min(base.len())];
        let signal = concat(&[&silence(0.5), first, &silence(1.5), second, &silence(1.5)]);
        let (utts, _probs, active) = run_pipeline(&signal).unwrap();
        assert!(utts.len() >= 2, "expected split utterances, got {}", utts.len());
        assert!(active.iter().any(|&a| a), "expected active speech frames");
        // Last active frame must be false (silence closed the turn).
        assert_eq!(active.last().copied(), Some(false));
    }
}
