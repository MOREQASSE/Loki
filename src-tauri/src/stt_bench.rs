//! Local STT benchmark harness (ignored test — run manually).
//!
//! Run from `src-tauri`:
//! ```text
//! cargo test --lib stt_benchmark -- --ignored --nocapture
//! ```
//!
//! Environment overrides:
//!  - `LOKI_BENCH_WAVS`        corpus folder of `.wav` (+ optional `.txt` refs)
//!  - `LOKI_BENCH_SERVER_BIN`  whisper-server binary
//!  - `LOKI_BENCH_MODELS`      `;`- or `,`-separated GGML model paths
//!  - `LOKI_BENCH_THREADS`     comma-separated thread sweep, default `1,2,4`
//!  - `LOKI_BENCH_CTX_SWEEP`   `0` disables the audio_ctx sweep (default on)
//!  - `LOKI_BENCH_VAD_EXE` / `LOKI_BENCH_VAD_MODEL` Silero VAD assets
//!  - `LOKI_BENCH_OUT`         output folder (default `target/stt-bench`)
//!
//! Outputs `bench-latest.json`, `bench-<timestamp>.json` and
//! `bench-latest.txt` in the output folder.

use serde::Serialize;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::vad::test_support::{noise_only, read_wav_16k_mono, silence};
use crate::vad::{normalize_utterance, LiveVadPipeline, VAD_FRAME_SAMPLES, VAD_SAMPLE_RATE};
use crate::{
    build_transcript_outcome, clean_transcript, encode_wav, free_local_port, has_raw_repetition,
    merge_transcripts, wav_duration_secs, wait_for_whisper_health, whisper_server_args,
    whisper_server_request, whisper_server_request_repaired, NoWindowExt, MIN_UTTERANCE_SAMPLES,
};

const CTX_POLICIES: [&str; 9] = [
    "pad1.5_min128",
    "pad2.5_min200",
    "pad3.5_min250",
    "pad4.5_min275",
    "pad5.0_min300",
    "pad5.5_min325",
    "pad6.0_min350",
    "pad8.0_min450",
    "full1500",
];

#[derive(Debug, Clone, Serialize)]
struct MachineInfo {
    logical_cpus: usize,
}

#[derive(Debug, Clone, Serialize)]
struct UtteranceReport {
    duration_secs: f32,
    normalize_us: u64,
    encode_us: u64,
    speech_frames: u32,
    speech_ratio: f32,
    peak_prob: f32,
    rms: f32,
}

#[derive(Debug, Clone, Serialize)]
struct ClipReport {
    name: String,
    reference: String,
    clip_secs: f32,
    frames: usize,
    vad_ms: f64,
    vad_ms_per_frame: f64,
    mean_endpoint_wait_ms: Option<f64>,
    mean_speculative_wait_ms: Option<f64>,
    raw_utterances: usize,
    gated_out: usize,
    utterances: Vec<UtteranceReport>,
}

struct WavUtterance {
    wav: Vec<u8>,
}

struct ClipData {
    report: ClipReport,
    utts: Vec<WavUtterance>,
}

#[derive(Debug, Clone, Serialize)]
struct JunkCase {
    name: String,
    raw_utterances: usize,
    accepted_utterances: usize,
    max_prob: f32,
    peak_rms: f32,
}

#[derive(Debug, Clone, Serialize)]
struct VadJunkReport {
    cases: Vec<JunkCase>,
}

#[derive(Debug, Clone, Serialize)]
struct LatencyStats {
    count: usize,
    min_ms: f64,
    mean_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    max_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
struct RequestReport {
    text: String,
    raw_text: String,
    decoded_text: String,
    rejected: Option<String>,
    avg_logprob: Option<f32>,
    no_speech_prob: Option<f32>,
    avg_word_prob: Option<f32>,
    latency_ms: f64,
    raw_repetition: bool,
    retries: u8,
    error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct ClipRunReport {
    name: String,
    text: String,
    requests: usize,
    rejections: usize,
    wer: Option<f64>,
    keyword_hit_rate: Option<f64>,
    mean_ms: Option<f64>,
    details: Vec<RequestReport>,
}

#[derive(Debug, Clone, Serialize)]
struct HallucinationCase {
    name: String,
    latency_ms: f64,
    text: String,
    raw_text: String,
    rejected: Option<String>,
    avg_logprob: Option<f32>,
    no_speech_prob: Option<f32>,
    avg_word_prob: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize)]
struct HallucinationReport {
    cases: Vec<HallucinationCase>,
    hallucination_rate: f64,
    raw_hallucination_rate: f64,
}

#[derive(Debug, Clone, Serialize)]
struct ShortReplyCase {
    name: String,
    reference: String,
    text: String,
    raw_text: String,
    rejected: Option<String>,
    avg_logprob: Option<f32>,
    no_speech_prob: Option<f32>,
    avg_word_prob: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize)]
struct ShortReplyReport {
    cases: Vec<ShortReplyCase>,
    dropped_valid: usize,
}

#[derive(Debug, Clone, Serialize)]
struct ModelRun {
    model: String,
    language: String,
    threads: u8,
    server_load_ms: f64,
    cold_inference_ms: f64,
    warmup_ok: bool,
    requests: usize,
    rejection_rate: f64,
    loop_requests: usize,
    retry_requests: usize,
    wer: Option<f64>,
    keyword_hit_rate: Option<f64>,
    latency: Option<LatencyStats>,
    clips: Vec<ClipRunReport>,
    hallucination: Option<HallucinationReport>,
    short_replies: Option<ShortReplyReport>,
}

#[derive(Debug, Clone, Serialize)]
struct CtxSweepRow {
    model: String,
    policy: String,
    clip: String,
    audio_secs: f32,
    ctx: u32,
    latency_ms: f64,
    wer: Option<f64>,
    keyword_hit_rate: Option<f64>,
    loop_detected: bool,
    text: String,
}

#[derive(Debug, Clone, Serialize)]
struct BenchReport {
    generated_at: String,
    machine: MachineInfo,
    corpus_dir: String,
    clips: Vec<ClipReport>,
    vad_junk: VadJunkReport,
    runs: Vec<ModelRun>,
    ctx_sweep: Vec<CtxSweepRow>,
}

struct ServerGuard {
    child: Child,
    port: u16,
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn first_existing(paths: &[PathBuf]) -> Option<PathBuf> {
    paths.iter().find(|p| p.is_file()).cloned()
}

fn resolve_wavs_dir() -> PathBuf {
    if let Some(p) = env_path("LOKI_BENCH_WAVS") {
        return p;
    }
    let candidates = [
        PathBuf::from("target/stt-bench/wavs"),
        PathBuf::from("src-tauri/target/stt-bench/wavs"),
    ];
    candidates
        .iter()
        .find(|p| p.is_dir())
        .cloned()
        .unwrap_or_else(|| candidates[0].clone())
}

fn resolve_out_dir() -> PathBuf {
    env_path("LOKI_BENCH_OUT").unwrap_or_else(|| PathBuf::from("target/stt-bench"))
}

fn resolve_server_bin() -> PathBuf {
    if let Some(p) = env_path("LOKI_BENCH_SERVER_BIN").or_else(|| env_path("LOKI_TEST_SERVER_BIN"))
    {
        return p;
    }
    first_existing(&[
        PathBuf::from("binaries/whisper-server-x86_64-pc-windows-gnu.exe"),
        PathBuf::from("binaries/whisper-server.exe"),
        PathBuf::from("src-tauri/binaries/whisper-server-x86_64-pc-windows-gnu.exe"),
    ])
    .expect(
        "whisper-server binary not found — set LOKI_BENCH_SERVER_BIN or build the sidecars first",
    )
}

fn resolve_vad_paths() -> (PathBuf, PathBuf) {
    let exe = env_path("LOKI_BENCH_VAD_EXE")
        .or_else(|| env_path("LOKI_TEST_VAD_EXE"))
        .unwrap_or_else(|| {
            first_existing(&[
                PathBuf::from("binaries/loki-vad-x86_64-pc-windows-gnu.exe"),
                PathBuf::from("binaries/loki-vad.exe"),
            ])
            .unwrap_or_else(|| PathBuf::from("binaries/loki-vad-x86_64-pc-windows-gnu.exe"))
        });
    let model = env_path("LOKI_BENCH_VAD_MODEL")
        .or_else(|| env_path("LOKI_TEST_VAD_MODEL"))
        .unwrap_or_else(|| PathBuf::from("resources/ggml-silero-v6.2.0.bin"));
    (exe, model)
}

fn resolve_models() -> Vec<PathBuf> {
    if let Some(raw) = env_path("LOKI_BENCH_MODELS") {
        let raw_str = raw.to_string_lossy().to_string();
        let models: Vec<PathBuf> = raw_str
            .split(|c| c == ';' || c == ',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .collect();
        if !models.is_empty() {
            return models;
        }
        panic!("LOKI_BENCH_MODELS did not contain any existing model files: {raw_str}");
    }
    let mut models = Vec::new();
    if let Ok(appdata) = std::env::var("APPDATA") {
        let dir = PathBuf::from(appdata)
            .join("com.loki.copilot")
            .join("models");
        // Default discovery follows the benchmark corpus language. Override
        // explicitly with LOKI_BENCH_MODELS when mixing corpora and models.
        let lang = env_path("LOKI_BENCH_LANG")
            .map(|p| p.to_string_lossy().to_lowercase())
            .unwrap_or_else(|| "en".into());
        let names: &[&str] = if lang.starts_with("fr") {
            &[
                "ggml-tiny-q5_1.bin",
                "ggml-base-q5_1.bin",
                "ggml-small-q5_1.bin",
            ]
        } else {
            &["ggml-tiny.en-q5_1.bin", "ggml-base.en-q5_1.bin"]
        };
        for name in names {
            let p = dir.join(name);
            if p.is_file() {
                models.push(p);
            }
        }
    }
    if models.is_empty() {
        panic!(
            "No benchmark models found — set LOKI_BENCH_MODELS to one or more GGML model paths"
        );
    }
    models
}

fn resolve_threads() -> Vec<u8> {
    let raw = std::env::var("LOKI_BENCH_THREADS").unwrap_or_else(|_| "1,2,4".into());
    let mut threads: Vec<u8> = raw
        .split(|c| c == ',' || c == ';')
        .filter_map(|s| s.trim().parse::<u8>().ok())
        .filter(|&t| t > 0)
        .collect();
    threads.sort_unstable();
    threads.dedup();
    if threads.is_empty() {
        threads = vec![2, 4];
    }
    threads
}

fn ctx_sweep_enabled() -> bool {
    !matches!(
        std::env::var("LOKI_BENCH_CTX_SWEEP").ok().as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

fn norm_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}

fn levenshtein(a: &[String], b: &[String]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, wa) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, wb) in b.iter().enumerate() {
            let cost = if wa == wb { 0 } else { 1 };
            cur[j + 1] = (prev[j + 1] + 1)
                .min(cur[j] + 1)
                .min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn word_error_rate(reference: &str, hypothesis: &str) -> Option<f64> {
    let r = norm_words(reference);
    if r.is_empty() {
        return None;
    }
    let h = norm_words(hypothesis);
    Some(levenshtein(&r, &h) as f64 / r.len() as f64)
}

fn keyword_hit_rate(reference: &str, hypothesis: &str) -> Option<f64> {
    const STOP: &[&str] = &[
        "the", "and", "you", "your", "what", "with", "that", "this", "have", "from", "they",
        "them", "then", "than", "when", "where", "which", "while", "will", "would", "could",
        "should", "about", "into", "over", "under", "been", "were", "yours", "tell", "walk",
        "yourself", "want", "join", "our", "how", "why", "for", "are", "was", "did", "can",
        "using", "recent",
        // French stop words so French keyword coverage is meaningful.
        "dans", "avec", "pour", "vous", "nous", "votre", "vos", "notre", "elle", "elles", "ils",
        "leur", "leurs", "cette", "cet", "ces", "mais", "donc", "parce", "quand", "comment",
        "pourquoi", "quel", "quelle", "quels", "quelles", "avez", "pouvez", "veux", "voulez",
        "faire", "fait", "êtes", "suis", "sont", "était", "être", "avoir", "aussi", "plus",
        "moins", "très", "bien", "tout", "tous", "toute", "toutes", "sans", "sous", "entre",
        "comme", "chez", "dont", "alors", "ainsi", "depuis", "pendant", "encore", "autre",
        "autres", "même", "mêmes", "chose", "choses", "gens", "peu", "beaucoup", "toujours",
        "jamais", "rien", "quelque", "quelques", "explique", "expliquez", "décris", "décrivez",
        "parlez", "parle", "raconte", "racontez", "donnez", "donne", "partagez", "partage",
    ];
    let ref_words: Vec<String> = norm_words(reference)
        .into_iter()
        .filter(|w| w.chars().count() >= 4)
        .collect();
    let keywords: Vec<String> = ref_words
        .iter()
        .filter(|w| !STOP.contains(&w.as_str()))
        .cloned()
        .collect();
    let keys = if keywords.is_empty() { ref_words } else { keywords };
    if keys.is_empty() {
        return None;
    }
    let hyp: Vec<String> = norm_words(hypothesis);
    let hits = keys
        .iter()
        .filter(|k| hyp.iter().any(|h| h == *k))
        .count();
    Some(hits as f64 / keys.len() as f64)
}

fn latency_stats(mut samples: Vec<f64>) -> Option<LatencyStats> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let count = samples.len();
    let pct = |q: f64| -> f64 {
        let idx = (((count - 1) as f64) * q).round() as usize;
        samples[idx.min(count - 1)]
    };
    let mean = samples.iter().sum::<f64>() / count as f64;
    Some(LatencyStats {
        count,
        min_ms: samples[0],
        mean_ms: mean,
        p50_ms: pct(0.5),
        p95_ms: pct(0.95),
        max_ms: samples[count - 1],
    })
}

fn mean(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        None
    } else {
        Some(values.iter().sum::<f64>() / values.len() as f64)
    }
}

fn load_corpus(wav_dir: &Path) -> Vec<(String, String, Vec<i16>)> {
    let mut paths: Vec<PathBuf> = fs::read_dir(wav_dir)
        .unwrap_or_else(|e| panic!("cannot read corpus dir {}: {e}", wav_dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .map(|x| x.to_string_lossy().eq_ignore_ascii_case("wav"))
                .unwrap_or(false)
        })
        .collect();
    paths.sort();
    if paths.is_empty() {
        panic!(
            "No .wav files in {} — generate them with scripts/gen-stt-bench.ps1 or set LOKI_BENCH_WAVS",
            wav_dir.display()
        );
    }
    paths
        .into_iter()
        .map(|path| {
            let name = path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "clip".into());
            let reference = fs::read_to_string(path.with_extension("txt"))
                .unwrap_or_default()
                .trim()
                .to_string();
            let samples = read_wav_16k_mono(&path)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            (name, reference, samples)
        })
        .collect()
}

fn analyze_clip(
    name: &str,
    reference: &str,
    samples: &[i16],
    vad_exe: &Path,
    vad_model: &Path,
) -> Result<ClipData, String> {
    let clip_secs = samples.len() as f32 / VAD_SAMPLE_RATE as f32;
    let mut padded = samples.to_vec();
    padded.extend(silence(1.0));
    let mut pipe = LiveVadPipeline::new(vad_exe, vad_model, 1)?;
    let frames: Vec<&[i16]> = padded.chunks(VAD_FRAME_SAMPLES).collect();
    let mut vad_ms_sum = 0.0f64;
    let mut raw_utterances = 0usize;
    let mut gated_out = 0usize;
    let mut endpoint_waits: Vec<f64> = Vec::new();
    let mut spec_waits: Vec<f64> = Vec::new();
    let mut utt_reports: Vec<UtteranceReport> = Vec::new();
    let mut utts: Vec<WavUtterance> = Vec::new();
    let mut last_speech_frame: Option<usize> = None;
    let mut spec_frame_this_utt: Option<usize> = None;

    for (idx, frame) in frames.iter().enumerate() {
        let t0 = Instant::now();
        let (out, done) = pipe.process_frame_detailed(frame)?;
        vad_ms_sum += t0.elapsed().as_secs_f64() * 1000.0;

        if out.speech_started {
            last_speech_frame = Some(idx);
            spec_frame_this_utt = None;
        } else if out.speech_active && out.prob >= 0.5 {
            last_speech_frame = Some(idx);
        }
        if out.speculative_end {
            if spec_frame_this_utt.is_none() {
                spec_frame_this_utt = Some(idx);
            }
        } else if out.speech_active && out.prob >= 0.35 {
            // Speech resumed: speculative result would be discarded.
            spec_frame_this_utt = None;
        }

        if let Some(fin) = done {
            raw_utterances += 1;
            if let Some(last) = last_speech_frame {
                endpoint_waits.push((idx.saturating_sub(last)) as f64 * 32.0);
                if let Some(sf) = spec_frame_this_utt {
                    spec_waits.push((sf.saturating_sub(last)) as f64 * 32.0);
                }
            }
            last_speech_frame = None;
            spec_frame_this_utt = None;
            let accepted =
                fin.quality.worth_transcribing() && fin.samples.len() >= MIN_UTTERANCE_SAMPLES;
            if !accepted {
                gated_out += 1;
                continue;
            }
            let n0 = Instant::now();
            let normalized = normalize_utterance(&fin.samples);
            let normalize_us = n0.elapsed().as_micros() as u64;
            let e0 = Instant::now();
            let wav = encode_wav(&normalized, VAD_SAMPLE_RATE);
            let encode_us = e0.elapsed().as_micros() as u64;
            utt_reports.push(UtteranceReport {
                duration_secs: fin.samples.len() as f32 / VAD_SAMPLE_RATE as f32,
                normalize_us,
                encode_us,
                speech_frames: fin.quality.speech_frames,
                speech_ratio: fin.quality.speech_ratio(),
                peak_prob: fin.quality.peak_prob,
                rms: fin.quality.rms,
            });
            utts.push(WavUtterance { wav });
        }
    }

    let report = ClipReport {
        name: name.to_string(),
        reference: reference.to_string(),
        clip_secs,
        frames: frames.len(),
        vad_ms: vad_ms_sum,
        vad_ms_per_frame: if frames.is_empty() {
            0.0
        } else {
            vad_ms_sum / frames.len() as f64
        },
        mean_endpoint_wait_ms: mean(&endpoint_waits),
        mean_speculative_wait_ms: mean(&spec_waits),
        raw_utterances,
        gated_out,
        utterances: utt_reports,
    };
    Ok(ClipData {
        report,
        utts,
    })
}

fn vad_junk_check(vad_exe: &Path, vad_model: &Path) -> VadJunkReport {
    let cases: Vec<(&str, Vec<i16>)> = vec![
        ("silence_4s", silence(4.0)),
        ("noise_4s_sigma0.02", noise_only(4.0, 0.02, 5)),
        ("quiet_noise_4s_sigma0.005", noise_only(4.0, 0.005, 9)),
    ];
    let mut out = Vec::new();
    for (name, signal) in cases {
        let mut pipe = match LiveVadPipeline::new(vad_exe, vad_model, 1) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[bench] VAD junk check unavailable: {e}");
                return VadJunkReport { cases: out };
            }
        };
        let mut raw = 0usize;
        let mut accepted = 0usize;
        let mut max_prob = 0.0f32;
        let mut peak_rms = 0.0f32;
        for frame in signal.chunks(VAD_FRAME_SAMPLES) {
            match pipe.process_frame_detailed(frame) {
                Ok((o, done)) => {
                    max_prob = max_prob.max(o.prob);
                    if let Some(fin) = done {
                        raw += 1;
                        peak_rms = peak_rms.max(fin.quality.rms);
                        if fin.quality.worth_transcribing()
                            && fin.samples.len() >= MIN_UTTERANCE_SAMPLES
                        {
                            accepted += 1;
                        }
                    }
                }
                Err(_) => break,
            }
        }
        out.push(JunkCase {
            name: name.to_string(),
            raw_utterances: raw,
            accepted_utterances: accepted,
            max_prob,
            peak_rms,
        });
    }
    VadJunkReport { cases: out }
}

fn start_server(
    server_bin: &Path,
    model: &Path,
    threads: u8,
) -> Result<(ServerGuard, f64), String> {
    let port = free_local_port().ok_or("could not find a free local port")?;
    let args = whisper_server_args(&model.to_path_buf(), threads, port);
    let t0 = Instant::now();
    let child = Command::new(server_bin)
        .no_window()
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("could not start whisper-server {}: {e}", server_bin.display()))?;
    if !wait_for_whisper_health(port, Duration::from_secs(60)) {
        let mut guard = ServerGuard { child, port };
        let _ = guard.child.kill();
        return Err(format!(
            "whisper-server did not become healthy for {}",
            model.display()
        ));
    }
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((ServerGuard { child, port }, load_ms))
}

fn run_hallucination_cases(port: u16, language: &str) -> HallucinationReport {
    let cases = [
        ("silence_2s", silence(2.0)),
        ("silence_4s", silence(4.0)),
        ("noise_4s_sigma0.02", noise_only(4.0, 0.02, 5)),
        ("quiet_noise_4s_sigma0.005", noise_only(4.0, 0.005, 9)),
    ];
    let mut out = Vec::new();
    let mut hallucinated = 0usize;
    let mut raw_non_empty = 0usize;
    for (name, samples) in cases {
        let wav = encode_wav(&samples, VAD_SAMPLE_RATE);
        let t0 = Instant::now();
        let result = whisper_server_request_repaired(port, &wav, language).map(|(raw, _)| raw);
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        match result {
            Ok(raw) => {
                let avg_logprob = raw.meta.avg_logprob;
                let no_speech_prob = raw.meta.no_speech_prob;
                let avg_word_prob = raw.meta.avg_word_prob;
                let outcome = build_transcript_outcome(raw);
                if !outcome.text.is_empty() {
                    hallucinated += 1;
                }
                if !outcome.raw_text.is_empty() {
                    raw_non_empty += 1;
                }
                out.push(HallucinationCase {
                    name: name.to_string(),
                    latency_ms,
                    text: outcome.text,
                    raw_text: outcome.raw_text,
                    rejected: outcome.rejected.map(|r| r.to_string()),
                    avg_logprob,
                    no_speech_prob,
                    avg_word_prob,
                });
            }
            Err(e) => {
                out.push(HallucinationCase {
                    name: name.to_string(),
                    latency_ms,
                    text: String::new(),
                    raw_text: String::new(),
                    rejected: Some(format!("request_error: {e}")),
                    avg_logprob: None,
                    no_speech_prob: None,
                    avg_word_prob: None,
                });
            }
        }
    }
    let n = out.len().max(1) as f64;
    HallucinationReport {
        cases: out,
        hallucination_rate: hallucinated as f64 / n,
        raw_hallucination_rate: raw_non_empty as f64 / n,
    }
}

fn run_short_replies(
    port: u16,
    short_dir: &Path,
    vad_exe: &Path,
    vad_model: &Path,
    language: &str,
) -> ShortReplyReport {
    let mut report = ShortReplyReport::default();
    if !short_dir.is_dir() {
        return report;
    }
    let mut paths: Vec<PathBuf> = fs::read_dir(short_dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.extension()
                        .map(|x| x.to_string_lossy().eq_ignore_ascii_case("wav"))
                        .unwrap_or(false)
                })
                .collect()
        })
        .unwrap_or_default();
    paths.sort();
    for path in paths {
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "short".into());
        let reference = fs::read_to_string(path.with_extension("txt"))
            .unwrap_or_default()
            .trim()
            .to_string();
        let Ok(samples) = read_wav_16k_mono(&path) else {
            continue;
        };
        let Ok(data) = analyze_clip(&name, &reference, &samples, vad_exe, vad_model) else {
            continue;
        };
        let Some(utt) = data.utts.first() else {
            report.cases.push(ShortReplyCase {
                name,
                reference,
                text: String::new(),
                raw_text: String::new(),
                rejected: Some("vad_dropped".into()),
                avg_logprob: None,
                no_speech_prob: None,
                avg_word_prob: None,
            });
            report.dropped_valid += 1;
            continue;
        };
        match whisper_server_request_repaired(port, &utt.wav, language).map(|(raw, _)| raw) {
            Ok(raw) => {
                let avg_logprob = raw.meta.avg_logprob;
                let no_speech_prob = raw.meta.no_speech_prob;
                let avg_word_prob = raw.meta.avg_word_prob;
                let outcome = build_transcript_outcome(raw);
                let dropped = outcome.text.is_empty();
                if dropped {
                    report.dropped_valid += 1;
                }
                report.cases.push(ShortReplyCase {
                    name,
                    reference,
                    text: outcome.text,
                    raw_text: outcome.raw_text,
                    rejected: outcome.rejected.map(|r| r.to_string()),
                    avg_logprob,
                    no_speech_prob,
                    avg_word_prob,
                });
            }
            Err(e) => {
                report.cases.push(ShortReplyCase {
                    name,
                    reference,
                    text: String::new(),
                    raw_text: String::new(),
                    rejected: Some(format!("request_error: {e}")),
                    avg_logprob: None,
                    no_speech_prob: None,
                    avg_word_prob: None,
                });
            }
        }
    }
    report
}

fn ctx_for_policy(policy: &str, secs: f32) -> u32 {
    let (pad, min) = match policy {
        "pad1.5_min128" => (1.5, 128),
        "pad2.5_min200" => (2.5, 200),
        "pad3.5_min250" => (3.5, 250),
        "pad4.5_min275" => (4.5, 275),
        "pad5.0_min300" => (5.0, 300),
        "pad5.5_min325" => (5.5, 325),
        "pad6.0_min350" => (6.0, 350),
        "pad8.0_min450" => (8.0, 450),
        _ => return 1500,
    };
    let mut ctx = (((secs + pad) * 50.0).ceil() as u32).clamp(min, 1500);
    // Match production audio_ctx_for_wav: even contexts keep the Q5_1 2x4
    // AVX2 kernel enabled.
    if ctx < 1500 && ctx % 2 != 0 {
        ctx += 1;
    }
    ctx
}

fn run_ctx_sweep(
    port: u16,
    model_label: &str,
    language: &str,
    clips: &[ClipData],
    rows: &mut Vec<CtxSweepRow>,
) {
    for policy in CTX_POLICIES {
        for clip in clips {
            let Some(utt) = clip.utts.first() else {
                continue;
            };
            let secs = wav_duration_secs(&utt.wav);
            let ctx = ctx_for_policy(policy, secs);
            let t0 = Instant::now();
            match whisper_server_request(port, &utt.wav, Some(ctx), language) {
                Ok(raw) => {
                    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let loop_detected = has_raw_repetition(&raw.text);
                    let text = clean_transcript(&raw.text);
                    rows.push(CtxSweepRow {
                        model: model_label.to_string(),
                        policy: policy.to_string(),
                        clip: clip.report.name.clone(),
                        audio_secs: secs,
                        ctx,
                        latency_ms,
                        wer: word_error_rate(&clip.report.reference, &text),
                        keyword_hit_rate: keyword_hit_rate(&clip.report.reference, &text),
                        loop_detected,
                        text,
                    });
                }
                Err(e) => {
                    eprintln!(
                        "[bench] ctx sweep {model_label} {policy} {}: {e}",
                        clip.report.name
                    );
                }
            }
        }
    }
}

fn benchmark_model_thread(
    server_bin: &Path,
    model: &Path,
    model_label: &str,
    threads: u8,
    clips: &[ClipData],
    short_dir: &Path,
    vad_exe: &Path,
    vad_model: &Path,
    with_hallucination: bool,
    with_ctx_sweep: bool,
    ctx_rows: &mut Vec<CtxSweepRow>,
) -> Result<ModelRun, String> {
    let language = crate::model_language(model_label).to_string();
    let (server, load_ms) = start_server(server_bin, model, threads)?;
    let port = server.port;

    let warmup_wav = encode_wav(&silence(0.5), VAD_SAMPLE_RATE);
    let c0 = Instant::now();
    let warmup = whisper_server_request(port, &warmup_wav, Some(128), &language);
    let cold_inference_ms = c0.elapsed().as_secs_f64() * 1000.0;
    let warmup_ok = warmup.is_ok();
    if let Err(e) = &warmup {
        eprintln!("[bench] warm-up inference failed ({model_label}, t{threads}): {e}");
    }

    let mut latencies: Vec<f64> = Vec::new();
    let mut clip_reports: Vec<ClipRunReport> = Vec::new();
    let mut all_wers: Vec<f64> = Vec::new();
    let mut all_kw: Vec<f64> = Vec::new();
    let mut total_requests = 0usize;
    let mut total_rejections = 0usize;
    let mut loop_requests = 0usize;
    let mut total_retries = 0usize;

    for clip in clips {
        let mut texts: Vec<String> = Vec::new();
        let mut clip_lat: Vec<f64> = Vec::new();
        let mut clip_rejections = 0usize;
        let mut details: Vec<RequestReport> = Vec::new();
        for utt in &clip.utts {
            let t0 = Instant::now();
            let (result, retries) = match whisper_server_request_repaired(port, &utt.wav, &language) {
                Ok((raw, attempts)) => (Ok(raw), attempts.saturating_sub(1)),
                Err(e) => (Err(e), 0u8),
            };
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            total_requests += 1;
            total_retries += retries as usize;
            match result {
                Ok(raw) => {
                    let decoded_text = raw.text.clone();
                    let raw_repetition = has_raw_repetition(&decoded_text);
                    if raw_repetition {
                        loop_requests += 1;
                    }
                    let avg_logprob = raw.meta.avg_logprob;
                    let no_speech_prob = raw.meta.no_speech_prob;
                    let avg_word_prob = raw.meta.avg_word_prob;
                    let outcome = build_transcript_outcome(raw);
                    if outcome.rejected.is_some() {
                        clip_rejections += 1;
                    }
                    latencies.push(ms);
                    clip_lat.push(ms);
                    if !outcome.text.is_empty() {
                        texts.push(outcome.text.clone());
                    }
                    details.push(RequestReport {
                        text: outcome.text,
                        raw_text: outcome.raw_text,
                        decoded_text,
                        rejected: outcome.rejected.map(|r| r.to_string()),
                        avg_logprob,
                        no_speech_prob,
                        avg_word_prob,
                        latency_ms: ms,
                        raw_repetition,
                        retries,
                        error: None,
                    });
                }
                Err(e) => {
                    eprintln!(
                        "[bench] {model_label} t{threads} {}: {e}",
                        clip.report.name
                    );
                    details.push(RequestReport {
                        text: String::new(),
                        raw_text: String::new(),
                        decoded_text: String::new(),
                        rejected: Some("request_error".into()),
                        avg_logprob: None,
                        no_speech_prob: None,
                        avg_word_prob: None,
                        latency_ms: ms,
                        raw_repetition: false,
                        retries,
                        error: Some(e),
                    });
                }
            }
        }
        total_rejections += clip_rejections;
        let text = texts
            .iter()
            .fold(String::new(), |acc, t| merge_transcripts(&acc, t));
        let wer = word_error_rate(&clip.report.reference, &text);
        let kw = keyword_hit_rate(&clip.report.reference, &text);
        if let Some(w) = wer {
            all_wers.push(w);
        }
        if let Some(k) = kw {
            all_kw.push(k);
        }
        clip_reports.push(ClipRunReport {
            name: clip.report.name.clone(),
            text,
            requests: clip.utts.len(),
            rejections: clip_rejections,
            wer,
            keyword_hit_rate: kw,
            mean_ms: mean(&clip_lat),
            details,
        });
    }

    let hallucination = if with_hallucination {
        Some(run_hallucination_cases(port, &language))
    } else {
        None
    };
    let short_replies = if with_hallucination {
        Some(run_short_replies(port, short_dir, vad_exe, vad_model, &language))
    } else {
        None
    };
    if with_ctx_sweep {
        run_ctx_sweep(port, model_label, &language, clips, ctx_rows);
    }

    let run = ModelRun {
        model: model_label.to_string(),
        language,
        threads,
        server_load_ms: load_ms,
        cold_inference_ms,
        warmup_ok,
        requests: total_requests,
        rejection_rate: if total_requests == 0 {
            0.0
        } else {
            total_rejections as f64 / total_requests as f64
        },
        loop_requests,
        retry_requests: total_retries,
        wer: mean(&all_wers),
        keyword_hit_rate: mean(&all_kw),
        latency: latency_stats(latencies),
        clips: clip_reports,
        hallucination,
        short_replies,
    };
    drop(server);
    Ok(run)
}

fn build_summary(report: &BenchReport) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "STT benchmark — {} (cpus={}, corpus={})",
        report.generated_at, report.machine.logical_cpus, report.corpus_dir
    );
    let _ = writeln!(s, "\nCorpus / VAD:");
    for c in &report.clips {
        let ep = c
            .mean_endpoint_wait_ms
            .map(|v| format!("{v:.0} ms"))
            .unwrap_or_else(|| "-".into());
        let sp = c
            .mean_speculative_wait_ms
            .map(|v| format!("{v:.0} ms"))
            .unwrap_or_else(|| "-".into());
        let utt_ms: Vec<String> = c
            .utterances
            .iter()
            .map(|u| {
                format!(
                    "{:.2}s (norm {}us, enc {}us, q={:.2}/{:.2})",
                    u.duration_secs, u.normalize_us, u.encode_us, u.speech_ratio, u.peak_prob
                )
            })
            .collect();
        let _ = writeln!(
            s,
            "  {}: {:.2}s, vad {:.1} ms ({:.2} ms/frame), endpoint {}, spec {}, raw {} gated {}, utts: {}",
            c.name,
            c.clip_secs,
            c.vad_ms,
            c.vad_ms_per_frame,
            ep,
            sp,
            c.raw_utterances,
            c.gated_out,
            if utt_ms.is_empty() { "none".into() } else { utt_ms.join("; ") }
        );
    }
    if !report.vad_junk.cases.is_empty() {
        let _ = writeln!(s, "  VAD junk gate:");
        for j in &report.vad_junk.cases {
            let _ = writeln!(
                s,
                "    {}: raw={} accepted={} max_prob={:.3} peak_rms={:.4}",
                j.name, j.raw_utterances, j.accepted_utterances, j.max_prob, j.peak_rms
            );
        }
    }

    let _ = writeln!(s, "\nModel / thread runs:");
    for r in &report.runs {
        let lat = r
            .latency
            .as_ref()
            .map(|l| {
                format!(
                    "p50 {:.0} / p95 {:.0} / max {:.0} ms",
                    l.p50_ms, l.p95_ms, l.max_ms
                )
            })
            .unwrap_or_else(|| "no requests".into());
        let _ = writeln!(
            s,
            "  {} [{}] t{}: load {:.0} ms, cold {:.0} ms, warm {}, {} reqs, reject {:.1}%, loops {}, retries {}, WER {}, keyword {}, latency {}",
            r.model,
            r.language,
            r.threads,
            r.server_load_ms,
            r.cold_inference_ms,
            if r.warmup_ok { "ok" } else { "FAILED" },
            r.requests,
            r.rejection_rate * 100.0,
            r.loop_requests,
            r.retry_requests,
            r.wer
                .map(|v| format!("{:.3}", v))
                .unwrap_or_else(|| "-".into()),
            r.keyword_hit_rate
                .map(|v| format!("{:.2}", v))
                .unwrap_or_else(|| "-".into()),
            lat
        );
        for c in &r.clips {
            for d in &c.details {
                if d.rejected.is_some() || d.raw_repetition || d.error.is_some() {
                    let _ = writeln!(
                        s,
                        "      [{}] rejected={:?} loop={} logprob={:?} no_speech={:?} wordprob={:?} decoded={:?} clean={:?}",
                        c.name,
                        d.rejected,
                        d.raw_repetition,
                        d.avg_logprob,
                        d.no_speech_prob,
                        d.avg_word_prob,
                        d.decoded_text,
                        d.raw_text
                    );
                }
            }
        }
        if let Some(h) = &r.hallucination {
            let _ = writeln!(
                s,
                "    silence/noise: hallucination {:.0}% (raw {:.0}%) across {} cases",
                h.hallucination_rate * 100.0,
                h.raw_hallucination_rate * 100.0,
                h.cases.len()
            );
            for c in &h.cases {
                let _ = writeln!(
                    s,
                    "      {}: text={:?} raw={:?} rejected={:?} no_speech={:?} logprob={:?} wordprob={:?} ({:.0} ms)",
                    c.name,
                    c.text,
                    c.raw_text,
                    c.rejected,
                    c.no_speech_prob,
                    c.avg_logprob,
                    c.avg_word_prob,
                    c.latency_ms
                );
            }
        }
        if let Some(sr) = &r.short_replies {
            if !sr.cases.is_empty() {
                let _ = writeln!(
                    s,
                    "    short replies guardrail: {} / {} dropped",
                    sr.dropped_valid,
                    sr.cases.len()
                );
                for c in &sr.cases {
                    let _ = writeln!(
                        s,
                        "      {}: ref={:?} text={:?} rejected={:?} no_speech={:?} logprob={:?} wordprob={:?}",
                        c.name, c.reference, c.text, c.rejected, c.no_speech_prob, c.avg_logprob, c.avg_word_prob
                    );
                }
            }
        }
    }

    if !report.ctx_sweep.is_empty() {
        let _ = writeln!(s, "\naudio_ctx sweep (macro over clips):");
        let mut keys: Vec<(String, String)> = Vec::new();
        for row in &report.ctx_sweep {
            let k = (row.model.clone(), row.policy.clone());
            if !keys.contains(&k) {
                keys.push(k);
            }
        }
        for (model, policy) in keys {
            let rows: Vec<&CtxSweepRow> = report
                .ctx_sweep
                .iter()
                .filter(|r| r.model == model && r.policy == policy)
                .collect();
            let wers: Vec<f64> = rows.iter().filter_map(|r| r.wer).collect();
            let kws: Vec<f64> = rows.iter().filter_map(|r| r.keyword_hit_rate).collect();
            let lats: Vec<f64> = rows.iter().map(|r| r.latency_ms).collect();
            let loops = rows.iter().filter(|r| r.loop_detected).count();
            let _ = writeln!(
                s,
                "  {} {}: WER {}, keyword {}, latency {:.0} ms, loops {} / {}",
                model,
                policy,
                mean(&wers)
                    .map(|v| format!("{:.3}", v))
                    .unwrap_or_else(|| "-".into()),
                mean(&kws)
                    .map(|v| format!("{:.2}", v))
                    .unwrap_or_else(|| "-".into()),
                mean(&lats).unwrap_or(0.0),
                loops,
                rows.len()
            );
        }
    }
    s
}

pub fn run() {
    let wav_dir = resolve_wavs_dir();
    if !wav_dir.is_dir() {
        panic!(
            "Benchmark corpus folder {} does not exist — run scripts/gen-stt-bench.ps1 or set LOKI_BENCH_WAVS",
            wav_dir.display()
        );
    }
    let server_bin = resolve_server_bin();
    let models = resolve_models();
    let threads = resolve_threads();
    let (vad_exe, vad_model) = resolve_vad_paths();
    let out_dir = resolve_out_dir();
    fs::create_dir_all(&out_dir)
        .unwrap_or_else(|e| panic!("cannot create output dir {}: {e}", out_dir.display()));

    eprintln!(
        "[bench] corpus={} models={} threads={:?} server={}",
        wav_dir.display(),
        models
            .iter()
            .map(|p| p.file_name().unwrap_or_default().to_string_lossy().to_string())
            .collect::<Vec<_>>()
            .join(","),
        threads,
        server_bin.display()
    );

    let raw_clips = load_corpus(&wav_dir);
    let mut clips: Vec<ClipData> = Vec::new();
    for (name, reference, samples) in &raw_clips {
        eprintln!("[bench] VAD pass: {name}");
        let data = analyze_clip(name, reference, samples, &vad_exe, &vad_model)
            .unwrap_or_else(|e| panic!("VAD pass failed for {name}: {e}"));
        clips.push(data);
    }
    let vad_junk = vad_junk_check(&vad_exe, &vad_model);

    let sweep_thread = {
        let mut chosen = *threads.last().unwrap_or(&2);
        if let Some(&t) = threads.iter().find(|&&t| t == 2) {
            chosen = t;
        }
        chosen
    };
    let sweep_on = ctx_sweep_enabled();
    let mut runs: Vec<ModelRun> = Vec::new();
    let mut ctx_rows: Vec<CtxSweepRow> = Vec::new();
    for model in &models {
        let model_label = model
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        for (idx, &t) in threads.iter().enumerate() {
            eprintln!("[bench] {model_label} threads={t}");
            let run = benchmark_model_thread(
                &server_bin,
                model,
                &model_label,
                t,
                &clips,
                &wav_dir.join("short"),
                &vad_exe,
                &vad_model,
                idx == 0,
                sweep_on && t == sweep_thread,
                &mut ctx_rows,
            )
            .unwrap_or_else(|e| panic!("benchmark failed for {model_label} t{t}: {e}"));
            runs.push(run);
        }
    }

    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let report = BenchReport {
        generated_at: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        machine: MachineInfo {
            logical_cpus: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(0),
        },
        corpus_dir: wav_dir.display().to_string(),
        clips: clips.iter().map(|c| c.report.clone()).collect(),
        vad_junk,
        runs,
        ctx_sweep: ctx_rows,
    };
    let summary = build_summary(&report);
    let json = serde_json::to_string_pretty(&report).expect("serialize bench report");
    let latest_json = out_dir.join("bench-latest.json");
    let stamped_json = out_dir.join(format!("bench-{millis}.json"));
    let latest_txt = out_dir.join("bench-latest.txt");
    fs::write(&latest_json, &json).expect("write bench-latest.json");
    fs::write(&stamped_json, &json).expect("write stamped bench json");
    fs::write(&latest_txt, &summary).expect("write bench-latest.txt");
    println!("{summary}");
    eprintln!(
        "[bench] wrote {} and {}",
        latest_json.display(),
        latest_txt.display()
    );
}
