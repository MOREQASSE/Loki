<div align="center">
  <img src="public/loki-icon.png" width="112" alt="Loki icon" />
  <h1>Loki — Interview Copilot</h1>
  <p><strong>Listen. Understand. Answer — in your own voice.</strong></p>
  <p>
    A local-first Windows desktop copilot that listens to your interview or meeting, transcribes speech on-device,
    detects the question, and drafts a grounded answer from your resume and experience — right inside a floating overlay.
  </p>

  [![Tauri 2](https://img.shields.io/badge/Tauri-2-24C8DB?style=flat-square&logo=tauri&logoColor=white)](https://tauri.app)
  [![React 18](https://img.shields.io/badge/React-18-61DAFB?style=flat-square&logo=react&logoColor=0b1014)](https://react.dev)
  [![Rust](https://img.shields.io/badge/Rust-stable-CE422B?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org)
  [![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D4?style=flat-square&logo=windows&logoColor=white)](#quick-start)
  [![Speech](https://img.shields.io/badge/STT-Local%20Whisper%20%2B%20Groq-10B981?style=flat-square)](#speech-to-text)
  [![Languages](https://img.shields.io/badge/Languages-English%20%7C%20French-D4AF37?style=flat-square)](#speech-to-text)
  [![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue?style=flat-square&logo=gnu&logoColor=white)](LICENSE)

  <p>
    <a href="#why-loki">Why Loki</a> ·
    <a href="#screenshots">Screenshots</a> ·
    <a href="#quick-start">Quick start</a> ·
    <a href="#speech-to-text">Speech-to-text</a> ·
    <a href="#shortcuts">Shortcuts</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="#development">Development</a> ·
    <a href="#license">License</a>
  </p>
</div>

<p align="center">
  <img src="docs/og.png" alt="Loki — Interview Copilot: every question, answered in your own voice. A floating overlay streams a grounded answer from the user's resume." width="100%" />
</p>

---

## Why Loki

Most interview copilots are thin wrappers around a cloud transcription API and a generic chatbot prompt. Loki keeps the latency-sensitive parts on your machine and makes the answer pipeline predictable: speech is segmented with a real VAD, transcribed locally by bundled Whisper models by default, and the draft is constrained to facts you actually provided.

- **Local-first speech-to-text** — bundled `whisper.cpp` sidecars run on CPU with no GPU requirement. English and French each keep their own saved model, and the warm server pool makes switching languages instant.
- **Optional cloud STT** — one shared `Groq Whisper` option (tagged `Api`) works for both English and French with the same saved key and model.
- **Answers grounded in you** — your profile and resume are injected into every prompt. The model is instructed to use only those facts, and an offline template engine guarantees an answer when all APIs fail.
- **A real floating overlay** — transparent, semi-transparent, or opaque; draggable; always-on-top; optional click-through; multiple sizes; pause/resume; and an in-overlay STT/language picker.
- **Bilingual by design** — live switching between English and French with a customizable global shortcut, without restarting capture, VAD, or pause state.
- **Local data, masked keys** — API keys stay in the local app-data folder and are only returned to the UI as a masked hint. History, profile, modes, and shortcuts are stored locally too.
- **No account, no telemetry** — add a provider key only if you want cloud answers; local STT + local draft mode works without one.

## Feature tour

### Speech-to-text

Loki speaks two languages natively and lets you choose how much horsepower to spend on transcription.

| Language | Model | Tag | Download | Default | Notes |
|----------|-------|-----|----------|---------|-------|
| English | Tiny | `Fastest` | 31 MB | Yes | Quickest live replies on low-core CPUs |
| English | Base | `Balanced` | 57 MB | | Fewer word errors, moderate latency |
| English | Small | `Most accurate` | 181 MB | | Best accuracy, slower on low-core CPUs |
| French | Tiny | `Fastest` | 31 MB | | Smallest and fastest; Base recommended for live French |
| French | Base | `Balanced` | 57 MB | Yes | Recommended French default for live use |
| French | Small | `Most accurate` | 181 MB | | Best French accuracy in the bundled benchmark |
| English / French | Groq Whisper | `Api` | Cloud | | One shared `Api` option using your saved Groq key |

Local models are downloaded on demand from **Settings → Speech-to-text** and stored in `%APPDATA%\com.loki.copilot\models`. The Settings menu uses clean model names, purpose tags, and quality icons — never raw GGML filenames.

How the local path works:

- **Silero VAD v6.2 sidecar** (`loki-vad.exe`) detects real speech and filters silence before Whisper runs.
- **Bundled `whisper-server.exe` pool** keeps up to two models warm, keyed by model/thread/language, so the active language and the previous one stay ready for instant switching.
- **Greedy decoding with bounded audio context** keeps CPU latency low; confidence and repetition filters drop whisper silence hallucinations.
- **Live editing** — pause/resume, model changes, and language switches do not restart audio capture or lose your session state.
- **Stale-result protection** — in-flight and speculative results from the previous language are discarded when you switch, so answers never mix languages.

**Auto-detect preference:** Settings includes an *Auto-detect English / French* toggle that is saved with your configuration. Manual switching with `Alt+L` or the overlay language button is always immediate and remains the reliable path.

### Optional Groq Whisper

Choose **Groq Whisper** from the same model menu (English or French) to offload transcription to Groq's Whisper API. It is a single shared configuration: switching language also updates the Groq transcription language, and the default cloud model is `whisper-large-v3-turbo` with `whisper-large-v3` available for maximum accuracy. The local model slots for both languages are preserved when you switch to Groq and back.

### Overlay built for calls

The overlay is a separate frameless Tauri window with real per-pixel transparency and a solid-fill card so WebView2 renders reliably.

| Mode | Preset | Opacity | Feel |
|------|--------|---------|------|
| **Transparent** | Ghost | 62% | Minimal card, text-first |
| **Semi-transparent** | Veil | 80% | Balanced readability (default) |
| **Opaque** | Solid | 100% | Full card |
| **Custom** | Slider | 55–100% | Fine-tune live, even mid-call |

Overlay controls include:

- Drag from the header; resize from the corner; remember last position and monitor.
- **Always on top** and **click-through** toggles.
- Sizes **S / M / L / XL / Full**.
- Collapse to a compact pill, pause/resume transcription, stop/start listening, switch audio source, and pick STT/language without leaving the overlay.
- Optional **hide from capture** so each Loki window can be excluded from screenshots, recordings, and screen shares (Windows 10 2004+).
- Keyboard-first model/language menus with accessible roles and destructive-action confirmation.

### Answers grounded in your profile

Your profile stores name, target role and company, education, work history, projects, skills, preferred tone, and free-form notes. Resume import accepts PDF, TXT, and MD files and extracts text locally with `pdf-extract`; the extracted text stays editable and is injected into every prompt.

The answer pipeline:

1. **Primary provider** — Groq (default), OpenRouter, Google Gemini, or `Local draft only`.
2. **Optional fallback provider** — a second provider/key used only when the primary fails.
3. **Local draft engine** — profile-aware template answers for common interview questions; always available as the final fallback.

The app includes **Test connection** feedback, key masking (`Saved ••••1234`), and a **Local draft only** provider that needs no API key at all.

| Provider | Key | Role | Default model at time of writing |
|----------|-----|------|-----------------------------------|
| **Groq** | [console.groq.com](https://console.groq.com) | Primary, fastest inference | `openai/gpt-oss-120b` |
| **OpenRouter** | [openrouter.ai](https://openrouter.ai) | Alternative / free-tier models | `z-ai/glm-5.3:free` |
| **Google Gemini** | [Google AI Studio](https://aistudio.google.com) | Alternative | `gemini-helium` |
| **Local draft only** | None | Offline answer fallback | Built-in template engine |

Provider catalogs live in `src/lib/logic.ts` and `src-tauri/src/lib.rs`; retired model IDs are automatically migrated from older settings files.

### Modes, history, and shortcuts

- **Modes** — ship with **General**, **Interview**, **Coding**, and **Meeting** presets, each with its own system prompt. Create custom modes, control which appear in the overlay, and edit prompts up to 4,000 characters.
- **History** — every question/answer pair is saved locally with its source and timestamp; copy any answer with one click or clear history from the page.
- **Shortcuts** — every global shortcut is recorded, saved, and reset from the Shortcuts page.

## Shortcuts

| Action | Default | Notes |
|--------|---------|-------|
| Toggle copilot overlay | `Alt+R` | Show/hide the floating overlay from anywhere |
| Audio source: microphone | `Alt+1` | Restarts capture if already listening |
| Audio source: system audio | `Alt+2` | Listen to the other party only |
| Audio source: mic + system audio | `Alt+3` | Mix both sources |
| Switch transcription language | `Alt+L` | Cycles English ↔ French using each language's saved model |
| Pause / resume transcriber | `Alt+P` | Keeps the listening session open |
| Stop / start listening | `Alt+S` | Toggle the capture session |

All seven bindings are customizable from **Shortcuts → Record shortcut** and persisted in `%APPDATA%\com.loki.copilot\shortcuts.json`. Older shortcut files are migrated automatically without overwriting user-customized bindings.

## Quick start

### Option 1 — Installer

Download the latest `Loki-Setup.exe` from **GitHub Releases** (once published). The NSIS installer bundles Loki, the whisper/VAD sidecars, and the Silero VAD model, and bootstraps the WebView2 runtime if Windows needs it.

> Build outputs such as `Loki.exe`, `Loki-Setup.exe`, and the root-level sidecar copies are generated artifacts and are not tracked in source control.

### Option 2 — Run from source

**Prerequisites**

| Requirement | Details |
|-------------|---------|
| Windows 10/11 x64 | Primary target |
| Node.js 20+ | Frontend, Vite, Tauri CLI |
| Rust (stable) | `stable-x86_64-pc-windows-gnu` is the tested toolchain (see note below) |
| MinGW-w64 | WinLibs on `PATH`, e.g. `C:\WinLibs\mingw64\bin` |
| WebView2 | Preinstalled on Windows 10/11; installer can bootstrap it |

> **Sidecar note:** the checked-in binaries in `src-tauri/binaries/` are built for the Windows GNU target (`*-x86_64-pc-windows-gnu.exe`). Using the MSVC target requires supplying matching `*-x86_64-pc-windows-msvc.exe` sidecars first.

```powershell
git clone <your-repo-url>
cd <repo-folder>
npm install

$env:PATH = "C:\WinLibs\mingw64\bin;$env:PATH"
$env:RUSTUP_TOOLCHAIN = "stable-x86_64-pc-windows-gnu"
npm run tauri dev
```


**One-command Windows GNU build**

The repository ships prebuilt Windows GNU sidecars under `src-tauri/binaries/` so this path works without a Visual Studio installation. With WinLibs installed at `C:\WinLibs\mingw64`:

```bat
build-gnu.bat
```

The script runs the frontend build, `cargo test`, `npx tauri build --bundles nsis`, and copies the portable bundle (`Loki.exe`, `WebView2Loader.dll`, `whisper-*.exe`, `loki-vad.exe`) plus `Loki-Setup.exe` to the repo root.

**Standard Tauri build (Windows GNU toolchain)**

```powershell
$env:PATH = "C:\WinLibs\mingw64\bin;$env:PATH"
$env:RUSTUP_TOOLCHAIN = "stable-x86_64-pc-windows-gnu"
npm run tauri build -- --bundles nsis
```

Outputs land in `src-tauri/target/release/` and `src-tauri/target/release/bundle/`.

### First run in two minutes

1. Open **Settings → Speech-to-text** and download a local Whisper model (Tiny is 31 MB; Base is 57 MB).
2. Fill **My Profile** or import your resume from the **Resume** tab.
3. Optional: in **Settings → Main provider**, paste a Groq API key (or choose **Local draft only** for zero-key use). Test the connection and save.
4. Open **Live Copilot**, choose Microphone / System audio / Mic + system audio, and press **Start listening** — or paste a question or try a demo chip.
5. Press `Alt+R` to show the overlay. Drag it over your meeting; press `Alt+L` to switch English ↔ French.

## Architecture

```mermaid
flowchart LR
  subgraph Audio["Audio capture - cpal"]
    M["Microphone"] --> CAP["Capture streams"]
    S["System loopback"] --> CAP
  end

  CAP --> VAD["Silero VAD v6.2<br/>loki-vad.exe"]
  VAD --> WORKER["Transcription worker<br/>+ speculative jobs"]
  WORKER --> LOCAL["Local whisper-server pool<br/>English + French models"]
  WORKER --> GROQ["Groq Whisper API<br/>optional, shared config"]

  LOCAL --> TRANS["Transcripts + question detection"]
  GROQ --> TRANS
  TRANS --> ANSWER["Answer pipeline"]
  ANSWER --> PRIMARY["Primary LLM provider"]
  PRIMARY -->|fallback| FALLBACK["Optional fallback provider"]
  PRIMARY -->|no key / fails| DRAFT["Local template draft engine"]
  FALLBACK -->|fails| DRAFT
  PRIMARY --> OUT["Overlay + History"]
  FALLBACK --> OUT
  DRAFT --> OUT
```

| Path | Responsibility |
|------|----------------|
| `src/App.tsx` | Main window: Dashboard, Live Copilot, Modes, Shortcuts, My Profile, Resume, Settings & Overlay, History |
| `src/Overlay.tsx` | Floating overlay window: live transcript, draft, STT/language picker, pause/listen/size/audio controls |
| `src/lib/api.ts` | Typed Tauri `invoke` wrappers |
| `src/lib/logic.ts` | Model catalog, provider catalog, default modes, shortcuts, question detection, humanized labels |
| `src/lib/types.ts` | Shared TypeScript contract and default settings/shortcuts |
| `src/components/` | Custom title bar, Loki mark, mode/source glyphs, waveform, model purpose tags |
| `src-tauri/src/lib.rs` | Settings persistence, audio capture, STT orchestration, warm server pool, provider calls, prompts, overlay/window control, shortcut registration |
| `src-tauri/src/vad.rs` | Silero VAD sidecar protocol and live VAD pipeline |
| `src-tauri/src/stt_bench.rs` | Ignored EN/FR benchmark harness (WER, hallucination, VAD, latency) |
| `src-tauri/vad-helper/` | Source for `loki-vad.exe` and GCC build script |
| `src-tauri/binaries/` | Prebuilt Windows GNU sidecars: `whisper-cli`, `whisper-server`, `loki-vad` |
| `src-tauri/resources/` | Bundled Silero VAD model (`ggml-silero-v6.2.0.bin`) |
| `scripts/gen-stt-bench.ps1` | Generates deterministic Windows SAPI benchmark corpora for English and French |

**Local data locations** (Windows): `%APPDATA%\com.loki.copilot\`

- `settings.json` — runtime settings and API keys
- `shortcuts.json` — global shortcut bindings
- `models/` — downloaded Whisper GGML models

## Privacy and security

- **Local by default.** Speech is transcribed locally with Whisper, and the built-in draft engine produces answers without any network call. A cloud provider is only contacted when you configure its key and select it.
- **Keys stay local.** API keys are stored in `settings.json` in your Windows app-data directory. The frontend only receives booleans and masked hints such as `Saved ••••1234`; full key values are never serialized back to the UI.
- **Explicit data boundaries.** Audio/text leaves your machine only when you use Groq Whisper or a configured LLM provider. No analytics, crash reporting, or telemetry is included.
- **Screen-share controls.** Each Loki window can be hidden from screenshots, recordings, and screen sharing from **Settings → Screenshots & screen sharing**.
- **Everything is removable.** Delete local models, clear provider keys, and clear history from the app. The app stores no hidden cloud copy.

## Development

```powershell
# Frontend type-check + production build
npm run build

# Rust unit tests (57 passing tests at time of writing; 6 ignored benchmark/integration tests)
cargo test --manifest-path src-tauri/Cargo.toml

# Dev app with hot reload
npm run tauri dev
```

Rust tests cover question detection, WAV encoding, resampling, transparency presets, prompt construction, template answers, key masking, model catalogs and language slot migration, transcript cleanup/deduplication, Whisper verbose confidence gating, shortcut validation/migration, mode validation, overlay clamping, and more.

**Local STT benchmark harness**

```powershell
# Generate deterministic WAV corpus using built-in Windows SAPI voices
powershell -ExecutionPolicy Bypass -File scripts\gen-stt-bench.ps1 -Lang en
powershell -ExecutionPolicy Bypass -File scripts\gen-stt-bench.ps1 -Lang fr

# Run the ignored benchmark test (from src-tauri)
cd src-tauri
cargo test --lib stt_benchmark -- --ignored --nocapture
```

The harness reports WER, keyword accuracy, hallucination rate, latency percentiles, VAD timings, and junk-gate results per model/thread/context policy. Outputs are written under `src-tauri/target/stt-bench/` and are ignored by git.

### Tech stack

| Layer | Tools |
|-------|-------|
| Desktop shell | Tauri v2, WebView2, NSIS bundling |
| Frontend | React 18, TypeScript, Vite, Lucide icons, custom Art Deco CSS |
| Backend | Rust, `cpal`, `reqwest` (rustls), `serde`, `pdf-extract`, `tauri-plugin-global-shortcut` |
| Speech | whisper.cpp sidecars, Silero VAD v6.2 native helper, Groq Whisper API |
| AI providers | Groq, OpenRouter, Google Gemini, built-in local draft engine |

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| “Whisper engine missing” | Use the setup installer or keep the sidecars next to `Loki.exe` (portable builds need `whisper-server.exe`, `whisper-cli.exe`, `loki-vad.exe`, `WebView2Loader.dll`, and `ggml-silero-v6.2.0.bin`) |
| Model menu shows “Not downloaded” | Open **Settings → Speech-to-text**, choose a model, and click **Download** |
| System audio does not start | Some audio drivers do not expose a WASAPI loopback input; use Microphone mode, or Mic + system audio with a supported output device |
| Overlay is not visible | Press `Alt+R` (or your customized overlay shortcut); check **Always on top** and confirm the window is not hidden from capture |
| Overlay clicks pass through | Turn off **Click-through overlay** in Settings, or use the overlay shortcut to focus it |
| Groq returns 429 / rate limit | Add a fallback provider, switch models, or use **Local draft only** |
| Global shortcut does nothing | Another app may own the combo — record a new binding on the **Shortcuts** page |
| Blank/black overlay on older Windows | Update the WebView2 Runtime from Microsoft; Loki needs a modern WebView2 for per-pixel transparency |

## Roadmap

- Runtime automatic English/French language detection (the Settings preference is already persisted)
- Additional STT languages and downloadable model packs
- Signed Windows builds and automated GitHub Releases
- Optional local LLM provider path for fully offline answer generation

## Responsible use

Loki is built for legitimate interview preparation, practice, and meetings where AI assistance is permitted. Transcribing or recording another person may require their consent, and many interview platforms and employers have their own rules. You are responsible for using Loki in accordance with applicable law and the policies of the platform, employer, and interview you are in.

Loki is an independent project and is not affiliated with any interview platform, Whisper, Silero, Groq, OpenRouter, or Google.

## Screenshots

<table>
  <tr>
    <td width="50%">
      <img src="docs/screenshots/dashboard.png" alt="Loki dashboard with profile completeness, transcription, and overlay cards" />
      <br />
      <sub><strong>Dashboard</strong> — profile readiness, active STT engine, and overlay controls.</sub>
    </td>
    <td width="50%">
      <img src="docs/screenshots/stt-settings.png" alt="Loki speech-to-text settings showing local Whisper models and language controls" />
      <br />
      <sub><strong>Speech-to-text settings</strong> — per-language models, warm status, and minimal action controls.</sub>
    </td>
  </tr>
</table>

## License

Loki is free and open-source software licensed under the **GNU General Public License v3.0** (`GPL-3.0-only`). See [LICENSE](LICENSE) for the full license text.

Copyright © 2026 Mohammed Reqasse.

You may use, study, share, and modify Loki under the terms of the GPLv3. If you distribute Loki or a modified version, you must make the corresponding source code available under the same license and keep the copyright and license notices intact.

---

<div align="center">
  <sub>Built with Rust, Tauri, React, whisper.cpp, and Silero VAD.</sub>
</div>
