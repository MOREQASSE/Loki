# Generates a small deterministic English or French STT benchmark corpus
# using the built-in Windows SAPI voices (Microsoft David Desktop / Microsoft
# Zira Desktop for English, Microsoft Hortense Desktop for French). Each clip
# is a WAV plus a matching .txt reference; the benchmark harness resamples to
# 16 kHz mono.
#
# Usage (from repo root):
#   powershell -ExecutionPolicy Bypass -File scripts\gen-stt-bench.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\gen-stt-bench.ps1 -OutDir "src-tauri\target\stt-bench\wavs"
#   powershell -ExecutionPolicy Bypass -File scripts\gen-stt-bench.ps1 -Lang fr

param(
    [string]$OutDir = "",
    [ValidateSet("en", "fr")]
    [string]$Lang = "en"
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    if ($Lang -eq "fr") {
        $OutDir = "src-tauri\target\stt-bench\wavs-fr"
    } else {
        $OutDir = "src-tauri\target\stt-bench\wavs"
    }
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

if ($Lang -eq "fr") {
    $mainVoice = "Microsoft Hortense Desktop"
    $altVoice = "Microsoft Hortense Desktop"
    $clips = @(
        @{
            Name  = "01_self_intro"
            Voice = $mainVoice
            Rate  = 0
            Text  = "Parlez-moi de vous et expliquez pourquoi vous voulez rejoindre notre équipe."
        },
        @{
            Name  = "02_process_thread"
            Voice = $altVoice
            Rate  = 0
            Text  = "Pouvez-vous expliquer la différence entre un processus et un thread dans un système d'exploitation ?"
        },
        @{
            Name  = "03_rate_limiter"
            Voice = $mainVoice
            Rate  = 0
            Text  = "Expliquez comment vous concevriez un limiteur de débit pour une API publique avec Redis."
        },
        @{
            Name  = "04_strength"
            Voice = $altVoice
            Rate  = 0
            Text  = "Quelle est votre plus grande force et quel défi avez-vous surmonté dans un projet récent ?"
        },
        @{
            Name  = "05_pause"
            Voice = $mainVoice
            Rate  = -1
            Text  = "Pouvez-vous me dire la différence entre, ... un processus et un thread ?"
        }
    )
    $shortClips = @(
        @{ Name = "yes"; Voice = $mainVoice; Rate = 0; Text = "Oui." },
        @{ Name = "no"; Voice = $altVoice; Rate = 0; Text = "Non." },
        @{ Name = "thank_you"; Voice = $mainVoice; Rate = 0; Text = "Merci." },
        @{ Name = "okay"; Voice = $altVoice; Rate = 0; Text = "D'accord." },
        @{ Name = "idk"; Voice = $mainVoice; Rate = 0; Text = "Je ne sais pas." }
    )
    $silenceName = "silence2s-fr.wav"
} else {
    $mainVoice = "Microsoft Zira Desktop"
    $altVoice = "Microsoft David Desktop"
    $clips = @(
        @{
            Name  = "01_self_intro"
            Voice = $mainVoice
            Rate  = 0
            Text  = "Tell me about yourself and why you want to join our team."
        },
        @{
            Name  = "02_process_thread"
            Voice = $altVoice
            Rate  = 0
            Text  = "Can you explain the difference between a process and a thread in operating systems?"
        },
        @{
            Name  = "03_rate_limiter"
            Voice = $mainVoice
            Rate  = 0
            Text  = "Walk me through how you would design a rate limiter for a public API using Redis."
        },
        @{
            Name  = "04_strength"
            Voice = $altVoice
            Rate  = 0
            Text  = "What is your greatest strength and a challenge you overcame in a recent project?"
        },
        @{
            Name  = "05_pause"
            Voice = $mainVoice
            Rate  = -1
            Text  = "Can you tell me the difference between, ... a process and a thread?"
        }
    )
    $shortClips = @(
        @{ Name = "yes"; Voice = $mainVoice; Rate = 0; Text = "Yes." },
        @{ Name = "no"; Voice = $altVoice; Rate = 0; Text = "No." },
        @{ Name = "thank_you"; Voice = $mainVoice; Rate = 0; Text = "Thank you." },
        @{ Name = "okay"; Voice = $altVoice; Rate = 0; Text = "Okay." },
        @{ Name = "idk"; Voice = $mainVoice; Rate = 0; Text = "I don't know." }
    )
    $silenceName = "silence2s.wav"
}

$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$installed = $synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }
Write-Host "Installed SAPI voices: $($installed -join ', ')"

foreach ($clip in $clips) {
    if ($installed -contains $clip.Voice) {
        $synth.SelectVoice($clip.Voice)
    } else {
        Write-Warning "Voice '$($clip.Voice)' not installed; using default voice for $($clip.Name)."
    }
    $synth.Rate = $clip.Rate
    $wavPath = Join-Path $OutDir ($clip.Name + ".wav")
    $txtPath = Join-Path $OutDir ($clip.Name + ".txt")
    $synth.SetOutputToWaveFile($wavPath)
    $synth.Speak($clip.Text)
    $synth.SetOutputToNull()
    [System.IO.File]::WriteAllText($txtPath, $clip.Text, [System.Text.UTF8Encoding]::new($false))
    Write-Host "Wrote $wavPath"
}

# Short legitimate replies used as a confidence-gate guardrail (the gate must
# not drop real one/two-word answers while rejecting silence artifacts).
$shortDir = Join-Path $OutDir "short"
New-Item -ItemType Directory -Force -Path $shortDir | Out-Null
foreach ($clip in $shortClips) {
    if ($installed -contains $clip.Voice) {
        $synth.SelectVoice($clip.Voice)
    } else {
        Write-Warning "Voice '$($clip.Voice)' not installed; using default voice for $($clip.Name)."
    }
    $synth.Rate = $clip.Rate
    $wavPath = Join-Path $shortDir ($clip.Name + ".wav")
    $txtPath = Join-Path $shortDir ($clip.Name + ".txt")
    $synth.SetOutputToWaveFile($wavPath)
    $synth.Speak($clip.Text)
    $synth.SetOutputToNull()
    [System.IO.File]::WriteAllText($txtPath, $clip.Text, [System.Text.UTF8Encoding]::new($false))
    Write-Host "Wrote $wavPath"
}

# 2 s of digital silence for manual Whisper hallucination probes.
$silencePath = Join-Path (Split-Path $OutDir -Parent) $silenceName
$samples = 16000 * 2
$dataBytes = $samples * 2
$fs = [System.IO.File]::Create($silencePath)
$bw = New-Object System.IO.BinaryWriter -ArgumentList $fs
try {
    $bw.Write([System.Text.Encoding]::ASCII.GetBytes("RIFF"))
    $bw.Write([uint32](36 + $dataBytes))
    $bw.Write([System.Text.Encoding]::ASCII.GetBytes("WAVEfmt "))
    $bw.Write([uint32]16)
    $bw.Write([uint16]1)
    $bw.Write([uint16]1)
    $bw.Write([uint32]16000)
    $bw.Write([uint32]32000)
    $bw.Write([uint16]2)
    $bw.Write([uint16]16)
    $bw.Write([System.Text.Encoding]::ASCII.GetBytes("data"))
    $bw.Write([uint32]$dataBytes)
    $bw.Write((New-Object byte[] $dataBytes))
} finally {
    $bw.Dispose()
    $fs.Dispose()
}
Write-Host "Wrote $silencePath"
