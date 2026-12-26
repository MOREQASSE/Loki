@echo off
REM Build Loki on THIS machine (no Visual Studio Build Tools needed):
REM MinGW-w64 in C:\WinLibs + GNU Rust toolchain. Produces the NSIS
REM installer (bundles exe + WebView2Loader.dll + runtime bootstrapper)
REM plus a portable Loki.exe + WebView2Loader.dll pair in the root.
setlocal
cd /d "%~dp0"
set "PATH=C:\WinLibs\mingw64\bin;%PATH%"
set "RUSTUP_TOOLCHAIN=stable-x86_64-pc-windows-gnu"
call npm run build
if errorlevel 1 goto :err
cargo test --manifest-path src-tauri\Cargo.toml
if errorlevel 1 goto :err
call npx tauri build --bundles nsis
if errorlevel 1 goto :err
copy /Y "src-tauri\target\release\loki.exe" "%~dp0Loki.exe"
copy /Y "src-tauri\target\release\WebView2Loader.dll" "%~dp0WebView2Loader.dll"
copy /Y "src-tauri\target\release\whisper-cli.exe" "%~dp0whisper-cli.exe"
copy /Y "src-tauri\target\release\whisper-server.exe" "%~dp0whisper-server.exe"
copy /Y "src-tauri\target\release\loki-vad.exe" "%~dp0loki-vad.exe"
if exist "src-tauri\target\release\resources\ggml-silero-v6.2.0.bin" (
  copy /Y "src-tauri\target\release\resources\ggml-silero-v6.2.0.bin" "%~dp0ggml-silero-v6.2.0.bin"
) else (
  copy /Y "src-tauri\target\release\ggml-silero-v6.2.0.bin" "%~dp0ggml-silero-v6.2.0.bin"
)
copy /Y "src-tauri\target\release\bundle\nsis\Loki_0.1.0_x64-setup.exe" "%~dp0Loki-Setup.exe"
echo.
echo DONE: Loki.exe + WebView2Loader.dll + whisper exes (portable, keep
echo       together) and Loki-Setup.exe (installer, bundles everything and
echo       installs the WebView2 runtime if needed) are in the project root.
echo       Note: the Whisper model downloads once inside the app
echo       (Settings ^> Speech-to-text) - 31 MB for Tiny, stored locally.
goto :eof
:err
echo BUILD FAILED - see output above.
exit /b 1
