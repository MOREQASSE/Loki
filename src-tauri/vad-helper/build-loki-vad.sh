#!/usr/bin/env bash
# Builds loki-vad.exe against an existing whisper.cpp build directory.
# Usage: ./build-loki-vad.sh [path-to-whisper.cpp] [path-to-whisper-build]
set -euo pipefail
SRC="${1:-/c/whisper-src}"
BUILD="${2:-$SRC/build}"
OUT="$(dirname "$0")/../binaries/loki-vad-x86_64-pc-windows-gnu.exe"
g++ -DGGML_USE_CPU -O2 -std=c++17 \
  -I"$SRC/src/." -I"$SRC/include" -I"$SRC/ggml/include" \
  -o "$OUT" "$(dirname "$0")/loki-vad.cpp" \
  -static-libgcc -static-libstdc++ -static \
  "$BUILD/src/libwhisper.a" "$BUILD/ggml/src/ggml.a" \
  "$BUILD/ggml/src/ggml-cpu.a" "$BUILD/ggml/src/ggml-base.a" \
  -lkernel32 -luser32 -lgdi32 -lwinspool -lshell32 -lole32 -loleaut32 -luuid -lcomdlg32 -ladvapi32
echo "Built $OUT"
