#!/usr/bin/env bash
# Build the C0 driver on the ROCm box against the fixed -O3 llama.cpp tree.
# Run on the target ROCm box (or via ssh): bash build-driver.sh
set -euo pipefail
L=WORKDIR/llama.cpp
B=$L/build-hip-o3
cd WORKDIR
g++ -std=c++17 -O2 -o qwen3moe-ggml qwen3moe-ggml.cpp \
  -I"$L/ggml/include" -I"$L/ggml/src" \
  -L"$B/bin" -Wl,-rpath,"$B/bin" \
  -lggml -lggml-base -lm
echo BUILD-DRIVER-OK
ldd qwen3moe-ggml | grep -E "ggml|not found" | head -5
