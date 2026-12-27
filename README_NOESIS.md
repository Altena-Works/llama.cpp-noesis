<h1 align="center">llama.cpp-noesis</h1>

<p align="center">
  <img alt="C++17 ggml" src="https://img.shields.io/badge/C%2B%2B17-ggml-35505B?style=for-the-badge&labelColor=182D36&logo=cplusplus&logoColor=white">
  <img alt="Noesis v1 Zero-KV" src="https://img.shields.io/badge/Noesis_v1-Zero--KV-35505B?style=for-the-badge&labelColor=182D36">
  <img alt="Noesis-Halo v2 Strict O(1)" src="https://img.shields.io/badge/Noesis--Halo_v2-Strict_O(1)-35505B?style=for-the-badge&labelColor=182D36">
  <a href="LICENSE"><img alt="License MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-35505B?style=for-the-badge&labelColor=182D36"></a>
  <a href="https://github.com/Altena-Works/Noesis-Halo"><img alt="Noesis-Halo Framework" src="https://img.shields.io/badge/Framework-Noesis--Halo-35505B?style=for-the-badge&labelColor=182D36&logo=github&logoColor=white"></a>
</p>

<p align="center">
  <strong>Native C++17 / <code>ggml</code> GGUF Inference Engine for Noesis v1 (Zero-KV) &amp; Noesis-Halo v2 (Strict Total-O(1))</strong>
</p>

<p align="center">
  <a href="https://github.com/Altena-Works/Noesis-Halo">Noesis-Halo</a> ·
  <a href="https://github.com/Altena-Works/Noesis">Noesis v1</a> ·
  <a href="https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2-GGUF">Muse-Glimmer 30B INT4 v2 GGUF</a>
</p>

Native C++17 / `ggml` GGUF inference fork of `llama.cpp` providing:

1. **Noesis-Halo v2 Runtime (Default ON, 500M+ Token Verified)** — Strict Total-O(1) hierarchical KV-cache (`W=1024, K=512, S=4`, `Tier-R/M/L/XL (64×)/D`, 8-way Bounded Identifier Dictionary, Episode Gist Bank with companion `noesis_halo.safetensors` auto-detection, **FP64 RoPE phase precision** on CPU & CUDA, **GPU KV Epoch Rebase** with strict logical↔physical coordinate translation, and Adaptive Per-Turn TBCR) is **enabled by default** across standard and ISWA GGUF models in `llama-cli`, `llama-completion`, and `llama-server`. Pass `--no-noesis-halo` to disable and fall back to standard Full-KV, or override `--noesis-halo-window / --noesis-halo-recall / --noesis-halo-sink / --noesis-halo-gist`.
2. **Noesis v1 (`llama-noesis-cli`)** — Attention-Free, Zero-KV, O(1) persistent state inference engine.

## Supported Architectures & Models
- **Noesis-Halo v2 (Default ON)**: Standard and ISWA GGUF models (e.g., [`4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2-GGUF`](https://huggingface.co/4ltena/Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2-GGUF)) and retrofitted frozen pretrained LLMs via [`Altena-Works/Noesis-Halo`](https://github.com/Altena-Works/Noesis-Halo)
  - **500M Exhaustive Verification**: `31,250,000` actual sequential pages (`500,000,000` tokens, zero skip) ingested at `0.967 Mtok/s` with **`Δ0 B` host growth** and **`18/18 PASS`** recall/revision/abstention/revocation.
  - **GPU KV Epoch Rebase (RTX 4080, 30B `Q4_K`)**: 3 consecutive GPU KV Epoch Rebases (`delta=3248 → 6704 → 9856`) across multi-turn prefix reuse (`cache_n=10,781 → 14,457`) with **`0` errors**, **constant `15,274 MiB` VRAM (`Δ0 MiB`)**, and unhinted `P1` recall.
  - **FP64 RoPE (CPU & CUDA)**: `ggml/src/ggml-cpu/ops.cpp` and `ggml/src/ggml-cuda/rope.cu` use FP64 phase + 2-term Cody-Waite `2π` reduction to eliminate FP32 phase collapse past `2^24` tokens (`500M` recall `32/32` vs. FP32 `2/32`).
- **Noesis v1**: [`4ltena/kasumi-1-137M`](https://huggingface.co/4ltena/kasumi-1-137M) (`137.4M` params, Attention-Free, `0 B` KV-Cache, `601.9 KiB` FP8 / `1.01 MiB` BF16 persistent O(1) state)

## Quickstart — Noesis-Halo v2 (`llama-server` / `llama-cli`)

```bash
# Build with CUDA (set -DGGML_CUDA=OFF for CPU-only)
cmake -B build -DGGML_CUDA=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build --target llama-server llama-cli test-noesis-halo --config Release -j

# Run 30B Q4_K with Noesis-Halo v2 (default ON) + companion gist encoder
./build/bin/Release/llama-server \
  -m Muse-Glimmer-1.5-30B-INT4-noesis-halo-v2-Q4_K.gguf \
  --noesis-halo-gist noesis_halo.safetensors \
  -ngl 99 -c 16384 -fa on --jinja --ctx-checkpoints 0
```

> **Operational Tip (`--ctx-checkpoints 0`)**: For ultra-long multi-turn `llama-server` sessions crossing GPU KV Epoch Rebases, pass `--ctx-checkpoints 0` so SWA context-checkpoint restoration (`state_read`) does not reset the Noesis-Halo archive. Note also that `-hf repo:Q4_K` downloads only the `.gguf` file; download `noesis_halo.safetensors` alongside it (or pass `--noesis-halo-gist <path>`) to enable neural topic gist routing.

## Quickstart — Noesis v1 (`llama-noesis-cli`)

### 1. Build `llama-noesis-cli`
```bash
cmake -B build -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build build --target llama-noesis-cli --config Release -j
```

### 2. Convert HuggingFace SafeTensors (`4ltena/kasumi-1-137M`) to GGUF
```bash
python convert_noesis_to_gguf.py /path/to/kasumi-1-137M -o kasumi-1-137M-f16.gguf --outtype f16
```

### 3. Run Inference
```bash
./build/bin/Release/llama-noesis-cli -m kasumi-1-137M-f16.gguf \
  -p "The fundamental principle of thermodynamics states that" \
  -n 64 --temp 0.8
```

## Quickstart — Noesis-Halo v2 C++17 Core (`test-noesis-halo`)

### Option A: Standalone C++17 Build (Zero External Dependencies)
```bash
# Linux / macOS (GCC or Clang)
g++ -std=c++17 -O2 -Wall -Wextra -Werror \
  -Iinclude src/llama-noesis-halo.cpp tests/test-noesis-halo.cpp \
  -o test-noesis-halo && ./test-noesis-halo
```

```powershell
# Windows (MSVC Developer Command Prompt)
cl /std:c++17 /EHsc /O2 /W4 /WX /utf-8 /D_CRT_SECURE_NO_WARNINGS ^
  /Iinclude src\llama-noesis-halo.cpp tests\test-noesis-halo.cpp /Fe:test-noesis-halo.exe
.\test-noesis-halo.exe
```

### Option B: CMake Target
```bash
cmake -B build -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build build --target test-noesis-halo --config Release -j
ctest --test-dir build -C Release -R test-noesis-halo --output-on-failure
```

## License

**MIT + NO CLAUDE License (`MITNC-1.0`)** — `SPDX-License-Identifier: LicenseRef-MITNC-1.0` (source-available, not OSI Open Source).

- **Altena Works Additions & Derivative Repository ([`LICENSE`](LICENSE))**: Copyright (c) 2026 Altena Works. All Noesis v1 (`llama-noesis-cli`, `convert_noesis_to_gguf.py`) and Noesis-Halo v2 (`include/llama-noesis-halo.h`, `src/llama-noesis-halo.cpp`, `tests/test-noesis-halo.cpp`) additions, modifications, documentation, and this derivative repository as a whole are licensed under `MITNC-1.0`.
- **Upstream `llama.cpp` Attribution ([`LICENSE-MIT-UPSTREAM`](LICENSE-MIT-UPSTREAM) & [`NOTICE`](NOTICE))**: Unmodified upstream `ggml-org/llama.cpp` source files retain their original MIT License (`Copyright (c) 2023-2026 The ggml authors`) and third-party notices.
- See [`Altena-Works/Noesis-Halo`](https://github.com/Altena-Works/Noesis-Halo) for the Python retrofit framework, formal specifications, and documentation.
