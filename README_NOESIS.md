# llama.cpp-noesis

Native C++ / `ggml` GGUF inference fork of `llama.cpp` with **Noesis** Attention-Free, Zero-KV, O(1) persistent state architecture support.

## Supported Models
- **Noesis v1** (`4ltena/kasumi-1-137M`, 137.18M params, Attention-Free, 0 B KV-Cache, 711.0 KiB O(1) state)

## Quickstart

### 1. Build `llama-noesis-cli`
```bash
cmake -B build -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build build --target llama-noesis-cli --config Release -j
```

### 2. Convert HuggingFace SafeTensors to GGUF (optional — pre-converted GGUF is hosted on HuggingFace)
```bash
python convert_noesis_to_gguf.py /path/to/kasumi-1-137M -o kasumi-1-137M-f16.gguf --outtype f16
```

### 3. Run Inference
```bash
./build/bin/Release/llama-noesis-cli -m kasumi-1-137M-f16.gguf \
  -p "The fundamental principle of thermodynamics states that" \
  -n 64 --temp 0.8
```
