#!/usr/bin/env python3
"""
Convert a HuggingFace Noesis v1 repository (e.g. 4ltena/kasumi-1-137M)
to a standalone GGUF file compatible with llama.cpp-noesis (`llama-noesis-cli`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

# Use the bundled gguf-py from this llama.cpp fork
FORK_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(FORK_ROOT / "gguf-py"))
from gguf import GGUFWriter, GGMLQuantizationType, TokenType  # noqa: E402


def write_tokenizer_metadata(writer: GGUFWriter, repo_dir: Path) -> None:
    tok_json_path = repo_dir / "tokenizer.json"
    tok_data = json.loads(tok_json_path.read_text(encoding="utf-8"))
    vocab_raw = tok_data["model"]["vocab"]
    vocab_size = len(vocab_raw)

    tokens = [""] * vocab_size
    scores = [0.0] * vocab_size
    tok_types = [TokenType.NORMAL] * vocab_size

    if isinstance(vocab_raw, list):
        # SentencePiece / Unigram list of [piece, score]
        for idx, item in enumerate(vocab_raw):
            tokens[idx] = item[0]
            scores[idx] = float(item[1])
    elif isinstance(vocab_raw, dict):
        # BPE dict of piece -> id
        for piece, idx in vocab_raw.items():
            tokens[int(idx)] = piece
            scores[int(idx)] = -float(idx)

    # Mark byte fallback & special tokens
    for i, t in enumerate(tokens):
        if len(t) == 6 and t.startswith("<0x") and t.endswith(">"):
            tok_types[i] = TokenType.BYTE
    for added in tok_data.get("added_tokens", []):
        idx = int(added["id"])
        if 0 <= idx < vocab_size:
            tokens[idx] = added["content"]
            tok_types[idx] = TokenType.CONTROL if added.get("special", False) else TokenType.USER_DEFINED

    writer.add_tokenizer_model("llama")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(tok_types)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    writer.add_add_bos_token(True)
    writer.add_add_eos_token(False)


def convert(repo_dir: Path, out_path: Path, out_type: str = "f16") -> None:
    cfg = json.loads((repo_dir / "config.json").read_text(encoding="utf-8"))
    arch = cfg.get("model_type", "noesis_v1")
    writer = GGUFWriter(str(out_path), arch=arch)

    writer.add_name(repo_dir.name)
    writer.add_uint32(f"{arch}.vocab_size", int(cfg["vocab_size"]))
    writer.add_uint32(f"{arch}.embedding_length", int(cfg["hidden_size"]))
    writer.add_uint32(f"{arch}.compression_ratio", int(cfg["compression_ratio"]))
    writer.add_uint32(f"{arch}.num_heads", int(cfg["num_heads"]))
    writer.add_uint32(f"{arch}.head_dim", int(cfg["head_dim"]))
    writer.add_uint32(f"{arch}.d_ff_fine", int(cfg["d_ff_fine"]))
    writer.add_uint32(f"{arch}.d_ff_shared", int(cfg["d_ff_shared"]))
    writer.add_uint32(f"{arch}.d_ff_exp", int(cfg["d_ff_exp"]))
    writer.add_uint32(f"{arch}.expert_count", int(cfg["num_experts"]))
    writer.add_uint32(f"{arch}.expert_used_count", int(cfg["top_k"]))
    writer.add_uint32(f"{arch}.num_enc_layers", int(cfg["num_enc_layers"]))
    writer.add_uint32(f"{arch}.num_coarse_layers", int(cfg["num_coarse_layers"]))
    writer.add_uint32(f"{arch}.num_dec_layers", int(cfg["num_dec_layers"]))
    writer.add_uint32(f"{arch}.o1_state_bytes", int(cfg.get("o1_state_bytes", 728064)))

    write_tokenizer_metadata(writer, repo_dir)

    st_path = repo_dir / "model.safetensors"
    n_written = 0
    with safe_open(str(st_path), framework="pt") as f:
        for name in sorted(f.keys()):
            if name == "mtp_proj.weight":
                continue  # train-only auxiliary head
            t = f.get_tensor(name).float().cpu().numpy()
            # Keep 0D/1D/small conv/h0/bias tensors in F32; 2D/3D matrices in F16 or F32
            if t.ndim == 0:
                t = t.reshape(1)
            if name == "bos_coarse":
                t = t.reshape(-1)
            if t.ndim >= 2 and t.size >= 4096 and out_type == "f16" and not name.endswith(("conv.weight", ".h0")):
                arr = t.astype(np.float16)
                qtype = GGMLQuantizationType.F16
            else:
                arr = t.astype(np.float32)
                qtype = GGMLQuantizationType.F32
            writer.add_tensor(name, arr, raw_dtype=qtype)
            n_written += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"[OK] Exported {n_written} tensors -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_dir", type=Path)
    ap.add_argument("-o", "--outfile", type=Path, required=True)
    ap.add_argument("--outtype", choices=["f16", "f32"], default="f16")
    args = ap.parse_args()
    convert(args.repo_dir, args.outfile, args.outtype)


if __name__ == "__main__":
    main()
