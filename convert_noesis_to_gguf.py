#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Altena Works
"""
Convert a Noesis v1 checkpoint (HF repo dir OR direct .safetensors file, e.g. kasumi-1-137M)
to a standalone GGUF file compatible with llama.cpp-noesis (`llama-noesis-cli`).

Supports Official Noesis v1 (UTF-8 Byte-Level Unit-Octonion S^7, vocab=256,
1F+9C+3F Hourglass, 14-Expert Aux-Free Coarse-MoE, Ho-Kalman Dual-Read DeltaRule + H_64 WHT,
Double-Householder SO(8), Zero-Lag Causal Chord + FiLM, Tier-3 Latent MLI).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

FORK_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(FORK_ROOT / "gguf-py"))
from gguf import GGUFWriter, GGMLQuantizationType, TokenType  # noqa: E402


def write_byte_tokenizer_metadata(writer: GGUFWriter) -> None:
    tokens = [f"<0x{i:02X}>" for i in range(256)]
    scores = [0.0] * 256
    tok_types = [TokenType.BYTE] * 256
    writer.add_tokenizer_model("noesis_byte")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(tok_types)
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(0)
    writer.add_unk_token_id(0)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)


def convert(src_path: Path, out_path: Path, out_type: str = "f16") -> None:
    if src_path.is_dir():
        st_path = src_path / "model.safetensors"
        name = src_path.name
    else:
        st_path = src_path
        name = src_path.stem

    with safe_open(str(st_path), framework="pt") as f:
        keys = sorted(f.keys())
        emb_shape = list(f.get_tensor("emb.weight").shape)
        vocab_size, d = int(emb_shape[0]), int(emb_shape[1])
        C = int(f.get_tensor("compress.weight").shape[1]) // d
        H = int(f.get_tensor("enc_blocks.0.ab_proj.weight").shape[0]) // 2
        dh = d // H
        d_ff_enc = int(f.get_tensor("enc_blocks.0.ffn.w3.weight").shape[1])
        d_ff_dec = int(f.get_tensor("dec_blocks.0.ffn.w3.weight").shape[1])
        d_ff_sh = int(f.get_tensor("coarse_blocks.0.ffn.shared.w3.weight").shape[1])
        w3_e_shape = list(f.get_tensor("coarse_blocks.0.ffn.w3").shape)
        E = int(w3_e_shape[0])
        d_ff_ex = int(w3_e_shape[2]) if w3_e_shape[1] == d else int(w3_e_shape[1])
        r_gate = int(f.get_tensor("enc_blocks.0.out_gate_down.weight").shape[0])
        r_film = int(f.get_tensor("chord_down.weight").shape[0])

        arch = "noesis_v1"
        writer = GGUFWriter(str(out_path), arch=arch)
        writer.add_name(name)
        writer.add_uint32(f"{arch}.vocab_size", vocab_size)
        writer.add_uint32(f"{arch}.embedding_length", d)
        writer.add_uint32(f"{arch}.compression_ratio", C)
        writer.add_uint32(f"{arch}.num_heads", H)
        writer.add_uint32(f"{arch}.head_dim", dh)
        writer.add_uint32(f"{arch}.d_ff_enc", d_ff_enc)
        writer.add_uint32(f"{arch}.d_ff_dec", d_ff_dec)
        writer.add_uint32(f"{arch}.d_ff_shared", d_ff_sh)
        writer.add_uint32(f"{arch}.d_ff_exp", d_ff_ex)
        writer.add_uint32(f"{arch}.expert_count", E)
        writer.add_uint32(f"{arch}.expert_used_count", 2)
        writer.add_uint32(f"{arch}.r_gate", r_gate)
        writer.add_uint32(f"{arch}.r_film", r_film)
        writer.add_uint32(f"{arch}.num_enc_layers", 1)
        writer.add_uint32(f"{arch}.num_coarse_layers", 9)
        writer.add_uint32(f"{arch}.num_dec_layers", 3)
        writer.add_uint32(f"{arch}.byte_octonion", 1 if vocab_size == 256 else 0)

        if vocab_size == 256:
            write_byte_tokenizer_metadata(writer)

        n_written = 0
        for k in keys:
            if k in ("mtp_proj.weight", "jepa_norm.weight") or k.startswith("jepa_pred."):
                continue  # train-only auxiliary heads
            t = f.get_tensor(k).float().cpu().numpy()
            if t.ndim == 0:
                t = t.reshape(1)
            if k == "bos_coarse":
                t = t.reshape(-1)
            # Ensure MoE w12/w3 are [E, out_d, in_d] row-major for fast GEMV/cuBLAS
            if k.endswith(".ffn.w12") and t.shape[1] == d and t.shape[2] == 2 * d_ff_ex:
                t = np.ascontiguousarray(np.transpose(t, (0, 2, 1)))
            if k.endswith(".ffn.w3") and t.shape[1] == d_ff_ex and t.shape[2] == d:
                t = np.ascontiguousarray(np.transpose(t, (0, 2, 1)))

            if t.ndim >= 2 and t.size >= 4096 and out_type == "f16" and not k.endswith(("conv.weight", ".h0")):
                arr = t.astype(np.float16)
                qtype = GGMLQuantizationType.F16
            else:
                arr = t.astype(np.float32)
                qtype = GGMLQuantizationType.F32
            writer.add_tensor(k, arr, raw_dtype=qtype)
            n_written += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"[OK] Exported {n_written} tensors (vocab={vocab_size}, d={d}, H={H}, E={E}) -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src_path", type=Path, help="HF repo dir or .safetensors file")
    ap.add_argument("-o", "--outfile", type=Path, required=True)
    ap.add_argument("--outtype", choices=["f16", "f32"], default="f16")
    args = ap.parse_args()
    convert(args.src_path, args.outfile, args.outtype)


if __name__ == "__main__":
    main()
