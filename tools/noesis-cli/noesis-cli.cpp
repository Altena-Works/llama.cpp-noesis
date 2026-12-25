// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 Altena Works
// llama-noesis-cli — Native C++ / ggml (+ optional CUDA/cuBLAS) GGUF Inference Engine
// Official Noesis v1 (kasumi-1-137M / Mikage-1-3B):
//   - Attention-Free, 0 B KV-Cache, strict O(1) streaming state
//   - Tokenizer-Free UTF-8 Byte-Level Unit-Octonion S^7 (vocab=256)
//   - 1F + 9C + 3F Hourglass (C=4), Zero-Lag Causal Chord + FiLM
//   - Ho-Kalman Dual-Read DeltaRule + H_64 WHT + BOS-Safe Causal EMA Surprise Gate
//   - Double-Householder SO(8) (linearity-fused readout) + Aux-Loss-Free Coarse-MoE

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef NOESIS_USE_CUDA
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#endif

static inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float gelu_f(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f));
}

// Fast in-place normalized Walsh-Hadamard Transform of length N (power of 2, e.g. 64)
static void wht_inplace(float * x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    float inv = 1.0f / std::sqrt((float)n);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

// Exact Fano-plane Cayley-Dickson octonion multiplication on 8-float chunks
static inline void octonion_mul(const float * a, const float * b, float * out) {
    float a0=a[0], a1=a[1], a2=a[2], a3=a[3], a4=a[4], a5=a[5], a6=a[6], a7=a[7];
    float b0=b[0], b1=b[1], b2=b[2], b3=b[3], b4=b[4], b5=b[5], b6=b[6], b7=b[7];
    out[0] = a0*b0 - a1*b1 - a2*b2 - a3*b3 - a4*b4 - a5*b5 - a6*b6 - a7*b7;
    out[1] = a0*b1 + a1*b0 + a2*b3 - a3*b2 + a4*b5 - a5*b4 - a6*b7 + a7*b6;
    out[2] = a0*b2 - a1*b3 + a2*b0 + a3*b1 + a4*b6 + a5*b7 - a6*b4 - a7*b5;
    out[3] = a0*b3 + a1*b2 - a2*b1 + a3*b0 + a4*b7 - a5*b6 + a6*b5 - a7*b4;
    out[4] = a0*b4 - a1*b5 - a2*b6 - a3*b7 + a4*b0 + a5*b1 + a6*b2 + a7*b3;
    out[5] = a0*b5 + a1*b4 - a2*b7 + a3*b6 - a4*b1 + a5*b0 - a6*b3 + a7*b2;
    out[6] = a0*b6 + a1*b7 + a2*b4 - a3*b5 - a4*b2 + a5*b3 + a6*b0 - a7*b1;
    out[7] = a0*b7 - a1*b6 + a2*b5 + a3*b4 - a4*b3 - a5*b2 + a6*b1 + a7*b0;
}

struct TensorView {
    const void * data = nullptr;
    size_t offset = 0;
    ggml_type type = GGML_TYPE_F32;
};

static void rmsnorm(const float * x, const TensorView & w, float * y, int d) {
    float ss = 0.0f;
    for (int i = 0; i < d; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / (float)d + 1e-6f);
    const float * wf = (const float *)w.data;
    for (int i = 0; i < d; ++i) y[i] = x[i] * inv * wf[i];
}

static void dwconv4_step(const float * in, const TensorView & w, const TensorView & b,
                         float * state3, float * out, int d) {
    const float * wf = (const float *)w.data; // [d, 4]
    const float * bf = (const float *)b.data; // [d]
    for (int i = 0; i < d; ++i) {
        float * s = state3 + i * 3;
        const float * wi = wf + i * 4;
        float acc = bf[i] + wi[0] * s[0] + wi[1] * s[1] + wi[2] * s[2] + wi[3] * in[i];
        s[0] = s[1]; s[1] = s[2]; s[2] = in[i];
        out[i] = silu_f(acc);
    }
}

struct NoesisV1Model {
    int vocab = 256, d = 768, C = 4, H = 12, dh = 64;
    int h_slow = 4, h_fast = 8;
    int d_ff_enc = 960, d_ff_dec = 1152, d_ff_sh = 288, d_ff_ex = 288;
    int E = 14, top_k = 2, r_gate = 192, r_film = 128;
    bool byte_octonion = true;

    gguf_context * ctx_gguf = nullptr;
    std::vector<uint8_t> raw_data;
    std::unordered_map<std::string, TensorView> tensors;

    // Optional CUDA/cuBLAS backend (uploads 283 MB GGUF blob to GPU once!)
    bool use_cuda = false;
    int gpu_id = 0;
#ifdef NOESIS_USE_CUDA
    cublasHandle_t cublas = nullptr;
    uint8_t * d_raw_data = nullptr;
    float * d_x_f32 = nullptr;
    __half * d_x_f16 = nullptr;
    float * d_y_f32 = nullptr;
    std::vector<__half> h_x_f16;
    std::vector<float> h_y_tmp;
#endif

    // O(1) Streaming State
    std::vector<float> prev_oct_a;
    bool has_prev_oct = false;
    std::unordered_map<std::string, std::vector<float>> conv_state;
    std::unordered_map<std::string, std::vector<float>> ema_state;
    std::unordered_map<std::string, bool> ema_init;
    std::unordered_map<std::string, std::vector<float>> ssm_state;
    std::unordered_map<std::string, std::vector<float>> delta_S;
    std::unordered_map<std::string, std::vector<float>> so8_h;

    std::vector<float> part_acc;   // [d] running causal intra-chunk partial sum
    std::vector<float> cur_ctx;    // [C * d] causally lagged coarse broadcast
    int chunk_pos = 0;

    ~NoesisV1Model() {
#ifdef NOESIS_USE_CUDA
        if (use_cuda) {
            if (d_raw_data) cudaFree(d_raw_data);
            if (d_x_f32) cudaFree(d_x_f32);
            if (d_x_f16) cudaFree(d_x_f16);
            if (d_y_f32) cudaFree(d_y_f32);
            if (cublas) cublasDestroy(cublas);
        }
#endif
        if (ctx_gguf) gguf_free(ctx_gguf);
    }

    bool load(const std::string & path, int req_gpu) {
        gguf_init_params params = { /*no_alloc=*/true, /*ctx=*/nullptr };
        ctx_gguf = gguf_init_from_file(path.c_str(), params);
        if (!ctx_gguf) { std::fprintf(stderr, "Failed to open GGUF: %s\n", path.c_str()); return false; }

        auto get_u32 = [&](const char * k, int def) -> int {
            int64_t id = gguf_find_key(ctx_gguf, k);
            return id >= 0 ? (int)gguf_get_val_u32(ctx_gguf, id) : def;
        };
        vocab    = get_u32("noesis_v1.vocab_size", 256);
        d        = get_u32("noesis_v1.embedding_length", 768);
        C        = get_u32("noesis_v1.compression_ratio", 4);
        H        = get_u32("noesis_v1.num_heads", 12);
        dh       = get_u32("noesis_v1.head_dim", d / H);
        h_slow   = std::max(1, H / 3);
        h_fast   = H - h_slow;
        d_ff_enc = get_u32("noesis_v1.d_ff_enc", (int)(d * 1.25));
        d_ff_dec = get_u32("noesis_v1.d_ff_dec", (int)(d * 1.50));
        d_ff_sh  = get_u32("noesis_v1.d_ff_shared", (int)(d * 0.375));
        d_ff_ex  = get_u32("noesis_v1.d_ff_exp", (int)(d * 0.375));
        E        = get_u32("noesis_v1.expert_count", 14);
        top_k    = get_u32("noesis_v1.expert_used_count", 2);
        r_gate   = get_u32("noesis_v1.r_gate", std::max(64, d / 4));
        r_film   = get_u32("noesis_v1.r_film", std::min(448, d / 6));
        byte_octonion = get_u32("noesis_v1.byte_octonion", vocab == 256 ? 1 : 0) != 0;

        size_t data_off = gguf_get_data_offset(ctx_gguf);
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        size_t fsize = (size_t)ifs.tellg();
        raw_data.resize(fsize - data_off);
        ifs.seekg((std::streamoff)data_off);
        ifs.read((char *)raw_data.data(), (std::streamsize)raw_data.size());

        int64_t n_tensors = gguf_get_n_tensors(ctx_gguf);
        for (int64_t i = 0; i < n_tensors; ++i) {
            std::string name = gguf_get_tensor_name(ctx_gguf, i);
            TensorView tv;
            tv.offset = gguf_get_tensor_offset(ctx_gguf, i);
            tv.data = raw_data.data() + tv.offset;
            tv.type = gguf_get_tensor_type(ctx_gguf, i);
            tensors[name] = tv;
        }

#ifdef NOESIS_USE_CUDA
        if (req_gpu >= 0) {
            int count = 0;
            if (cudaGetDeviceCount(&count) == cudaSuccess && req_gpu < count) {
                cudaSetDevice(req_gpu);
                cudaDeviceProp prop;
                cudaGetDeviceProperties(&prop, req_gpu);
                gpu_id = req_gpu;
                use_cuda = true;
                cublasCreate(&cublas);
                cudaMalloc(&d_raw_data, raw_data.size());
                cudaMemcpy(d_raw_data, raw_data.data(), raw_data.size(), cudaMemcpyHostToDevice);
                size_t max_vec = (size_t)std::max(C * d, std::max(3 * d, 2 * d_ff_dec));
                cudaMalloc(&d_x_f32, max_vec * sizeof(float));
                cudaMalloc(&d_x_f16, max_vec * sizeof(__half));
                cudaMalloc(&d_y_f32, max_vec * sizeof(float));
                h_x_f16.resize(max_vec);
                h_y_tmp.resize(max_vec);
                std::fprintf(stderr, "[llama-noesis-cli] CUDA active on GPU %d: %s (%.1f MB weights uploaded)\n",
                             gpu_id, prop.name, raw_data.size() / 1e6);
            }
        }
#else
        (void)req_gpu;
#endif
        reset_state();
        return true;
    }

    const TensorView & T(const std::string & k) const {
        auto it = tensors.find(k);
        if (it == tensors.end()) { std::fprintf(stderr, "Missing tensor: %s\n", k.c_str()); std::exit(1); }
        return it->second;
    }

    // y[out_d] = W[out_d, in_d] @ x[in_d] (with optional row offset for expert/chunk slices)
    void matvec_slice(const TensorView & W, size_t elem_off, const float * x, float * y,
                      int out_d, int in_d, bool add = false) {
#ifdef NOESIS_USE_CUDA
        if (use_cuda && (size_t)out_d * in_d >= 16384) {
            float alpha = 1.0f, beta = 0.0f;
            if (W.type == GGML_TYPE_F16) {
                for (int i = 0; i < in_d; ++i) h_x_f16[i] = __float2half(x[i]);
                cudaMemcpy(d_x_f16, h_x_f16.data(), (size_t)in_d * sizeof(__half), cudaMemcpyHostToDevice);
                const __half * d_w = (const __half *)(d_raw_data + W.offset) + elem_off;
                // Row-major W[out_d, in_d] == Col-major W^T[in_d, out_d] -> op(A)=T gives [out_d, 1]
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             out_d, 1, in_d, &alpha,
                             d_w, CUDA_R_16F, in_d,
                             d_x_f16, CUDA_R_16F, in_d,
                             &beta, d_y_f32, CUDA_R_32F, out_d,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            } else {
                cudaMemcpy(d_x_f32, x, (size_t)in_d * sizeof(float), cudaMemcpyHostToDevice);
                const float * d_w = (const float *)(d_raw_data + W.offset) + elem_off;
                cublasSgemv(cublas, CUBLAS_OP_T, in_d, out_d, &alpha, d_w, in_d, d_x_f32, 1, &beta, d_y_f32, 1);
            }
            if (add) {
                cudaMemcpy(h_y_tmp.data(), d_y_f32, (size_t)out_d * sizeof(float), cudaMemcpyDeviceToHost);
                for (int o = 0; o < out_d; ++o) y[o] += h_y_tmp[o];
            } else {
                cudaMemcpy(y, d_y_f32, (size_t)out_d * sizeof(float), cudaMemcpyDeviceToHost);
            }
            return;
        }
#endif
        if (W.type == GGML_TYPE_F16) {
            const ggml_fp16_t * wp = (const ggml_fp16_t *)W.data + elem_off;
            #pragma omp parallel for schedule(static) if (out_d >= 256)
            for (int o = 0; o < out_d; ++o) {
                const ggml_fp16_t * row = wp + (size_t)o * in_d;
                float acc = 0.0f;
                for (int i = 0; i < in_d; ++i) acc += ggml_fp16_to_fp32(row[i]) * x[i];
                y[o] = add ? (y[o] + acc) : acc;
            }
        } else {
            const float * wp = (const float *)W.data + elem_off;
            #pragma omp parallel for schedule(static) if (out_d >= 256)
            for (int o = 0; o < out_d; ++o) {
                const float * row = wp + (size_t)o * in_d;
                float acc = 0.0f;
                for (int i = 0; i < in_d; ++i) acc += row[i] * x[i];
                y[o] = add ? (y[o] + acc) : acc;
            }
        }
    }

    void matvec(const TensorView & W, const float * x, float * y, int out_d, int in_d, bool add = false) {
        matvec_slice(W, 0, x, y, out_d, in_d, add);
    }

    void reset_state() {
        prev_oct_a.assign(d, 0.0f);
        has_prev_oct = false;
        conv_state.clear(); ema_state.clear(); ema_init.clear();
        ssm_state.clear(); delta_S.clear(); so8_h.clear();

        // 9 Delta blocks: enc_blocks.0, coarse_blocks.{0,1,3,4,5,7,8}, dec_blocks.0
        const char * delta_names[] = {
            "enc_blocks.0",
            "coarse_blocks.0", "coarse_blocks.1", "coarse_blocks.3", "coarse_blocks.4",
            "coarse_blocks.5", "coarse_blocks.7", "coarse_blocks.8",
            "dec_blocks.0"
        };
        for (const char * p : delta_names) {
            conv_state[std::string(p) + ".q"].assign(d * 3, 0.0f);
            conv_state[std::string(p) + ".k"].assign(d * 3, 0.0f);
            conv_state[std::string(p) + ".v"].assign(d * 3, 0.0f);
            ema_state[p].assign(d, 0.0f);
            ema_init[p] = false;
            delta_S[p].assign((size_t)H * dh * dh, 0.0f);
        }
        // 3 SO(8) blocks: coarse_blocks.{2,6}, dec_blocks.1
        for (const char * p : {"coarse_blocks.2", "coarse_blocks.6", "dec_blocks.1"}) {
            const float * h0 = (const float *)T(std::string(p) + ".h0").data;
            so8_h[p].assign(h0, h0 + d);
        }
        // 1 Diag-SSM block: dec_blocks.2
        conv_state["dec_blocks.2.dw"].assign(d * 3, 0.0f);
        ssm_state["dec_blocks.2"].assign(d, 0.0f);

        part_acc.assign(d, 0.0f);
        cur_ctx.assign(C * d, 0.0f);
        std::vector<float> split_raw(C * d);
        const float * bos = (const float *)T("bos_coarse").data;
        matvec(T("ctx_split.weight"), bos, split_raw.data(), C * d, d);
        for (int c = 0; c < C; ++c) rmsnorm(split_raw.data() + c * d, T("ctx_norm.weight"), cur_ctx.data() + c * d, d);
        chunk_pos = 0;
    }

    void swiglu(const std::string & pfx, const float * x, float * out, int d_ff) {
        std::vector<float> h12(2 * d_ff), act(d_ff);
        matvec(T(pfx + ".w12.weight"), x, h12.data(), 2 * d_ff, d);
        for (int i = 0; i < d_ff; ++i) act[i] = silu_f(h12[i]) * h12[d_ff + i];
        matvec(T(pfx + ".w3.weight"), act.data(), out, d, d_ff);
    }

    void coarse_moe(const std::string & pfx, const float * x, float * out) {
        swiglu(pfx + ".shared", x, out, d_ff_sh);
        std::vector<float> logits(E), scores(E);
        matvec(T(pfx + ".router.weight"), x, logits.data(), E, d);
        float mx = *std::max_element(logits.begin(), logits.end()), sum = 0.0f;
        for (int e = 0; e < E; ++e) { scores[e] = std::exp(logits[e] - mx); sum += scores[e]; }
        for (int e = 0; e < E; ++e) scores[e] /= sum;

        const float * rbias = nullptr;
        auto it = tensors.find(pfx + ".router_bias");
        if (it != tensors.end()) rbias = (const float *)it->second.data;

        std::vector<int> idx(E);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int a, int b) {
            float ba = rbias ? rbias[a] : 0.0f;
            float bb = rbias ? rbias[b] : 0.0f;
            return (scores[a] + ba) > (scores[b] + bb);
        });
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) wsum += scores[idx[k]];
        wsum = std::max(wsum, 1e-6f);

        std::vector<float> h12(2 * d_ff_ex), act(d_ff_ex), eo(d);
        const TensorView & W12 = T(pfx + ".w12");
        const TensorView & W3 = T(pfx + ".w3");
        for (int k = 0; k < top_k; ++k) {
            int e = idx[k];
            float w = scores[e] / wsum;
            matvec_slice(W12, (size_t)e * (2 * d_ff_ex) * d, x, h12.data(), 2 * d_ff_ex, d);
            for (int i = 0; i < d_ff_ex; ++i) act[i] = silu_f(h12[i]) * h12[d_ff_ex + i];
            matvec_slice(W3, (size_t)e * d * d_ff_ex, act.data(), eo.data(), d, d_ff_ex);
            for (int i = 0; i < d; ++i) out[i] += w * eo[i];
        }
    }

    void step_delta_v2(const std::string & pfx, std::vector<float> & x, bool dual_read, bool is_moe, int d_ff_fine) {
        std::vector<float> h(d), qkv(3 * d), q(d), k(d), v(d), ab(2 * H);
        rmsnorm(x.data(), T(pfx + ".norm1.weight"), h.data(), d);
        matvec(T(pfx + ".qkv.weight"), h.data(), qkv.data(), 3 * d, d);
        dwconv4_step(qkv.data(),         T(pfx + ".q_conv.weight"), T(pfx + ".q_conv.bias"), conv_state[pfx + ".q"].data(), q.data(), d);
        dwconv4_step(qkv.data() + d,     T(pfx + ".k_conv.weight"), T(pfx + ".k_conv.bias"), conv_state[pfx + ".k"].data(), k.data(), d);
        dwconv4_step(qkv.data() + 2 * d, T(pfx + ".v_conv.weight"), T(pfx + ".v_conv.bias"), conv_state[pfx + ".v"].data(), v.data(), d);

        // BOS-safe Causal EMA Surprise Gate on H_slow (lam = 0.75)
        float * ema = ema_state[pfx].data();
        float r_t = 0.0f;
        if (!ema_init[pfx]) {
            std::memcpy(ema, x.data(), (size_t)d * sizeof(float));
            ema_init[pfx] = true;
            r_t = 0.0f;
        } else {
            float diff_sq = 0.0f, x_sq = 0.0f;
            for (int i = 0; i < d; ++i) {
                float df = x[i] - ema[i];
                diff_sq += df * df;
                x_sq += x[i] * x[i];
                ema[i] = 0.75f * ema[i] + 0.25f * x[i];
            }
            r_t = std::log1p(std::sqrt(diff_sq) / (std::sqrt(x_sq) + 1e-6f));
        }
        std::vector<float> sal_lin(h_slow);
        matvec(T(pfx + ".sal_proj.weight"), h.data(), sal_lin.data(), h_slow, d);
        const float * sal_kappa = (const float *)T(pfx + ".sal_kappa").data;
        const float * sal_theta = (const float *)T(pfx + ".sal_theta").data;
        std::vector<float> g_sal(h_slow);
        for (int s = 0; s < h_slow; ++s) {
            g_sal[s] = sigmoid_f(sal_kappa[s] * (r_t - sal_theta[s]) + sal_lin[s]);
        }

        matvec(T(pfx + ".ab_proj.weight"), h.data(), ab.data(), 2 * H, d);
        const float * abb = (const float *)T(pfx + ".ab_proj.bias").data;

        std::vector<float> y1(d);
        float * S_all = delta_S[pfx].data();
        std::vector<float> qh(dh), kh(dh), vh(dh), yh(dh);

        for (int hi = 0; hi < H; ++hi) {
            float qn = 1e-12f, kn = 1e-12f;
            for (int j = 0; j < dh; ++j) {
                qh[j] = q[hi * dh + j]; kh[j] = k[hi * dh + j]; vh[j] = v[hi * dh + j];
                qn += qh[j] * qh[j]; kn += kh[j] * kh[j];
            }
            qn = 1.0f / std::sqrt(qn); kn = 1.0f / std::sqrt(kn);
            for (int j = 0; j < dh; ++j) { qh[j] *= qn; kh[j] *= kn; }

            wht_inplace(qh.data(), dh);
            wht_inplace(kh.data(), dh);
            wht_inplace(vh.data(), dh);

            float alpha = sigmoid_f(ab[hi] + abb[hi]);
            float beta = 2.0f * sigmoid_f(ab[H + hi] + abb[H + hi]);
            if (hi >= h_fast) beta *= g_sal[hi - h_fast];

            float * S = S_all + (size_t)hi * dh * dh;
            for (int r = 0; r < dh; ++r) {
                float * Sr = S + r * dh;
                float sk = 0.0f;
                for (int c = 0; c < dh; ++c) { Sr[c] *= alpha; sk += Sr[c] * kh[c]; }
                float diff = beta * (vh[r] - sk);
                float sq = 0.0f;
                for (int c = 0; c < dh; ++c) { Sr[c] += diff * kh[c]; sq += Sr[c] * qh[c]; }
                yh[r] = sq;
            }
            wht_inplace(yh.data(), dh);
            std::memcpy(y1.data() + hi * dh, yh.data(), (size_t)dh * sizeof(float));
        }

        std::vector<float> y(d);
        if (dual_read) {
            std::vector<float> o1_n(d), q2_mid(r_gate), dq2(d), y2(d), o2_n(d);
            rmsnorm(y1.data(), T(pfx + ".o1_norm.weight"), o1_n.data(), d);
            matvec(T(pfx + ".q2_down.weight"), o1_n.data(), q2_mid.data(), r_gate, d);
            for (int i = 0; i < r_gate; ++i) q2_mid[i] = silu_f(q2_mid[i]);
            matvec(T(pfx + ".q2_up.weight"), q2_mid.data(), dq2.data(), d, r_gate);
            const float * aq2 = (const float *)T(pfx + ".alpha_q2").data;
            for (int i = 0; i < d; ++i) dq2[i] = q[i] + aq2[i] * dq2[i];

            for (int hi = 0; hi < H; ++hi) {
                float q2n = 1e-12f;
                for (int j = 0; j < dh; ++j) { qh[j] = dq2[hi * dh + j]; q2n += qh[j] * qh[j]; }
                q2n = 1.0f / std::sqrt(q2n);
                for (int j = 0; j < dh; ++j) qh[j] *= q2n;
                wht_inplace(qh.data(), dh);
                const float * S = S_all + (size_t)hi * dh * dh;
                for (int r = 0; r < dh; ++r) {
                    const float * Sr = S + r * dh;
                    float sq = 0.0f;
                    for (int c = 0; c < dh; ++c) sq += Sr[c] * qh[c];
                    yh[r] = sq;
                }
                wht_inplace(yh.data(), dh);
                std::memcpy(y2.data() + hi * dh, yh.data(), (size_t)dh * sizeof(float));
            }
            rmsnorm(y2.data(), T(pfx + ".o2_norm.weight"), o2_n.data(), d);
            const float * g_hop2 = (const float *)T(pfx + ".gamma_hop2").data;
            const float * g_tri  = (const float *)T(pfx + ".gamma_tri").data;
            for (int i = 0; i < d; ++i) {
                y[i] = y1[i] + std::tanh(g_hop2[i]) * y2[i] + std::tanh(g_tri[i]) * (o1_n[i] * o2_n[i]);
            }
        } else {
            y = y1;
        }

        // Low-rank output gate (d -> r_gate -> d)
        std::vector<float> gm(r_gate), gate(d), dx(d);
        matvec(T(pfx + ".out_gate_down.weight"), h.data(), gm.data(), r_gate, d);
        for (int i = 0; i < r_gate; ++i) gm[i] = silu_f(gm[i]);
        matvec(T(pfx + ".out_gate_up.weight"), gm.data(), gate.data(), d, r_gate);
        for (int i = 0; i < d; ++i) y[i] *= silu_f(gate[i]);

        matvec(T(pfx + ".out_proj.weight"), y.data(), x.data(), d, d, true);
        rmsnorm(x.data(), T(pfx + ".norm2.weight"), h.data(), d);
        if (is_moe) coarse_moe(pfx + ".ffn", h.data(), dx.data());
        else swiglu(pfx + ".ffn", h.data(), dx.data(), d_ff_fine);
        for (int i = 0; i < d; ++i) x[i] += dx[i];
    }

    void step_so8_v2(const std::string & pfx, std::vector<float> & u, bool is_moe, int d_ff_fine) {
        int G = d / 8;
        std::vector<float> h(d), uv(G * 16), r(d), z(d), ro(d), ro_n(d), dx(d);
        rmsnorm(u.data(), T(pfx + ".in_norm.weight"), h.data(), d);
        matvec(T(pfx + ".to_u.weight"), h.data(), uv.data(), G * 16, d);
        float * hs = so8_h[pfx].data();
        for (int g = 0; g < G; ++g) {
            float * hg = hs + g * 8;
            const float * u1 = uv.data() + g * 16;
            const float * u2 = u1 + 8;
            float n1 = 1e-6f, d1 = 0.0f;
            for (int j = 0; j < 8; ++j) { n1 += u1[j] * u1[j]; d1 += u1[j] * hg[j]; }
            float s1 = 2.0f * d1 / n1;
            for (int j = 0; j < 8; ++j) hg[j] -= s1 * u1[j];
            float n2 = 1e-6f, d2 = 0.0f;
            for (int j = 0; j < 8; ++j) { n2 += u2[j] * u2[j]; d2 += u2[j] * hg[j]; }
            float s2 = 2.0f * d2 / n2;
            for (int j = 0; j < 8; ++j) hg[j] -= s2 * u2[j];
        }
        matvec(T(pfx + ".ro_in.weight"), hs, r.data(), d, d);
        for (int i = 0; i < d; ++i) z[i] = 0.5f * (gelu_f(r[i]) + gelu_f(-r[i]));
        matvec(T(pfx + ".ro_out.weight"), z.data(), ro.data(), d, d);
        float gam = std::tanh(((const float *)T(pfx + ".gamma").data)[0]);
        for (int i = 0; i < d; ++i) ro[i] *= gam;
        rmsnorm(ro.data(), T(pfx + ".out_norm.weight"), ro_n.data(), d);
        for (int i = 0; i < d; ++i) u[i] += ro_n[i];

        rmsnorm(u.data(), T(pfx + ".norm2.weight"), h.data(), d);
        if (is_moe) coarse_moe(pfx + ".ffn", h.data(), dx.data());
        else swiglu(pfx + ".ffn", h.data(), dx.data(), d_ff_fine);
        for (int i = 0; i < d; ++i) u[i] += dx[i];
    }

    void step_ssm(const std::string & pfx, std::vector<float> & x, int d_ff_fine) {
        std::vector<float> h(d), ugr(3 * d), uc(d), y(d), dx(d);
        rmsnorm(x.data(), T(pfx + ".norm1.weight"), h.data(), d);
        matvec(T(pfx + ".in_proj.weight"), h.data(), ugr.data(), 3 * d, d);
        dwconv4_step(ugr.data(), T(pfx + ".dw_conv.weight"), T(pfx + ".dw_conv.bias"),
                     conv_state[pfx + ".dw"].data(), uc.data(), d);
        const float * dbias = (const float *)T(pfx + ".decay_bias").data;
        float * s = ssm_state[pfx].data();
        for (int i = 0; i < d; ++i) {
            float a = std::min(0.9995f, std::max(1e-4f, sigmoid_f(ugr[2 * d + i] + dbias[i])));
            s[i] = a * s[i] + (1.0f - a) * uc[i];
            y[i] = s[i] * silu_f(ugr[d + i]);
        }
        matvec(T(pfx + ".out_proj.weight"), y.data(), x.data(), d, d, true);
        rmsnorm(x.data(), T(pfx + ".norm2.weight"), h.data(), d);
        swiglu(pfx + ".ffn", h.data(), dx.data(), d_ff_fine);
        for (int i = 0; i < d; ++i) x[i] += dx[i];
    }

    // Single-byte strict O(1) streaming forward -> returns logits[vocab]
    void forward_token(int tok_id, std::vector<float> & logits) {
        std::vector<float> h(d);
        const TensorView & emb = T("emb.weight");
        if (emb.type == GGML_TYPE_F16) {
            const ggml_fp16_t * row = (const ggml_fp16_t *)emb.data + (size_t)tok_id * d;
            for (int i = 0; i < d; ++i) h[i] = ggml_fp16_to_fp32(row[i]);
        } else {
            const float * row = (const float *)emb.data + (size_t)tok_id * d;
            std::memcpy(h.data(), row, (size_t)d * sizeof(float));
        }

        // Unit-Octonion S^7 causal bigram byte embedding
        if (byte_octonion) {
            std::vector<float> a(d);
            for (int g = 0; g < d / 8; ++g) {
                float ss = 1e-12f;
                for (int j = 0; j < 8; ++j) ss += h[g * 8 + j] * h[g * 8 + j];
                float inv = 1.0f / std::sqrt(ss);
                for (int j = 0; j < 8; ++j) a[g * 8 + j] = h[g * 8 + j] * inv;
            }
            if (!has_prev_oct) {
                h = a;
                has_prev_oct = true;
            } else {
                float prod[8];
                for (int g = 0; g < d / 8; ++g) {
                    octonion_mul(a.data() + g * 8, prev_oct_a.data() + g * 8, prod);
                    for (int j = 0; j < 8; ++j) h[g * 8 + j] = 0.5f * (a[g * 8 + j] + prod[j]);
                }
            }
            prev_oct_a = a;
        }

        // 01: Fine Encoder (1L)
        step_delta_v2("enc_blocks.0", h, true, false, d_ff_enc);

        // Zero-Lag Causal Chord: block-wise compress.weight[:, chunk_pos*d : (chunk_pos+1)*d] @ h
        // compress.weight is [d, C*d] row-major -> row o has stride C*d
        const TensorView & Wc = T("compress.weight");
        std::vector<float> p_r(d, 0.0f);
        if (Wc.type == GGML_TYPE_F16) {
            const ggml_fp16_t * wp = (const ggml_fp16_t *)Wc.data;
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < d; ++o) {
                const ggml_fp16_t * row = wp + (size_t)o * (C * d) + (size_t)chunk_pos * d;
                float acc = 0.0f;
                for (int i = 0; i < d; ++i) acc += ggml_fp16_to_fp32(row[i]) * h[i];
                p_r[o] = acc;
            }
        } else {
            const float * wp = (const float *)Wc.data;
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < d; ++o) {
                const float * row = wp + (size_t)o * (C * d) + (size_t)chunk_pos * d;
                float acc = 0.0f;
                for (int i = 0; i < d; ++i) acc += row[i] * h[i];
                p_r[o] = acc;
            }
        }
        if (chunk_pos == 0) part_acc = p_r;
        else for (int i = 0; i < d; ++i) part_acc[i] += p_r[i];

        std::vector<float> u_part(d), ch_mid(r_film), ch_up(d), c_vec(d);
        rmsnorm(part_acc.data(), T("part_norm.weight"), u_part.data(), d);
        matvec(T("chord_down.weight"), u_part.data(), ch_mid.data(), r_film, d);
        for (int i = 0; i < r_film; ++i) ch_mid[i] = silu_f(ch_mid[i]);
        matvec(T("chord_up.weight"), ch_mid.data(), ch_up.data(), d, r_film);
        const float * g_ch = (const float *)T("gamma_chord").data;
        const float * ctx_lag = cur_ctx.data() + (size_t)chunk_pos * d;
        for (int i = 0; i < d; ++i) c_vec[i] = ctx_lag[i] + std::tanh(g_ch[i]) * ch_up[i];

        // Fine-Conditional FiLM
        std::vector<float> film_in(2 * d), film_mid(r_film), dgb(2 * d);
        rmsnorm(h.data(), T("film_h_norm.weight"), film_in.data(), d);
        rmsnorm(c_vec.data(), T("film_c_norm.weight"), film_in.data() + d, d);
        matvec(T("film_in.weight"), film_in.data(), film_mid.data(), r_film, 2 * d);
        for (int i = 0; i < r_film; ++i) film_mid[i] = silu_f(film_mid[i]);
        matvec(T("film_out.weight"), film_mid.data(), dgb.data(), 2 * d, r_film);
        const float * cg = (const float *)T("ctx_gate").data;
        const float * bg = (const float *)T("beta_gate").data;
        for (int i = 0; i < d; ++i) {
            h[i] = h[i] + std::tanh(cg[i] + dgb[i]) * c_vec[i] + std::tanh(bg[i]) * dgb[d + i];
        }

        // 04: Fine Decoder (3L)
        step_delta_v2("dec_blocks.0", h, true, false, d_ff_dec);
        step_so8_v2("dec_blocks.1", h, false, d_ff_dec);
        step_ssm("dec_blocks.2", h, d_ff_dec);

        // Final norm + tied byte head
        std::vector<float> h_out(d);
        rmsnorm(h.data(), T("norm.weight"), h_out.data(), d);
        logits.resize(vocab);
        matvec(emb, h_out.data(), logits.data(), vocab, d);

        // Advance coarse core on chunk boundary (every C=4 bytes, affects NEXT chunk causally)
        chunk_pos++;
        if (chunk_pos == C) {
            std::vector<float> u(d);
            rmsnorm(part_acc.data(), T("compress_norm.weight"), u.data(), d);
            step_delta_v2("coarse_blocks.0", u, true,  true, 0);
            step_delta_v2("coarse_blocks.1", u, false, true, 0);
            step_so8_v2  ("coarse_blocks.2", u,        true, 0);
            step_delta_v2("coarse_blocks.3", u, true,  true, 0);
            step_delta_v2("coarse_blocks.4", u, false, true, 0);
            step_delta_v2("coarse_blocks.5", u, true,  true, 0);
            step_so8_v2  ("coarse_blocks.6", u,        true, 0);
            step_delta_v2("coarse_blocks.7", u, false, true, 0);
            step_delta_v2("coarse_blocks.8", u, true,  true, 0);
            std::vector<float> u_norm(d), split_raw(C * d);
            rmsnorm(u.data(), T("coarse_norm.weight"), u_norm.data(), d);
            matvec(T("ctx_split.weight"), u_norm.data(), split_raw.data(), C * d, d);
            for (int c = 0; c < C; ++c) rmsnorm(split_raw.data() + c * d, T("ctx_norm.weight"), cur_ctx.data() + c * d, d);
            chunk_pos = 0;
        }
    }
};

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompt = "The universe is ";
    int n_predict = 128;
    int gpu_id = 0;
    float temp = 0.7f;
    int top_k = 40;
    int seed = 42;
    bool dump_logits = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if ((a == "-n" || a == "--n-predict") && i + 1 < argc) n_predict = std::atoi(argv[++i]);
        else if (a == "--gpu" && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = (float)std::atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (a == "--dump-logits") dump_logits = true;
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: llama-noesis-cli -m <model.gguf> -p \"prompt\" [-n 128] [--gpu 0|-1] [--temp 0.7]\n");
        return 1;
    }

    NoesisV1Model model;
    if (!model.load(model_path, gpu_id)) return 1;
    std::fprintf(stderr, "[llama-noesis-cli] Loaded Noesis v1 (vocab=%d, d=%d, H=%d, E=%d, Attention-Free, 0 B KV-Cache)\n",
                 model.vocab, model.d, model.H, model.E);

    std::vector<float> logits;
    auto t0 = std::chrono::steady_clock::now();
    for (unsigned char ch : prompt) {
        model.forward_token((int)ch, logits);
    }
    auto t1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (dump_logits) {
        std::printf("LOGITS_FIRST8:");
        for (int i = 0; i < 8; ++i) std::printf(" %.6f", logits[i]);
        std::printf("\n");
        int best = (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        std::printf("ARGMAX: %d (%.6f)\n", best, logits[best]);
        return 0;
    }

    std::mt19937 rng(seed);
    std::cout << prompt << std::flush;
    auto tg0 = std::chrono::steady_clock::now();
    for (int step = 0; step < n_predict; ++step) {
        int next_b = 0;
        if (temp <= 1e-4f) {
            next_b = (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        } else {
            std::vector<int> idx(model.vocab);
            std::iota(idx.begin(), idx.end(), 0);
            int k = std::min(top_k, model.vocab);
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                              [&](int a, int b) { return logits[a] > logits[b]; });
            float mx = logits[idx[0]];
            std::vector<double> probs(k);
            double sum = 0.0;
            for (int i = 0; i < k; ++i) { probs[i] = std::exp((logits[idx[i]] - mx) / temp); sum += probs[i]; }
            std::discrete_distribution<int> dist(probs.begin(), probs.end());
            next_b = idx[dist(rng)];
        }
        std::cout << (char)(unsigned char)next_b << std::flush;
        model.forward_token(next_b, logits);
    }
    auto tg1 = std::chrono::steady_clock::now();
    double gen_s = std::chrono::duration<double>(tg1 - tg0).count();
    std::fprintf(stderr, "\n[llama-noesis-cli] prefill=%zu B (%.1f ms, %.1f B/s) | gen=%d B (%.2f s, %.1f B/s) | KV-cache=0 B\n",
                 prompt.size(), prefill_ms, prompt.size() / (prefill_ms / 1e3 + 1e-9),
                 n_predict, gen_s, n_predict / (gen_s + 1e-9));
    return 0;
}
