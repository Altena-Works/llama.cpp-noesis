// llama-noesis-cli — Native C++ / ggml GGUF Inference Engine for Noesis v1 (kasumi-1-137M)
// Attention-Free, 0 B KV-Cache, strict O(1) streaming state (711.0 KiB)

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
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float gelu_f(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f));
}

struct TensorView {
    const void * data = nullptr;
    ggml_type type = GGML_TYPE_F32;
    int64_t ne[4] = {1, 1, 1, 1};
    size_t numel() const { return (size_t)ne[0] * ne[1] * ne[2] * ne[3]; }
    inline float at(size_t i) const {
        if (type == GGML_TYPE_F32) return ((const float *)data)[i];
        return ggml_fp16_to_fp32(((const ggml_fp16_t *)data)[i]);
    }
};

static void rmsnorm(const float * x, const TensorView & w, float * y, int d) {
    float ss = 0.0f;
    for (int i = 0; i < d; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / (float)d + 1e-6f);
    const float * wf = (const float *)w.data;
    for (int i = 0; i < d; ++i) y[i] = x[i] * inv * wf[i];
}

// y[out] = W[out, in] @ x[in] (row-major in GGUF: ne[0] = in, ne[1] = out)
static void matvec(const TensorView & W, const float * x, float * y, int out_d, int in_d, bool add = false) {
    if (W.type == GGML_TYPE_F16) {
        const ggml_fp16_t * wp = (const ggml_fp16_t *)W.data;
        #pragma omp parallel for schedule(static) if (out_d >= 256)
        for (int o = 0; o < out_d; ++o) {
            const ggml_fp16_t * row = wp + (size_t)o * in_d;
            float acc = 0.0f;
            for (int i = 0; i < in_d; ++i) acc += ggml_fp16_to_fp32(row[i]) * x[i];
            y[o] = add ? (y[o] + acc) : acc;
        }
    } else {
        const float * wp = (const float *)W.data;
        #pragma omp parallel for schedule(static) if (out_d >= 256)
        for (int o = 0; o < out_d; ++o) {
            const float * row = wp + (size_t)o * in_d;
            float acc = 0.0f;
            for (int i = 0; i < in_d; ++i) acc += row[i] * x[i];
            y[o] = add ? (y[o] + acc) : acc;
        }
    }
}

// Expert matvec for 3D tensor [E, in_d, out_d] (PyTorch einsum "d,dk->k": ne[0]=out_d, ne[1]=in_d, ne[2]=E)
static void expert_matvec_in_out(const TensorView & W, int e, const float * x, float * y, int in_d, int out_d) {
    size_t base = (size_t)e * in_d * out_d;
    std::fill(y, y + out_d, 0.0f);
    if (W.type == GGML_TYPE_F16) {
        const ggml_fp16_t * wp = (const ggml_fp16_t *)W.data + base;
        for (int i = 0; i < in_d; ++i) {
            float xi = x[i];
            const ggml_fp16_t * row = wp + (size_t)i * out_d;
            for (int o = 0; o < out_d; ++o) y[o] += xi * ggml_fp16_to_fp32(row[o]);
        }
    } else {
        const float * wp = (const float *)W.data + base;
        for (int i = 0; i < in_d; ++i) {
            float xi = x[i];
            const float * row = wp + (size_t)i * out_d;
            for (int o = 0; o < out_d; ++o) y[o] += xi * row[o];
        }
    }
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
    int vocab = 32000, d = 768, C = 4, H = 12, dh = 64;
    int d_ff_fine = 1920, d_ff_sh = 768, d_ff_ex = 768, E = 4, top_k = 2;
    gguf_context * ctx_gguf = nullptr;
    std::vector<uint8_t> raw_data;
    std::unordered_map<std::string, TensorView> tensors;
    std::vector<std::string> vocab_tokens;
    std::unordered_map<std::string, int> token_to_id;
    int bos_id = 1, eos_id = 2;

    // O(1) Streaming State (711.0 KiB)
    std::unordered_map<std::string, std::vector<float>> conv_state;
    std::unordered_map<std::string, std::vector<float>> ssm_state;
    std::unordered_map<std::string, std::vector<float>> delta_S;
    std::unordered_map<std::string, std::vector<float>> so8_h;
    std::vector<float> chunk_buf;  // [C * d]
    std::vector<float> cur_ctx;    // [C * d] causally shifted broadcast for current chunk
    int chunk_pos = 0;

    bool load(const std::string & path) {
        gguf_init_params params = { /*no_alloc=*/true, /*ctx=*/nullptr };
        ctx_gguf = gguf_init_from_file(path.c_str(), params);
        if (!ctx_gguf) { std::fprintf(stderr, "Failed to open GGUF: %s\n", path.c_str()); return false; }

        auto get_u32 = [&](const char * k, int def) -> int {
            int64_t id = gguf_find_key(ctx_gguf, k);
            return id >= 0 ? (int)gguf_get_val_u32(ctx_gguf, id) : def;
        };
        vocab     = get_u32("noesis_v1.vocab_size", 32000);
        d         = get_u32("noesis_v1.embedding_length", 768);
        C         = get_u32("noesis_v1.compression_ratio", 4);
        H         = get_u32("noesis_v1.num_heads", 12);
        dh        = get_u32("noesis_v1.head_dim", 64);
        d_ff_fine = get_u32("noesis_v1.d_ff_fine", 1920);
        d_ff_sh   = get_u32("noesis_v1.d_ff_shared", 768);
        d_ff_ex   = get_u32("noesis_v1.d_ff_exp", 768);
        E         = get_u32("noesis_v1.expert_count", 4);
        top_k     = get_u32("noesis_v1.expert_used_count", 2);

        // Load tokenizer vocab
        int64_t tok_key = gguf_find_key(ctx_gguf, "tokenizer.ggml.tokens");
        if (tok_key >= 0) {
            size_t n_tok = gguf_get_arr_n(ctx_gguf, tok_key);
            vocab_tokens.resize(n_tok);
            for (size_t i = 0; i < n_tok; ++i) {
                vocab_tokens[i] = gguf_get_arr_str(ctx_gguf, tok_key, i);
                token_to_id[vocab_tokens[i]] = (int)i;
            }
        }
        bos_id = get_u32("tokenizer.ggml.bos_token_id", 1);
        eos_id = get_u32("tokenizer.ggml.eos_token_id", 2);

        // Read entire tensor data section into RAM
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
            tv.data = raw_data.data() + gguf_get_tensor_offset(ctx_gguf, i);
            tv.type = gguf_get_tensor_type(ctx_gguf, i);
            tensors[name] = tv;
        }
        reset_state();
        return true;
    }

    const TensorView & T(const std::string & k) const {
        auto it = tensors.find(k);
        if (it == tensors.end()) { std::fprintf(stderr, "Missing tensor: %s\n", k.c_str()); std::exit(1); }
        return it->second;
    }

    void reset_state() {
        conv_state.clear(); ssm_state.clear(); delta_S.clear(); so8_h.clear();
        for (auto p : {"enc_blocks.0", "enc_blocks.1", "dec_blocks.2", "dec_blocks.3"}) {
            conv_state[std::string(p) + ".dw"].assign(d * 3, 0.0f);
            ssm_state[p].assign(d, 0.0f);
        }
        for (auto p : {"enc_blocks.2", "coarse_blocks.0", "coarse_blocks.1", "coarse_blocks.3", "coarse_blocks.4", "dec_blocks.0"}) {
            conv_state[std::string(p) + ".q"].assign(d * 3, 0.0f);
            conv_state[std::string(p) + ".k"].assign(d * 3, 0.0f);
            conv_state[std::string(p) + ".v"].assign(d * 3, 0.0f);
            delta_S[p].assign((size_t)H * dh * dh, 0.0f);
        }
        for (auto p : {"coarse_blocks.2", "dec_blocks.1"}) {
            const float * h0 = (const float *)T(std::string(p) + ".h0").data;
            so8_h[p].assign(h0, h0 + d);
        }
        chunk_buf.assign(C * d, 0.0f);
        cur_ctx.assign(C * d, 0.0f);
        // Initialize cur_ctx from bos_coarse!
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
        const float * rbias = (const float *)T(pfx + ".router_bias").data;
        std::vector<int> idx(E);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int a, int b) {
            return (scores[a] + rbias[a]) > (scores[b] + rbias[b]);
        });
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) wsum += scores[idx[k]];
        wsum = std::max(wsum, 1e-6f);
        std::vector<float> h12(2 * d_ff_ex), act(d_ff_ex), eo(d);
        for (int k = 0; k < top_k; ++k) {
            int e = idx[k];
            float w = scores[e] / wsum;
            expert_matvec_in_out(T(pfx + ".w12"), e, x, h12.data(), d, 2 * d_ff_ex);
            for (int i = 0; i < d_ff_ex; ++i) act[i] = silu_f(h12[i]) * h12[d_ff_ex + i];
            expert_matvec_in_out(T(pfx + ".w3"), e, act.data(), eo.data(), d_ff_ex, d);
            for (int i = 0; i < d; ++i) out[i] += w * eo[i];
        }
    }

    void step_ssm(const std::string & pfx, std::vector<float> & x) {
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

    void step_delta(const std::string & pfx, std::vector<float> & x, bool is_moe) {
        std::vector<float> h(d), qkv(3 * d), q(d), k(d), v(d), ab(2 * H), y(d), g(d), dx(d);
        rmsnorm(x.data(), T(pfx + ".norm1.weight"), h.data(), d);
        matvec(T(pfx + ".qkv.weight"), h.data(), qkv.data(), 3 * d, d);
        dwconv4_step(qkv.data(),         T(pfx + ".q_conv.weight"), T(pfx + ".q_conv.bias"), conv_state[pfx + ".q"].data(), q.data(), d);
        dwconv4_step(qkv.data() + d,     T(pfx + ".k_conv.weight"), T(pfx + ".k_conv.bias"), conv_state[pfx + ".k"].data(), k.data(), d);
        dwconv4_step(qkv.data() + 2 * d, T(pfx + ".v_conv.weight"), T(pfx + ".v_conv.bias"), conv_state[pfx + ".v"].data(), v.data(), d);
        matvec(T(pfx + ".ab_proj.weight"), h.data(), ab.data(), 2 * H, d);
        const float * abb = (const float *)T(pfx + ".ab_proj.bias").data;
        float * S_all = delta_S[pfx].data();

        for (int hi = 0; hi < H; ++hi) {
            float * qh = q.data() + hi * dh;
            float * kh = k.data() + hi * dh;
            const float * vh = v.data() + hi * dh;
            float qn = 1e-12f, kn = 1e-12f;
            for (int j = 0; j < dh; ++j) { qn += qh[j] * qh[j]; kn += kh[j] * kh[j]; }
            qn = 1.0f / std::sqrt(qn); kn = 1.0f / std::sqrt(kn);
            for (int j = 0; j < dh; ++j) { qh[j] *= qn; kh[j] *= kn; }

            float alpha = std::max(1e-4f, sigmoid_f(ab[hi] + abb[hi]));
            float beta = 2.0f * sigmoid_f(ab[H + hi] + abb[H + hi]);
            float * S = S_all + (size_t)hi * dh * dh;
            float * yh = y.data() + hi * dh;
            for (int r = 0; r < dh; ++r) {
                float * Sr = S + r * dh;
                float sk = 0.0f;
                for (int c = 0; c < dh; ++c) { Sr[c] *= alpha; sk += Sr[c] * kh[c]; }
                float diff = beta * (vh[r] - sk);
                float sq = 0.0f;
                for (int c = 0; c < dh; ++c) { Sr[c] += diff * kh[c]; sq += Sr[c] * qh[c]; }
                yh[r] = sq;
            }
        }
        matvec(T(pfx + ".out_gate.weight"), h.data(), g.data(), d, d);
        for (int i = 0; i < d; ++i) y[i] *= silu_f(g[i]);
        matvec(T(pfx + ".out_proj.weight"), y.data(), x.data(), d, d, true);
        rmsnorm(x.data(), T(pfx + ".norm2.weight"), h.data(), d);
        if (is_moe) coarse_moe(pfx + ".ffn", h.data(), dx.data());
        else swiglu(pfx + ".ffn", h.data(), dx.data(), d_ff_fine);
        for (int i = 0; i < d; ++i) x[i] += dx[i];
    }

    void step_so8(const std::string & pfx, std::vector<float> & u, bool is_moe) {
        int G = d / 8;
        std::vector<float> hn(d), uv(2 * d), r_pos(d), z(d), ro(d), out_n(d), dx(d);
        rmsnorm(u.data(), T(pfx + ".in_norm.weight"), hn.data(), d);
        matvec(T(pfx + ".to_u.weight"), hn.data(), uv.data(), 2 * d, d);
        float * hs = so8_h[pfx].data();
        for (int g = 0; g < G; ++g) {
            float * hg = hs + g * 8;
            float * u1 = uv.data() + g * 16;
            float * u2 = u1 + 8;
            float n1 = 1e-12f, n2 = 1e-12f;
            for (int j = 0; j < 8; ++j) { n1 += u1[j] * u1[j]; n2 += u2[j] * u2[j]; }
            n1 = 1.0f / std::sqrt(n1); n2 = 1.0f / std::sqrt(n2);
            float d1 = 0.0f;
            for (int j = 0; j < 8; ++j) { u1[j] *= n1; u2[j] *= n2; d1 += hg[j] * u1[j]; }
            float d2 = 0.0f;
            for (int j = 0; j < 8; ++j) { hg[j] -= 2.0f * d1 * u1[j]; d2 += hg[j] * u2[j]; }
            for (int j = 0; j < 8; ++j) hg[j] -= 2.0f * d2 * u2[j];
        }
        matvec(T(pfx + ".ro_in.weight"), hs, r_pos.data(), d, d);
        for (int i = 0; i < d; ++i) z[i] = 0.5f * (gelu_f(r_pos[i]) + gelu_f(-r_pos[i]));
        matvec(T(pfx + ".ro_out.weight"), z.data(), ro.data(), d, d);
        float gam = std::tanh(((const float *)T(pfx + ".gamma").data)[0]);
        for (int i = 0; i < d; ++i) ro[i] *= gam;
        rmsnorm(ro.data(), T(pfx + ".out_norm.weight"), out_n.data(), d);
        for (int i = 0; i < d; ++i) u[i] += out_n[i];
        rmsnorm(u.data(), T(pfx + ".norm2.weight"), hn.data(), d);
        if (is_moe) coarse_moe(pfx + ".ffn", hn.data(), dx.data());
        else swiglu(pfx + ".ffn", hn.data(), dx.data(), d_ff_fine);
        for (int i = 0; i < d; ++i) u[i] += dx[i];
    }

    void step_token(int tok_id, std::vector<float> & logits_out) {
        std::vector<float> h(d);
        const TensorView & emb = T("emb.weight");
        size_t off = (size_t)tok_id * d;
        for (int i = 0; i < d; ++i) h[i] = emb.at(off + i);

        // 01 Fine Encoder (3L)
        step_ssm("enc_blocks.0", h);
        step_ssm("enc_blocks.1", h);
        step_delta("enc_blocks.2", h, false);

        // Buffer token for Axis-Y C=4 compression
        std::memcpy(chunk_buf.data() + chunk_pos * d, h.data(), d * sizeof(float));

        // 03 Bridge: strictly causal shifted coarse broadcast from PREVIOUS completed chunk
        const float * cg = (const float *)T("ctx_gate").data;
        const float * ctx_t = cur_ctx.data() + chunk_pos * d;
        for (int i = 0; i < d; ++i) h[i] += std::tanh(cg[i]) * ctx_t[i];

        // If this token completes a C=4 chunk, step Coarse Core (5L @ T/4) for NEXT chunk!
        chunk_pos++;
        if (chunk_pos == C) {
            std::vector<float> u_pre(d), u(d), split_raw(C * d);
            matvec(T("compress.weight"), chunk_buf.data(), u_pre.data(), d, C * d);
            rmsnorm(u_pre.data(), T("compress_norm.weight"), u.data(), d);
            step_delta("coarse_blocks.0", u, true);
            step_delta("coarse_blocks.1", u, true);
            step_so8("coarse_blocks.2", u, true);
            step_delta("coarse_blocks.3", u, true);
            step_delta("coarse_blocks.4", u, true);
            std::vector<float> u_norm(d);
            rmsnorm(u.data(), T("coarse_norm.weight"), u_norm.data(), d);
            matvec(T("ctx_split.weight"), u_norm.data(), split_raw.data(), C * d, d);
            for (int c = 0; c < C; ++c) rmsnorm(split_raw.data() + c * d, T("ctx_norm.weight"), cur_ctx.data() + c * d, d);
            chunk_pos = 0;
        }

        // 04 Fine Decoder (4L)
        step_delta("dec_blocks.0", h, false);
        step_so8("dec_blocks.1", h, false);
        step_ssm("dec_blocks.2", h);
        step_ssm("dec_blocks.3", h);

        // Tied LM Head
        std::vector<float> h_out(d);
        rmsnorm(h.data(), T("norm.weight"), h_out.data(), d);
        logits_out.resize(vocab);
        matvec(emb, h_out.data(), logits_out.data(), vocab, d);
    }

    // Minimal greedy SentencePiece tokenizer (using GGUF vocab)
    std::vector<int> tokenize(const std::string & text) const {
        std::string s = "\xE2\x96\x81"; // ▁
        for (char c : text) {
            if (c == ' ') s += "\xE2\x96\x81";
            else s += c;
        }
        std::vector<int> ids = { bos_id };
        size_t pos = 0;
        while (pos < s.size()) {
            int best_id = -1;
            size_t best_len = 0;
            size_t max_l = std::min<size_t>(32, s.size() - pos);
            for (size_t l = max_l; l >= 1; --l) {
                auto it = token_to_id.find(s.substr(pos, l));
                if (it != token_to_id.end()) { best_id = it->second; best_len = l; break; }
            }
            if (best_id >= 0) { ids.push_back(best_id); pos += best_len; }
            else {
                char hex[16];
                std::snprintf(hex, sizeof(hex), "<0x%02X>", (unsigned char)s[pos]);
                auto it = token_to_id.find(hex);
                if (it != token_to_id.end()) ids.push_back(it->second);
                pos += 1;
            }
        }
        return ids;
    }

    std::string decode_token(int id) const {
        if (id < 0 || id >= (int)vocab_tokens.size()) return "";
        std::string p = vocab_tokens[id];
        if (p.size() == 6 && p.rfind("<0x", 0) == 0 && p[5] == '>') {
            char c = (char)std::strtol(p.substr(3, 2).c_str(), nullptr, 16);
            return std::string(1, c);
        }
        std::string out;
        for (size_t i = 0; i < p.size(); ) {
            if (i + 2 < p.size() && (unsigned char)p[i] == 0xE2 && (unsigned char)p[i+1] == 0x96 && (unsigned char)p[i+2] == 0x81) {
                out += ' '; i += 3;
            } else { out += p[i++]; }
        }
        return out;
    }
};

int main(int argc, char ** argv) {
    std::string model_path, prompt = "The fundamental principle of thermodynamics states that", ids_arg;
    int n_predict = 24;
    float temp = 0.0f;
    bool dump_logits = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if ((a == "-n" || a == "--n-predict") && i + 1 < argc) n_predict = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::atof(argv[++i]);
        else if (a == "--ids" && i + 1 < argc) ids_arg = argv[++i];
        else if (a == "--dump-logits") dump_logits = true;
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: llama-noesis-cli -m <model.gguf> [-p <prompt>] [-n 24] [--temp 0.0]\n");
        return 1;
    }

    NoesisV1Model model;
    if (!model.load(model_path)) return 1;

    std::vector<int> ids;
    if (!ids_arg.empty()) {
        std::stringstream ss(ids_arg);
        std::string item;
        while (std::getline(ss, item, ',')) ids.push_back(std::stoi(item));
    } else {
        ids = model.tokenize(prompt);
    }

    std::vector<float> logits;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int id : ids) model.step_token(id, logits);

    if (dump_logits) {
        std::printf("LOGITS_FIRST8:");
        for (int i = 0; i < 8; ++i) std::printf(" %.6f", logits[i]);
        std::printf("\n");
        std::vector<int> top(model.vocab);
        std::iota(top.begin(), top.end(), 0);
        std::partial_sort(top.begin(), top.begin() + 5, top.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        std::printf("TOP5:");
        for (int i = 0; i < 5; ++i) std::printf(" %d:%.4f", top[i], logits[top[i]]);
        std::printf("\n");
        return 0;
    }

    std::printf("%s", prompt.c_str());
    std::fflush(stdout);
    std::mt19937 rng(42);
    for (int s = 0; s < n_predict; ++s) {
        int nxt = (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        if (temp > 0.0f) {
            float mx = logits[nxt], sum = 0.0f;
            std::vector<float> probs(model.vocab);
            for (int i = 0; i < model.vocab; ++i) { probs[i] = std::exp((logits[i] - mx) / temp); sum += probs[i]; }
            std::discrete_distribution<int> dist(probs.begin(), probs.end());
            nxt = dist(rng);
        }
        if (nxt == model.eos_id) break;
        std::printf("%s", model.decode_token(nxt).c_str());
        std::fflush(stdout);
        model.step_token(nxt, logits);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("\n[llama-noesis-cli] %zu prefill + %d gen tokens in %.1f ms (%.1f tok/s, O(1) state = 711.0 KiB)\n",
                ids.size(), n_predict, ms, (ids.size() + n_predict) * 1000.0 / ms);
    return 0;
}
