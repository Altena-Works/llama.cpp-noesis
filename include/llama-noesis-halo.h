// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 Altena Works
#pragma once

// llama-noesis-halo.h — Native C++17 / C API for Noesis-Halo v2 Strict Total-O(1)
// Pyramid KV (Tier-R 1x / Tier-M 4x / Tier-L 16x / Tier-D 1x) + 8-Way Set-Associative
// Bounded Identifier Dictionary + Adaptive Per-Turn TBCR Boundary Controller.
//
// Hard Invariants (SPEC-O1-TOTAL-V2 + Zero-Benchmaxing Single Config):
//   - Strict O(1) GPU KV & Host RAM (0 B persistent growth from 4K -> 1M+ tokens, 0 B disk spill)
//   - Chunk-size invariant R -> M -> L promotion (C=1, 4, 16, 32 bit-identical)
//   - Phase-Aligned FP32 RoPE Coarsening + exact +log(m_r) multiplicity conservation
//   - Always-ON Calibrated Dual Abstention Gate + Per-Turn Continuity EMA

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef LLAMA_API
#    ifdef LLAMA_SHARED
#        if defined(_WIN32) && !defined(__MINGW32__)
#            ifdef LLAMA_BUILD
#                define LLAMA_API __declspec(dllexport)
#            else
#                define LLAMA_API __declspec(dllimport)
#            endif
#        else
#            define LLAMA_API __attribute__ ((visibility ("default")))
#        endif
#    else
#        define LLAMA_API
#    endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum llama_noesis_tier {
    LLAMA_NOESIS_TIER_R  = 0, // 1x raw evicted ring
    LLAMA_NOESIS_TIER_M  = 1, // 4x phase-aligned coarsened ring
    LLAMA_NOESIS_TIER_L  = 2, // 16x phase-aligned coarsened ring
    LLAMA_NOESIS_TIER_D  = 3, // 1x verbatim priority-protected pin bank
    LLAMA_NOESIS_TIER_XL = 4, // 64x ACT-R time-decayed priority macro pyramid
} llama_noesis_tier;

typedef enum llama_noesis_priority_class {
    LLAMA_NOESIS_PRIO_P0_USER   = 0,   // User directives, corrections, constraints, key points
    LLAMA_NOESIS_PRIO_P1_TERM   = 1,   // Recurring terminology, definitions, high-specificity codes
    LLAMA_NOESIS_PRIO_P2_NORMAL = 2,   // Normal substantive context
    LLAMA_NOESIS_PRIO_P3_CASUAL = 3,   // Casual chitchat, phatic acknowledgements, one-off filler
    LLAMA_NOESIS_PRIO_AUTO      = 255, // Auto-classify from text & W-TinyLFU sketch
} llama_noesis_priority_class;

typedef enum llama_noesis_belief_state {
    LLAMA_NOESIS_STATE_EMPTY      = 0, // 00
    LLAMA_NOESIS_STATE_ACTIVE     = 1, // 01
    LLAMA_NOESIS_STATE_SUPERSEDED = 2, // 10
    LLAMA_NOESIS_STATE_REVOKED    = 3, // 11 (irreversible -inf block)
} llama_noesis_belief_state;

typedef enum llama_noesis_routing_regime {
    LLAMA_NOESIS_REGIME_CSR         = 0,
    LLAMA_NOESIS_REGIME_PEAKED      = 1,
    LLAMA_NOESIS_REGIME_FLAT_HYBRID = 2,
    LLAMA_NOESIS_REGIME_ABSTAINED   = 3,
} llama_noesis_routing_regime;

typedef struct llama_noesis_halo_config {
    // Tier-0 GPU working desk (strict O(1))
    int32_t window_size;          // default 1024
    int32_t sink_size;            // default 4
    int32_t system_prefix_slots;  // default 0 (optional bounded O(1) pin <= 128; 0 = 0-bit default sink_size)
    int32_t recall_slots;         // default 512 (single locked config across all tasks)

    // Tier-1 Host R/M/L/D pyramid (strictly pre-allocated O(1))
    int32_t page_size;        // default 16
    int32_t n_recent_blocks;  // default 256 (Tier-R: 4,096 raw tok)
    int32_t n_mid_blocks;     // default 512 (Tier-M: 32,768 covered tok)
    int32_t n_long_blocks;    // default 1024 (Tier-L: 262,144+ covered tok)
    int32_t n_dict_blocks;    // default 256 (Tier-D: 4,096 verbatim slots)
    int32_t mid_anchors;      // default 6
    int32_t long_anchors;     // default 4

    // Tier-2 Bounded Identifier Dictionary (8-way set-associative, 0 B disk spill)
    int32_t dict_max_keys;     // default 16384 (multiple of 8)
    int32_t dict_max_postings; // default 16
    float   pin_salience_thresh; // default 2.10f

    // Tier-2.5 Compact Episode / Topic-Direction Gist Bank (strictly O(1), 0 B disk spill)
    int32_t n_episodes;        // default 256
    bool    enable_episode_gist; // default true
    int32_t episode_max_pages; // default 12
    float   episode_shift_cos; // default 0.30f

    // Tier-3 Adaptive Per-Turn TBCR Controller (Abstention ALWAYS-ON)
    float   gamma_prev;       // default 0.25f
    float   gamma_next;       // default 0.15f
    float   alpha_soft_id;    // default 0.18f
    float   beta_superseded;  // default 0.35f
    float   tau_rel;          // default 0.18f
    float   tau_swap;         // default -0.15f
    float   tau_alt;          // default 0.35f
    float   tau_peak_delta5;  // default 0.18f
    float   tau_peak_conf;    // default 0.45f
    int32_t k_blk_peaked;     // default 8
    int32_t k_blk_flat;       // default 24
    float   eta_time_flat;    // default 0.28f

    // RoPE & Multiplicity
    bool    enable_log_mult_bias;
    bool    enable_phase_aligned_coarsening;
    bool    rope_interleaved; // false = NEOX split-half (j, j+half); true = NORM interleaved (2j, 2j+1)
    int32_t rephase_recall_beyond; // default 16384; <= 0 disables (NoPE)

    // Unbounded Context (500M -> inf) Stationary Statistics, Tier-XL & ACT-R Priority Decay
    int32_t n_xl_blocks;       // default 512 (Tier-XL: 64x priority-evicted macro pyramid; 0 = Tier-L priority fallback)
    int32_t xl_anchors;        // default 2
    int32_t idf_window_pages;  // default 16384 (synchronized halving period for N_eff, CMS, and dict df_dec)
    int32_t dk_reset_pages;    // default 8192 (W-TinyLFU 1-bit Bloom Doorkeeper reset period)
    int32_t ema_warmup_tokens; // default 65536 (exact Welford mean <=64K, stationary EMA alpha=1/65536 beyond)
    float   decay_tau_pages;   // default 256.0f (ACT-R log-time scale = 4,096 tokens)
    float   beta_decay_p0;     // default 0.02f (P0 user directives: near-immortal)
    float   beta_decay_p1;     // default 0.07f (P1 terminology: slow decay)
    float   beta_decay_p2;     // default 0.20f (P2 normal discussion)
    float   beta_decay_p3;     // default 0.45f (P3 casual chatter: aggressive decay)
    float   hit_decay_pages;   // default 65536.0f (lazy exponential decay scale for hit counts)
    bool    enable_priority_decay; // default true
} llama_noesis_halo_config;

typedef struct llama_noesis_halo_metrics {
    size_t   host_bytes;
    size_t   gpu_kv_est_bytes;
    int64_t  committed_evicted_tokens;
    int64_t  sealed_pages_total;
    int32_t  r_cnt;
    int32_t  m_cnt;
    int32_t  l_cnt;
    int32_t  d_cnt;
    int32_t  turn_idx;
    double   last_route_ms;
    int32_t  last_regime;
    bool     last_abstained;
    bool     last_used_continuity;
    bool     gist_encoder_attached;
    int32_t  gist_d_vec;
    int32_t  xl_cnt;
    int32_t  d_p0_cnt;
    int32_t  d_p1_cnt;
    int64_t  p0_pages_total;
    int64_t  p1_pages_total;
    int64_t  p3_pages_total;
    int32_t  page_size;
    int32_t  sink_cnt;
    int32_t  sink_cap;
    int32_t  window_cnt;
    int32_t  window_cap;
    int32_t  recall_cnt;
    int32_t  recall_cap;
    int32_t  r_cap;
    int32_t  m_cap;
    int32_t  l_cap;
    int32_t  xl_cap;
    int32_t  d_cap;
    int32_t  ep_cnt;
    int32_t  ep_cap;
    int32_t  dict_keys_cnt;
    int32_t  dict_keys_cap;
    int64_t  pos_epoch_offset;
} llama_noesis_halo_metrics;

typedef struct llama_noesis_halo_route_result {
    int32_t  regime; // llama_noesis_routing_regime
    bool     abstained;
    bool     used_turn_continuity;
    int32_t  k_slots_cap;
    float    forced_max_frac;
    float    max_raw;
    float    top_adj;
    float    delta5;
    int32_t  n_blocks;
    int32_t  blocks[64];
    int32_t  tiers[64];
    char     reason[128];
} llama_noesis_halo_route_result;

typedef struct llama_noesis_halo_ctx llama_noesis_halo_ctx;

LLAMA_API llama_noesis_halo_config llama_noesis_halo_default_config(void);
LLAMA_API int32_t llama_noesis_halo_effective_sink_size(const llama_noesis_halo_config * cfg);

// Creates a pre-allocated Strict Total-O(1) Pyramid KV + Adaptive Per-Turn TBCR context.
// inv_freq: optional [rotary_dim/2] FP32 array for RoPE Phase-Aligned Coarsening (NULL for NoPE).
LLAMA_API llama_noesis_halo_ctx * llama_noesis_halo_init(
        const llama_noesis_halo_config * cfg,
        int32_t n_global_layers,
        int32_t n_kv_heads,
        int32_t head_dim,
        int32_t hidden_size,
        const float * inv_freq,
        int32_t rotary_dim);

LLAMA_API void llama_noesis_halo_free(llama_noesis_halo_ctx * ctx);
LLAMA_API void llama_noesis_halo_reset(llama_noesis_halo_ctx * ctx);
LLAMA_API void llama_noesis_halo_reset_turn_state(llama_noesis_halo_ctx * ctx);

// Sets exact FP64 RoPE frequency base (matching CUDA/CPU FP64 RoPE at pos=500M..2B+).
LLAMA_API void llama_noesis_halo_set_rope_freq_base(
        llama_noesis_halo_ctx * ctx,
        double freq_base);

// Applies exact FP64 Cody-Waite 2*pi RoPE rotation by `delta_pos` in-place to `n_slots` key vectors [n_slots, head_dim].
LLAMA_API void llama_noesis_halo_rotate_k_f32(
        const llama_noesis_halo_ctx * ctx,
        float * k,
        int32_t n_slots,
        int64_t delta_pos);

// Ingests `n_ev` newly evicted tokens into stage_r -> R -> M -> L -> XL & Tier-D (chunk-size invariant!).
// priority_hint: llama_noesis_priority_class (use LLAMA_NOESIS_PRIO_AUTO for automatic classification).
LLAMA_API void llama_noesis_halo_ingest_evicted_ex(
        llama_noesis_halo_ctx * ctx,
        const float * k_ev,
        const float * v_ev,
        const float * h_ev,
        const int32_t * tok_ids,
        int32_t n_ev,
        int64_t start_pos,
        const char * utf8_text,
        uint8_t priority_hint);

// Backwards-compatible wrapper calling llama_noesis_halo_ingest_evicted_ex(..., LLAMA_NOESIS_PRIO_AUTO).
LLAMA_API void llama_noesis_halo_ingest_evicted(
        llama_noesis_halo_ctx * ctx,
        const float * k_ev,
        const float * v_ev,
        const float * h_ev,
        const int32_t * tok_ids,
        int32_t n_ev,
        int64_t start_pos,
        const char * utf8_text);

// Runs Adaptive Per-Turn TBCR 6-Step Strict-O(1) Routing (Always-ON Dual Abstention Gate).
// query_hidden: optional [hidden_size] FP32 mean hidden state of current turn query (may be NULL).
// query_q:      optional [n_kv_heads, head_dim] FP32 query vector of last global layer (may be NULL).
LLAMA_API void llama_noesis_halo_route_turn(
        llama_noesis_halo_ctx * ctx,
        const int32_t * query_tokens,
        int32_t n_query_tokens,
        int64_t t0,
        const char * query_text,
        const float * query_hidden,
        const float * query_q,
        bool commit_turn_state,
        llama_noesis_halo_route_result * out_res);

// Epoch-aware KV gather: maps logical keys to physical GPU phase when `pos_epoch_offset > 0`
// and updates `out_pos` to match rephased virtual positions for RoPE models.
LLAMA_API int32_t llama_noesis_halo_gather_blocks_kv_epoch(
        const llama_noesis_halo_ctx * ctx,
        int32_t layer_idx,
        int32_t head_idx,
        const int32_t * block_ids,
        int32_t n_blocks,
        int64_t t0_logical,
        int64_t pos_epoch_offset,
        int32_t max_slots,
        float * out_k,
        float * out_v,
        float * out_log_m,
        int64_t * out_pos);

// Backwards-compatible wrapper calling llama_noesis_halo_gather_blocks_kv_epoch(..., pos_epoch_offset=0, ...).
LLAMA_API int32_t llama_noesis_halo_gather_blocks_kv(
        const llama_noesis_halo_ctx * ctx,
        int32_t layer_idx,
        int32_t head_idx,
        const int32_t * block_ids,
        int32_t n_blocks,
        int64_t t0,
        int32_t max_slots,
        float * out_k,
        float * out_v,
        float * out_log_m,
        int64_t * out_pos);

// NaN-safe +log(m_r) additive attention mask injection (in-place on `[n_q, kv_len]` FP32 mask).
LLAMA_API void llama_noesis_halo_inject_log_mult_mask_f32(
        float * attn_mask,
        int32_t n_q,
        int32_t kv_len,
        int32_t recall_offset,
        const float * log_m,
        int32_t recall_len);

// Attaches NeuralTopicGistEncoder weights (mu_bg [D], whiten_proj [d_gist, D],
// res_a [d_mid, D], res_b [d_gist, d_mid]) and resizes fixed episode buffers to O(n_ep * d_gist).
LLAMA_API bool llama_noesis_halo_set_gist_encoder(
        llama_noesis_halo_ctx * ctx,
        int32_t d_gist,
        int32_t d_mid,
        const float * mu_bg,
        const float * whiten_proj,
        const float * res_a,
        const float * res_b);

// Loads NeuralTopicGistEncoder directly from ANY SafeTensors file (model.safetensors,
// noesis_halo.safetensors, noesis_halo_gist.safetensors) or sharded `model.safetensors.index.json`.
// Supports both `noesis_halo_gist.*` prefixed keys and bare keys in F32 / F16 / BF16.
LLAMA_API bool llama_noesis_halo_load_gist_safetensors(
        llama_noesis_halo_ctx * ctx,
        const char * path);

// Projects a causal-centered `[hidden_size]` FP32 vector into normalized `[ep_d]` topic gist space.
// Returns output dimension (`gist_d_vec` if attached, else `hidden_size`), or 0 on error.
LLAMA_API int32_t llama_noesis_halo_project_gist(
        const llama_noesis_halo_ctx * ctx,
        const float * h_raw,
        float * out_g,
        int32_t max_out);

// Irreversibly revokes all blocks matching `entity_utf8` (`STATE_REVOKED = 11`, 0% leak).
LLAMA_API int32_t llama_noesis_halo_revoke(llama_noesis_halo_ctx * ctx, const char * entity_utf8);

// Returns current Strict Total-O(1) memory & telemetry metrics.
LLAMA_API llama_noesis_halo_metrics llama_noesis_halo_get_metrics(const llama_noesis_halo_ctx * ctx);

// Debug / verification helper: verifies multiplicity conservation across all valid blocks.
LLAMA_API bool llama_noesis_halo_verify_invariants(const llama_noesis_halo_ctx * ctx);

// Forward declaration for llama_context integration helpers (implemented in llama-context.cpp).
struct llama_context;

// Returns true if Noesis-Halo v2 Strict Total-O(1) runtime is active on `ctx`.
LLAMA_API bool llama_noesis_halo_context_is_enabled(const struct llama_context * ctx);

// Reads active Noesis-Halo v2 config from `ctx`.
LLAMA_API bool llama_noesis_halo_context_get_config(
        const struct llama_context * ctx,
        llama_noesis_halo_config * out_cfg);

// Reads per-sequence Noesis-Halo v2 metrics from an active llama_context (seq_id = 0 for default stream).
LLAMA_API bool llama_noesis_halo_context_get_metrics(
        const struct llama_context * ctx,
        int32_t seq_id,
        llama_noesis_halo_metrics * out_metrics);

// Irreversibly revokes all blocks matching `entity_utf8` for `seq_id` (or all sequences if seq_id < 0).
LLAMA_API int32_t llama_noesis_halo_context_revoke(
        struct llama_context * ctx,
        int32_t seq_id,
        const char * entity_utf8);

#ifdef __cplusplus
}
#endif
