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

#ifdef __cplusplus
extern "C" {
#endif

typedef enum llama_noesis_tier {
    LLAMA_NOESIS_TIER_R = 0, // 1x raw evicted ring
    LLAMA_NOESIS_TIER_M = 1, // 4x phase-aligned coarsened ring
    LLAMA_NOESIS_TIER_L = 2, // 16x priority-evicted macro pyramid
    LLAMA_NOESIS_TIER_D = 3, // 1x verbatim identifier/fact pinned protection
} llama_noesis_tier;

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
    int32_t window_size;      // default 1024
    int32_t sink_size;        // default 4
    int32_t recall_slots;     // default 512 (single locked config across all tasks)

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
    int32_t dict_max_postings; // default 8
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
    int32_t rephase_recall_beyond; // default 16384; <= 0 disables (NoPE)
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

llama_noesis_halo_config llama_noesis_halo_default_config(void);

// Creates a pre-allocated Strict Total-O(1) Pyramid KV + Adaptive Per-Turn TBCR context.
// inv_freq: optional [rotary_dim/2] FP32 array for RoPE Phase-Aligned Coarsening (NULL for NoPE).
llama_noesis_halo_ctx * llama_noesis_halo_init(
        const llama_noesis_halo_config * cfg,
        int32_t n_global_layers,
        int32_t n_kv_heads,
        int32_t head_dim,
        int32_t hidden_size,
        const float * inv_freq,
        int32_t rotary_dim);

void llama_noesis_halo_free(llama_noesis_halo_ctx * ctx);
void llama_noesis_halo_reset(llama_noesis_halo_ctx * ctx);
void llama_noesis_halo_reset_turn_state(llama_noesis_halo_ctx * ctx);

// Ingests `n_ev` newly evicted tokens into stage_r -> R -> M -> L & Tier-D (chunk-size invariant!).
// k_ev / v_ev: [n_global_layers, n_kv_heads, n_ev, head_dim] FP32 row-major.
// h_ev:        [n_ev, hidden_size] FP32 causal-centered semantic hidden (70% depth).
// tok_ids:     [n_ev] int32 token IDs.
// page_texts:  optional UTF-8 text snippet for these tokens (may be NULL for token-only mode).
void llama_noesis_halo_ingest_evicted(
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
void llama_noesis_halo_route_turn(
        llama_noesis_halo_ctx * ctx,
        const int32_t * query_tokens,
        int32_t n_query_tokens,
        int64_t t0,
        const char * query_text,
        const float * query_hidden,
        const float * query_q,
        bool commit_turn_state,
        llama_noesis_halo_route_result * out_res);

// Gathers & dequantizes selected blocks for (layer_idx, head_idx) into caller buffers,
// applying Span-Aware Contiguous-Run FP32 RoPE Rephasing when `t0 - pos > rephase_recall_beyond`.
// Returns number of gathered slots (<= max_slots).
int32_t llama_noesis_halo_gather_blocks_kv(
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
void llama_noesis_halo_inject_log_mult_mask_f32(
        float * attn_mask,
        int32_t n_q,
        int32_t kv_len,
        int32_t recall_offset,
        const float * log_m,
        int32_t recall_len);

// Attaches NeuralTopicGistEncoder weights (mu_bg [D], whiten_proj [d_gist, D],
// res_a [d_mid, D], res_b [d_gist, d_mid]) and resizes fixed episode buffers to O(n_ep * d_gist).
bool llama_noesis_halo_set_gist_encoder(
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
bool llama_noesis_halo_load_gist_safetensors(
        llama_noesis_halo_ctx * ctx,
        const char * path);

// Projects a causal-centered `[hidden_size]` FP32 vector into normalized `[ep_d]` topic gist space.
// Returns output dimension (`gist_d_vec` if attached, else `hidden_size`), or 0 on error.
int32_t llama_noesis_halo_project_gist(
        const llama_noesis_halo_ctx * ctx,
        const float * h_raw,
        float * out_g,
        int32_t max_out);

// Irreversibly revokes all blocks matching `entity_utf8` (`STATE_REVOKED = 11`, 0% leak).
int32_t llama_noesis_halo_revoke(llama_noesis_halo_ctx * ctx, const char * entity_utf8);

// Returns current Strict Total-O(1) memory & telemetry metrics.
llama_noesis_halo_metrics llama_noesis_halo_get_metrics(const llama_noesis_halo_ctx * ctx);

// Debug / verification helper: verifies multiplicity conservation across all valid blocks.
bool llama_noesis_halo_verify_invariants(const llama_noesis_halo_ctx * ctx);

#ifdef __cplusplus
}
#endif
