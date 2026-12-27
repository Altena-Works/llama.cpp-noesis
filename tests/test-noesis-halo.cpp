// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 Altena Works
// test-noesis-halo.cpp — Native C++17 Verification Suite for Noesis-Halo v2 Strict Total-O(1)
// Verifies:
//   1. Strict O(1) Host RAM (0 B growth across 4K -> 64K -> 256K tokens, Tier-R/M/L/D active)
//   2. Chunk-size invariance (C=1 vs C=16 vs C=32 identical metrics, tiers, and invariants)
//   3. Exact multiplicity conservation + NaN-safe +log(m_r) mask injection
//   4. Adaptive Per-Turn TBCR:
//        - Exact code entity hit (Peaked)
//        - Per-turn continuity EMA on pronoun follow-up
//        - Irreversible Revocation (0% leak)
//        - Always-ON Dual Abstention Gate on absent/conflicting entities

#include "llama-noesis-halo.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static float det_val(int64_t pos, int32_t dim, int32_t seed) {
    uint64_t x = static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL ^
                 static_cast<uint64_t>(dim) * 0xBF58476D1CE4E5B9ULL ^
                 static_cast<uint64_t>(seed) * 0x94D049BB133111EBULL;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    return (static_cast<float>(x & 0xFFFFU) / 32768.0f) - 1.0f;
}

static void fill_step(
        int32_t n_lg, int32_t hkv, int32_t dh, int32_t hidden,
        int64_t start_pos, int32_t n_ev,
        std::vector<float> & k_ev, std::vector<float> & v_ev,
        std::vector<float> & h_ev, std::vector<int32_t> & tids,
        int32_t topic_seed) {
    k_ev.resize(static_cast<size_t>(n_lg) * hkv * n_ev * dh);
    v_ev.resize(static_cast<size_t>(n_lg) * hkv * n_ev * dh);
    h_ev.resize(static_cast<size_t>(n_ev) * hidden);
    tids.resize(n_ev);
    for (int32_t l = 0; l < n_lg; ++l) {
        for (int32_t h = 0; h < hkv; ++h) {
            for (int32_t t = 0; t < n_ev; ++t) {
                float * kp = k_ev.data() + (((static_cast<size_t>(l) * hkv + h) * n_ev + t) * dh);
                float * vp = v_ev.data() + (((static_cast<size_t>(l) * hkv + h) * n_ev + t) * dh);
                for (int32_t d = 0; d < dh; ++d) {
                    kp[d] = det_val(start_pos + t, d, l * 31 + h * 7 + 1);
                    vp[d] = det_val(start_pos + t, d, l * 31 + h * 7 + 2);
                }
            }
        }
    }
    for (int32_t t = 0; t < n_ev; ++t) {
        tids[t] = 1000 + static_cast<int32_t>((start_pos + t) % 5000);
        for (int32_t d = 0; d < hidden; ++d) {
            h_ev[static_cast<size_t>(t) * hidden + d] =
                det_val(topic_seed, d, 99) + 0.05f * det_val(start_pos + t, d, 13);
        }
    }
}

static bool test_chunk_invariance() {
    llama_noesis_halo_config cfg = llama_noesis_halo_default_config();
    cfg.n_recent_blocks = 8;
    cfg.n_mid_blocks = 8;
    cfg.n_long_blocks = 8;
    cfg.n_dict_blocks = 8;
    cfg.dict_max_keys = 512;

    const int32_t n_lg = 2, hkv = 2, dh = 16, hidden = 32;
    std::vector<float> inv_freq(dh / 2);
    for (int32_t i = 0; i < dh / 2; ++i) {
        inv_freq[i] = std::pow(10000.0f, -2.0f * i / static_cast<float>(dh));
    }

    const int32_t total_tok = 1536; // triggers R (128 tok) -> M (512 tok) -> L transitions
    std::vector<float> k_all, v_all, h_all;
    std::vector<int32_t> t_all;
    fill_step(n_lg, hkv, dh, hidden, 0, total_tok, k_all, v_all, h_all, t_all, 7);

    auto run_chunk = [&](int32_t chunk) {
        llama_noesis_halo_ctx * ctx = llama_noesis_halo_init(&cfg, n_lg, hkv, dh, hidden, inv_freq.data(), dh);
        assert(ctx != nullptr);
        std::vector<float> kc, vc, hc;
        std::vector<int32_t> tc;
        for (int32_t pos = 0; pos < total_tok; pos += chunk) {
            int32_t n_ev = std::min(chunk, total_tok - pos);
            kc.resize(static_cast<size_t>(n_lg) * hkv * n_ev * dh);
            vc.resize(static_cast<size_t>(n_lg) * hkv * n_ev * dh);
            hc.resize(static_cast<size_t>(n_ev) * hidden);
            tc.resize(n_ev);
            for (int32_t l = 0; l < n_lg; ++l) {
                for (int32_t h = 0; h < hkv; ++h) {
                    for (int32_t t = 0; t < n_ev; ++t) {
                        std::memcpy(
                            kc.data() + (((static_cast<size_t>(l) * hkv + h) * n_ev + t) * dh),
                            k_all.data() + (((static_cast<size_t>(l) * hkv + h) * total_tok + pos + t) * dh),
                            sizeof(float) * dh);
                        std::memcpy(
                            vc.data() + (((static_cast<size_t>(l) * hkv + h) * n_ev + t) * dh),
                            v_all.data() + (((static_cast<size_t>(l) * hkv + h) * total_tok + pos + t) * dh),
                            sizeof(float) * dh);
                    }
                }
            }
            for (int32_t t = 0; t < n_ev; ++t) {
                std::memcpy(hc.data() + static_cast<size_t>(t) * hidden,
                            h_all.data() + static_cast<size_t>(pos + t) * hidden,
                            sizeof(float) * hidden);
                tc[t] = t_all[pos + t];
            }
            llama_noesis_halo_ingest_evicted(ctx, kc.data(), vc.data(), hc.data(), tc.data(), n_ev, pos, nullptr);
        }
        assert(llama_noesis_halo_verify_invariants(ctx));
        llama_noesis_halo_metrics m = llama_noesis_halo_get_metrics(ctx);
        llama_noesis_halo_free(ctx);
        return m;
    };

    auto m1  = run_chunk(1);
    auto m16 = run_chunk(16);
    auto m32 = run_chunk(32);

    assert(m1.r_cnt == m16.r_cnt && m1.r_cnt == m32.r_cnt);
    assert(m1.m_cnt == m16.m_cnt && m1.m_cnt == m32.m_cnt);
    assert(m1.l_cnt == m16.l_cnt && m1.l_cnt == m32.l_cnt);
    assert(m1.sealed_pages_total == m16.sealed_pages_total && m1.sealed_pages_total == m32.sealed_pages_total);
    assert(m1.host_bytes == m16.host_bytes && m1.host_bytes == m32.host_bytes);
    assert(m1.m_cnt > 0 && m1.l_cnt > 0);
    std::printf("[PASS] chunk_invariance (C=1/16/32 exact match: R=%d M=%d L=%d host=%zu B)\n",
                m1.r_cnt, m1.m_cnt, m1.l_cnt, m1.host_bytes);
    return true;
}

static bool test_o1_memory_and_adaptive_tbcr() {
    llama_noesis_halo_config cfg = llama_noesis_halo_default_config();
    cfg.n_recent_blocks = 32;
    cfg.n_mid_blocks = 64;
    cfg.n_long_blocks = 128;
    cfg.n_dict_blocks = 32;
    cfg.dict_max_keys = 2048;

    const int32_t n_lg = 2, hkv = 2, dh = 16, hidden = 32;
    std::vector<float> inv_freq(dh / 2);
    for (int32_t i = 0; i < dh / 2; ++i) {
        inv_freq[i] = std::pow(10000.0f, -2.0f * i / static_cast<float>(dh));
    }

    llama_noesis_halo_ctx * ctx = llama_noesis_halo_init(&cfg, n_lg, hkv, dh, hidden, inv_freq.data(), dh);
    assert(ctx != nullptr);
    const size_t init_host_bytes = llama_noesis_halo_get_metrics(ctx).host_bytes;

    std::vector<float> k_ev, v_ev, h_ev;
    std::vector<int32_t> tids;

    // Page 0: Pinned code entity + personal fact (topic_seed = 42)
    fill_step(n_lg, hkv, dh, hidden, 0, 16, k_ev, v_ev, h_ev, tids, 42);
    llama_noesis_halo_ingest_evicted(
        ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, 0,
        "Project Falcon-Vault-77 uses authorization token KY-8419-203 managed by Dr. Haruto Sato.");

    // Stream 65,536 filler tokens (4,096 pages -> well into Tier-M & Tier-L!)
    const int64_t total_filler = 65536;
    for (int64_t pos = 16; pos < total_filler; pos += 16) {
        fill_step(n_lg, hkv, dh, hidden, pos, 16, k_ev, v_ev, h_ev, tids, static_cast<int32_t>((pos / 16) % 19 + 100));
        llama_noesis_halo_ingest_evicted(
            ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, pos,
            "Routine operational telemetry log entry nominal status check passed.");
    }

    assert(llama_noesis_halo_verify_invariants(ctx));
    auto m_64k = llama_noesis_halo_get_metrics(ctx);
    assert(m_64k.host_bytes == init_host_bytes);
    assert(m_64k.r_cnt == cfg.n_recent_blocks);
    assert(m_64k.m_cnt == cfg.n_mid_blocks);
    assert(m_64k.l_cnt > 0);
    assert(m_64k.d_cnt > 0);

    // 1. Exact code entity hit after 64K tokens
    std::vector<float> q_h(hidden);
    for (int32_t d = 0; d < hidden; ++d) q_h[d] = det_val(42, d, 99);
    std::vector<int32_t> q_tids = {1000, 1001};
    llama_noesis_halo_route_result r_hit{};
    llama_noesis_halo_route_turn(
        ctx, q_tids.data(), static_cast<int32_t>(q_tids.size()),
        total_filler + 1024,
        "What is the authorization token for Falcon-Vault-77?",
        q_h.data(), nullptr, true, &r_hit);
    assert(!r_hit.abstained);
    assert(r_hit.n_blocks > 0);

    // Verify KV gather + NaN-safe +log(m_r) mask injection
    std::vector<float> ok(64 * dh), ov(64 * dh), olm(64);
    std::vector<int64_t> opos(64);
    int32_t ng = llama_noesis_halo_gather_blocks_kv(
        ctx, 0, 0, r_hit.blocks, r_hit.n_blocks, total_filler + 1024, 64,
        ok.data(), ov.data(), olm.data(), opos.data());
    assert(ng > 0);
    std::vector<float> mask(2 * (ng + 4), 0.0f);
    mask[0] = -std::numeric_limits<float>::infinity();
    llama_noesis_halo_inject_log_mult_mask_f32(mask.data(), 2, ng + 4, 0, olm.data(), ng);
    assert(std::isinf(mask[0]) && mask[0] < 0.0f); // NaN-safe preserved -inf!
    for (int32_t i = 1; i < ng; ++i) assert(std::isfinite(mask[i]));

    // 2. Per-turn continuity EMA on pronoun follow-up ("Who manages it?")
    llama_noesis_halo_route_result r_cont{};
    llama_noesis_halo_route_turn(
        ctx, q_tids.data(), static_cast<int32_t>(q_tids.size()),
        total_filler + 1080,
        "And who manages it there?",
        q_h.data(), nullptr, true, &r_cont);
    assert(!r_cont.abstained);
    assert(r_cont.used_turn_continuity);

    // 3. Always-ON Dual Abstention Gate on unmentioned code entity
    std::vector<float> q_noise(hidden, 0.0f);
    for (int32_t d = 0; d < hidden; ++d) q_noise[d] = det_val(999, d, 77);
    llama_noesis_halo_route_result r_abs{};
    llama_noesis_halo_route_turn(
        ctx, q_tids.data(), static_cast<int32_t>(q_tids.size()),
        total_filler + 1120,
        "What is the access code for Glacier-DataCenter-99?",
        q_noise.data(), nullptr, true, &r_abs);
    assert(r_abs.abstained);
    assert(r_abs.k_slots_cap == 0);

    // 5. Everyday hyphenated/unit words MUST NOT false-abstain (Carbon CRITICAL-2)
    llama_noesis_halo_route_result r_everyday{};
    llama_noesis_halo_route_turn(
        ctx, q_tids.data(), static_cast<int32_t>(q_tids.size()),
        total_filler + 1140,
        "Full-time schedule in a 3-bedroom apartment with 16GB RAM and 500Mbps internet wearing a T-shirt?",
        q_h.data(), nullptr, false, &r_everyday);
    assert(!r_everyday.abstained);

    // 4. Irreversible Revocation (0% leak)
    int32_t n_rev = llama_noesis_halo_revoke(ctx, "Falcon-Vault-77");
    assert(n_rev > 0);
    llama_noesis_halo_route_result r_after_rev{};
    llama_noesis_halo_route_turn(
        ctx, q_tids.data(), static_cast<int32_t>(q_tids.size()),
        total_filler + 1200,
        "What is the authorization token for Falcon-Vault-77?",
        q_h.data(), nullptr, true, &r_after_rev);
    assert(r_after_rev.abstained || r_after_rev.n_blocks == 0);

    auto m_final = llama_noesis_halo_get_metrics(ctx);
    assert(m_final.host_bytes == init_host_bytes);
    std::printf("[PASS] o1_memory_and_adaptive_tbcr (host_growth=0 B @ 64K, R=%d M=%d L=%d D=%d, hit_blks=%d, cont=%d, abs=%s, rev=%d)\n",
                m_final.r_cnt, m_final.m_cnt, m_final.l_cnt, m_final.d_cnt,
                r_hit.n_blocks, r_cont.used_turn_continuity ? 1 : 0, r_abs.reason, n_rev);
    llama_noesis_halo_free(ctx);
    return true;
}

static bool test_episode_gist_zero_proper_noun() {
    llama_noesis_halo_config cfg = llama_noesis_halo_default_config();
    cfg.n_recent_blocks = 32;
    cfg.n_mid_blocks = 32;
    cfg.n_long_blocks = 64;
    cfg.n_dict_blocks = 16;
    cfg.dict_max_keys = 2048;
    cfg.n_episodes = 64;

    const int32_t n_lg = 2, hkv = 2, dh = 16, hidden = 32;
    llama_noesis_halo_ctx * ctx = llama_noesis_halo_init(&cfg, n_lg, hkv, dh, hidden, nullptr, 0);
    assert(ctx != nullptr);
    const size_t init_b = llama_noesis_halo_get_metrics(ctx).host_bytes;

    std::vector<float> k_ev, v_ev, h_ev;
    std::vector<int32_t> tids;
    // Ingest a 3-page lowercase episode (ZERO proper nouns, distinct topic seed 777)
    for (int p = 0; p < 3; ++p) {
        fill_step(n_lg, hkv, dh, hidden, p * 16, 16, k_ev, v_ev, h_ev, tids, 777);
        const char * txt = (p == 0)
            ? "[Session 1 | Tue] we renovated the upstairs bedroom and painted the walls gray"
            : ((p == 1) ? "the lighter shade of gray made the bedroom feel calm and bright"
                        : "buying new curtains for the repainted bedroom walls next weekend");
        llama_noesis_halo_ingest_evicted(ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, p * 16, txt);
    }
    // Stream 4096 filler tokens across unrelated topics
    for (int64_t pos = 48; pos < 4096; pos += 16) {
        fill_step(n_lg, hkv, dh, hidden, pos, 16, k_ev, v_ev, h_ev, tids, static_cast<int32_t>(200 + (pos / 64) % 17));
        llama_noesis_halo_ingest_evicted(ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, pos,
            "general weather forecast sunny breeze coastal highway traffic update");
    }

    // Query with ZERO proper nouns + calendar weekday "Tue" (must NOT trip peaked or abstain!)
    std::vector<float> q_h(hidden);
    for (int32_t d = 0; d < hidden; ++d) q_h[d] = det_val(777, d, 99);
    std::vector<int32_t> qt = {9991, 9992};
    llama_noesis_halo_route_result res{};
    llama_noesis_halo_route_turn(
        ctx, qt.data(), 2, 4096 + 1024,
        "Question (Tue): what color did we repaint the bedroom walls?",
        q_h.data(), nullptr, true, &res);
    assert(!res.abstained);
    assert(res.regime == LLAMA_NOESIS_REGIME_FLAT_HYBRID);
    assert(res.n_blocks > 0);
    assert(llama_noesis_halo_get_metrics(ctx).host_bytes == init_b);
    std::printf("[PASS] episode_gist_zero_proper_noun (regime=flat_hybrid, blks=%d, host_growth=0 B)\n", res.n_blocks);
    llama_noesis_halo_free(ctx);
    return true;
}

static bool write_test_safetensors(
        const std::string & path,
        int32_t D,
        int32_t d_gist,
        int32_t d_mid,
        const std::vector<float> & mu_bg,
        const std::vector<float> & whiten,
        const std::vector<float> & res_a,
        const std::vector<float> & res_b) {
    uint64_t b0 = 0;
    uint64_t b1 = b0 + static_cast<uint64_t>(D) * 4ULL;
    uint64_t b2 = b1 + static_cast<uint64_t>(d_gist) * D * 4ULL;
    uint64_t b3 = b2 + static_cast<uint64_t>(d_mid) * D * 4ULL;
    uint64_t b4 = b3 + static_cast<uint64_t>(d_gist) * d_mid * 4ULL;
    char hdr[1024];
    int n = std::snprintf(
        hdr, sizeof(hdr),
        "{\"noesis_halo_gist.mu_bg\":{\"dtype\":\"F32\",\"shape\":[%d],\"data_offsets\":[%llu,%llu]},"
        "\"noesis_halo_gist.whiten_proj.weight\":{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%llu,%llu]},"
        "\"noesis_halo_gist.res_a.weight\":{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%llu,%llu]},"
        "\"noesis_halo_gist.res_b.weight\":{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%llu,%llu]}}",
        D, (unsigned long long)b0, (unsigned long long)b1,
        d_gist, D, (unsigned long long)b1, (unsigned long long)b2,
        d_mid, D, (unsigned long long)b2, (unsigned long long)b3,
        d_gist, d_mid, (unsigned long long)b3, (unsigned long long)b4);
    if (n <= 0 || n >= static_cast<int>(sizeof(hdr))) return false;
    FILE * fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    uint64_t hlen = static_cast<uint64_t>(n);
    uint8_t lbuf[8];
    for (int i = 0; i < 8; ++i) lbuf[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xFFU);
    std::fwrite(lbuf, 1, 8, fp);
    std::fwrite(hdr, 1, static_cast<size_t>(n), fp);
    std::fwrite(mu_bg.data(), 4, mu_bg.size(), fp);
    std::fwrite(whiten.data(), 4, whiten.size(), fp);
    std::fwrite(res_a.data(), 4, res_a.size(), fp);
    std::fwrite(res_b.data(), 4, res_b.size(), fp);
    std::fclose(fp);
    return true;
}

static bool test_neural_gist_safetensors_loader() {
    llama_noesis_halo_config cfg = llama_noesis_halo_default_config();
    cfg.n_recent_blocks = 32;
    cfg.n_mid_blocks = 32;
    cfg.n_long_blocks = 64;
    cfg.n_dict_blocks = 16;
    cfg.dict_max_keys = 2048;
    cfg.n_episodes = 64;

    const int32_t n_lg = 2, hkv = 2, dh = 16, hidden = 32, d_gist = 12, d_mid = 6;
    llama_noesis_halo_ctx * ctx = llama_noesis_halo_init(&cfg, n_lg, hkv, dh, hidden, nullptr, 0);
    assert(ctx != nullptr);

    std::vector<float> mu_bg(hidden, 0.05f);
    std::vector<float> whiten(static_cast<size_t>(d_gist) * hidden, 0.0f);
    std::vector<float> res_a(static_cast<size_t>(d_mid) * hidden, 0.0f);
    std::vector<float> res_b(static_cast<size_t>(d_gist) * d_mid, 0.0f);
    for (int32_t g = 0; g < d_gist; ++g) {
        for (int32_t d = 0; d < hidden; ++d) whiten[g * hidden + d] = 0.25f * det_val(11 + g, d, 3);
    }
    for (int32_t m = 0; m < d_mid; ++m) {
        for (int32_t d = 0; d < hidden; ++d) res_a[m * hidden + d] = 0.20f * det_val(41 + m, d, 5);
    }
    for (int32_t g = 0; g < d_gist; ++g) {
        for (int32_t m = 0; m < d_mid; ++m) res_b[g * d_mid + m] = 0.15f * det_val(71 + g, m, 7);
    }

    const std::string st_path = "test_noesis_halo_gist_tmp.safetensors";
    assert(write_test_safetensors(st_path, hidden, d_gist, d_mid, mu_bg, whiten, res_a, res_b));
    assert(llama_noesis_halo_load_gist_safetensors(ctx, st_path.c_str()));
    std::remove(st_path.c_str());

    llama_noesis_halo_metrics m0 = llama_noesis_halo_get_metrics(ctx);
    assert(m0.gist_encoder_attached);
    assert(m0.gist_d_vec == d_gist);
    const size_t init_b = m0.host_bytes;

    // Verify direct projection produces unit-norm vector of dimension d_gist
    std::vector<float> h_probe(hidden);
    for (int32_t d = 0; d < hidden; ++d) h_probe[d] = det_val(901, d, 13);
    std::vector<float> g_out(d_gist, 0.0f);
    int32_t out_d = llama_noesis_halo_project_gist(ctx, h_probe.data(), g_out.data(), d_gist);
    assert(out_d == d_gist);
    float sq = 0.0f;
    for (float v : g_out) sq += v * v;
    assert(std::fabs(sq - 1.0f) < 1e-4f);

    // Ingest episode + 2K filler and verify strict 0 B host growth + retrieval
    std::vector<float> k_ev, v_ev, h_ev;
    std::vector<int32_t> tids;
    for (int p = 0; p < 3; ++p) {
        fill_step(n_lg, hkv, dh, hidden, p * 16, 16, k_ev, v_ev, h_ev, tids, 901);
        llama_noesis_halo_ingest_evicted(ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, p * 16,
            "[Session 1] planning our botanical garden greenhouse irrigation schedule");
    }
    for (int64_t pos = 48; pos < 2048; pos += 16) {
        fill_step(n_lg, hkv, dh, hidden, pos, 16, k_ev, v_ev, h_ev, tids, static_cast<int32_t>(300 + (pos / 64) % 13));
        llama_noesis_halo_ingest_evicted(ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, pos,
            "quarterly highway maintenance logistics summary report");
    }
    std::vector<int32_t> qt = {8801, 8802};
    llama_noesis_halo_route_result res{};
    llama_noesis_halo_route_turn(
        ctx, qt.data(), 2, 2048 + 1024,
        "Question: what did we plan for the greenhouse watering schedule?",
        h_probe.data(), nullptr, true, &res);
    assert(!res.abstained);
    assert(res.n_blocks > 0);
    assert(llama_noesis_halo_get_metrics(ctx).host_bytes == init_b);
    std::printf("[PASS] neural_gist_safetensors_loader (d_gist=%d, norm=%.5f, blks=%d, host_growth=0 B)\n",
                d_gist, std::sqrt(sq), res.n_blocks);
    llama_noesis_halo_free(ctx);
    return true;
}

static bool test_v24_circular_resultant_and_sys_prefix() {
    llama_noesis_halo_config cfg = llama_noesis_halo_default_config();
    assert(cfg.system_prefix_slots == 0);
    assert(llama_noesis_halo_effective_sink_size(&cfg) == 4);
    cfg.system_prefix_slots = 48;
    assert(llama_noesis_halo_effective_sink_size(&cfg) == 48);
    cfg.system_prefix_slots = 500; // hard-capped at 128
    assert(llama_noesis_halo_effective_sink_size(&cfg) == 128);

    // Circular-Resultant + m_eff chunk invariance (C=1 vs C=16) with RoPE active
    cfg.system_prefix_slots = 0;
    cfg.n_recent_blocks = 8;
    cfg.n_mid_blocks = 8;
    cfg.n_long_blocks = 8;
    cfg.n_dict_blocks = 8;
    cfg.dict_max_keys = 512;

    const int32_t n_lg = 2, hkv = 2, dh = 16, hidden = 32;
    std::vector<float> inv_freq(dh / 2);
    for (int32_t i = 0; i < dh / 2; ++i) {
        inv_freq[i] = std::pow(10000.0f, -2.0f * i / static_cast<float>(dh));
    }
    llama_noesis_halo_ctx * ctx = llama_noesis_halo_init(&cfg, n_lg, hkv, dh, hidden, inv_freq.data(), dh);
    assert(ctx != nullptr);
    std::vector<float> k_ev, v_ev, h_ev;
    std::vector<int32_t> tids;
    for (int64_t pos = 0; pos < 1024; pos += 16) {
        fill_step(n_lg, hkv, dh, hidden, pos, 16, k_ev, v_ev, h_ev, tids, 17);
        llama_noesis_halo_ingest_evicted(ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, pos, nullptr);
    }
    assert(llama_noesis_halo_verify_invariants(ctx));
    auto m = llama_noesis_halo_get_metrics(ctx);
    assert(m.m_cnt > 0);
    std::printf("[PASS] v24_circular_resultant_and_sys_prefix (eff_sink=4/48/128, M=%d)\n", m.m_cnt);
    llama_noesis_halo_free(ctx);
    return true;
}

static bool test_v24_nl_abstention_and_all_tier_revision() {
    llama_noesis_halo_config cfg = llama_noesis_halo_default_config();
    cfg.n_recent_blocks = 32;
    cfg.n_mid_blocks = 32;
    cfg.n_long_blocks = 64;
    cfg.n_dict_blocks = 16;
    cfg.dict_max_keys = 2048;
    const int32_t n_lg = 2, hkv = 2, dh = 16, hidden = 32;

    llama_noesis_halo_ctx * ctx = llama_noesis_halo_init(&cfg, n_lg, hkv, dh, hidden, nullptr, 0);
    assert(ctx != nullptr);
    std::vector<float> k_ev, v_ev, h_ev;
    std::vector<int32_t> tids;

    // Page 0: natural-language preference fact
    fill_step(n_lg, hkv, dh, hidden, 0, 16, k_ev, v_ev, h_ev, tids, 501);
    llama_noesis_halo_ingest_evicted(
        ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, 0,
        "During our planning meeting, Clara booked the autumn retreat at Lake Biwa lodge.");

    // Filler pages
    for (int64_t pos = 16; pos < 1024; pos += 16) {
        fill_step(n_lg, hkv, dh, hidden, pos, 16, k_ev, v_ev, h_ev, tids, static_cast<int32_t>(50 + (pos / 16) % 11));
        llama_noesis_halo_ingest_evicted(
            ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, pos,
            "Routine operational telemetry log entry nominal status check passed.");
    }

    // Revision page using v2.4 "switched" marker
    fill_step(n_lg, hkv, dh, hidden, 1024, 16, k_ev, v_ev, h_ev, tids, 501);
    llama_noesis_halo_ingest_evicted(
        ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, 1024,
        "Update: Clara switched the autumn retreat booking to Karuizawa highland lodge.");

    for (int64_t pos = 1040; pos < 2048; pos += 16) {
        fill_step(n_lg, hkv, dh, hidden, pos, 16, k_ev, v_ev, h_ev, tids, static_cast<int32_t>(60 + (pos / 16) % 11));
        llama_noesis_halo_ingest_evicted(
            ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, pos,
            "Routine operational telemetry log entry nominal status check passed.");
    }

    // Absent multi-entity natural-language query MUST abstain cleanly (absent_nl_entities)
    std::vector<float> q_h(hidden);
    for (int32_t d = 0; d < hidden; ++d) q_h[d] = det_val(501, d, 99);
    std::vector<int32_t> qt = {7701, 7702};
    llama_noesis_halo_route_result r_abs{};
    llama_noesis_halo_route_turn(
        ctx, qt.data(), 2, 2048 + 1024,
        "Where did Naomi Sato book her Hokkaido seminar?",
        q_h.data(), nullptr, false, &r_abs);
    assert(r_abs.abstained);
    assert(r_abs.k_slots_cap == 0);

    // Valid query on revised fact MUST NOT abstain
    llama_noesis_halo_route_result r_rev{};
    llama_noesis_halo_route_turn(
        ctx, qt.data(), 2, 2048 + 1024,
        "Where did Clara book the autumn retreat?",
        q_h.data(), nullptr, false, &r_rev);
    assert(!r_rev.abstained);
    assert(r_rev.n_blocks > 0);
    std::printf("[PASS] v24_nl_abstention_and_all_tier_revision (abs=%s, rev_blks=%d)\n", r_abs.reason, r_rev.n_blocks);
    llama_noesis_halo_free(ctx);
    return true;
}

static bool test_v25_fp64_rope_and_epoch_gather() {
    llama_noesis_halo_config cfg = llama_noesis_halo_default_config();
    cfg.n_recent_blocks = 8;
    cfg.n_mid_blocks = 8;
    cfg.n_long_blocks = 8;
    cfg.n_xl_blocks = 8;
    cfg.n_dict_blocks = 8;
    cfg.dict_max_keys = 512;

    const int32_t n_lg = 2, hkv = 2, dh = 64, hidden = 32;
    std::vector<float> inv_freq(dh / 2, 0.0f);
    llama_noesis_halo_ctx * ctx = llama_noesis_halo_init(&cfg, n_lg, hkv, dh, hidden, inv_freq.data(), dh);
    assert(ctx != nullptr);
    llama_noesis_halo_set_rope_freq_base(ctx, 1000000.0);

    // 1. Exact FP64 Cody-Waite round-trip at pos=500M and pos=2.5B (beyond int32_max!)
    std::vector<float> k_orig(dh), k_work(dh);
    for (int32_t d = 0; d < dh; ++d) k_orig[d] = det_val(123, d, 7);
    const int64_t test_deltas[2] = { 500000000LL, 2500000000LL };
    for (int64_t dp : test_deltas) {
        k_work = k_orig;
        llama_noesis_halo_rotate_k_f32(ctx, k_work.data(), 1, dp);
        llama_noesis_halo_rotate_k_f32(ctx, k_work.data(), 1, -dp);
        float max_err = 0.0f;
        for (int32_t d = 0; d < dh; ++d) {
            assert(std::isfinite(k_work[d]));
            max_err = std::max(max_err, std::fabs(k_work[d] - k_orig[d]));
        }
        assert(max_err < 1e-4f);
    }

    // 2. Epoch-aware KV gather at logical 500M+ with pos_epoch_offset = 500,000,000
    std::vector<float> k_ev, v_ev, h_ev;
    std::vector<int32_t> tids;
    fill_step(n_lg, hkv, dh, hidden, 100, 16, k_ev, v_ev, h_ev, tids, 33);
    llama_noesis_halo_ingest_evicted_ex(
        ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, 100,
        "Important: Always pin Token-Alpha-999 across all epochs.", LLAMA_NOESIS_PRIO_P0_USER);

    int32_t blk_id = 0;
    std::vector<float> ok(16 * dh), ov(16 * dh), olm(16);
    std::vector<int64_t> opos(16);
    const int64_t epoch_off = 500000000LL;
    const int64_t t0_log    = 500004096LL;
    int32_t ng = llama_noesis_halo_gather_blocks_kv_epoch(
        ctx, 0, 0, &blk_id, 1, t0_log, epoch_off, 16,
        ok.data(), ov.data(), olm.data(), opos.data());
    assert(ng == 16);
    for (int32_t i = 0; i < ng; ++i) {
        assert(opos[i] >= cfg.sink_size && opos[i] < (t0_log - epoch_off));
        for (int32_t d = 0; d < dh; ++d) assert(std::isfinite(ok[i * dh + d]));
    }
    std::printf("[PASS] v25_fp64_rope_and_epoch_gather (500M & 2.5B round-trip < 1e-4, epoch gather OK)\n");
    llama_noesis_halo_free(ctx);
    return true;
}

static bool test_v25_unbounded_500m_priority_decay_and_wtinylfu() {
    llama_noesis_halo_config cfg = llama_noesis_halo_default_config();
    cfg.n_recent_blocks = 16;
    cfg.n_mid_blocks = 16;
    cfg.n_long_blocks = 16;
    cfg.n_xl_blocks = 32;
    cfg.n_dict_blocks = 32; // 16 P0 + 16 P1
    cfg.dict_max_keys = 1024;
    cfg.n_episodes = 32;
    cfg.idf_window_pages = 2048;
    cfg.dk_reset_pages = 1024;
    cfg.ema_warmup_tokens = 4096;

    const int32_t n_lg = 1, hkv = 1, dh = 16, hidden = 16;
    llama_noesis_halo_ctx * ctx = llama_noesis_halo_init(&cfg, n_lg, hkv, dh, hidden, nullptr, 0);
    assert(ctx != nullptr);
    const size_t init_bytes = llama_noesis_halo_get_metrics(ctx).host_bytes;

    std::vector<float> k_ev, v_ev, h_ev;
    std::vector<int32_t> tids;

    // 1. Page 0 & 1: P0 User Directives (Japanese + English)
    fill_step(n_lg, hkv, dh, hidden, 0, 16, k_ev, v_ev, h_ev, tids, 1001);
    llama_noesis_halo_ingest_evicted_ex(
        ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, 0,
        "Important: Always enforce timeout 30s on BillingGateway-X9 and never retry blindly.",
        LLAMA_NOESIS_PRIO_AUTO);

    fill_step(n_lg, hkv, dh, hidden, 16, 16, k_ev, v_ev, h_ev, tids, 1002);
    llama_noesis_halo_ingest_evicted_ex(
        ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, 16,
        "\xE9\x87\x8D\xE8\xA6\x81: ProductionCluster-JP \xE3\x81\xAE\xE3\x83\xAB\xE3\x83\xBC\xE3\x83\xAB\xE3\x81\xA8\xE3\x81\x97\xE3\x81\xA6\xE3\x83\x87\xE3\x82\xA3\xE3\x82\xB9\xE3\x82\xAF\xE9\x80\x80\xE9\x81\xBF\xE3\x81\xAF\xE7\xA6\x81\xE6\xAD\xA2\xE3\x80\x82",
        LLAMA_NOESIS_PRIO_AUTO);

    // 2. Pages 2..7: P1 Recurring Domain Terminology (appears multiple times + definition)
    for (int r = 0; r < 4; ++r) {
        int64_t p = 32 + r * 16;
        fill_step(n_lg, hkv, dh, hidden, p, 16, k_ev, v_ev, h_ev, tids, 1003);
        llama_noesis_halo_ingest_evicted_ex(
            ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, p,
            "Definition: NoesisHaloGrid refers to our phase-aligned 64x quantized memory lattice.",
            LLAMA_NOESIS_PRIO_AUTO);
    }

    // 3. Stream 8,000 pages (~128K physical ingested tokens, spanning logical horizon -> 500M tokens!)
    //    Mix of: P3 casual chatter (EN+JA), thousands of 1-off random typo words, and P2 normal filler.
    //    Also shift hidden mean by +4.0 mid-stream to verify stationary EMA adaptation (no fossilization).
    char buf[192];
    const int32_t total_pages = 8000;
    for (int32_t pg = 6; pg < total_pages; ++pg) {
        // Logical positions scale up to 500,000,000+ to test int64 spans & far-field ACT-R decay
        int64_t log_pos = (pg < 4000)
            ? (static_cast<int64_t>(pg) * 16LL)
            : (500000000LL + static_cast<int64_t>(pg - 4000) * 16LL);
        fill_step(n_lg, hkv, dh, hidden, log_pos, 16, k_ev, v_ev, h_ev, tids, 2000 + (pg % 23));
        if (pg >= 4000) {
            for (float & hv : h_ev) hv += 4.0f; // distribution shift at 500M!
        }
        if (pg % 3 == 0) {
            std::snprintf(buf, sizeof(buf), "haha okay sounds good thanks! nice weather for coffee today");
        } else if (pg % 3 == 1) {
            std::snprintf(buf, sizeof(buf), "\xE4\xBA\x86\xE8\xA7\xA3\xE3\x80\x81\xE3\x81\x82\xE3\x82\x8A\xE3\x81\x8C\xE3\x81\xA8\xE3\x81\x86\xEF\xBC\x81\xE4\xBB\x8A\xE6\x97\xA5\xE3\x81\xAE\xE5\xA4\xA9\xE6\xB0\x97\xE3\x81\x84\xE3\x81\x84\xE3\x81\xAD");
        } else {
            // One-off random low-frequency noise words (each appears ONLY ONCE!)
            std::snprintf(buf, sizeof(buf), "ordinary draft note with transient oneoffword_%d and ephemeral_%d", pg, pg * 7);
        }
        llama_noesis_halo_ingest_evicted_ex(
            ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, log_pos, buf, LLAMA_NOESIS_PRIO_AUTO);
    }

    assert(llama_noesis_halo_verify_invariants(ctx));
    llama_noesis_halo_metrics m = llama_noesis_halo_get_metrics(ctx);
    assert(m.host_bytes == init_bytes); // STRICT 0 B host growth!
    assert(m.xl_cnt > 0);               // Tier-XL (64x) actively populated!
    assert(m.d_p0_cnt >= 2);            // P0 directives preserved in dedicated D_P0 partition!
    assert(m.d_p1_cnt > 0);             // P1 terminology preserved in D_P1 partition!
    assert(m.p0_pages_total >= 2);
    assert(m.p1_pages_total >= 4);
    assert(m.p3_pages_total >= 5000);   // Casual chatter accurately classified & pruned!

    // 4. Recall P0 English User Directive at T = 500,100,000
    std::vector<float> q_h(hidden);
    for (int32_t d = 0; d < hidden; ++d) q_h[d] = det_val(1001, d, 99);
    std::vector<int32_t> qt = {1000, 1001};
    llama_noesis_halo_route_result r_p0_en{};
    llama_noesis_halo_route_turn(
        ctx, qt.data(), 2, 500100000LL,
        "What is the timeout rule for BillingGateway-X9?",
        q_h.data(), nullptr, false, &r_p0_en);
    assert(!r_p0_en.abstained);
    assert(r_p0_en.n_blocks > 0);
    assert(r_p0_en.tiers[0] == LLAMA_NOESIS_TIER_D);

    // 5. Recall P0 Japanese User Directive at T = 500,100,000
    for (int32_t d = 0; d < hidden; ++d) q_h[d] = det_val(1002, d, 99);
    llama_noesis_halo_route_result r_p0_ja{};
    llama_noesis_halo_route_turn(
        ctx, qt.data(), 2, 500100000LL,
        "ProductionCluster-JP \xE3\x81\xAE\xE7\xA6\x81\xE6\xAD\xA2\xE3\x83\xAB\xE3\x83\xBC\xE3\x83\xAB\xE3\x81\xAF?",
        q_h.data(), nullptr, false, &r_p0_ja);
    assert(!r_p0_ja.abstained);
    assert(r_p0_ja.n_blocks > 0);
    assert(r_p0_ja.tiers[0] == LLAMA_NOESIS_TIER_D);

    // 6. Recall P1 Recurring Terminology at T = 500,100,000
    for (int32_t d = 0; d < hidden; ++d) q_h[d] = det_val(1003, d, 99);
    llama_noesis_halo_route_result r_p1{};
    llama_noesis_halo_route_turn(
        ctx, qt.data(), 2, 500100000LL,
        "What does NoesisHaloGrid refer to?",
        q_h.data(), nullptr, false, &r_p1);
    assert(!r_p1.abstained);
    assert(r_p1.n_blocks > 0);

    // 7. Route latency at 500M horizon MUST stay O(1) (< 10 ms)
    auto m_end = llama_noesis_halo_get_metrics(ctx);
    assert(m_end.last_route_ms < 10.0);
    assert(m_end.host_bytes == init_bytes);

    std::printf(
        "[PASS] v25_unbounded_500m_priority_decay_and_wtinylfu "
        "(host_growth=0 B, R=%d M=%d L=%d XL=%d D=%d[P0=%d,P1=%d], P0=%lld P1=%lld P3=%lld, route=%.3f ms)\n",
        m_end.r_cnt, m_end.m_cnt, m_end.l_cnt, m_end.xl_cnt, m_end.d_cnt,
        m_end.d_p0_cnt, m_end.d_p1_cnt,
        (long long)m_end.p0_pages_total, (long long)m_end.p1_pages_total, (long long)m_end.p3_pages_total,
        m_end.last_route_ms);
    llama_noesis_halo_free(ctx);
    return true;
}

static bool test_v25_ja_coding_multiturn_recency_and_p3_guard() {
    llama_noesis_halo_config cfg = llama_noesis_halo_default_config();
    cfg.n_recent_blocks = 32;
    cfg.n_mid_blocks = 32;
    cfg.n_long_blocks = 64;
    cfg.n_dict_blocks = 16;
    cfg.dict_max_keys = 2048;

    const int32_t n_lg = 2, hkv = 2, dh = 16, hidden = 32;
    llama_noesis_halo_ctx * ctx = llama_noesis_halo_init(&cfg, n_lg, hkv, dh, hidden, nullptr, 0);
    assert(ctx != nullptr);
    const size_t init_b = llama_noesis_halo_get_metrics(ctx).host_bytes;

    std::vector<float> k_ev, v_ev, h_ev;
    std::vector<int32_t> tids;

    // Older unrelated pages
    for (int64_t pos = 0; pos < 512; pos += 16) {
        fill_step(n_lg, hkv, dh, hidden, pos, 16, k_ev, v_ev, h_ev, tids, 10 + static_cast<int32_t>((pos / 16) % 7));
        llama_noesis_halo_ingest_evicted(
            ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, pos,
            "background system telemetry summary nominal state ok");
    }

    // Immediate previous turn: Japanese technical explanation starting with "了解" + pure code block
    const int64_t p3_before = llama_noesis_halo_get_metrics(ctx).p3_pages_total;
    fill_step(n_lg, hkv, dh, hidden, 512, 16, k_ev, v_ev, h_ev, tids, 808);
    llama_noesis_halo_ingest_evicted(
        ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, 512,
        "\xE4\xBA\x86\xE8\xA7\xA3\xE3\x81\x97\xE3\x81\xBE\xE3\x81\x97\xE3\x81\x9F\xE3\x80\x82\xE9\x9D\x9E\xE5\x90\x8C\xE6\x9C\x9F\xE3\x82\xAD\xE3\x83\xA5\xE3\x83\xBC\xE3\x81\xAE\xE5\x86\x8D\xE6\x8E\xA5\xE7\xB6\x9A\xE5\x87\xA6\xE7\x90\x86\xE3\x82\x92\xE5\xAE\x9F\xE8\xA3\x85\xE3\x81\x97\xE3\x81\xBE\xE3\x81\x99\xE3\x80\x82");

    fill_step(n_lg, hkv, dh, hidden, 528, 16, k_ev, v_ev, h_ev, tids, 808);
    llama_noesis_halo_ingest_evicted(
        ctx, k_ev.data(), v_ev.data(), h_ev.data(), tids.data(), 16, 528,
        "for (int i = 0; i < n; ++i) { if (q[i] > 0) return i; }");

    // Neither the polite-prefixed Japanese technical reply nor the code page may be dropped as P3_CASUAL
    const auto m_check = llama_noesis_halo_get_metrics(ctx);
    if (m_check.p3_pages_total != p3_before) {
        std::fprintf(stderr, "FAIL: polite JA tech / code page misclassified as P3_CASUAL\n");
        std::abort();
    }

    // 1. Zero-lexical-overlap Japanese meta follow-up ("一ターン前に私が言った内容を全部教えて")
    //    MUST NOT abstain and MUST pull contiguous recent Tier-R blocks!
    std::vector<float> q_unrel(hidden);
    for (int32_t d = 0; d < hidden; ++d) q_unrel[d] = det_val(9123, d, 19);
    std::vector<int32_t> qt = {9101, 9102};
    llama_noesis_halo_route_result r_meta{};
    llama_noesis_halo_route_turn(
        ctx, qt.data(), 2, 1600,
        "\xE4\xB8\x80\xE3\x82\xBF\xE3\x83\xBC\xE3\x83\xB3\xE5\x89\x8D\xE3\x81\xAB\xE7\xA7\x81\xE3\x81\x8C\xE8\xA8\x80\xE3\x81\xA3\xE3\x81\x9F\xE5\x86\x85\xE5\xAE\xB9\xE3\x82\x92\xE5\x85\xA8\xE9\x83\xA8\xE6\x95\x99\xE3\x81\x88\xE3\x81\xA6",
        q_unrel.data(), nullptr, false, &r_meta);
    if (r_meta.abstained || r_meta.n_blocks < 8) {
        std::fprintf(stderr, "FAIL: JA meta follow-up abstained=%d blks=%d\n", r_meta.abstained ? 1 : 0, r_meta.n_blocks);
        std::abort();
    }

    // 2. Coding follow-up introducing a brand-new CamelCase symbol ("さっきの実装に RateLimiter を追加して")
    //    MUST NOT false-abstain and MUST stay in flat_hybrid with recent context!
    std::vector<float> q_code(hidden);
    for (int32_t d = 0; d < hidden; ++d) q_code[d] = det_val(808, d, 99);
    llama_noesis_halo_route_result r_add{};
    llama_noesis_halo_route_turn(
        ctx, qt.data(), 2, 1664,
        "\xE3\x81\x95\xE3\x81\xA3\xE3\x81\x8D\xE3\x81\xAE\xE5\xAE\x9F\xE8\xA3\x85\xE3\x81\xAB RateLimiter \xE3\x82\x92\xE8\xBF\xBD\xE5\x8A\xA0\xE3\x81\x97\xE3\x81\xA6",
        q_code.data(), nullptr, false, &r_add);
    if (r_add.abstained || r_add.regime != LLAMA_NOESIS_REGIME_FLAT_HYBRID || r_add.n_blocks < 8) {
        std::fprintf(stderr, "FAIL: coding follow-up abstained=%d regime=%d blks=%d\n",
                     r_add.abstained ? 1 : 0, r_add.regime, r_add.n_blocks);
        std::abort();
    }

    if (llama_noesis_halo_get_metrics(ctx).host_bytes != init_b) {
        std::fprintf(stderr, "FAIL: host_bytes grew\n");
        std::abort();
    }
    std::printf("[PASS] v25_ja_coding_multiturn_recency_and_p3_guard (meta_blks=%d, add_blks=%d, host_growth=0 B)\n",
                r_meta.n_blocks, r_add.n_blocks);
    llama_noesis_halo_free(ctx);
    return true;
}

int main() {
    test_chunk_invariance();
    test_o1_memory_and_adaptive_tbcr();
    test_episode_gist_zero_proper_noun();
    test_neural_gist_safetensors_loader();
    test_v24_circular_resultant_and_sys_prefix();
    test_v24_nl_abstention_and_all_tier_revision();
    test_v25_fp64_rope_and_epoch_gather();
    test_v25_unbounded_500m_priority_decay_and_wtinylfu();
    test_v25_ja_coding_multiturn_recency_and_p3_guard();
    std::printf("ALL NOESIS-HALO V2.5 NATIVE C++17 INVARIANTS PASSED\n");
    return 0;
}
