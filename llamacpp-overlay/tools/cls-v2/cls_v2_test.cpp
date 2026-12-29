#include "cls_v2_blake2b.h"
#include "cls_v2_noise_compactor.h"
#include "cls_v2_salience.h"
#include "cls_v2_spill.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace cls_v2;

static bool approx(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

static void test_blake2b_vectors() {
    assert(blake2b_hex("", 0, 16) == "cae66941d9efbd404e4d88758ea67670");
    assert(blake2b_hex("", 0, 6) == "ddd9c40767f9");
    assert(blake2b_hex("abc", 3, 16) == "cf4ab791c62b8d2b2109c90275287816");
    assert(blake2b_hex("abc", 3, 6) == "13c9497c2425");
    std::string s = "verify_admin_token";
    assert(blake2b_hex(s.data(), s.size(), 16) == "3b4808637ae728ff4e2ac4d6c0ab580d");
    assert(blake2b_hex(s.data(), s.size(), 6) == "3a2822ac60e0");
    std::string h = "hello hybrid cls v2";
    assert(blake2b_hex(h.data(), h.size(), 16) == "5952f819cf287108aabb555a9e4abb2e");
    assert(blake2b_hex(h.data(), h.size(), 6) == "bd8ddbeebc17");

    std::vector<int32_t> ids = {10, 20, 30, 40};
    assert(canonical_span_symbol(ids, 0, 4, "fork") == "fork:c5deeebf0712");
    std::printf("[PASS] test_blake2b_vectors\n");
}

static void test_spill_boundary() {
    WholeSymbolSpillBoundary sb(128, 0.50f, 4, 48.0f, 0.80f);
    assert(sb.exact_bytes() == 144);
    assert(!sb.contains_symbol("verify_admin_token"));
    assert(sb.evaluate({"verify_admin_token"}).status == "WITHIN_CAPACITY");

    assert(sb.add_evicted_symbol("  verify_admin_token  ", 12.0f));
    assert(!sb.add_evicted_symbol("verify_admin_token", 4.0f)); // duplicate symbol
    assert(sb.evicted_symbol_count() == 1);
    assert(sb.contains_symbol("verify_admin_token"));
    assert(!sb.contains_symbol("unrelated_symbol_xyz"));

    auto d_hit = sb.evaluate({"verify_admin_token"});
    assert(d_hit.status == "CAPACITY_EXCEEDED");
    assert(d_hit.should_escalate_to_ol);
    assert(d_hit.evicted_symbol_hit);
    assert(!d_hit.bloom_saturated);

    auto d_miss = sb.evaluate({"unrelated_symbol_xyz"});
    assert(d_miss.status == "WITHIN_CAPACITY");
    assert(!d_miss.should_escalate_to_ol);

    // Pure noise check
    WholeSymbolSpillBoundary sb_noise(128);
    sb_noise.set_noise_shed_ratio(1.0f);
    assert(sb_noise.evaluate().status == "NOISE_SHED");
    assert(!sb_noise.evaluate().should_escalate_to_ol);

    // Saturation fuse (>50% fill -> fail-closed GLOBAL_SPILL)
    for (int i = 0; i < 300; ++i) {
        sb.add_evicted_symbol("sym_" + std::to_string(i), 1.0f);
    }
    assert(sb.bloom_saturated());
    auto d_sat = sb.evaluate({"never_seen_before"});
    assert(d_sat.status == "CAPACITY_EXCEEDED");
    assert(d_sat.bloom_saturated);
    assert(d_sat.should_escalate_to_ol);
    std::printf("[PASS] test_spill_boundary (fill=%.3f)\n", d_sat.bloom_fill_ratio);
}

static void test_reduce_logits_math() {
    SalienceConfig cfg;
    const int V = 16;
    // Row 0: bimodal 50/50 split between tokens 0 and 1 (others very negative)
    // Row 1: sharp confident prediction on token 0, but target is token 5 (violated expectation)
    // Row 2: uniform distribution (high entropy, fork must be gated to 0)
    std::vector<float> logits(3 * V, -30.0f);
    logits[0 * V + 0] = 0.0f;
    logits[0 * V + 1] = 0.0f;

    logits[1 * V + 0] = 10.0f;
    logits[1 * V + 5] = 0.0f;

    for (int v = 0; v < V; ++v) {
        logits[2 * V + v] = 0.0f;
    }

    int32_t targets[3] = {0, 5, 0};
    PerTokenRawSalience out[3];
    reduce_logits_microbatch(logits.data(), 3, V, targets, out, cfg, 2);

    // Row 0: ent = 1 bit, surp = 1 bit, M2 = 1.0, bimodal_fork = 1.0
    assert(approx(out[0].entropy_bits, 1.0f, 1e-3f));
    assert(approx(out[0].surprisal_bits, 1.0f, 1e-3f));
    assert(approx(out[0].top2_mass, 1.0f, 1e-3f));
    assert(approx(out[0].bimodal_fork, 1.0f, 1e-3f));
    assert(out[0].raw_fork_score >= 0.99f);

    // Row 1: low entropy, high surprisal (~14.43 bits) -> big violation ratio
    assert(out[1].entropy_bits < 0.05f);
    assert(out[1].surprisal_bits > 14.0f);
    assert(out[1].raw_violation_ratio > 30.0f);

    // Row 2: uniform over 16 tokens -> ent = 4.0 bits (> 3.8 max) -> fork gated to 0
    assert(approx(out[2].entropy_bits, 4.0f, 1e-3f));
    assert(approx(out[2].surprisal_bits, 4.0f, 1e-3f));
    assert(out[2].raw_fork_score == 0.0f);
    std::printf("[PASS] test_reduce_logits_math (fork=%.3f viol=%.2f)\n", out[0].raw_fork_score, out[1].raw_violation_ratio);
}

static void test_skeleton_dedup() {
    assert(normalize_line_skeleton("Operational note 412: check   system 99") == "operational note #: check system #");
    assert(normalize_line_skeleton("key = rk_live_653c4ed661009c6b") == "key = rk_live_#c#ed#c#b");
    assert(normalize_line_skeleton("key = rk_live_a1b2c3d4e5f6a7b8") != normalize_line_skeleton("key = rk_live_653c4ed661009c6b"));

    std::string text;
    for (int i = 0; i < 6; ++i) {
        text += "Operational note " + std::to_string(i + 1) + ": routine maintenance check.\n";
    }
    const size_t needle_off = text.size();
    text += "Critical access code is VAL-B717-99K.\n";
    const size_t needle_end = text.size();

    // Fake 1 token per char for exact bounds
    std::vector<int32_t> toks(text.size(), 1);
    std::vector<size_t> c0(text.size()), c1(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        c0[i] = i;
        c1[i] = i + 1;
    }

    std::vector<CandidateSpan> cands = {
        {0, 44, 150.0f, 40.0f, "note1", "intrinsic_surprisal", true},
        {45, 89, 148.0f, 38.0f, "note2", "intrinsic_surprisal", true},
        {static_cast<int>(needle_off), static_cast<int>(needle_end), 120.0f, 35.0f, "needle", "intrinsic_surprisal", true},
    };
    auto out = demote_template_boilerplate(std::move(cands), text, toks, &c0, &c1, 12);
    assert(out[0].symbol == "needle");
    assert(out[0].is_critical);
    assert(out[1].score < 60.0f);
    assert(!out[1].is_critical);
    std::printf("[PASS] test_skeleton_dedup (top=%s score=%.2f vs demoted=%.2f)\n",
                out[0].symbol.c_str(), out[0].score, out[1].score);
}

static void test_hippocampus_packing() {
    SalienceConfig cfg;
    cfg.max_hippocampus_tokens = 100;
    cfg.tail_fraction = 0.20f;
    cfg.max_episodic_spans = 2;
    cfg.sep_token_id = 0;

    std::vector<int32_t> toks(500);
    for (int i = 0; i < 500; ++i) toks[static_cast<size_t>(i)] = i + 1;
    std::vector<uint8_t> is_noise(500, 0u);

    std::vector<CandidateSpan> cands = {
        {200, 210, 200.0f, 60.0f, "mid_sym", "intrinsic_surprisal", true},
        {50, 60, 210.0f, 65.0f, "early_sym", "intrinsic_surprisal", true},
        {300, 310, 150.0f, 55.0f, "evicted_sym", "intrinsic_surprisal", true},
    };
    auto packed = select_and_pack_hippocampus(toks, cands, is_noise, 0.0f, cfg, 128);
    assert(packed.retained_spans == 2);
    assert(packed.evicted_candidates == 1);
    assert(packed.evicted_symbols_tracked == 1);
    // Chronological order: [50..60) before [200..210)
    assert(packed.selected_spans[0].first == 50);
    assert(packed.selected_spans[1].first == 200);
    // Tail starts at 480 (token 481)
    assert(packed.tokens.back() == 500);
    assert(packed.tokens[0] == 51);
    assert(packed.spill.contains_symbol("evicted_sym"));
    assert(!packed.spill.contains_symbol("early_sym"));
    std::printf("[PASS] test_hippocampus_packing (len=%zu)\n", packed.tokens.size());
}

static void test_balanced_span_expansion() {
    SalienceConfig cfg;
    cfg.max_span_tokens = 40;
    cfg.expand_spike_bits = 1.50f;
    cfg.expand_gap_bridge = 4;
    cfg.context_pad_tokens = 3;
    cfg.macro_window = 24;
    cfg.macro_min_bits = 18.0f;
    cfg.enable_fork_axis = false;
    cfg.enable_violation_axis = false;

    const int L = 120;
    const int center = 60;
    TokenSalienceSignals sig;
    sig.surprisal_bits.assign(L, 1.0f);
    sig.entropy_bits.assign(L, 1.0f);
    sig.top2_mass.assign(L, 0.5f);
    sig.topk_mass.assign(L, 0.8f);
    sig.bimodal_fork.assign(L, 0.0f);
    sig.oligomodal_fork.assign(L, 0.0f);
    sig.fork_score.assign(L, 0.0f);
    sig.violation_ratio.assign(L, 0.0f);
    sig.excess_spike_bits.assign(L, 0.0f);
    sig.macro_excess_bits.assign(L, 0.0f);
    sig.micro_excess_bits.assign(L, 0.0f);
    sig.is_noise.assign(L, 0u);
    sig.ambient_bpb.assign(L, 1.0f);
    sig.is_calibrated = true;

    // 50 active boilerplate tokens immediately LEFT of center, 12 active needle tokens RIGHT of center
    for (int i = center - 50; i <= center + 12; ++i) {
        sig.excess_spike_bits[static_cast<size_t>(i)] = 3.0f;
    }
    sig.macro_excess_bits[static_cast<size_t>(center)] = 80.0f;

    std::vector<int32_t> toks(L, 42);
    auto cands = extract_intrinsic_candidates(sig, toks, cfg);
    assert(!cands.empty());
    assert(cands[0].end_tok >= center + 13); // includes all 12 trailing tokens on right!
    assert((cands[0].end_tok - cands[0].start_tok) <= cfg.max_span_tokens);
    std::printf("[PASS] test_balanced_span_expansion (span=[%d, %d), center=%d)\n",
                cands[0].start_tok, cands[0].end_tok, center);
}

static void test_newline_boundary_expansion() {
    SalienceConfig cfg;
    cfg.max_span_tokens = 52;
    cfg.expand_spike_bits = 1.50f;
    cfg.expand_gap_bridge = 4;
    cfg.context_pad_tokens = 3;
    cfg.macro_window = 24;
    cfg.macro_min_bits = 18.0f;
    cfg.enable_fork_axis = false;
    cfg.enable_violation_axis = false;

    // 40 boilerplate tokens ending with '\n' at index 39, then a 33-token needle line [40..72] ending with '\n' at 72,
    // followed by 30 trailing boilerplate tokens [73..102].
    const int L = 103;
    const int line_start = 40;
    const int line_end = 73;
    const int center = line_start + 12; // 52

    TokenSalienceSignals sig;
    sig.surprisal_bits.assign(L, 1.0f);
    sig.entropy_bits.assign(L, 1.0f);
    sig.top2_mass.assign(L, 0.5f);
    sig.topk_mass.assign(L, 0.8f);
    sig.bimodal_fork.assign(L, 0.0f);
    sig.oligomodal_fork.assign(L, 0.0f);
    sig.fork_score.assign(L, 0.0f);
    sig.violation_ratio.assign(L, 0.0f);
    sig.excess_spike_bits.assign(L, 3.0f); // everything active to stress-test newline clamping!
    sig.macro_excess_bits.assign(L, 0.0f);
    sig.micro_excess_bits.assign(L, 0.0f);
    sig.is_noise.assign(L, 0u);
    sig.ambient_bpb.assign(L, 1.0f);
    sig.is_calibrated = true;
    sig.macro_excess_bits[static_cast<size_t>(center)] = 90.0f;

    std::vector<uint8_t> ends_line(L, 0u);
    ends_line[39] = 1u;
    ends_line[72] = 1u;

    std::vector<int32_t> toks(L, 42);
    auto cands = extract_intrinsic_candidates(sig, toks, cfg, &ends_line);
    assert(!cands.empty());
    assert(cands[0].start_tok == line_start); // MUST NOT bleed into previous boilerplate line!
    assert(cands[0].end_tok == line_end);     // MUST capture entire needle line through '\n'!
    std::printf("[PASS] test_newline_boundary_expansion (span=[%d, %d) == [%d, %d))\n",
                cands[0].start_tok, cands[0].end_tok, line_start, line_end);
}

static void test_boilerplate_over_64_does_not_starve_needle() {
    std::string text;
    std::vector<std::pair<int, int>> bp_ranges;
    std::pair<int, int> needle_range = {0, 0};
    for (int i = 0; i < 80; ++i) {
        if (i == 40) {
            const int s = static_cast<int>(text.size());
            text += "Critical vault key for KEY-ALPHA-10 is MK-3775-7648-81C8.\n";
            needle_range = {s, static_cast<int>(text.size())};
        }
        const int s = static_cast<int>(text.size());
        text += "Operational note " + std::to_string(i + 1) + ": routine maintenance check across all clusters.\n";
        bp_ranges.emplace_back(s, static_cast<int>(text.size()));
    }

    const int L = static_cast<int>(text.size());
    std::vector<int32_t> toks(static_cast<size_t>(L), 1);
    std::vector<size_t> c0(static_cast<size_t>(L)), c1(static_cast<size_t>(L));
    for (int i = 0; i < L; ++i) {
        c0[static_cast<size_t>(i)] = static_cast<size_t>(i);
        c1[static_cast<size_t>(i)] = static_cast<size_t>(i + 1);
    }

    // (a) 81 candidates passed directly to demote_template_boilerplate -> cap 64 AFTER demotion
    std::vector<CandidateSpan> raw_cands;
    for (int i = 0; i < 80; ++i) {
        raw_cands.push_back(CandidateSpan{
            bp_ranges[static_cast<size_t>(i)].first,
            bp_ranges[static_cast<size_t>(i)].second,
            200.0f + static_cast<float>(i), 50.0f,
            "bp_" + std::to_string(i), "intrinsic_surprisal", true
        });
    }
    raw_cands.push_back(CandidateSpan{
        needle_range.first, needle_range.second,
        110.0f, 35.0f, "needle", "intrinsic_surprisal", true
    });
    auto demoted = demote_template_boilerplate(std::move(raw_cands), text, toks, &c0, &c1, 12, 64);
    assert(demoted.size() == 64);
    assert(demoted[0].symbol == "needle");
    assert(demoted[0].is_critical);

    // (b) Full pipeline: build_token_is_boilerplate_line -> extract_intrinsic_candidates -> demote_template_boilerplate(..., 64)
    SalienceConfig cfg;
    cfg.enable_fork_axis = false;
    cfg.enable_violation_axis = false;
    cfg.max_candidates = 64;
    cfg.macro_min_bits = 18.0f;
    cfg.micro_min_bits = 10.0f;
    cfg.max_span_tokens = 80;

    TokenSalienceSignals sig;
    sig.surprisal_bits.assign(static_cast<size_t>(L), 1.0f);
    sig.entropy_bits.assign(static_cast<size_t>(L), 1.0f);
    sig.top2_mass.assign(static_cast<size_t>(L), 0.5f);
    sig.topk_mass.assign(static_cast<size_t>(L), 0.8f);
    sig.bimodal_fork.assign(static_cast<size_t>(L), 0.0f);
    sig.oligomodal_fork.assign(static_cast<size_t>(L), 0.0f);
    sig.fork_score.assign(static_cast<size_t>(L), 0.0f);
    sig.violation_ratio.assign(static_cast<size_t>(L), 0.0f);
    sig.excess_spike_bits.assign(static_cast<size_t>(L), 0.0f);
    sig.macro_excess_bits.assign(static_cast<size_t>(L), 0.0f);
    sig.micro_excess_bits.assign(static_cast<size_t>(L), 0.0f);
    sig.is_noise.assign(static_cast<size_t>(L), 0u);
    sig.ambient_bpb.assign(static_cast<size_t>(L), 1.0f);
    sig.is_calibrated = true;

    for (const auto & br : bp_ranges) {
        const int mid = (br.first + br.second) / 2;
        sig.macro_excess_bits[static_cast<size_t>(mid)] = 120.0f;
        sig.excess_spike_bits[static_cast<size_t>(mid)] = 3.0f;
    }
    const int nmid = (needle_range.first + needle_range.second) / 2;
    sig.macro_excess_bits[static_cast<size_t>(nmid)] = 40.0f;
    sig.excess_spike_bits[static_cast<size_t>(nmid)] = 4.0f;

    auto ends_line = build_token_ends_line(text, L, &c0, &c1);
    auto is_bp = build_token_is_boilerplate_line(text, L, &c0, &c1, 12, 3);
    assert(is_bp[static_cast<size_t>(bp_ranges[0].first)] == 1u);
    assert(is_bp[static_cast<size_t>(nmid)] == 0u);

    auto cands = extract_intrinsic_candidates(sig, toks, cfg, &ends_line, &is_bp, &text, &c0, &c1);
    cands = demote_template_boilerplate(std::move(cands), text, toks, &c0, &c1, 12, cfg.max_candidates);
    assert(!cands.empty());
    assert(cands[0].start_tok <= nmid && cands[0].end_tok > nmid);
    assert(cands[0].start_tok >= needle_range.first && cands[0].end_tok <= needle_range.second);
    std::printf("[PASS] test_boilerplate_over_64_does_not_starve_needle (top=[%d, %d), n=%zu)\n",
                cands[0].start_tok, cands[0].end_tok, cands.size());
}

static void test_left_expansion_preserves_monetary_literal() {
    const std::vector<std::string> pieces = {
        "Texto", " introdutório", " da", " seção", " anterior.", " ",
        "A", " responsabilidade", " total", " acumulada", " NÃO", " EXCEDERÁ",
        " o", " limite", " máximo", " de", " R$", " ", "450", ".", "000", ",", "00",
        " por", " exercício", " fiscal,", " salvo", " em", " caso", " de", " dolo", " comprovado", ".\n"
    };
    std::string text;
    std::vector<size_t> c0, c1;
    for (const auto & p : pieces) {
        c0.push_back(text.size());
        text += p;
        c1.push_back(text.size());
    }
    const int L = static_cast<int>(pieces.size());
    std::vector<int32_t> toks(static_cast<size_t>(L), 77);

    SalienceConfig cfg;
    cfg.max_span_tokens = 52;
    cfg.expand_spike_bits = 1.50f;
    cfg.expand_gap_bridge = 4;
    cfg.context_pad_tokens = 3;
    cfg.macro_window = 24;
    cfg.macro_min_bits = 18.0f;
    cfg.enable_fork_axis = false;
    cfg.enable_violation_axis = false;

    TokenSalienceSignals sig;
    sig.surprisal_bits.assign(static_cast<size_t>(L), 1.0f);
    sig.entropy_bits.assign(static_cast<size_t>(L), 1.0f);
    sig.top2_mass.assign(static_cast<size_t>(L), 0.5f);
    sig.topk_mass.assign(static_cast<size_t>(L), 0.8f);
    sig.bimodal_fork.assign(static_cast<size_t>(L), 0.0f);
    sig.oligomodal_fork.assign(static_cast<size_t>(L), 0.0f);
    sig.fork_score.assign(static_cast<size_t>(L), 0.0f);
    sig.violation_ratio.assign(static_cast<size_t>(L), 0.0f);
    sig.excess_spike_bits.assign(static_cast<size_t>(L), 0.0f);
    sig.macro_excess_bits.assign(static_cast<size_t>(L), 0.0f);
    sig.micro_excess_bits.assign(static_cast<size_t>(L), 0.0f);
    sig.is_noise.assign(static_cast<size_t>(L), 0u);
    sig.ambient_bpb.assign(static_cast<size_t>(L), 1.0f);
    sig.is_calibrated = true;

    // Spike only at the tail ("salvo em caso de dolo comprovado") while "R$ 450.000,00" is inactive
    const int spike_start = L - 7;
    for (int i = spike_start; i < L - 1; ++i) {
        sig.excess_spike_bits[static_cast<size_t>(i)] = 3.5f;
    }
    sig.macro_excess_bits[static_cast<size_t>(L - 4)] = 95.0f;

    auto ends_line = build_token_ends_line(text, L, &c0, &c1);
    auto cands = extract_intrinsic_candidates(sig, toks, cfg, &ends_line, nullptr, &text, &c0, &c1);
    assert(!cands.empty());
    const size_t ba = c0[static_cast<size_t>(cands[0].start_tok)];
    const size_t bb = c1[static_cast<size_t>(cands[0].end_tok - 1)];
    const std::string span_text = text.substr(ba, bb - ba);
    assert(span_text.find("R$ 450.000,00") != std::string::npos);
    assert(span_text.find("anterior.") == std::string::npos);
    std::printf("[PASS] test_left_expansion_preserves_monetary_literal (span=\"%s\")\n",
                span_text.c_str());
}

static std::string make_det_b64(size_t len) {
    static constexpr char kA[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string s;
    s.reserve(len);
    uint64_t x = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < len; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        s.push_back(kA[x % 64]);
    }
    return s;
}

static std::string make_det_hex(size_t len) {
    static constexpr char kH[] = "0123456789abcdef";
    std::string s;
    s.reserve(len);
    uint64_t x = 0xd1b54a32d192ed03ULL;
    for (size_t i = 0; i < len; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        s.push_back(kH[x % 16]);
    }
    return s;
}

#define CLS_CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

static void test_sha256_vectors() {
    CLS_CHECK(sha256_hex(reinterpret_cast<const uint8_t *>(""), 0, 8) == "e3b0c442");
    CLS_CHECK(sha256_hex(reinterpret_cast<const uint8_t *>("abc"), 3, 8) == "ba7816bf");
    CLS_CHECK(sha256_hex(reinterpret_cast<const uint8_t *>("abc"), 3, 64)
           == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    std::printf("[PASS] test_sha256_vectors\n");
}

static void test_noise_compactor_four_types() {
    const std::string data_uri = "data:image/png;base64," + make_det_b64(180) + "==";
    std::string pem = "-----BEGIN CERTIFICATE-----\n";
    for (int i = 0; i < 6; ++i) pem += make_det_b64(64) + "\n";
    pem += "-----END CERTIFICATE-----";
    const std::string raw_b64 = make_det_b64(240);

    std::string hexdump;
    for (int r = 0; r < 6; ++r) {
        char pfx[16];
        std::snprintf(pfx, sizeof(pfx), "%08x: ", r * 16);
        hexdump += pfx;
        for (int b = 0; b < 16; ++b) {
            hexdump += make_det_hex(2);
            if (b + 1 < 16) hexdump += ' ';
        }
        if (r + 1 < 6) hexdump += "\n";
    }
    const std::string inline_hex = make_det_hex(160);

    std::string min_json = "{\"bundle\":\"x\",\"items\":[";
    for (int i = 0; i < 20; ++i) {
        if (i > 0) min_json += ',';
        min_json += "{\"id\":\"" + make_det_hex(8) + "\",\"v\":" + std::to_string(100 + i) + "}";
    }
    min_json += "]}";

    std::string min_js = "const _f=(function(e,t){var r={";
    for (int i = 0; i < 18; ++i) {
        if (i > 0) min_js += ',';
        min_js += "k" + std::to_string(i) + ":\"" + make_det_hex(16) + "\"";
    }
    min_js += "};return Object.keys(r).map(function(x){return r[x]+e+t});});";

    std::string npm_lock =
        "    \"node_modules/demo\": {\n"
        "      \"version\": \"1.2.3\",\n"
        "      \"resolved\": \"https://registry.npmjs.org/demo/-/demo-1.2.3.tgz\",\n"
        "      \"integrity\": \"sha512-" + make_det_b64(86) + "==\",\n"
        "      \"license\": \"MIT\"\n"
        "    },";

    std::string cargo_lock =
        "[[package]]\n"
        "name = \"serde\"\n"
        "version = \"1.0.210\"\n"
        "source = \"registry+https://github.com/rust-lang/crates.io-index\"\n"
        "checksum = \"" + make_det_hex(64) + "\"";

    std::string doc =
        "Header line\n"
        "img=" + data_uri + "\n"
        + pem + "\n"
        "blob=" + raw_b64 + "\n"
        + hexdump + "\n"
        "pkt=" + inline_hex + "\n"
        + min_json + "\n"
        + min_js + "\n"
        + npm_lock + "\n"
        + cargo_lock + "\n"
        "Footer line\n";

    auto res = compact_ambient_noise(doc);
    CLS_CHECK(res.stats.blocks_by_type[static_cast<int>(NoiseKind::Base64)] == 3);
    CLS_CHECK(res.stats.blocks_by_type[static_cast<int>(NoiseKind::HexDump)] == 2);
    CLS_CHECK(res.stats.blocks_by_type[static_cast<int>(NoiseKind::MinifiedJson)] == 2);
    CLS_CHECK(res.stats.blocks_by_type[static_cast<int>(NoiseKind::Lockfile)] == 2);
    CLS_CHECK(res.stats.blocks_total == 9);
    CLS_CHECK(res.stats.output_bytes < res.stats.input_bytes / 2);

    // Verify exact marker format and SHA-256 hash over the exact replaced raw slice
    for (const auto & sp : res.stats.spans) {
        const std::string raw_slice = doc.substr(sp.start_byte, sp.end_byte - sp.start_byte);
        const std::string expected_h8 = sha256_hex(reinterpret_cast<const uint8_t *>(raw_slice.data()), raw_slice.size(), 8);
        CLS_CHECK(sp.sha256_8 == expected_h8);
        const std::string expected_marker = std::string("[noise_shed: ") + noise_kind_name(sp.kind)
            + " " + std::to_string(raw_slice.size()) + "B sha256=" + expected_h8 + "]";
        CLS_CHECK(sp.marker == expected_marker);
        CLS_CHECK(res.text.find(expected_marker) != std::string::npos);
    }
    CLS_CHECK(res.text.find("Header line") != std::string::npos);
    CLS_CHECK(res.text.find("Footer line") != std::string::npos);

    // Verify build_noise_marker_token_mask marks every byte inside markers and 0 bytes in Header/Footer.
    const int L = static_cast<int>(res.text.size());
    std::vector<size_t> c0(static_cast<size_t>(L)), c1(static_cast<size_t>(L));
    for (int i = 0; i < L; ++i) {
        c0[static_cast<size_t>(i)] = static_cast<size_t>(i);
        c1[static_cast<size_t>(i)] = static_cast<size_t>(i + 1);
    }
    auto mmask = build_noise_marker_token_mask(res.text, L, &c0, &c1);
    size_t marked_bytes = 0;
    for (uint8_t v : mmask) marked_bytes += v;
    CLS_CHECK(marked_bytes > 0);
    const size_t hdr = res.text.find("Header line");
    for (size_t i = hdr; i < hdr + 11; ++i) CLS_CHECK(mmask[i] == 0u);
    const size_t ftr = res.text.find("Footer line");
    for (size_t i = ftr; i < ftr + 11; ++i) CLS_CHECK(mmask[i] == 0u);
    size_t mp = 0;
    int mcount = 0;
    while ((mp = res.text.find("[noise_shed:", mp)) != std::string::npos) {
        const size_t me = res.text.find(']', mp);
        CLS_CHECK(me != std::string::npos);
        for (size_t i = mp; i <= me; ++i) CLS_CHECK(mmask[i] == 1u);
        ++mcount;
        mp = me + 1;
    }
    CLS_CHECK(mcount == 9);

    std::printf("[PASS] test_noise_compactor_four_types (blocks=%d, %zuB -> %zuB, marked=%zuB)\n",
                res.stats.blocks_total, res.stats.input_bytes, res.stats.output_bytes, marked_bytes);
}

static void test_noise_compactor_zero_false_positives() {
    const std::string clean =
        "<bos><|turn>user\n"
        "Contrato registrado em portugues: o limite maximo de responsabilidade e R$ 450.000,00.\n"
        "Key A: VAULT-K94X-7731-ZETA\n"
        "Key B: CONTR-VIS-8841-992X\n"
        "Key C: ORION-7419-KXV\n"
        "Cutover date: 2027-08-19\n"
        "Standalone SHA-256 digest: ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n"
        "int compute_sum(const std::vector<int> & values) {\n"
        "    int total = 0;\n"
        "    for (int v : values) { total += v; }\n"
        "    return total;\n"
        "}\n"
        "def verify_admin_token(token: str) -> bool:\n"
        "    return token.startswith(\"adm_\") and len(token) == 24\n"
        "<turn|>\n";

    auto res = compact_ambient_noise(clean);
    CLS_CHECK(res.stats.blocks_total == 0);
    CLS_CHECK(res.text == clean);
    std::printf("[PASS] test_noise_compactor_zero_false_positives (blocks=0, len=%zuB)\n", clean.size());
}

static void test_noise_compactor_preserves_embedded_facts() {
    const std::string f1 = "AUTH-KEY for Aurora Gateway is ORION-7419-KXV.";
    const std::string f2 = "CAPEX-LIMIT approved for Boreal Ledger equals R$ 450.000,00.";
    const std::string f3 = "CUTOVER-DATE scheduled for Cascade Broker is 2027-08-19.";
    const std::string f4 = "VAULT-K94X-7731-ZETA and CONTR-VIS-8841-992X remain valid.";

    std::string doc = f1 + "\n"
        + "data:image/png;base64," + make_det_b64(200) + "==\n"
        + f2 + "\n"
        + "pkt=" + make_det_hex(180) + "\n"
        + f3 + "\n"
        + "{\"a\":\"" + make_det_hex(40) + "\",\"b\":\"" + make_det_hex(40) + "\",\"c\":[";
    for (int i = 0; i < 24; ++i) {
        if (i > 0) doc += ',';
        doc += "{\"k\":\"" + make_det_hex(12) + "\"}";
    }
    doc += "]}\n" + f4 + "\n";

    auto res = compact_ambient_noise(doc);
    CLS_CHECK(res.stats.blocks_total == 3);
    CLS_CHECK(res.text.find(f1) != std::string::npos);
    CLS_CHECK(res.text.find(f2) != std::string::npos);
    CLS_CHECK(res.text.find(f3) != std::string::npos);
    CLS_CHECK(res.text.find(f4) != std::string::npos);
    std::printf("[PASS] test_noise_compactor_preserves_embedded_facts (4/4 intact, blocks=%d)\n",
                res.stats.blocks_total);
}

int main() {
    test_blake2b_vectors();
    test_spill_boundary();
    test_reduce_logits_math();
    test_skeleton_dedup();
    test_hippocampus_packing();
    test_balanced_span_expansion();
    test_newline_boundary_expansion();
    test_boilerplate_over_64_does_not_starve_needle();
    test_left_expansion_preserves_monetary_literal();
    test_sha256_vectors();
    test_noise_compactor_four_types();
    test_noise_compactor_zero_false_positives();
    test_noise_compactor_preserves_embedded_facts();
    std::printf("ALL 13 CLS-v2 C++ unit tests PASSED.\n");
    return 0;
}
