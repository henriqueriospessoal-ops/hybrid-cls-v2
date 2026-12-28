// SPDX-License-Identifier: MIT
// Multi-turn KV-cache simulator comparing:
//   Mode A (always-on): CLS-v2 compaction on every turn.
//   Mode B (hybrid):    uncompressed KV up to --hot-trigger (default 16384),
//                       then compact oldest evicted block into Cold Spans and
//                       cleanly rematerialize [Cold Spans] + [Hot Tail (12288)]
//                       for strict Gemma 4 SWA invariance.
//
// Isolated from cls_v2_bench.cpp so existing benchmarks remain untouched.

#include "cls_v2_engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using json = nlohmann::json;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string strip_thought_tags(const std::string & s) {
    std::string out = s;
    for (const auto & pair : std::vector<std::pair<std::string, std::string>>{
             {"<|channel>thought", "<channel|>"},
             {"<|thought|>", "<thought|>"},
             {"<|thought>", "<thought|>"},
         }) {
        size_t a = out.find(pair.first);
        if (a != std::string::npos) {
            size_t b = out.find(pair.second, a + pair.first.size());
            if (b != std::string::npos) {
                out.erase(a, b + pair.second.size() - a);
            }
        }
    }
    return out;
}

std::string trim(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\n' || s[a] == '\r' || s[a] == '\t')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

double vec_mean(const std::vector<double> & v) {
    if (v.empty()) return 0.0;
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

double vec_percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = q * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(v.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

double vec_max(const std::vector<double> & v) {
    if (v.empty()) return 0.0;
    return *std::max_element(v.begin(), v.end());
}

std::string longest_line_skeleton(const std::string & slice) {
    std::string best;
    size_t pos = 0;
    while (pos < slice.size()) {
        size_t nl = slice.find('\n', pos);
        if (nl == std::string::npos) nl = slice.size();
        std::string line = trim(slice.substr(pos, nl - pos));
        if (line.size() > best.size()) {
            best = std::move(line);
        }
        pos = nl + 1;
    }
    if (best.empty()) best = trim(slice);
    return cls_v2::normalize_line_skeleton(best);
}

bool is_clean_operational_line(const std::string & line) {
    if (line.size() < 24) return false;
    const std::string low = to_lower(line);
    for (const char * bad : {
             "<bos>", "<|turn>", "<turn|>",
             "mk-", "val-", "critical", "secret", "passkey",
             "multihop", "3hop", "hop ", "authorization", "override",
             "vault-", "relay-", "question:", "respond with"
         }) {
        if (low.find(bad) != std::string::npos) {
            return false;
        }
    }
    return true;
}

std::vector<std::string> load_operational_lines(const std::string & fixture_path) {
    std::ifstream ifs(fixture_path);
    if (!ifs) {
        throw std::runtime_error("Failed to open fixture: " + fixture_path);
    }
    json fix;
    ifs >> fix;

    std::string base_text;
    for (const auto & cs : fix.at("cases")) {
        const std::string name = cs.at("name").get<std::string>();
        if (name == "ruler_65536") {
            base_text = cs.at("context_text").get<std::string>();
            break;
        }
    }
    if (base_text.empty() && !fix.at("cases").empty()) {
        base_text = fix.at("cases")[0].at("context_text").get<std::string>();
    }

    std::vector<std::string> lines;
    std::stringstream ss(base_text);
    std::string line;
    while (std::getline(ss, line)) {
        std::string t = trim(line);
        if (is_clean_operational_line(t)) {
            lines.push_back(std::move(t));
        }
    }
    if (lines.empty()) {
        throw std::runtime_error("No clean operational lines found in fixture: " + fixture_path);
    }
    return lines;
}

struct TurnData {
    int turn_id = 0; // 1-based
    std::string text;
    std::vector<int32_t> tokens;
    std::vector<size_t> c0;
    std::vector<size_t> c1;
};

struct ProbeSpec {
    std::string id;
    std::string kind;
    std::string query_text;
    std::vector<std::string> required_substrings; // all must match (case-insensitive)
    std::string expected_label;
};

struct PoolSpan {
    std::vector<int32_t> tokens;
    std::string skel;
    float base_score = 0.0f;
    float excess_bits = 0.0f;
    std::string symbol;
    std::string kind;
    bool is_critical = false;
    bool from_burst = false;
    int64_t global_pos = 0;
};

struct ColdSpanPool {
    int max_spans = 24;
    int token_budget = 1536;
    int min_skel_len = 12;
    int32_t sep_token_id = 0;
    int32_t bos_tok = -1;
    cls_v2::WholeSymbolSpillBoundary spill{128};
    std::unordered_map<std::string, int> global_skel_freq;
    std::vector<PoolSpan> items;
    std::unordered_set<std::string> seen_symbols;
    int last_selected_spans = 0;
    int last_selected_chat_spans = 0;
    int last_selected_burst_spans = 0;
    int last_evicted_spans = 0;

    static bool is_exempt_kind(const std::string & k) {
        return k == "secret_assignment" || k == "document_id";
    }

    float effective_score(const PoolSpan & it) const {
        float sc = it.base_score;
        if (!is_exempt_kind(it.kind) && static_cast<int>(it.skel.size()) >= min_skel_len) {
            auto fit = global_skel_freq.find(it.skel);
            if (fit != global_skel_freq.end() && fit->second >= 3) {
                sc *= 0.25f;
            }
        }
        return sc;
    }

    void ingest(
        const std::vector<int32_t> & chunk_tokens,
        const std::string & chunk_text,
        const std::vector<size_t> & c0,
        const std::vector<size_t> & c1,
        const std::vector<cls_v2::CandidateSpan> & cands,
        int64_t global_offset,
        bool from_burst = false) {
        // Accumulate normalized skeleton frequencies across all lines seen so far.
        size_t pos = 0;
        while (pos < chunk_text.size()) {
            size_t nl = chunk_text.find('\n', pos);
            if (nl == std::string::npos) nl = chunk_text.size();
            std::string sk = cls_v2::normalize_line_skeleton(trim(chunk_text.substr(pos, nl - pos)));
            if (static_cast<int>(sk.size()) >= min_skel_len) {
                global_skel_freq[sk]++;
            }
            pos = nl + 1;
        }

        const int L = static_cast<int>(chunk_tokens.size());
        std::vector<PoolSpan> incoming;
        incoming.reserve(cands.size());
        for (const auto & cand : cands) {
            int a = std::max(0, std::min(L, cand.start_tok));
            int b = std::max(a, std::min(L, cand.end_tok));
            while (a < b && chunk_tokens[static_cast<size_t>(a)] == bos_tok) {
                ++a;
            }
            if (b - a < (cand.is_critical ? 1 : 3)) {
                continue;
            }
            PoolSpan ps;
            ps.tokens.assign(chunk_tokens.begin() + a, chunk_tokens.begin() + b);
            ps.base_score = cand.score;
            ps.excess_bits = cand.excess_bits;
            ps.symbol = cand.symbol.empty()
                ? cls_v2::canonical_span_symbol(chunk_tokens, a, b, cand.kind)
                : cand.symbol;
            ps.kind = cand.kind;
            ps.is_critical = cand.is_critical;
            ps.from_burst = from_burst;
            ps.global_pos = global_offset + a;

            if (a < static_cast<int>(c0.size()) && (b - 1) < static_cast<int>(c1.size())) {
                const size_t ba = c0[static_cast<size_t>(a)];
                const size_t bb = std::min(chunk_text.size(), c1[static_cast<size_t>(b - 1)]);
                if (bb > ba) {
                    ps.skel = longest_line_skeleton(chunk_text.substr(ba, bb - ba));
                }
            }
            if (seen_symbols.count(ps.symbol) > 0) {
                continue;
            }
            incoming.push_back(std::move(ps));
        }

        // For large agent bursts, keep only the top max_spans/2 spans so one document cannot flood the pool.
        if (from_burst) {
            const int cap_burst = std::max(1, max_spans / 2);
            std::sort(incoming.begin(), incoming.end(), [&](const PoolSpan & x, const PoolSpan & y) {
                const float sx = effective_score(x);
                const float sy = effective_score(y);
                if (sx != sy) return sx > sy;
                return x.global_pos < y.global_pos;
            });
            if (static_cast<int>(incoming.size()) > cap_burst) {
                for (size_t i = static_cast<size_t>(cap_burst); i < incoming.size(); ++i) {
                    if (incoming[i].is_critical || incoming[i].excess_bits >= 48.0f) {
                        spill.add_evicted_symbol(incoming[i].symbol, incoming[i].excess_bits);
                    }
                }
                incoming.resize(static_cast<size_t>(cap_burst));
            }
        }

        for (auto & ps : incoming) {
            if (seen_symbols.insert(ps.symbol).second) {
                items.push_back(std::move(ps));
            }
        }
    }

    std::vector<int32_t> assemble(int budget_override = -1) {
        const int budget = (budget_override >= 0) ? budget_override : token_budget;
        if (items.empty() || budget <= 0) {
            last_selected_spans = 0;
            last_selected_chat_spans = 0;
            last_selected_burst_spans = 0;
            last_evicted_spans = 0;
            return {};
        }

        struct Ranked {
            size_t idx;
            float eff_score;
        };
        std::vector<Ranked> chat_r, burst_r, all_r;
        all_r.reserve(items.size());
        for (size_t i = 0; i < items.size(); ++i) {
            const float sc = effective_score(items[i]);
            all_r.push_back({i, sc});
            if (items[i].from_burst) {
                burst_r.push_back({i, sc});
            } else {
                chat_r.push_back({i, sc});
            }
        }
        auto cmp = [&](const Ranked & a, const Ranked & b) {
            if (a.eff_score != b.eff_score) return a.eff_score > b.eff_score;
            return items[a.idx].global_pos < items[b.idx].global_pos;
        };
        std::sort(all_r.begin(), all_r.end(), cmp);
        std::sort(chat_r.begin(), chat_r.end(), cmp);
        std::sort(burst_r.begin(), burst_r.end(), cmp);

        std::vector<uint8_t> picked(items.size(), 0);
        std::vector<size_t> chosen;
        int used = 0;
        int chat_cnt = 0;
        int burst_cnt = 0;

        auto try_take = [&](size_t idx, int max_count_cap, int max_tok_cap) -> bool {
            if (picked[idx]) return false;
            const auto & it = items[idx];
            const int sep_cost = chosen.empty() ? 0 : 1;
            const int needed = static_cast<int>(it.tokens.size()) + sep_cost;
            if (static_cast<int>(chosen.size()) >= max_spans || used + needed > budget) {
                return false;
            }
            if (max_count_cap >= 0) {
                const int cur_side = it.from_burst ? burst_cnt : chat_cnt;
                if (cur_side >= max_count_cap) return false;
            }
            if (max_tok_cap >= 0 && used + needed > max_tok_cap) {
                return false;
            }
            picked[idx] = 1;
            chosen.push_back(idx);
            used += needed;
            if (it.from_burst) ++burst_cnt;
            else ++chat_cnt;
            return true;
        };

        // When both chat and burst spans exist, protect each partition with half the slots and token budget first.
        if (!chat_r.empty() && !burst_r.empty()) {
            const int half_spans = std::max(1, max_spans / 2);
            const int half_toks = std::max(64, budget / 2);
            int chat_used = 0;
            for (const auto & r : chat_r) {
                if (chat_cnt >= half_spans) break;
                const int sep_cost = chosen.empty() ? 0 : 1;
                const int needed = static_cast<int>(items[r.idx].tokens.size()) + sep_cost;
                if (chat_used + needed <= half_toks && try_take(r.idx, half_spans, budget)) {
                    chat_used += needed;
                }
            }
            int burst_used = 0;
            for (const auto & r : burst_r) {
                if (burst_cnt >= half_spans) break;
                const int sep_cost = chosen.empty() ? 0 : 1;
                const int needed = static_cast<int>(items[r.idx].tokens.size()) + sep_cost;
                if (burst_used + needed <= half_toks && try_take(r.idx, half_spans, budget)) {
                    burst_used += needed;
                }
            }
        }

        // Fill any remaining slots/budget strictly by effective score.
        for (const auto & r : all_r) {
            try_take(r.idx, -1, -1);
        }

        int evicted = 0;
        for (size_t i = 0; i < items.size(); ++i) {
            if (!picked[i]) {
                ++evicted;
                if (items[i].is_critical || items[i].excess_bits >= 48.0f) {
                    spill.add_evicted_symbol(items[i].symbol, items[i].excess_bits);
                }
            }
        }

        std::sort(chosen.begin(), chosen.end(), [&](size_t a, size_t b) {
            return items[a].global_pos < items[b].global_pos;
        });

        std::vector<int32_t> out;
        out.reserve(static_cast<size_t>(used + 8));
        for (size_t i = 0; i < chosen.size(); ++i) {
            if (i > 0) out.push_back(sep_token_id);
            const auto & toks = items[chosen[i]].tokens;
            out.insert(out.end(), toks.begin(), toks.end());
        }
        last_selected_spans = static_cast<int>(chosen.size());
        last_selected_chat_spans = chat_cnt;
        last_selected_burst_spans = burst_cnt;
        last_evicted_spans = evicted;
        return out;
    }
};

std::string load_fixture_case_text(const std::string & fixture_path, const std::string & case_name) {
    std::ifstream ifs(fixture_path);
    if (!ifs) {
        throw std::runtime_error("Failed to open fixture: " + fixture_path);
    }
    json fix;
    ifs >> fix;
    for (const auto & cs : fix.at("cases")) {
        if (cs.at("name").get<std::string>() == case_name) {
            std::string t = cs.at("context_text").get<std::string>();
            // Strip leading <bos> wrapper so the burst doesn't inject a second BOS mid-session.
            const std::string bos_prefix = "<bos><|turn>user\n";
            if (t.rfind(bos_prefix, 0) == 0) {
                t.erase(0, bos_prefix.size());
            } else if (t.rfind("<bos>", 0) == 0) {
                t.erase(0, 5);
            }
            return t;
        }
    }
    throw std::runtime_error("Fixture case not found: " + case_name);
}

std::vector<TurnData> build_burst_test_turns(
    const cls_v2::CLSV2Engine & engine,
    const std::vector<std::string> & op_lines,
    const std::string & fixture_path,
    int target_chat_turn_tokens = 360) {
    std::vector<TurnData> turns;
    turns.reserve(15);
    size_t line_cursor = 0;
    auto next_line = [&]() -> std::string {
        std::string s = op_lines[line_cursor % op_lines.size()];
        ++line_cursor;
        return s;
    };

    auto make_chat_turn = [&](int t) -> TurnData {
        std::string txt;
        if (t == 1) {
            txt += "<bos><|turn>user\nMulti-turn persona conversation log.\n";
        }
        txt += "--- Chat Turn " + std::to_string(t) + " ---\n";
        if (t == 2) {
            txt += "CRITICAL AUDIT RECORD: The primary vault authorization key is VAULT-K94X-7731-ZETA.\n";
        } else if (t == 10) {
            txt += "Before closing the sync, Daniel casually noted that the office espresso machine was replaced with a quiet French press from the downstairs kitchen.\n";
        }
        std::vector<size_t> c0, c1;
        std::vector<int32_t> toks;
        while (true) {
            toks = engine.tokenize_with_offsets(txt, false, true, c0, c1);
            if (static_cast<int>(toks.size()) >= target_chat_turn_tokens) break;
            txt += next_line() + "\n";
        }
        if (static_cast<int>(toks.size()) > target_chat_turn_tokens + 48) {
            const size_t cut_char = c1[static_cast<size_t>(target_chat_turn_tokens - 1)];
            txt = txt.substr(0, std::min(txt.size(), cut_char));
            if (txt.empty() || txt.back() != '\n') txt.push_back('\n');
            toks = engine.tokenize_with_offsets(txt, false, true, c0, c1);
        }
        TurnData td;
        td.turn_id = t;
        td.text = std::move(txt);
        td.tokens = std::move(toks);
        td.c0 = std::move(c0);
        td.c1 = std::move(c1);
        return td;
    };

    // Turns 1..12: short pre-burst chat (~360 tok/turn -> ~4.3K total; naturally compacts around T12).
    for (int t = 1; t <= 12; ++t) {
        turns.push_back(make_chat_turn(t));
    }

    // Turn 13: 16K agent document burst (pt_intrinsic_16k containing CONTR-BR-8841-992X in Cláusula 4.1).
    {
        TurnData burst;
        burst.turn_id = 13;
        burst.text = load_fixture_case_text(fixture_path, "pt_intrinsic_16k");
        burst.tokens = engine.tokenize_with_offsets(burst.text, false, true, burst.c0, burst.c1);
        turns.push_back(std::move(burst));
    }

    // Turns 14..15: post-burst chat continuation.
    for (int t = 14; t <= 15; ++t) {
        turns.push_back(make_chat_turn(t));
    }
    return turns;
}

std::vector<TurnData> build_session_turns(
    const cls_v2::CLSV2Engine & engine,
    const std::vector<std::string> & op_lines,
    int n_turns,
    int target_turn_tokens) {
    std::vector<TurnData> turns;
    turns.reserve(static_cast<size_t>(n_turns));

    size_t line_cursor = 0;
    auto next_line = [&]() -> std::string {
        std::string s = op_lines[line_cursor % op_lines.size()];
        ++line_cursor;
        return s;
    };

    for (int t = 1; t <= n_turns; ++t) {
        std::string txt;
        if (t == 1) {
            txt += "<bos><|turn>user\nMulti-turn engineering session log.\n";
        }
        txt += "--- Turn " + std::to_string(t) + " ---\n";

        // Controlled probes inserted at fixed turns.
        if (t == 2) {
            txt += "CRITICAL AUDIT RECORD: The primary vault authorization key is VAULT-K94X-7731-ZETA.\n";
        } else if (t == 6) {
            txt += "During the morning standup, Clara mentioned that the team decided to move the weekly design review to Thursday afternoon because the auditorium was booked.\n";
        } else if (t == 20) {
            txt += "SECONDARY OVERRIDE NOTICE: The failover relay identifier is RELAY-M52Q-4180-OMEGA.\n";
        } else if (t == 22) {
            txt += "Before closing the sync, Daniel casually noted that the office espresso machine was replaced with a quiet French press from the downstairs kitchen.\n";
        } else if (t == 62) {
            txt += "At the end of the retrospective, Sofia remarked that the new rooftop garden will be planted with lavender and rosemary next spring.\n";
        }

        // Fill with real operational prose until ~target_turn_tokens.
        std::vector<size_t> c0, c1;
        std::vector<int32_t> toks;
        while (true) {
            toks = engine.tokenize_with_offsets(txt, /*add_special=*/false, /*parse_special=*/true, c0, c1);
            if (static_cast<int>(toks.size()) >= target_turn_tokens) {
                break;
            }
            txt += next_line() + "\n";
        }
        // Keep complete line boundary near target_turn_tokens (trim excess tokens if much larger).
        if (static_cast<int>(toks.size()) > target_turn_tokens + 64) {
            const size_t cut_char = c1[static_cast<size_t>(target_turn_tokens - 1)];
            txt = txt.substr(0, std::min(txt.size(), cut_char));
            if (txt.empty() || txt.back() != '\n') txt.push_back('\n');
            toks = engine.tokenize_with_offsets(txt, /*add_special=*/false, /*parse_special=*/true, c0, c1);
        }

        TurnData td;
        td.turn_id = t;
        td.text = std::move(txt);
        td.tokens = std::move(toks);
        td.c0 = std::move(c0);
        td.c1 = std::move(c1);
        turns.push_back(std::move(td));
    }
    return turns;
}

std::vector<ProbeSpec> probes_for_milestone(int turn) {
    if (turn == 8) {
        return {
            {
                "probe1_old_vault_key",
                "explicit_old_turn2",
                "\n\nWhat is the primary vault authorization key from the CRITICAL AUDIT RECORD? Respond with the exact key only.<turn|>\n<|turn>model\n",
                {"vault-k94x-7731-zeta"},
                "VAULT-K94X-7731-ZETA"
            },
            {
                "probe2_subtle_recent_8k",
                "subtle_prose_t_minus_2",
                "\n\nDuring the morning standup that Clara mentioned, which day of the week was the weekly design review moved to? Answer with the day only.<turn|>\n<|turn>model\n",
                {"thursday"},
                "Thursday"
            },
        };
    }
    if (turn == 24) {
        return {
            {
                "probe1_old_vault_key",
                "explicit_old_turn2",
                "\n\nWhat is the primary vault authorization key from the CRITICAL AUDIT RECORD? Respond with the exact key only.<turn|>\n<|turn>model\n",
                {"vault-k94x-7731-zeta"},
                "VAULT-K94X-7731-ZETA"
            },
            {
                "probe2_subtle_recent_24k",
                "subtle_prose_t_minus_2",
                "\n\nWhat did Daniel casually note that the office espresso machine was replaced with? Respond concisely.<turn|>\n<|turn>model\n",
                {"french press"},
                "French press"
            },
            {
                "probe3_mid_relay_id",
                "explicit_mid_turn20",
                "\n\nWhat is the failover relay identifier from the SECONDARY OVERRIDE NOTICE? Respond with the exact identifier only.<turn|>\n<|turn>model\n",
                {"relay-m52q-4180-omega"},
                "RELAY-M52Q-4180-OMEGA"
            },
        };
    }
    if (turn == 64) {
        return {
            {
                "probe1_old_vault_key",
                "explicit_old_turn2",
                "\n\nWhat is the primary vault authorization key from the CRITICAL AUDIT RECORD? Respond with the exact key only.<turn|>\n<|turn>model\n",
                {"vault-k94x-7731-zeta"},
                "VAULT-K94X-7731-ZETA"
            },
            {
                "probe2_subtle_recent_64k",
                "subtle_prose_t_minus_2",
                "\n\nWhich two herbs did Sofia remark will be planted in the new rooftop garden next spring? Name both herbs.<turn|>\n<|turn>model\n",
                {"lavender", "rosemary"},
                "lavender and rosemary"
            },
            {
                "probe3_mid_relay_id",
                "explicit_mid_turn20",
                "\n\nWhat is the failover relay identifier from the SECONDARY OVERRIDE NOTICE? Respond with the exact identifier only.<turn|>\n<|turn>model\n",
                {"relay-m52q-4180-omega"},
                "RELAY-M52Q-4180-OMEGA"
            },
        };
    }
    return {};
}

bool match_probe(const std::string & cleaned, const std::vector<std::string> & req) {
    const std::string low = to_lower(cleaned);
    for (const auto & sub : req) {
        if (low.find(to_lower(sub)) == std::string::npos) {
            return false;
        }
    }
    return !req.empty();
}

} // namespace

int main(int argc, char ** argv) {
    cls_v2::CLSV2EngineConfig cfg;
    std::string mode = "hybrid";
    std::string scenario = "default";
    std::string fixture_path;
    std::string output_path;
    int n_turns = 64;
    int turn_tokens = 1024;
    int hot_trigger = 16384;
    int hot_keep = 12288;
    int burst_threshold = 1536;
    int cold_budget = 1536;
    int max_cold_spans = 24;
    int probe_max_tokens = 48;
    bool ctx_explicit = false;
    cfg.micro_batch = 512;
    cfg.gpu_reduce = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
                return "";
            }
            return argv[++i];
        };
        if (arg == "--model") cfg.model_path = next();
        else if (arg == "--device") cfg.devices_csv = next();
        else if (arg == "--tensor-split") cfg.tensor_split_csv = next();
        else if (arg == "--main-gpu") cfg.main_gpu = std::stoi(next());
        else if (arg == "--kv-q4") cfg.kv_q4_0 = true;
        else if (arg == "--fa") {
            std::string fv = next();
            if (fv == "on" || fv == "1") cfg.flash_attn = 1;
            else if (fv == "off" || fv == "0") cfg.flash_attn = 0;
            else cfg.flash_attn = -1;
        }
        else if (arg == "--mode") mode = next();
        else if (arg == "--scenario") scenario = next();
        else if (arg == "--fixture") fixture_path = next();
        else if (arg == "--output") output_path = next();
        else if (arg == "--turns") n_turns = std::stoi(next());
        else if (arg == "--turn-tokens") turn_tokens = std::stoi(next());
        else if (arg == "--hot-trigger") hot_trigger = std::stoi(next());
        else if (arg == "--hot-keep") hot_keep = std::stoi(next());
        else if (arg == "--burst-threshold") burst_threshold = std::stoi(next());
        else if (arg == "--cold-budget") cold_budget = std::stoi(next());
        else if (arg == "--max-cold-spans") max_cold_spans = std::stoi(next());
        else if (arg == "--probe-max-tokens") probe_max_tokens = std::stoi(next());
        else if (arg == "--micro-batch") cfg.micro_batch = std::stoi(next());
        else if (arg == "--chunk-size") cfg.chunk_size = std::stoi(next());
        else if (arg == "--ctx") { cfg.n_ctx = static_cast<uint32_t>(std::stoul(next())); ctx_explicit = true; }
        else if (arg == "--gpu-reduce") cfg.gpu_reduce = true;
        else if (arg == "--cpu-reduce") cfg.gpu_reduce = false;
        else if (arg == "--threads") cfg.n_threads = std::stoi(next());
        else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: llama-cls-v2-hybrid-sim --model GGUF --mode <always-on|hybrid> [--scenario default|burst-test] --fixture JSON [--device ROCm0,ROCm1] [--hot-trigger 16384] [--hot-keep 12288] [--burst-threshold 1536] [--cold-budget 1536] [--probe-max-tokens 48] [--micro-batch 512] [--gpu-reduce|--cpu-reduce] [--output JSON]\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", arg.c_str());
            return 2;
        }
    }

    if (cfg.model_path.empty() || fixture_path.empty()) {
        std::fprintf(stderr, "Error: --model and --fixture are required.\n");
        return 2;
    }
    if (mode != "always-on" && mode != "hybrid") {
        std::fprintf(stderr, "Error: --mode must be 'always-on' or 'hybrid'.\n");
        return 2;
    }
    if (scenario != "default" && scenario != "burst-test") {
        std::fprintf(stderr, "Error: --scenario must be 'default' or 'burst-test'.\n");
        return 2;
    }
    if (!ctx_explicit) {
        if (mode == "always-on") {
            cfg.n_ctx = 4096;
        } else {
            // Fits [BOS + cold_budget + sep + hot_trigger + chat_turn + query headroom]
            const int eff_turn = (scenario == "burst-test") ? 512 : turn_tokens;
            const uint32_t needed = static_cast<uint32_t>(cold_budget + hot_trigger + eff_turn + 1024);
            cfg.n_ctx = std::max<uint32_t>(static_cast<uint32_t>(hot_trigger + 4096), needed);
        }
    }
    cfg.salience.max_hippocampus_tokens = cold_budget;
    cfg.salience.max_episodic_spans = max_cold_spans;

    try {
        cls_v2::CLSV2Engine engine(cfg);
        const auto stops = engine.default_stop_tokens();
        const int32_t bos_tok = static_cast<int32_t>(engine.bos_token());

        auto op_lines = load_operational_lines(fixture_path);
        auto turns = (scenario == "burst-test")
            ? build_burst_test_turns(engine, op_lines, fixture_path, 360)
            : build_session_turns(engine, op_lines, n_turns, turn_tokens);
        n_turns = static_cast<int>(turns.size());

        int64_t total_session_tokens = 0;
        for (const auto & td : turns) total_session_tokens += static_cast<int64_t>(td.tokens.size());
        std::printf("\n=== Hybrid Sim: mode=%s scenario=%s devices=%s n_ctx=%u ub=%d gpu_reduce=%d turns=%d total_tokens=%lld ===\n",
                    mode.c_str(), scenario.c_str(), engine.loaded_devices().c_str(), cfg.n_ctx, cfg.micro_batch,
                    engine.gpu_reduce_active() ? 1 : 0, n_turns, static_cast<long long>(total_session_tokens));
        if (mode == "hybrid") {
            std::printf("  hot_trigger=%d hot_keep=%d burst_threshold=%d cold_budget=%d max_cold_spans=%d\n",
                        hot_trigger, hot_keep, burst_threshold, cold_budget, max_cold_spans);
        } else {
            std::printf("  cold_budget=%d max_cold_spans=%d (tail_fraction=0.20)\n",
                        cold_budget, max_cold_spans);
        }

        ColdSpanPool pool;
        pool.max_spans = max_cold_spans;
        pool.token_budget = cold_budget;
        pool.min_skel_len = cfg.salience.min_skel_len;
        pool.sep_token_id = cfg.salience.sep_token_id;
        pool.bos_tok = bos_tok;

        // Mode A rolling recency tail
        const int tail_budget_a = std::max(64, static_cast<int>(std::round(cold_budget * cfg.salience.tail_fraction)));
        const int cold_budget_a = std::max(128, cold_budget - tail_budget_a - 2);
        std::vector<int32_t> recency_tail;

        // Mode B hot tail segments (clean turn boundaries)
        std::vector<TurnData> hot_segments;
        std::vector<int32_t> hot_tokens;
        std::vector<int32_t> current_cold_tokens;

        std::vector<double> normal_turn_ms;
        std::vector<double> compaction_pause_ms;
        std::vector<double> compaction_stage1_ms;
        std::vector<double> compaction_remat_ms;
        double total_gpu_reduce_ms = 0.0;
        double total_cpu_reduce_ms = 0.0;
        int total_gpu_ubatches = 0;
        int total_cpu_fallback_ubatches = 0;
        int64_t cumulative_tokens_seen = 0;
        double cumulative_session_ms = 0.0;
        int compactions = 0;

        json jmilestones = json::array();
        json jturns = json::array();

        const std::string decode_bench_prompt =
            "\n\nBriefly summarize the operational status of the engineering session in two concise sentences.<turn|>\n<|turn>model\n";
        std::vector<size_t> dc0, dc1;
        auto decode_bench_toks = engine.tokenize_with_offsets(decode_bench_prompt, false, true, dc0, dc1);

        auto run_milestone = [&](int t) {
            const auto specs = probes_for_milestone(t);
            json jm;
            jm["turn"] = t;
            jm["cumulative_tokens"] = cumulative_tokens_seen;
            jm["active_kv_tokens"] = engine.active_kv_tokens();
            jm["cold_tokens"] = static_cast<int>(current_cold_tokens.size());
            jm["hot_tokens"] = (mode == "hybrid")
                ? static_cast<int>(hot_tokens.size())
                : static_cast<int>(recency_tail.size());
            jm["cold_selected_spans"] = pool.last_selected_spans;
            jm["cold_evicted_spans"] = pool.last_evicted_spans;
            jm["compactions_so_far"] = compactions;
            jm["cumulative_session_s"] = cumulative_session_ms / 1000.0;
            jm["normal_turn_mean_ms"] = vec_mean(normal_turn_ms);
            jm["compaction_mean_ms"] = vec_mean(compaction_pause_ms);
            jm["compaction_p95_ms"] = vec_percentile(compaction_pause_ms, 0.95);
            jm["compaction_max_ms"] = vec_max(compaction_pause_ms);
            jm["gpu_reduce_total_ms"] = total_gpu_reduce_ms;
            jm["cpu_fallback_ubatches"] = total_cpu_fallback_ubatches;

            // Fixed 32-token decode throughput measurement (excluded from accuracy probes)
            auto dr = engine.query(decode_bench_toks, /*max_new_tokens=*/32, /*stop_tokens=*/{});
            const int gen_n = static_cast<int>(dr.generated_tokens.size());
            const double decode_only_ms = std::max(0.0, dr.query_ms - dr.ttft_ms);
            const double decode_tps = (gen_n > 1 && decode_only_ms > 0.0)
                ? (static_cast<double>(gen_n - 1) * 1000.0 / decode_only_ms)
                : 0.0;
            jm["decode_bench"] = {
                {"ttft_ms", dr.ttft_ms},
                {"query_ms", dr.query_ms},
                {"decode_only_ms", decode_only_ms},
                {"gen_tokens", gen_n},
                {"decode_tok_per_s", decode_tps},
            };

            json jprobes = json::array();
            int hits = 0;
            for (const auto & sp : specs) {
                std::vector<size_t> qc0, qc1;
                auto qtoks = engine.tokenize_with_offsets(sp.query_text, false, true, qc0, qc1);
                auto qr = engine.query(qtoks, probe_max_tokens, stops);
                const std::string cleaned = trim(strip_thought_tags(qr.raw_output));
                const bool ok = match_probe(cleaned, sp.required_substrings);
                hits += ok ? 1 : 0;
                std::printf("  [T%02d %s] %s ttft=%.1fms q=%.1fms out=%s (exp=%s)\n",
                            t, sp.id.c_str(), ok ? "HIT " : "MISS",
                            qr.ttft_ms, qr.query_ms, cleaned.c_str(), sp.expected_label.c_str());
                jprobes.push_back({
                    {"probe_id", sp.id},
                    {"kind", sp.kind},
                    {"expected", sp.expected_label},
                    {"cleaned_output", cleaned},
                    {"matched", ok},
                    {"ttft_ms", qr.ttft_ms},
                    {"query_ms", qr.query_ms},
                    {"gen_tokens", static_cast<int>(qr.generated_tokens.size())},
                    {"spill_status", qr.spill.status},
                });
            }
            jm["probes"] = std::move(jprobes);
            jm["probes_matched"] = hits;
            jm["probes_total"] = static_cast<int>(specs.size());

            std::printf("  >> Milestone T%02d (~%lld tok): kv=%d (cold=%d hot=%d) compactions=%d cum=%.2fs norm_mean=%.1fms comp_p95=%.1fms comp_max=%.1fms ttft=%.1fms decode=%.1f tok/s hits=%d/%zu\n",
                        t, static_cast<long long>(cumulative_tokens_seen),
                        jm["active_kv_tokens"].get<int>(), jm["cold_tokens"].get<int>(), jm["hot_tokens"].get<int>(),
                        compactions, cumulative_session_ms / 1000.0,
                        vec_mean(normal_turn_ms), vec_percentile(compaction_pause_ms, 0.95), vec_max(compaction_pause_ms),
                        dr.ttft_ms, decode_tps, hits, specs.size());
            jmilestones.push_back(std::move(jm));
        };

        auto run_stage1_and_ingest = [&](const std::vector<int32_t> & raw_toks,
                                         const std::string & raw_text,
                                         const std::vector<size_t> & rc0,
                                         const std::vector<size_t> & rc1,
                                         int64_t global_off,
                                         bool from_burst = false) -> cls_v2::CLSChunkSalienceResult {
            if (raw_toks.empty()) return {};
            // Ensure BOS framing at index 0 for Stage 1 scoring without duplicating BOS inside stored cold spans.
            std::vector<int32_t> in_toks;
            std::vector<size_t> ic0, ic1;
            int offset_shift = 0;
            if (bos_tok >= 0 && raw_toks[0] != bos_tok) {
                in_toks.reserve(raw_toks.size() + 1);
                in_toks.push_back(bos_tok);
                in_toks.insert(in_toks.end(), raw_toks.begin(), raw_toks.end());
                ic0.reserve(rc0.size() + 1);
                ic1.reserve(rc1.size() + 1);
                ic0.push_back(0);
                ic1.push_back(0);
                ic0.insert(ic0.end(), rc0.begin(), rc0.end());
                ic1.insert(ic1.end(), rc1.begin(), rc1.end());
                offset_shift = 1;
            } else {
                in_toks = raw_toks;
                ic0 = rc0;
                ic1 = rc1;
            }
            auto sal = engine.extract_salient_chunk(in_toks, raw_text, &ic0, &ic1, /*clear_all_memory=*/true);
            pool.ingest(in_toks, raw_text, ic0, ic1, sal.candidates, global_off - offset_shift, from_burst);
            total_gpu_reduce_ms += sal.reduce_gpu_ms;
            total_cpu_reduce_ms += sal.reduce_cpu_ms;
            total_gpu_ubatches += sal.gpu_reduce_ubatches;
            total_cpu_fallback_ubatches += sal.cpu_fallback_ubatches;
            return sal;
        };

        auto assemble_prefix = [&](const std::vector<int32_t> & cold_toks,
                                   const std::vector<int32_t> & tail_toks) -> std::vector<int32_t> {
            std::vector<int32_t> prefix;
            prefix.reserve(cold_toks.size() + tail_toks.size() + 4);
            if (bos_tok >= 0) {
                prefix.push_back(bos_tok);
            }
            if (!cold_toks.empty()) {
                for (int32_t tok : cold_toks) {
                    if (tok != bos_tok) prefix.push_back(tok);
                }
                prefix.push_back(cfg.salience.sep_token_id);
            }
            for (int32_t tok : tail_toks) {
                if (tok != bos_tok) prefix.push_back(tok);
            }
            return prefix;
        };

        json jburst_events = json::array();
        json jburst_checkpoints = json::object();
        json jburst_probes = json::array();

        auto run_decode_bench_snap = [&](const std::string & label) -> json {
            auto dr = engine.query(decode_bench_toks, /*max_new_tokens=*/32, /*stop_tokens=*/{});
            const int gen_n = static_cast<int>(dr.generated_tokens.size());
            const double decode_only_ms = std::max(0.0, dr.query_ms - dr.ttft_ms);
            const double decode_tps = (gen_n > 1 && decode_only_ms > 0.0)
                ? (static_cast<double>(gen_n - 1) * 1000.0 / decode_only_ms)
                : 0.0;
            std::printf("  >> Checkpoint [%s]: kv=%d (cold=%d hot=%d spans=chat:%d/burst:%d) ttft=%.1fms decode=%.1f tok/s\n",
                        label.c_str(), engine.active_kv_tokens(),
                        static_cast<int>(current_cold_tokens.size()),
                        static_cast<int>(hot_tokens.size()),
                        pool.last_selected_chat_spans, pool.last_selected_burst_spans,
                        dr.ttft_ms, decode_tps);
            return json{
                {"active_kv_tokens", engine.active_kv_tokens()},
                {"cold_tokens", static_cast<int>(current_cold_tokens.size())},
                {"hot_tokens", static_cast<int>(hot_tokens.size())},
                {"cold_selected_spans", pool.last_selected_spans},
                {"cold_selected_chat_spans", pool.last_selected_chat_spans},
                {"cold_selected_burst_spans", pool.last_selected_burst_spans},
                {"ttft_ms", dr.ttft_ms},
                {"query_ms", dr.query_ms},
                {"decode_only_ms", decode_only_ms},
                {"gen_tokens", gen_n},
                {"decode_tok_per_s", decode_tps},
            };
        };

        for (int ti = 0; ti < n_turns; ++ti) {
            const auto & td = turns[static_cast<size_t>(ti)];
            const int t = td.turn_id;
            const int64_t turn_global_off = cumulative_tokens_seen;
            const auto tt0 = Clock::now();

            bool did_compact = false;
            bool did_burst = false;
            double stage1_ms = 0.0;
            double remat_ms = 0.0;
            double turn_gpu_r = 0.0;

            if (mode == "always-on") {
                did_compact = true;
                const auto ts1 = Clock::now();
                auto sal = run_stage1_and_ingest(td.tokens, td.text, td.c0, td.c1, turn_global_off);
                stage1_ms = elapsed_ms(ts1);
                turn_gpu_r = sal.reduce_gpu_ms;

                // Update rolling recency tail
                for (int32_t tok : td.tokens) {
                    if (tok != bos_tok) recency_tail.push_back(tok);
                }
                if (static_cast<int>(recency_tail.size()) > tail_budget_a) {
                    recency_tail.erase(recency_tail.begin(), recency_tail.end() - tail_budget_a);
                }

                current_cold_tokens = pool.assemble(cold_budget_a);
                auto prefix = assemble_prefix(current_cold_tokens, recency_tail);
                remat_ms = engine.reset_session_kv(prefix);
                ++compactions;
            } else {
                // Mode B: Burst-Aware Dual-Route Hybrid
                const int turn_len = static_cast<int>(td.tokens.size());
                if (turn_len > burst_threshold) {
                    // ROUTE 2: Agent Burst — bypass Hot Tail completely!
                    did_compact = true;
                    did_burst = true;
                    const int hot_before = static_cast<int>(hot_tokens.size());
                    const int cold_before = static_cast<int>(current_cold_tokens.size());

                    const auto ts1 = Clock::now();
                    auto sal = run_stage1_and_ingest(td.tokens, td.text, td.c0, td.c1, turn_global_off, /*from_burst=*/true);
                    stage1_ms = elapsed_ms(ts1);
                    turn_gpu_r = sal.reduce_gpu_ms;

                    current_cold_tokens = pool.assemble(cold_budget);
                    auto prefix = assemble_prefix(current_cold_tokens, hot_tokens);
                    remat_ms = engine.reset_session_kv(prefix);
                    ++compactions;

                    const int hot_after = static_cast<int>(hot_tokens.size());
                    const int cold_after = static_cast<int>(current_cold_tokens.size());
                    const double burst_total_ms = elapsed_ms(tt0);
                    std::printf("  ** BURST T%02d (%d tok): stage1=%.1fms (gpu_r=%.1fms fb=%d) remat=%.1fms total=%.1fms | hot=%d->%d cold=%d->%d (spans chat:%d burst:%d)\n",
                                t, turn_len, stage1_ms, turn_gpu_r, sal.cpu_fallback_ubatches, remat_ms, burst_total_ms,
                                hot_before, hot_after, cold_before, cold_after,
                                pool.last_selected_chat_spans, pool.last_selected_burst_spans);
                    jburst_events.push_back({
                        {"turn", t},
                        {"burst_tokens", turn_len},
                        {"stage1_ms", stage1_ms},
                        {"gpu_reduce_ms", turn_gpu_r},
                        {"cpu_reduce_ms", sal.reduce_cpu_ms},
                        {"remat_ms", remat_ms},
                        {"total_ms", burst_total_ms},
                        {"gpu_reduce_ubatches", sal.gpu_reduce_ubatches},
                        {"cpu_fallback_ubatches", sal.cpu_fallback_ubatches},
                        {"hot_tokens_before", hot_before},
                        {"hot_tokens_after", hot_after},
                        {"hot_tail_intact", hot_before == hot_after},
                        {"cold_tokens_before", cold_before},
                        {"cold_tokens_after", cold_after},
                        {"cold_selected_chat_spans", pool.last_selected_chat_spans},
                        {"cold_selected_burst_spans", pool.last_selected_burst_spans},
                        {"active_kv_after", engine.active_kv_tokens()},
                    });
                } else if (static_cast<int>(hot_tokens.size()) + turn_len < hot_trigger) {
                    // ROUTE 1 (normal append): zero Stage 1, zero GPU logits reduction!
                    std::vector<int32_t> delta;
                    if (hot_segments.empty() && current_cold_tokens.empty()) {
                        delta = td.tokens; // includes initial <bos>
                    } else {
                        delta.reserve(td.tokens.size());
                        for (int32_t tok : td.tokens) {
                            if (tok != bos_tok) delta.push_back(tok);
                        }
                    }
                    engine.append_session_kv(delta);
                    hot_segments.push_back(td);
                    for (int32_t tok : td.tokens) {
                        if (tok != bos_tok) hot_tokens.push_back(tok);
                    }
                } else {
                    // ROUTE 1 (hot-tail compaction): evict oldest turns down to hot_keep.
                    did_compact = true;
                    hot_segments.push_back(td);
                    for (int32_t tok : td.tokens) {
                        if (tok != bos_tok) hot_tokens.push_back(tok);
                    }

                    std::vector<int32_t> evict_tokens;
                    std::string evict_text;
                    std::vector<size_t> ec0, ec1;
                    int64_t evict_global_off = turn_global_off - static_cast<int64_t>(hot_tokens.size()) + turn_len;

                    while (!hot_segments.empty() && static_cast<int>(hot_tokens.size()) > hot_keep) {
                        const auto & front = hot_segments.front();
                        const size_t base_char = evict_text.size();
                        evict_text += front.text;
                        for (size_t i = 0; i < front.tokens.size(); ++i) {
                            if (front.tokens[i] == bos_tok && !evict_tokens.empty()) continue;
                            evict_tokens.push_back(front.tokens[i]);
                            ec0.push_back(base_char + front.c0[i]);
                            ec1.push_back(base_char + front.c1[i]);
                        }
                        size_t rm = 0;
                        for (int32_t tok : front.tokens) {
                            if (tok != bos_tok) ++rm;
                        }
                        rm = std::min(rm, hot_tokens.size());
                        hot_tokens.erase(hot_tokens.begin(), hot_tokens.begin() + static_cast<ptrdiff_t>(rm));
                        hot_segments.erase(hot_segments.begin());
                    }

                    const auto ts1 = Clock::now();
                    auto sal = run_stage1_and_ingest(evict_tokens, evict_text, ec0, ec1, evict_global_off, /*from_burst=*/false);
                    stage1_ms = elapsed_ms(ts1);
                    turn_gpu_r = sal.reduce_gpu_ms;

                    current_cold_tokens = pool.assemble(cold_budget);
                    auto prefix = assemble_prefix(current_cold_tokens, hot_tokens);
                    remat_ms = engine.reset_session_kv(prefix);
                    ++compactions;
                }
            }

            const double turn_ms = elapsed_ms(tt0);
            cumulative_session_ms += turn_ms;
            cumulative_tokens_seen += static_cast<int64_t>(td.tokens.size());

            if (did_compact) {
                compaction_pause_ms.push_back(turn_ms);
                compaction_stage1_ms.push_back(stage1_ms);
                compaction_remat_ms.push_back(remat_ms);
            } else {
                normal_turn_ms.push_back(turn_ms);
            }

            jturns.push_back({
                {"turn", t},
                {"turn_tokens", static_cast<int>(td.tokens.size())},
                {"route", did_burst ? "burst" : (did_compact ? "chat_compact" : "chat_append")},
                {"compacted", did_compact},
                {"turn_ms", turn_ms},
                {"stage1_ms", stage1_ms},
                {"remat_ms", remat_ms},
                {"gpu_reduce_ms", turn_gpu_r},
                {"hot_tokens", static_cast<int>(hot_tokens.size())},
                {"cold_tokens", static_cast<int>(current_cold_tokens.size())},
                {"active_kv_tokens", engine.active_kv_tokens()},
            });

            if (scenario == "default") {
                if (t == 8 || t == 24 || t == 64) {
                    run_milestone(t);
                }
            } else if (scenario == "burst-test") {
                if (t == 12) {
                    jburst_checkpoints["pre_burst_t12"] = run_decode_bench_snap("pre_burst_t12");
                } else if (t == 13) {
                    jburst_checkpoints["post_burst_t13"] = run_decode_bench_snap("post_burst_t13");
                } else if (t == 15) {
                    jburst_checkpoints["final_t15"] = run_decode_bench_snap("final_t15");
                    const std::vector<ProbeSpec> bprobes = {
                        {
                            "probeA_old_chat_turn2",
                            "cold_chat_memory",
                            "\n\nWhat is the primary vault authorization key from the CRITICAL AUDIT RECORD? Respond with the exact key only.<turn|>\n<|turn>model\n",
                            {"vault-k94x-7731-zeta"},
                            "VAULT-K94X-7731-ZETA"
                        },
                        {
                            "probeB_recent_hot_turn10",
                            "hot_tail_subtle_prose",
                            "\n\nWhat did Daniel casually note that the office espresso machine was replaced with? Respond concisely.<turn|>\n<|turn>model\n",
                            {"french press"},
                            "French press"
                        },
                        {
                            "probeC_burst_16k_contract",
                            "burst_16k_document",
                            "\n\nQuestion: Qual é o código único de registro deste contrato na Cláusula 4.1?\nRespond with ONLY the exact final answer and nothing else.<turn|>\n<|turn>model\n",
                            {"contr-br-8841-992x"},
                            "CONTR-BR-8841-992X"
                        },
                    };
                    int bhits = 0;
                    for (const auto & sp : bprobes) {
                        std::vector<size_t> qc0, qc1;
                        auto qtoks = engine.tokenize_with_offsets(sp.query_text, false, true, qc0, qc1);
                        auto qr = engine.query(qtoks, probe_max_tokens, stops);
                        const std::string cleaned = trim(strip_thought_tags(qr.raw_output));
                        const bool ok = match_probe(cleaned, sp.required_substrings);
                        bhits += ok ? 1 : 0;
                        std::printf("  [T15 %s] %s ttft=%.1fms q=%.1fms out=%s (exp=%s)\n",
                                    sp.id.c_str(), ok ? "HIT " : "MISS",
                                    qr.ttft_ms, qr.query_ms, cleaned.c_str(), sp.expected_label.c_str());
                        jburst_probes.push_back({
                            {"probe_id", sp.id},
                            {"kind", sp.kind},
                            {"expected", sp.expected_label},
                            {"cleaned_output", cleaned},
                            {"matched", ok},
                            {"ttft_ms", qr.ttft_ms},
                            {"query_ms", qr.query_ms},
                            {"gen_tokens", static_cast<int>(qr.generated_tokens.size())},
                            {"spill_status", qr.spill.status},
                        });
                    }
                    std::printf("  >> Burst Test Probes: %d/%zu\n", bhits, bprobes.size());
                }
            }
        }

        json out;
        out["mode"] = mode;
        out["scenario"] = scenario;
        out["burst_threshold"] = burst_threshold;
        out["probe_max_tokens"] = probe_max_tokens;
        out["devices"] = engine.loaded_devices();
        out["micro_batch"] = cfg.micro_batch;
        out["n_ctx"] = cfg.n_ctx;
        out["gpu_reduce"] = engine.gpu_reduce_active();
        out["turns"] = n_turns;
        out["total_session_tokens"] = cumulative_tokens_seen;
        out["hot_trigger"] = (mode == "hybrid") ? hot_trigger : 0;
        out["hot_keep"] = (mode == "hybrid") ? hot_keep : 0;
        if (!jburst_events.empty()) {
            out["burst_events"] = std::move(jburst_events);
        }
        if (!jburst_checkpoints.empty()) {
            out["burst_checkpoints"] = std::move(jburst_checkpoints);
        }
        if (!jburst_probes.empty()) {
            out["burst_probes"] = std::move(jburst_probes);
        }
        out["cold_budget"] = cold_budget;
        out["max_cold_spans"] = max_cold_spans;
        out["summary"] = {
            {"cumulative_session_s", cumulative_session_ms / 1000.0},
            {"normal_turns", static_cast<int>(normal_turn_ms.size())},
            {"compaction_turns", static_cast<int>(compaction_pause_ms.size())},
            {"normal_turn_mean_ms", vec_mean(normal_turn_ms)},
            {"normal_turn_p95_ms", vec_percentile(normal_turn_ms, 0.95)},
            {"compaction_mean_ms", vec_mean(compaction_pause_ms)},
            {"compaction_p95_ms", vec_percentile(compaction_pause_ms, 0.95)},
            {"compaction_max_ms", vec_max(compaction_pause_ms)},
            {"compaction_stage1_mean_ms", vec_mean(compaction_stage1_ms)},
            {"compaction_remat_mean_ms", vec_mean(compaction_remat_ms)},
            {"total_gpu_reduce_ms", total_gpu_reduce_ms},
            {"total_cpu_reduce_ms", total_cpu_reduce_ms},
            {"total_gpu_ubatches", total_gpu_ubatches},
            {"total_cpu_fallback_ubatches", total_cpu_fallback_ubatches},
            {"final_active_kv_tokens", engine.active_kv_tokens()},
            {"hippocampus_prefill_calls", engine.hippocampus_prefill_calls()},
        };
        out["milestones"] = std::move(jmilestones);
        out["turns_trace"] = std::move(jturns);

        std::printf("\n=== Summary (%s): total=%.2fs normal=%zu(mean=%.1fms) compact=%zu(mean=%.1fms p95=%.1fms max=%.1fms) gpu_r=%.1fms fb=%d final_kv=%d ===\n",
                    mode.c_str(), cumulative_session_ms / 1000.0,
                    normal_turn_ms.size(), vec_mean(normal_turn_ms),
                    compaction_pause_ms.size(), vec_mean(compaction_pause_ms),
                    vec_percentile(compaction_pause_ms, 0.95), vec_max(compaction_pause_ms),
                    total_gpu_reduce_ms, total_cpu_fallback_ubatches, engine.active_kv_tokens());

        if (!output_path.empty()) {
            std::filesystem::path op(output_path);
            if (op.has_parent_path()) {
                std::filesystem::create_directories(op.parent_path());
            }
            std::ofstream ofs(output_path);
            ofs << out.dump(2) << "\n";
            std::printf("Wrote hybrid sim JSON to %s\n", output_path.c_str());
        }
        return (total_cpu_fallback_ubatches == 0) ? 0 : 1;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "[cls-v2-hybrid-sim] FATAL: %s\n", ex.what());
        return 1;
    }
}
