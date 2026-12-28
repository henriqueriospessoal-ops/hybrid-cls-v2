// SPDX-License-Identifier: MIT
#include "cls_v2_engine.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string trim(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\n' || s[a] == '\r' || s[a] == '\t')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

std::string strip_thought(const std::string & s) {
    std::string out = s;
    const std::string a_tag = "<|channel>thought";
    const std::string b_tag = "<channel|>";
    size_t a = out.find(a_tag);
    if (a != std::string::npos) {
        size_t b = out.find(b_tag, a + a_tag.size());
        if (b != std::string::npos) {
            out.erase(a, b + b_tag.size() - a);
        }
    }
    return trim(out);
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

bool contains_ci(const std::string & hay, const std::string & needle) {
    return to_lower_ascii(hay).find(to_lower_ascii(needle)) != std::string::npos;
}

std::string collapse_ws(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    bool sp = false;
    for (char c : s) {
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            if (!sp && !out.empty()) {
                out.push_back(' ');
                sp = true;
            }
        } else {
            out.push_back(c);
            sp = false;
        }
    }
    return trim(out);
}

struct GenResult {
    std::vector<int32_t> tokens;
    std::string text;
    double ttft_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    double decode_tok_per_s = 0.0;
    int32_t first_tok = -1;
    float first_logit = 0.0f;
};

GenResult greedy_generate_from_logits(
    llama_context * ctx,
    const llama_vocab * vocab,
    int n_vocab,
    llama_seq_id seq_id,
    llama_pos start_pos,
    int max_new_tokens,
    const std::unordered_set<int32_t> & stops,
    const float * initial_logits,
    double pre_ttft_ms) {
    GenResult res;
    res.ttft_ms = pre_ttft_ms;
    const auto t0 = Clock::now();

    auto argmax = [&](const float * logits, float & out_val) -> int32_t {
        int32_t best = 0;
        float bv = logits[0];
        for (int v = 1; v < n_vocab; ++v) {
            if (logits[v] > bv) {
                bv = logits[v];
                best = v;
            }
        }
        out_val = bv;
        return best;
    };

    float bv = 0.0f;
    int32_t cur = argmax(initial_logits, bv);
    res.first_tok = cur;
    res.first_logit = bv;

    llama_batch batch = llama_batch_init(1, 0, 1);
    llama_pos pos = start_pos;
    const auto td0 = Clock::now();

    for (int step = 0; step < max_new_tokens; ++step) {
        if (llama_vocab_is_eog(vocab, static_cast<llama_token>(cur)) || stops.count(cur) > 0) {
            break;
        }
        res.tokens.push_back(cur);
        if (step + 1 >= max_new_tokens) {
            break;
        }
        batch.n_tokens = 1;
        batch.token[0] = static_cast<llama_token>(cur);
        batch.pos[0] = pos++;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = seq_id;
        batch.logits[0] = 1;
        if (llama_decode(ctx, batch) != 0) {
            llama_batch_free(batch);
            throw std::runtime_error("llama_decode failed during vision study greedy step");
        }
        const float * logits = llama_get_logits_ith(ctx, 0);
        cur = argmax(logits, bv);
    }
    llama_batch_free(batch);

    res.decode_ms = elapsed_ms(td0);
    res.total_ms = pre_ttft_ms + elapsed_ms(t0);
    const int gen_steps = std::max(0, static_cast<int>(res.tokens.size()) - 1);
    res.decode_tok_per_s = (gen_steps > 0 && res.decode_ms > 0.0)
        ? (static_cast<double>(gen_steps) * 1000.0 / res.decode_ms)
        : 0.0;
    return res;
}

// Evaluate tokenized mtmd chunks with separate timing for vision encode vs. LLM KV eval.
struct EvalMediaStats {
    size_t n_text_tokens = 0;
    size_t n_image_tokens = 0;
    size_t n_total_tokens = 0;
    double encode_ms = 0.0;
    double eval_ms = 0.0;
    double total_ms = 0.0;
    llama_pos new_n_past = 0;
};

EvalMediaStats eval_mtmd_chunks_timed(
    mtmd_context * mctx,
    llama_context * lctx,
    const mtmd_input_chunks * chunks,
    llama_pos n_past,
    llama_seq_id seq_id,
    int32_t n_batch,
    bool logits_last) {
    EvalMediaStats st;
    const auto t_all = Clock::now();
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    llama_pos cur_past = n_past;

    for (size_t i = 0; i < n_chunks; ++i) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
        const auto ctype = mtmd_input_chunk_get_type(ch);
        const bool is_last = (i + 1 == n_chunks);
        const size_t c_tok = mtmd_input_chunk_get_n_tokens(ch);

        if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            st.n_text_tokens += c_tok;
            const auto te0 = Clock::now();
            llama_pos np = cur_past;
            const int32_t rc = mtmd_helper_eval_chunk_single(
                mctx, lctx, ch, cur_past, seq_id, n_batch, logits_last && is_last, &np);
            if (rc != 0) {
                throw std::runtime_error("mtmd_helper_eval_chunk_single(text) failed rc=" + std::to_string(rc));
            }
            st.eval_ms += elapsed_ms(te0);
            cur_past = np;
        } else if (ctype == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            st.n_image_tokens += c_tok;
            const auto tenc0 = Clock::now();
            if (mtmd_encode_chunk(mctx, ch) != 0) {
                throw std::runtime_error("mtmd_encode_chunk failed");
            }
            st.encode_ms += elapsed_ms(tenc0);

            float * embd = mtmd_get_output_embd(mctx);
            const auto te0 = Clock::now();
            llama_pos np = cur_past;
            const int32_t rc = mtmd_helper_decode_image_chunk(
                mctx, lctx, ch, embd, cur_past, seq_id, n_batch, &np, nullptr, nullptr);
            if (rc != 0) {
                throw std::runtime_error("mtmd_helper_decode_image_chunk failed rc=" + std::to_string(rc));
            }
            st.eval_ms += elapsed_ms(te0);
            cur_past = np;
        } else {
            throw std::runtime_error("Unexpected mtmd chunk type: " + std::to_string(static_cast<int>(ctype)));
        }
    }

    st.n_total_tokens = st.n_text_tokens + st.n_image_tokens;
    st.new_n_past = cur_past;
    st.total_ms = elapsed_ms(t_all);
    return st;
}

mtmd_bitmap * load_bitmap_or_throw(const mtmd_context * mctx, const std::string & path) {
    mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    auto w = mtmd_helper_bitmap_init_from_file(mctx, path.c_str(), /*placeholder=*/false, opt);
    if (!w.bitmap) {
        throw std::runtime_error("Failed to load image bitmap: " + path);
    }
    return w.bitmap;
}

json run_single_image_bench(
    cls_v2::CLSV2Engine & engine,
    mtmd_context * mctx,
    const std::string & img_path,
    const std::string & label,
    const std::string & prompt,
    int n_batch,
    int max_new_tokens,
    const std::unordered_set<int32_t> & stops) {
    llama_context * lctx = engine.context();
    llama_memory_t mem = llama_get_memory(lctx);
    llama_memory_clear(mem, false);

    mtmd_bitmap * bmp = load_bitmap_or_throw(mctx, img_path);
    const std::string marker = mtmd_get_marker(mctx);
    const std::string full = "<bos><|turn>user\n" + marker + "\n" + prompt
        + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";

    mtmd_input_text itxt{};
    itxt.text = full.c_str();
    itxt.text_len = full.size();
    itxt.add_special = false;
    itxt.parse_special = true;

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bmps[1] = {bmp};
    if (mtmd_tokenize(mctx, chunks, &itxt, bmps, 1) != 0) {
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp);
        throw std::runtime_error("mtmd_tokenize failed for " + label);
    }

    auto est = eval_mtmd_chunks_timed(mctx, lctx, chunks, /*n_past=*/0, /*seq_id=*/0, n_batch, /*logits_last=*/true);
    const float * last_logits = llama_get_logits_ith(lctx, -1);
    auto gen = greedy_generate_from_logits(
        lctx, engine.vocab(), engine.vocab_size(), /*seq_id=*/0,
        est.new_n_past, max_new_tokens, stops, last_logits, est.total_ms);
    const std::string raw = engine.detokenize(gen.tokens);
    const std::string cleaned = strip_thought(raw);

    const uint32_t nx = mtmd_bitmap_get_nx(bmp);
    const uint32_t ny = mtmd_bitmap_get_ny(bmp);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);

    std::printf("  [Exp1 %s] img=%ux%u n_img_tok=%zu n_txt_tok=%zu encode=%.1fms eval=%.1fms ttft=%.1fms gen=%zu tok (%.1f tok/s)\n    out=%s\n",
                label.c_str(), nx, ny, est.n_image_tokens, est.n_text_tokens,
                est.encode_ms, est.eval_ms, gen.ttft_ms, gen.tokens.size(),
                gen.decode_tok_per_s, collapse_ws(cleaned).c_str());

    json j;
    j["label"] = label;
    j["width"] = nx;
    j["height"] = ny;
    j["n_image_tokens"] = est.n_image_tokens;
    j["n_text_tokens"] = est.n_text_tokens;
    j["n_total_tokens"] = est.n_total_tokens;
    j["encode_ms"] = est.encode_ms;
    j["eval_ms"] = est.eval_ms;
    j["ttft_ms"] = gen.ttft_ms;
    j["gen_tokens"] = gen.tokens.size();
    j["decode_ms"] = gen.decode_ms;
    j["decode_tok_per_s"] = gen.decode_tok_per_s;
    j["output"] = cleaned;
    return j;
}

std::string build_filler_text(int approx_chars, const std::string & tag) {
    std::string s;
    int i = 1;
    while (static_cast<int>(s.size()) < approx_chars) {
        s += tag + " " + std::to_string(i++)
          + ": rotina operacional de auditoria e telemetria padrao, verificacao de servicos internos nominal sem anomalias.\n";
    }
    return s;
}

json run_hot_tail_scaling(
    cls_v2::CLSV2Engine & engine,
    mtmd_context * mctx,
    const std::string & img_ui,
    const std::string & img_photo,
    int n_batch,
    const std::unordered_set<int32_t> & stops) {
    std::printf("\n=== Exp 2: Hot Tail Multi-Image Scaling (0 -> 3 images in KV, n_ctx=8192) ===\n");
    llama_context * lctx = engine.context();
    llama_memory_t mem = llama_get_memory(lctx);
    llama_memory_clear(mem, false);

    // Base text turn (~250 tokens)
    std::string base = "<bos><|turn>user\n" + build_filler_text(1050, "Nota") + "<turn|>\n<|turn>model\nRegistrado.<turn|>\n";
    std::vector<size_t> c0, c1;
    auto base_toks = engine.tokenize_with_offsets(base, false, true, c0, c1);
    engine.reset_session_kv(base_toks);
    llama_pos cur_pos = static_cast<llama_pos>(base_toks.size());

    auto probe_kv = [&](int n_imgs, llama_pos kv_used, double enc_ms, double ev_ms, size_t delta_kv) -> json {
        std::string q = "<|turn>user\nListe em uma frase curta tres topicos de monitoramento de servidores.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
        std::vector<size_t> qc0, qc1;
        auto qtoks = engine.tokenize_with_offsets(q, false, true, qc0, qc1);

        const auto tq0 = Clock::now();
        llama_memory_seq_rm(mem, 1, -1, -1);
        llama_memory_seq_cp(mem, 0, 1, -1, -1);

        llama_batch batch = llama_batch_init(static_cast<int32_t>(qtoks.size()), 0, 1);
        batch.n_tokens = static_cast<int32_t>(qtoks.size());
        for (size_t i = 0; i < qtoks.size(); ++i) {
            batch.token[i] = static_cast<llama_token>(qtoks[i]);
            batch.pos[i] = cur_pos + static_cast<llama_pos>(i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 1;
            batch.logits[i] = (i + 1 == qtoks.size()) ? 1 : 0;
        }
        if (llama_decode(lctx, batch) != 0) {
            llama_batch_free(batch);
            throw std::runtime_error("Exp2 probe llama_decode failed");
        }
        llama_batch_free(batch);
        const float * logits = llama_get_logits_ith(lctx, static_cast<int32_t>(qtoks.size()) - 1);
        const double ttft = elapsed_ms(tq0);
        auto gen = greedy_generate_from_logits(
            lctx, engine.vocab(), engine.vocab_size(), /*seq_id=*/1,
            cur_pos + static_cast<llama_pos>(qtoks.size()), 48, stops, logits, ttft);
        llama_memory_seq_rm(mem, 1, -1, -1);

        std::printf("  [Exp2 images=%d] kv_used=%d (delta=%zu) enc=%.1fms eval=%.1fms ttft=%.1fms decode=%.1f tok/s (gen=%zu)\n",
                    n_imgs, static_cast<int>(kv_used), delta_kv, enc_ms, ev_ms, gen.ttft_ms, gen.decode_tok_per_s, gen.tokens.size());

        json row;
        row["images_in_kv"] = n_imgs;
        row["kv_used_tokens"] = static_cast<int>(kv_used);
        row["delta_kv_tokens"] = delta_kv;
        row["encode_ms"] = enc_ms;
        row["eval_ms"] = ev_ms;
        row["ttft_ms"] = gen.ttft_ms;
        row["decode_tok_per_s"] = gen.decode_tok_per_s;
        row["gen_tokens"] = gen.tokens.size();
        return row;
    };

    json rows = json::array();
    rows.push_back(probe_kv(0, cur_pos, 0.0, 0.0, static_cast<size_t>(cur_pos)));

    const std::vector<std::string> seq_imgs = {img_ui, img_photo, img_ui};
    const std::string marker = mtmd_get_marker(mctx);
    for (size_t idx = 0; idx < seq_imgs.size(); ++idx) {
        mtmd_bitmap * bmp = load_bitmap_or_throw(mctx, seq_imgs[idx]);
        std::string turn = "<|turn>user\nImagem " + std::to_string(idx + 1) + ": " + marker
            + "\nRegistre esta imagem.<turn|>\n<|turn>model\nImagem recebida.<turn|>\n";
        mtmd_input_text itxt{turn.c_str(), turn.size(), false, true};
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const mtmd_bitmap * bmps[1] = {bmp};
        if (mtmd_tokenize(mctx, chunks, &itxt, bmps, 1) != 0) {
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bmp);
            throw std::runtime_error("Exp2 mtmd_tokenize failed");
        }
        auto est = eval_mtmd_chunks_timed(mctx, lctx, chunks, cur_pos, /*seq_id=*/0, n_batch, /*logits_last=*/false);
        const size_t delta = static_cast<size_t>(est.new_n_past - cur_pos);
        cur_pos = est.new_n_past;
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp);
        rows.push_back(probe_kv(static_cast<int>(idx + 1), cur_pos, est.encode_ms, est.eval_ms, delta));
    }

    return rows;
}

std::string query_prefix_decode(
    cls_v2::CLSV2Engine & engine,
    const std::string & query_str,
    int max_new_tokens,
    const std::vector<int32_t> & stop_vec,
    double & out_ttft_ms,
    double & out_decode_tps) {
    std::vector<size_t> qc0, qc1;
    auto qtoks = engine.tokenize_with_offsets(query_str, false, true, qc0, qc1);
    auto qr = engine.query(qtoks, max_new_tokens, stop_vec);
    out_ttft_ms = qr.ttft_ms;
    const double dec_ms = std::max(0.01, qr.query_ms - qr.ttft_ms);
    const int steps = std::max(0, static_cast<int>(qr.generated_tokens.size()) - 1);
    out_decode_tps = (steps > 0) ? (static_cast<double>(steps) * 1000.0 / dec_ms) : 0.0;
    return strip_thought(qr.raw_output);
}

json run_dehydration_strategies(
    cls_v2::CLSV2Engine & engine,
    const std::string & ui_summary,
    const std::string & photo_summary,
    size_t ui_img_tokens,
    size_t photo_img_tokens,
    const std::vector<int32_t> & stop_vec) {
    std::printf("\n=== Exp 3: Strategies A (On-Compaction Dehydration) & B (Immediate Visual Burst) ===\n");
    json out;

    const std::string anchor_ui = "[Memória Visual #1 — Tela de Auditoria]: " + collapse_ws(ui_summary) + "\n";
    const std::string anchor_photo = "[Memória Visual #2 — Foto]: " + collapse_ws(photo_summary) + "\n";
    std::vector<size_t> ac0, ac1;
    const auto anchor_ui_toks = engine.tokenize_with_offsets(anchor_ui, false, true, ac0, ac1);
    const auto anchor_photo_toks = engine.tokenize_with_offsets(anchor_photo, false, true, ac0, ac1);

    // Build shared recent hot tail (~1200 tokens) containing subtle low-surprise fact
    std::string hot_text = build_filler_text(2200, "ChatRecente")
        + "While watering the balcony plants this morning, I left a blue ceramic mug on the wooden railing next to the window.\n"
        + build_filler_text(2200, "ChatRecente");
    std::vector<size_t> hc0, hc1;
    auto hot_toks = engine.tokenize_with_offsets(hot_text, false, true, hc0, hc1);

    // Helper: pack selected top spans from extract_salient_chunk (up to 12 spans / 1024 tok)
    auto pack_spans = [&](const std::vector<int32_t> & src_toks,
                          const std::vector<cls_v2::CandidateSpan> & cands,
                          int max_spans,
                          int max_toks) -> std::vector<int32_t> {
        std::vector<cls_v2::CandidateSpan> sorted = cands;
        std::sort(sorted.begin(), sorted.end(), [](const auto & a, const auto & b) {
            if (a.score != b.score) return a.score > b.score;
            return a.start_tok < b.start_tok;
        });
        std::vector<std::pair<int, int>> picked;
        int used = 0;
        for (const auto & c : sorted) {
            if (static_cast<int>(picked.size()) >= max_spans) break;
            int a = std::max(0, std::min(static_cast<int>(src_toks.size()), c.start_tok));
            int b = std::max(a, std::min(static_cast<int>(src_toks.size()), c.end_tok));
            int len = b - a;
            if (len < 1 || used + len + 1 > max_toks) continue;
            picked.emplace_back(a, b);
            used += len + 1;
        }
        std::sort(picked.begin(), picked.end());
        std::vector<int32_t> packed;
        for (size_t i = 0; i < picked.size(); ++i) {
            if (i > 0) packed.push_back(107); // '\n'
            packed.insert(packed.end(), src_toks.begin() + picked[i].first, src_toks.begin() + picked[i].second);
        }
        return packed;
    };

    // --- Strategy A: Image 1 + ~3800 tok older chat dehydrated on compaction ---
    {
        std::string cold_text = "<bos><|turn>user\n" + build_filler_text(3500, "TurnoAntigo")
            + anchor_ui
            + build_filler_text(4000, "TurnoAntigo");
        std::vector<size_t> cc0, cc1;
        auto cold_toks = engine.tokenize_with_offsets(cold_text, false, true, cc0, cc1);
        auto res = engine.extract_salient_chunk(cold_toks, cold_text, &cc0, &cc1, /*clear_all_memory=*/true);
        auto cold_packed = pack_spans(cold_toks, res.candidates, 12, 1024);

        // Keep 2048-tok-ish hot tail + cold_packed
        std::vector<int32_t> prefix;
        prefix.push_back(engine.bos_token());
        prefix.insert(prefix.end(), cold_packed.begin(), cold_packed.end());
        prefix.push_back(107);
        prefix.insert(prefix.end(), hot_toks.begin(), hot_toks.end());
        double remat_ms = engine.reset_session_kv(prefix);

        double ttft = 0.0, dtps = 0.0;
        std::string ans_ui = query_prefix_decode(
            engine,
            "\n\nQuestion: Segundo a memoria visual registrada, qual e o codigo do contrato, o valor em reais e o codigo VAULT? Responda de forma objetiva.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
            64, stop_vec, ttft, dtps);

        const bool hit_contract = contains_ci(ans_ui, "CONTR-VIS-8841-992X");
        const bool hit_cap = contains_ci(ans_ui, "450.000,00") || contains_ci(ans_ui, "450000");
        const bool hit_vault = contains_ci(ans_ui, "VAULT-IMG-7391");

        std::printf("  [Exp3-A On-Compaction] img_tok=%zu -> anchor_tok=%zu (ratio=%.2fx) cold=%zu hot=%zu active_kv=%zu | gpu_r=%.2fms fb=%d remat=%.1fms ttft=%.1fms decode=%.1f tok/s | hits=%d/3\n    out=%s\n",
                    ui_img_tokens, anchor_ui_toks.size(),
                    anchor_ui_toks.empty() ? 0.0 : static_cast<double>(ui_img_tokens) / static_cast<double>(anchor_ui_toks.size()),
                    cold_packed.size(), hot_toks.size(), prefix.size(),
                    res.reduce_gpu_ms, res.cpu_fallback_ubatches, remat_ms, ttft, dtps,
                    (hit_contract ? 1 : 0) + (hit_cap ? 1 : 0) + (hit_vault ? 1 : 0),
                    collapse_ws(ans_ui).c_str());

        json ja;
        ja["visual_tokens_discarded"] = ui_img_tokens;
        ja["anchor_text_tokens"] = anchor_ui_toks.size();
        ja["compression_ratio"] = anchor_ui_toks.empty() ? 0.0 : static_cast<double>(ui_img_tokens) / static_cast<double>(anchor_ui_toks.size());
        ja["anchor_text"] = anchor_ui;
        ja["cold_packed_tokens"] = cold_packed.size();
        ja["hot_tokens"] = hot_toks.size();
        ja["active_kv_tokens"] = prefix.size();
        ja["gpu_reduce_ms"] = res.reduce_gpu_ms;
        ja["cpu_fallback_ubatches"] = res.cpu_fallback_ubatches;
        ja["remat_ms"] = remat_ms;
        ja["ttft_ms"] = ttft;
        ja["decode_tok_per_s"] = dtps;
        ja["recall_output"] = ans_ui;
        ja["hits"] = {
            {"contract_id", hit_contract},
            {"liability_cap", hit_cap},
            {"vault_code", hit_vault},
        };
        ja["matched"] = (hit_contract ? 1 : 0) + (hit_cap ? 1 : 0) + (hit_vault ? 1 : 0);
        ja["total"] = 3;
        out["strategy_a_dehydrate_on_compaction"] = ja;
    }

    // --- Strategy B: Immediate Visual Burst (2 images dehydrated into ColdSpanPool, Hot Tail untouched) ---
    {
        const size_t hot_before = hot_toks.size();
        std::string burst_text = "<bos><|turn>user\n" + build_filler_text(1800, "BurstLog")
            + anchor_ui + "\n" + anchor_photo + "\n" + build_filler_text(1800, "BurstLog");
        std::vector<size_t> bc0, bc1;
        auto burst_toks = engine.tokenize_with_offsets(burst_text, false, true, bc0, bc1);
        auto res = engine.extract_salient_chunk(burst_toks, burst_text, &bc0, &bc1, /*clear_all_memory=*/true);
        auto cold_packed = pack_spans(burst_toks, res.candidates, 12, 1024);

        std::vector<int32_t> prefix;
        prefix.push_back(engine.bos_token());
        prefix.insert(prefix.end(), cold_packed.begin(), cold_packed.end());
        prefix.push_back(107);
        prefix.insert(prefix.end(), hot_toks.begin(), hot_toks.end());
        double remat_ms = engine.reset_session_kv(prefix);
        const size_t hot_after = hot_toks.size();

        double ttft1 = 0.0, dtps1 = 0.0;
        std::string ans_vis = query_prefix_decode(
            engine,
            "\n\nQuestion: Qual e o codigo do contrato e o codigo VAULT registrados na Memoria Visual #1? Responda apenas os codigos.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
            48, stop_vec, ttft1, dtps1);
        double ttft2 = 0.0, dtps2 = 0.0;
        std::string ans_hot = query_prefix_decode(
            engine,
            "\n\nQuestion: What object did I leave on the wooden railing this morning?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
            48, stop_vec, ttft2, dtps2);

        const bool hit_contract = contains_ci(ans_vis, "CONTR-VIS-8841-992X");
        const bool hit_vault = contains_ci(ans_vis, "VAULT-IMG-7391");
        const bool hit_hot = contains_ci(ans_hot, "mug");

        std::printf("  [Exp3-B Visual Burst] 2_img_tok=%zu -> 2_anchor_tok=%zu (ratio=%.2fx) hot=%zu->%zu | gpu_r=%.2fms fb=%d remat=%.1fms ttft=%.1fms decode=%.1f tok/s | hits=%d/3\n    vis_out=%s\n    hot_out=%s\n",
                    ui_img_tokens + photo_img_tokens, anchor_ui_toks.size() + anchor_photo_toks.size(),
                    (anchor_ui_toks.size() + anchor_photo_toks.size()) == 0 ? 0.0
                        : static_cast<double>(ui_img_tokens + photo_img_tokens) / static_cast<double>(anchor_ui_toks.size() + anchor_photo_toks.size()),
                    hot_before, hot_after, res.reduce_gpu_ms, res.cpu_fallback_ubatches, remat_ms, ttft1, dtps1,
                    (hit_contract ? 1 : 0) + (hit_vault ? 1 : 0) + (hit_hot ? 1 : 0),
                    collapse_ws(ans_vis).c_str(), collapse_ws(ans_hot).c_str());

        json jb;
        jb["visual_tokens_discarded"] = ui_img_tokens + photo_img_tokens;
        jb["anchor_text_tokens"] = anchor_ui_toks.size() + anchor_photo_toks.size();
        jb["compression_ratio"] = (anchor_ui_toks.size() + anchor_photo_toks.size()) == 0 ? 0.0
            : static_cast<double>(ui_img_tokens + photo_img_tokens) / static_cast<double>(anchor_ui_toks.size() + anchor_photo_toks.size());
        jb["cold_packed_tokens"] = cold_packed.size();
        jb["hot_tokens_before"] = hot_before;
        jb["hot_tokens_after"] = hot_after;
        jb["hot_tail_intact"] = (hot_before == hot_after);
        jb["active_kv_tokens"] = prefix.size();
        jb["gpu_reduce_ms"] = res.reduce_gpu_ms;
        jb["cpu_fallback_ubatches"] = res.cpu_fallback_ubatches;
        jb["remat_ms"] = remat_ms;
        jb["ttft_ms"] = ttft1;
        jb["decode_tok_per_s"] = dtps1;
        jb["visual_recall_output"] = ans_vis;
        jb["hot_tail_recall_output"] = ans_hot;
        jb["hits"] = {
            {"contract_id", hit_contract},
            {"vault_code", hit_vault},
            {"hot_tail_mug", hit_hot},
        };
        jb["matched"] = (hit_contract ? 1 : 0) + (hit_vault ? 1 : 0) + (hit_hot ? 1 : 0);
        jb["total"] = 3;
        out["strategy_b_visual_burst_immediate"] = jb;
    }

    return out;
}

json run_swa_invariance_post_image(
    cls_v2::CLSV2Engine & engine,
    mtmd_context * mctx,
    const std::string & img_ui,
    int n_batch,
    const std::vector<int32_t> & stop_vec) {
    std::printf("\n=== Exp 4: SWA Invariance Post-Image (non-causal image turn -> clear -> remat) ===\n");
    std::string prefix_text = "<bos><|turn>user\n" + build_filler_text(900, "Log")
        + "CRITICAL RECORD: The relay pin is PIN-5820-OMEGA.\n"
        + build_filler_text(900, "Log");
    std::string q_text = "\n\nQuestion: What is the relay pin from CRITICAL RECORD? Exact code only.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
    std::vector<size_t> c0, c1, qc0, qc1;
    auto prefix_toks = engine.tokenize_with_offsets(prefix_text, false, true, c0, c1);
    auto q_toks = engine.tokenize_with_offsets(q_text, false, true, qc0, qc1);

    // 1. Reference before any image turn
    engine.reset_session_kv(prefix_toks);
    auto ref = engine.query(q_toks, 24, stop_vec);

    // 2. Real multimodal image turn (triggers non-causal attention toggle + image embeddings in KV)
    llama_context * lctx = engine.context();
    llama_memory_t mem = llama_get_memory(lctx);
    llama_memory_clear(mem, false);
    mtmd_bitmap * bmp = load_bitmap_or_throw(mctx, img_ui);
    const std::string marker = mtmd_get_marker(mctx);
    std::string mturn = "<bos><|turn>user\n" + marker + "\nDescribe this image briefly.<turn|>\n<|turn>model\n";
    mtmd_input_text itxt{mturn.c_str(), mturn.size(), false, true};
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bmps[1] = {bmp};
    if (mtmd_tokenize(mctx, chunks, &itxt, bmps, 1) != 0) {
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp);
        throw std::runtime_error("Exp4 mtmd_tokenize failed");
    }
    llama_pos np = 0;
    if (mtmd_helper_eval_chunks(mctx, lctx, chunks, 0, 0, n_batch, false, &np) != 0) {
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp);
        throw std::runtime_error("Exp4 mtmd_helper_eval_chunks failed");
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);

    // 3. Clear KV + rematerialize exact same deterministic prefix and re-query
    engine.reset_session_kv(prefix_toks);
    auto post = engine.query(q_toks, 24, stop_vec);

    const float diff = std::fabs(post.first_token_logit - ref.first_token_logit);
    const bool exact_match = (diff == 0.0f)
        && (post.first_token_id == ref.first_token_id)
        && (post.top8_checksum == ref.top8_checksum)
        && (post.generated_tokens == ref.generated_tokens);

    std::printf("  [Exp4 SWA Post-Image] ref_tok=%d (%.6f, %016llx) vs post_tok=%d (%.6f, %016llx) | max_logit_diff=%.8f invariance=%s\n    ref=%s | post=%s\n",
                ref.first_token_id, ref.first_token_logit, static_cast<unsigned long long>(ref.top8_checksum),
                post.first_token_id, post.first_token_logit, static_cast<unsigned long long>(post.top8_checksum),
                diff, exact_match ? "PASS" : "FAIL",
                strip_thought(ref.raw_output).c_str(), strip_thought(post.raw_output).c_str());

    json j;
    j["ref_first_token_id"] = ref.first_token_id;
    j["ref_first_token_logit"] = ref.first_token_logit;
    j["post_first_token_id"] = post.first_token_id;
    j["post_first_token_logit"] = post.first_token_logit;
    j["max_logit_diff"] = diff;
    j["top8_checksum_match"] = (post.top8_checksum == ref.top8_checksum);
    j["generated_tokens_match"] = (post.generated_tokens == ref.generated_tokens);
    j["invariance"] = exact_match ? "PASS" : "FAIL";
    j["ref_output"] = strip_thought(ref.raw_output);
    j["post_output"] = strip_thought(post.raw_output);
    return j;
}

} // namespace

int main(int argc, char ** argv) {
    cls_v2::CLSV2EngineConfig cfg;
    cfg.n_ctx = 8192;
    cfg.micro_batch = 512;
    cfg.chunk_size = 1024;
    cfg.gpu_reduce = true;

    std::string mmproj_path;
    std::string mmproj_dev_name = "ROCm1";
    std::string img_ui;
    std::string img_photo;
    std::string output_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--model") cfg.model_path = next();
        else if (arg == "--mmproj") mmproj_path = next();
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
        else if (arg == "--mmproj-device") mmproj_dev_name = next();
        else if (arg == "--ctx") cfg.n_ctx = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--micro-batch") cfg.micro_batch = std::stoi(next());
        else if (arg == "--image-ui") img_ui = next();
        else if (arg == "--image-photo") img_photo = next();
        else if (arg == "--output") output_path = next();
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", arg.c_str());
            return 2;
        }
    }

    if (cfg.model_path.empty() || mmproj_path.empty() || img_ui.empty() || img_photo.empty()) {
        std::fprintf(stderr, "Usage: llama-cls-v2-vision-study --model M --mmproj P --device D --mmproj-device MD --image-ui U --image-photo PH [--output J]\n");
        return 2;
    }

    try {
        cls_v2::CLSV2Engine engine(cfg);

        mtmd_context_params mparams = mtmd_context_params_default();
        mparams.use_gpu = true;
        mparams.device = ggml_backend_dev_by_name(mmproj_dev_name.c_str());
        mparams.print_timings = true;
        mparams.n_threads = cfg.n_threads;
        mparams.warmup = false;
        if (!mparams.device) {
            throw std::runtime_error("mmproj device not found: " + mmproj_dev_name);
        }

        const auto tm0 = Clock::now();
        mtmd_context * mctx = mtmd_init_from_file(mmproj_path.c_str(), engine.model(), mparams);
        if (!mctx) {
            throw std::runtime_error("mtmd_init_from_file failed for " + mmproj_path);
        }
        const double mmproj_load_ms = elapsed_ms(tm0);
        const bool has_vision = mtmd_support_vision(mctx);
        const bool has_audio = mtmd_support_audio(mctx);
        std::printf("[vision-study] Loaded mmproj on %s in %.1f ms (vision=%d, audio=%d, non_causal=%d, mrope=%d)\n",
                    mmproj_dev_name.c_str(), mmproj_load_ms, has_vision ? 1 : 0, has_audio ? 1 : 0,
                    mtmd_decode_use_non_causal(mctx, nullptr) ? 1 : 0, mtmd_decode_use_mrope(mctx) ? 1 : 0);

        const auto stop_vec = engine.default_stop_tokens();
        std::unordered_set<int32_t> stops(stop_vec.begin(), stop_vec.end());

        std::printf("\n=== Exp 1: Per-Image Vision Benchmark (ROCm) ===\n");
        json j_ui = run_single_image_bench(
            engine, mctx, img_ui, "ui_ocr",
            "Extraia em formato compacto e exato: o codigo do contrato (CONTR-...), o valor em reais (R$ ...), o status e o codigo VAULT visiveis nesta tela. Sem introducao.",
            cfg.micro_batch, 128, stops);
        j_ui["ocr_hits"] = {
            {"contract_id", contains_ci(j_ui["output"].get<std::string>(), "CONTR-VIS-8841-992X")},
            {"liability_cap", contains_ci(j_ui["output"].get<std::string>(), "450.000,00")},
            {"vault_code", contains_ci(j_ui["output"].get<std::string>(), "VAULT-IMG-7391")},
        };

        json j_photo = run_single_image_bench(
            engine, mctx, img_photo, "photo",
            "Descreva objetivamente o que aparece nesta imagem em 1 ou 2 frases curtas.",
            cfg.micro_batch, 96, stops);

        json j_scaling = run_hot_tail_scaling(engine, mctx, img_ui, img_photo, cfg.micro_batch, stops);

        json j_dehyd = run_dehydration_strategies(
            engine,
            j_ui["output"].get<std::string>(),
            j_photo["output"].get<std::string>(),
            j_ui["n_image_tokens"].get<size_t>(),
            j_photo["n_image_tokens"].get<size_t>(),
            stop_vec);

        json j_swa = run_swa_invariance_post_image(engine, mctx, img_ui, cfg.micro_batch, stop_vec);

        mtmd_free(mctx);

        json out;
        out["devices"] = cfg.devices_csv;
        out["mmproj_device"] = mmproj_dev_name;
        out["mmproj_load_ms"] = mmproj_load_ms;
        out["support_vision"] = has_vision;
        out["support_audio"] = has_audio;
        out["n_ctx"] = cfg.n_ctx;
        out["micro_batch"] = cfg.micro_batch;
        out["exp1_images"] = json::array({j_ui, j_photo});
        out["exp2_hot_tail_scaling"] = j_scaling;
        out["exp3_dehydration"] = j_dehyd;
        out["exp4_swa_post_image"] = j_swa;

        if (!output_path.empty()) {
            std::filesystem::path op(output_path);
            if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());
            std::ofstream ofs(output_path);
            ofs << out.dump(2) << "\n";
            std::printf("\nWrote vision study JSON to %s\n", output_path.c_str());
        }
        return 0;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "[vision-study] FATAL: %s\n", ex.what());
        return 1;
    }
}
