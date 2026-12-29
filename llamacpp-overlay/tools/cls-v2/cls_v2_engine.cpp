#include "cls_v2_engine.h"
#ifdef CLS_V2_HAS_HIP
#include "cls_v2_gpu_reduce.h"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace cls_v2 {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::vector<std::string> split_csv(const std::string & s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = 0;
        while (a < item.size() && item[a] == ' ') ++a;
        size_t b = item.size();
        while (b > a && item[b - 1] == ' ') --b;
        if (b > a) {
            out.push_back(item.substr(a, b - a));
        }
    }
    return out;
}

uint64_t hash_top8_logits(const float * logits, int n_vocab, int32_t & top1_id, float & top1_logit) {
    struct Entry {
        int32_t id;
        float val;
    };
    std::array<Entry, 8> top{};
    for (auto & e : top) {
        e = {-1, -std::numeric_limits<float>::infinity()};
    }
    float min_v = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < n_vocab; ++v) {
        const float val = logits[v];
        if (val > min_v) {
            int pos = 7;
            while (pos > 0 && val > top[static_cast<size_t>(pos - 1)].val) {
                top[static_cast<size_t>(pos)] = top[static_cast<size_t>(pos - 1)];
                --pos;
            }
            top[static_cast<size_t>(pos)] = {v, val};
            min_v = top[7].val;
        }
    }
    top1_id = top[0].id;
    top1_logit = top[0].val;

    // FNV-1a 64-bit checksum over top-8 (token_id, exact float bits)
    uint64_t h = 14695981039346656037ULL;
    for (const auto & e : top) {
        uint32_t id_bits = static_cast<uint32_t>(e.id);
        uint32_t val_bits = 0;
        std::memcpy(&val_bits, &e.val, sizeof(val_bits));
        for (uint32_t w : {id_bits, val_bits}) {
            for (int b = 0; b < 4; ++b) {
                h ^= static_cast<uint64_t>((w >> (b * 8)) & 0xffu);
                h *= 1099511628211ULL;
            }
        }
    }
    return h;
}

} // namespace

CLSV2Engine::CLSV2Engine(const CLSV2EngineConfig & cfg) : cfg_(cfg) {
    ggml_backend_load_all();

    // Resolve explicit backend devices if requested (e.g. "Vulkan0" or "Vulkan1,Vulkan0").
    if (!cfg_.devices_csv.empty()) {
        auto names = split_csv(cfg_.devices_csv);
        for (const auto & name : names) {
            ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
            if (!dev) {
                std::fprintf(stderr, "[cls-v2] Device '%s' not found. Available devices:\n", name.c_str());
                const size_t cnt = ggml_backend_dev_count();
                for (size_t i = 0; i < cnt; ++i) {
                    auto * d = ggml_backend_dev_get(i);
                    std::fprintf(stderr, "  - %s (%s)\n", ggml_backend_dev_name(d), ggml_backend_dev_description(d));
                }
                throw std::runtime_error("Requested device not found: " + name);
            }
            device_ptrs_.push_back(dev);
            if (!loaded_devices_.empty()) {
                loaded_devices_ += ",";
            }
            loaded_devices_ += name;
        }
        device_ptrs_.push_back(nullptr); // NULL-terminated array
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = cfg_.n_gpu_layers;
    mparams.load_mode = cfg_.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    std::vector<float> tensor_splits;
    if (!device_ptrs_.empty()) {
        const size_t n_devs = device_ptrs_.size() - 1;
        mparams.devices = device_ptrs_.data();
        mparams.split_mode = (n_devs >= 2) ? LLAMA_SPLIT_MODE_LAYER : LLAMA_SPLIT_MODE_NONE;
        mparams.main_gpu = cfg_.main_gpu;
        if (!cfg_.tensor_split_csv.empty() && n_devs >= 2) {
            auto parts = split_csv(cfg_.tensor_split_csv);
            for (const auto & p : parts) {
                tensor_splits.push_back(std::stof(p));
            }
            if (tensor_splits.size() == n_devs) {
                mparams.tensor_split = tensor_splits.data();
            } else {
                std::fprintf(stderr, "[cls-v2] Warning: tensor_split count (%zu) != device count (%zu); ignoring.\n",
                             tensor_splits.size(), n_devs);
            }
        }
    }

    model_ = llama_model_load_from_file(cfg_.model_path.c_str(), mparams);
    if (!model_) {
        throw std::runtime_error("Failed to load model: " + cfg_.model_path);
    }

    vocab_ = llama_model_get_vocab(model_);
    n_vocab_ = llama_vocab_n_tokens(vocab_);
    bos_tok_ = llama_vocab_bos(vocab_);

    const uint32_t ub = static_cast<uint32_t>(std::max(16, cfg_.micro_batch));
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = cfg_.n_ctx;
    cparams.n_batch = ub;
    cparams.n_ubatch = ub;
    cparams.n_outputs_max = ub;
    cparams.n_outputs_max_per_seq = ub;
    cparams.n_seq_max = 2;
    cparams.n_threads = cfg_.n_threads;
    cparams.n_threads_batch = cfg_.n_threads;
    if (cfg_.flash_attn == 1) {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    } else if (cfg_.flash_attn == 0) {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    } else {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    }
    if (cfg_.kv_q4_0) {
        cparams.type_k = GGML_TYPE_Q4_0;
        cparams.type_v = GGML_TYPE_Q4_0;
    }
    cparams.offload_kqv = true;
    cparams.swa_full = true;    // Required so SWA prefix stays intact across seq_cp
    cparams.kv_unified = true;  // Makes seq_cp(0 -> 1) zero-copy and bumps seq_count to 2

    ctx_ = llama_init_from_model(model_, cparams);
    if (!ctx_) {
        llama_model_free(model_);
        model_ = nullptr;
        throw std::runtime_error("Failed to create llama_context");
    }

    packed_.spill = WholeSymbolSpillBoundary(cfg_.bloom_bytes);
    packed_.token_capacity = cfg_.salience.max_hippocampus_tokens;

#ifdef CLS_V2_HAS_HIP
    if (cfg_.gpu_reduce && HipLogitsReducer::available()) {
        gpu_reducer_ = std::make_unique<HipLogitsReducer>();
    }
    const int gpu_reduce_flag = gpu_reducer_ ? 1 : 0;
#else
    const int gpu_reduce_flag = 0;
#endif

    const char * fa_str = (cfg_.flash_attn == 1) ? "on" : ((cfg_.flash_attn == 0) ? "off" : "auto");
    std::fprintf(stderr,
        "[cls-v2] Loaded model: n_vocab=%d bos=%d devices=%s split=%s main_gpu=%d n_ctx=%u ubatch=%u n_outputs_max=%u kv=%s fa=%s swa_full=1 kv_unified=1 gpu_reduce=%d\n",
        n_vocab_, static_cast<int>(bos_tok_), loaded_devices_.empty() ? "auto" : loaded_devices_.c_str(),
        cfg_.tensor_split_csv.empty() ? "auto" : cfg_.tensor_split_csv.c_str(),
        cfg_.main_gpu,
        cparams.n_ctx, cparams.n_ubatch, cparams.n_outputs_max,
        cfg_.kv_q4_0 ? "q4_0" : "f16", fa_str, gpu_reduce_flag);
}

CLSV2Engine::~CLSV2Engine() {
#ifdef CLS_V2_HAS_HIP
    if (ctx_) {
        llama_set_logits_dev_cb(ctx_, nullptr, nullptr);
    }
    gpu_reducer_.reset();
#endif
    if (ctx_) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (model_) {
        llama_model_free(model_);
        model_ = nullptr;
    }
}

bool CLSV2Engine::gpu_reduce_active() const {
#ifdef CLS_V2_HAS_HIP
    return gpu_reducer_ != nullptr;
#else
    return false;
#endif
}

std::vector<int32_t> CLSV2Engine::tokenize_with_offsets(
    const std::string & text,
    bool add_special,
    bool parse_special,
    std::vector<size_t> & out_char_starts,
    std::vector<size_t> & out_char_ends) const {
    out_char_starts.clear();
    out_char_ends.clear();
    if (text.empty()) {
        return {};
    }
    int32_t cap = static_cast<int32_t>(text.size()) + 16;
    std::vector<llama_token> toks(static_cast<size_t>(cap));
    int32_t n = llama_tokenize(vocab_, text.data(), static_cast<int32_t>(text.size()), toks.data(), cap, add_special, parse_special);
    if (n < 0) {
        cap = -n + 4;
        toks.resize(static_cast<size_t>(cap));
        n = llama_tokenize(vocab_, text.data(), static_cast<int32_t>(text.size()), toks.data(), cap, add_special, parse_special);
    }
    if (n < 0) {
        throw std::runtime_error("llama_tokenize failed");
    }
    toks.resize(static_cast<size_t>(n));

    // Piece-aligned byte offsets into `text` for exact skeleton deduplication
    out_char_starts.reserve(static_cast<size_t>(n));
    out_char_ends.reserve(static_cast<size_t>(n));
    size_t cursor = 0;
    char buf[512];
    for (int32_t i = 0; i < n; ++i) {
        int32_t pn = llama_token_to_piece(vocab_, toks[static_cast<size_t>(i)], buf, sizeof(buf), 0, true);
        if (pn < 0) {
            out_char_starts.push_back(cursor);
            out_char_ends.push_back(cursor);
            continue;
        }
        std::string piece(buf, static_cast<size_t>(pn));
        size_t pos = text.find(piece, cursor);
        if (pos != std::string::npos && pos <= cursor + 64) {
            out_char_starts.push_back(pos);
            out_char_ends.push_back(pos + piece.size());
            cursor = pos + piece.size();
        } else {
            out_char_starts.push_back(cursor);
            size_t adv = std::min(text.size() - cursor, piece.size());
            out_char_ends.push_back(cursor + adv);
            cursor += adv;
        }
    }

    std::vector<int32_t> res(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        res[static_cast<size_t>(i)] = static_cast<int32_t>(toks[static_cast<size_t>(i)]);
    }
    return res;
}

std::string CLSV2Engine::detokenize(const std::vector<int32_t> & tokens) const {
    std::string out;
    char buf[512];
    for (int32_t t : tokens) {
        int32_t n = llama_token_to_piece(vocab_, static_cast<llama_token>(t), buf, sizeof(buf), 0, false);
        if (n > 0) {
            out.append(buf, static_cast<size_t>(n));
        }
    }
    return out;
}

std::vector<int32_t> CLSV2Engine::default_stop_tokens() const {
    std::unordered_set<int32_t> stops;
    for (const char * sp : {"<turn|>", "<end_of_turn>", "<eos>"}) {
        llama_token tok[8];
        int32_t n = llama_tokenize(vocab_, sp, static_cast<int32_t>(std::strlen(sp)), tok, 8, false, true);
        if (n == 1) {
            stops.insert(static_cast<int32_t>(tok[0]));
        }
    }
    return std::vector<int32_t>(stops.begin(), stops.end());
}

void CLSV2Engine::run_stage1_chunked_on_seq(
    llama_seq_id seq_id,
    bool clear_all_memory,
    const std::vector<int32_t> & tokens,
    bool force_cpu_reduce,
    std::vector<PerTokenRawSalience> & out_raw,
    int & num_chunks,
    int & num_ubatches,
    int & num_logits_rows,
    double & reduce_cpu_ms,
    double & reduce_gpu_ms,
    int & gpu_reduce_ubatches,
    int & cpu_fallback_ubatches) {
    const int L = static_cast<int>(tokens.size());
    out_raw.assign(static_cast<size_t>(L), PerTokenRawSalience{});
    num_chunks = 0;
    num_ubatches = 0;
    num_logits_rows = 0;
    reduce_cpu_ms = 0.0;
    reduce_gpu_ms = 0.0;
    gpu_reduce_ubatches = 0;
    cpu_fallback_ubatches = 0;
    if (L == 0) {
        return;
    }

#ifdef CLS_V2_HAS_HIP
    const bool use_gpu_reduce = (!force_cpu_reduce && gpu_reducer_ != nullptr);
    struct DevCbGuard {
        llama_context * ctx;
        bool active;
        ~DevCbGuard() {
            if (active && ctx) {
                llama_set_logits_dev_cb(ctx, nullptr, nullptr);
            }
        }
    } cb_guard{ctx_, use_gpu_reduce};

    if (use_gpu_reduce) {
        llama_set_logits_dev_cb(ctx_, &hip_logits_dev_cb_trampoline, gpu_reducer_.get());
    }
#else
    (void) force_cpu_reduce;
    const bool use_gpu_reduce = false;
#endif

    const int chunk_size = std::max(16, cfg_.chunk_size);
    const int micro_batch = std::max(16, cfg_.micro_batch);
    int overlap = 32;
    if (L > chunk_size) {
        const int min_safe_ovl = (chunk_size >= 256) ? std::min(192, chunk_size / 4) : std::min(64, chunk_size / 4);
        overlap = std::min(std::max(overlap, min_safe_ovl), chunk_size / 2);
    } else {
        overlap = std::min(overlap, chunk_size / 2);
    }
    const int stride = std::max(1, chunk_size - overlap);

    const bool prepend_bos = (bos_tok_ != LLAMA_TOKEN_NULL && bos_tok_ >= 0 && tokens[0] == static_cast<int32_t>(bos_tok_));

    llama_memory_t mem = llama_get_memory(ctx_);
    llama_batch batch = llama_batch_init(micro_batch, 0, 1);

    std::vector<int32_t> chunk_in;
    std::vector<int32_t> row_targets;
    std::vector<int> row_global_dst;
    std::vector<float> flat_logits;
    std::vector<PerTokenRawSalience> row_sal;

    int pos = 0;
    while (pos < L) {
        const int c_start = (pos > 0) ? std::max(0, pos - overlap) : 0;
        const int c_end = (pos > 0) ? std::min(L, pos + stride) : std::min(L, chunk_size);
        const int c_len = c_end - c_start;
        const bool has_bos = (c_start > 0 && prepend_bos);
        const int bos_off = has_bos ? 1 : 0;
        const int write_start = std::max(pos, c_start + 1);

        chunk_in.clear();
        chunk_in.reserve(static_cast<size_t>(c_len + bos_off));
        if (has_bos) {
            chunk_in.push_back(static_cast<int32_t>(bos_tok_));
        }
        for (int i = c_start; i < c_end; ++i) {
            chunk_in.push_back(tokens[static_cast<size_t>(i)]);
        }

        if (clear_all_memory) {
            llama_memory_clear(mem, false);
        } else {
            llama_memory_seq_rm(mem, seq_id, -1, -1);
        }
        ++num_chunks;

        const int total_in = static_cast<int>(chunk_in.size());
        for (int off = 0; off < total_in; off += micro_batch) {
            const int n_tok = std::min(micro_batch, total_in - off);
            batch.n_tokens = n_tok;

            row_targets.clear();
            row_global_dst.clear();

            for (int j = 0; j < n_tok; ++j) {
                const int in_idx = off + j;
                batch.token[j] = static_cast<llama_token>(chunk_in[static_cast<size_t>(in_idx)]);
                batch.pos[j] = static_cast<llama_pos>(in_idx);
                batch.n_seq_id[j] = 1;
                batch.seq_id[j][0] = seq_id;

                // Logits at chunk_in[in_idx] predict next token target_global = c_start + (in_idx - bos_off) + 1.
                const int orig_local = in_idx - bos_off;
                bool want = false;
                if (orig_local >= 0 && orig_local < c_len - 1) {
                    const int target_global = c_start + orig_local + 1;
                    if (target_global >= write_start && target_global < c_end) {
                        want = true;
                        row_targets.push_back(tokens[static_cast<size_t>(target_global)]);
                        row_global_dst.push_back(target_global);
                    }
                }
                batch.logits[j] = want ? 1 : 0;
            }

            const int n_out = static_cast<int>(row_targets.size());
#ifdef CLS_V2_HAS_HIP
            if (use_gpu_reduce && n_out > 0) {
                gpu_reducer_->prepare(row_targets.data(), n_out, n_vocab_, cfg_.salience);
            }
#endif

            const int rc = llama_decode(ctx_, batch);
            if (rc != 0) {
                llama_batch_free(batch);
                throw std::runtime_error("llama_decode failed during Stage 1 chunk with code " + std::to_string(rc));
            }
            ++num_ubatches;

            if (n_out > 0) {
                row_sal.resize(static_cast<size_t>(n_out));
                bool got_gpu = false;
#ifdef CLS_V2_HAS_HIP
                if (use_gpu_reduce) {
                    double slice_gpu_ms = 0.0;
                    if (gpu_reducer_->finish(row_sal.data(), n_out, slice_gpu_ms)) {
                        reduce_gpu_ms += slice_gpu_ms;
                        ++gpu_reduce_ubatches;
                        got_gpu = true;
                    } else {
                        ++cpu_fallback_ubatches;
                    }
                }
#endif
                if (!got_gpu) {
                    // Ensure GPU forward + async D2H logits copy complete before timing CPU reduction
                    llama_synchronize(ctx_);
                    const auto tr0 = Clock::now();
                    // Check if output rows are contiguous inside llama.cpp buffer so we can reduce zero-copy!
                    int first_j = -1;
                    for (int j = 0; j < n_tok; ++j) {
                        if (batch.logits[j]) {
                            first_j = j;
                            break;
                        }
                    }
                    const float * base_ptr = llama_get_logits_ith(ctx_, first_j);
                    bool contiguous = (base_ptr != nullptr);
                    int out_idx = 0;
                    for (int j = 0; j < n_tok; ++j) {
                        if (batch.logits[j]) {
                            const float * p = llama_get_logits_ith(ctx_, j);
                            if (p != base_ptr + static_cast<size_t>(out_idx) * static_cast<size_t>(n_vocab_)) {
                                contiguous = false;
                                break;
                            }
                            ++out_idx;
                        }
                    }

                    if (contiguous) {
                        reduce_logits_microbatch(base_ptr, n_out, n_vocab_, row_targets.data(), row_sal.data(), cfg_.salience, cfg_.n_threads);
                    } else {
                        flat_logits.resize(static_cast<size_t>(n_out) * static_cast<size_t>(n_vocab_));
                        out_idx = 0;
                        for (int j = 0; j < n_tok; ++j) {
                            if (batch.logits[j]) {
                                const float * p = llama_get_logits_ith(ctx_, j);
                                std::memcpy(
                                    flat_logits.data() + static_cast<size_t>(out_idx) * static_cast<size_t>(n_vocab_),
                                    p,
                                    static_cast<size_t>(n_vocab_) * sizeof(float));
                                ++out_idx;
                            }
                        }
                        reduce_logits_microbatch(flat_logits.data(), n_out, n_vocab_, row_targets.data(), row_sal.data(), cfg_.salience, cfg_.n_threads);
                    }
                    reduce_cpu_ms += elapsed_ms(tr0);
                }

                for (int r = 0; r < n_out; ++r) {
                    out_raw[static_cast<size_t>(row_global_dst[static_cast<size_t>(r)])] = row_sal[static_cast<size_t>(r)];
                }
                num_logits_rows += n_out;
            }
        }

        if (c_end >= L) {
            break;
        }
        pos = c_end;
    }

    if (L > 1) {
        out_raw[0] = out_raw[1];
    }
    if (!clear_all_memory) {
        llama_memory_seq_rm(mem, seq_id, -1, -1);
    }
    llama_batch_free(batch);
}

CLSPrefillStats CLSV2Engine::prefill(
    const std::vector<int32_t> & tokens,
    const std::string & source_text,
    const std::vector<size_t> * tok_char_starts,
    const std::vector<size_t> * tok_char_ends) {
    const auto t0 = Clock::now();
    CLSPrefillStats stats;
    stats.context_tokens = static_cast<int>(tokens.size());

    std::vector<PerTokenRawSalience> raw;
    run_stage1_chunked_on_seq(
        /*seq_id=*/0,
        /*clear_all_memory=*/true,
        tokens,
        /*force_cpu_reduce=*/false,
        raw,
        stats.num_chunks,
        stats.num_micro_batches,
        stats.num_logits_rows,
        stats.reduce_cpu_ms,
        stats.reduce_gpu_ms,
        stats.gpu_reduce_ubatches,
        stats.cpu_fallback_ubatches);

    const auto tr1 = Clock::now();
    TokenSalienceSignals sig = build_salience_signals(raw, tokens, source_text, n_vocab_, cfg_.salience);
    stats.is_calibrated = sig.is_calibrated;
    stats.noise_shed_ratio = sig.noise_shed_ratio;

    std::vector<CandidateSpan> cands;
    if (sig.is_calibrated) {
        auto ends_line = build_token_ends_line(source_text, static_cast<int>(tokens.size()), tok_char_starts, tok_char_ends);
        auto is_bp = build_token_is_boilerplate_line(source_text, static_cast<int>(tokens.size()), tok_char_starts, tok_char_ends, cfg_.salience.min_skel_len, 3);
        cands = extract_intrinsic_candidates(
            sig, tokens, cfg_.salience,
            ends_line.empty() ? nullptr : &ends_line,
            is_bp.empty() ? nullptr : &is_bp,
            source_text.empty() ? nullptr : &source_text,
            tok_char_starts, tok_char_ends);
    }
    cands = demote_template_boilerplate(
        std::move(cands), source_text, tokens, tok_char_starts, tok_char_ends, cfg_.salience.min_skel_len, cfg_.salience.max_candidates);
    last_candidates_ = cands;

    packed_ = select_and_pack_hippocampus(tokens, cands, sig.is_noise, sig.noise_shed_ratio, cfg_.salience, cfg_.bloom_bytes);
    stats.reduce_cpu_ms += elapsed_ms(tr1);

    stats.retained_spans = packed_.retained_spans;
    stats.evicted_candidates = packed_.evicted_candidates;
    stats.evicted_symbols_tracked = packed_.evicted_symbols_tracked;
    stats.hippo_tokens = static_cast<int>(packed_.tokens.size());

    const SpillDecision sd = packed_.spill.evaluate();
    stats.spill_status = sd.status;
    stats.bloom_fill_ratio = sd.bloom_fill_ratio;

    stats.prefill_ms = elapsed_ms(t0);
    stats.prefill_tok_per_s = (stats.prefill_ms > 0.0)
        ? (static_cast<double>(stats.context_tokens) * 1000.0 / stats.prefill_ms)
        : 0.0;

    session_materialized_ = false;
    return stats;
}

bool CLSV2Engine::decode_sequence_batched(
    llama_seq_id seq_id,
    const std::vector<int32_t> & toks,
    llama_pos start_pos) {
    const int n = static_cast<int>(toks.size());
    if (n == 0) {
        return true;
    }
    const int micro_batch = std::max(16, cfg_.micro_batch);
    llama_batch batch = llama_batch_init(micro_batch, 0, 1);
    for (int off = 0; off < n; off += micro_batch) {
        const int m = std::min(micro_batch, n - off);
        batch.n_tokens = m;
        for (int j = 0; j < m; ++j) {
            batch.token[j] = static_cast<llama_token>(toks[static_cast<size_t>(off + j)]);
            batch.pos[j] = start_pos + off + j;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = seq_id;
            batch.logits[j] = 0;
        }
        const int rc = llama_decode(ctx_, batch);
        if (rc != 0) {
            llama_batch_free(batch);
            throw std::runtime_error("llama_decode failed in decode_sequence_batched rc=" + std::to_string(rc));
        }
    }
    llama_batch_free(batch);
    return true;
}

double CLSV2Engine::materialize_session() {
    const auto t0 = Clock::now();
    llama_memory_t mem = llama_get_memory(ctx_);
    llama_memory_clear(mem, false);
    if (!packed_.tokens.empty()) {
        decode_sequence_batched(/*seq_id=*/0, packed_.tokens, /*start_pos=*/0);
        ++hippo_prefill_calls_;
    }
    session_materialized_ = true;
    return elapsed_ms(t0);
}

CLSQueryResult CLSV2Engine::query(
    const std::vector<int32_t> & query_tokens,
    int max_new_tokens,
    const std::vector<int32_t> & stop_tokens,
    const std::vector<std::string> & query_symbols) {
    if (!session_materialized_) {
        materialize_session();
    }
    const auto t0 = Clock::now();
    CLSQueryResult res;
    res.spill = packed_.spill.evaluate(query_symbols);

    llama_memory_t mem = llama_get_memory(ctx_);
    // SWA-safe isolation: clear only seq_id=1, zero-copy clone seq_id=0 -> seq_id=1.
    // Because kv_unified=true, prefix cells have seq_count==2 so SWA NEVER evicts them!
    llama_memory_seq_rm(mem, 1, -1, -1);
    if (!packed_.tokens.empty()) {
        llama_memory_seq_cp(mem, 0, 1, -1, -1);
    }

    const llama_pos base_pos = static_cast<llama_pos>(packed_.tokens.size());
    const int Q = static_cast<int>(query_tokens.size());
    if (Q <= 0) {
        return res;
    }

    const int micro_batch = std::max(16, cfg_.micro_batch);
    llama_batch batch = llama_batch_init(micro_batch, 0, 1);

    // Feed query tokens into seq_id=1; request logits ONLY on the final token!
    for (int off = 0; off < Q; off += micro_batch) {
        const int m = std::min(micro_batch, Q - off);
        batch.n_tokens = m;
        for (int j = 0; j < m; ++j) {
            const int qi = off + j;
            batch.token[j] = static_cast<llama_token>(query_tokens[static_cast<size_t>(qi)]);
            batch.pos[j] = base_pos + qi;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 1;
            batch.logits[j] = (qi == Q - 1) ? 1 : 0;
        }
        const int rc = llama_decode(ctx_, batch);
        if (rc != 0) {
            llama_batch_free(batch);
            throw std::runtime_error("llama_decode failed during query prefill rc=" + std::to_string(rc));
        }
    }

    const int last_m = ((Q - 1) % micro_batch);
    const float * logits = llama_get_logits_ith(ctx_, last_m);
    res.top8_checksum = hash_top8_logits(logits, n_vocab_, res.first_token_id, res.first_token_logit);
    res.ttft_ms = elapsed_ms(t0);

    std::unordered_set<int32_t> stop_set(stop_tokens.begin(), stop_tokens.end());
    int32_t cur_tok = res.first_token_id;
    llama_pos cur_pos = base_pos + Q;

    for (int step = 0; step < max_new_tokens; ++step) {
        if (llama_vocab_is_eog(vocab_, static_cast<llama_token>(cur_tok)) || stop_set.count(cur_tok) > 0) {
            break;
        }
        res.generated_tokens.push_back(cur_tok);
        if (step + 1 >= max_new_tokens) {
            break;
        }
        batch.n_tokens = 1;
        batch.token[0] = static_cast<llama_token>(cur_tok);
        batch.pos[0] = cur_pos++;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 1;
        batch.logits[0] = 1;
        const int rc = llama_decode(ctx_, batch);
        if (rc != 0) {
            llama_batch_free(batch);
            throw std::runtime_error("llama_decode failed during greedy step rc=" + std::to_string(rc));
        }
        logits = llama_get_logits_ith(ctx_, 0);
        int32_t best_id = 0;
        float best_val = logits[0];
        for (int v = 1; v < n_vocab_; ++v) {
            if (logits[v] > best_val) {
                best_val = logits[v];
                best_id = v;
            }
        }
        cur_tok = best_id;
    }

    llama_batch_free(batch);
    // Clean up query sequence while keeping seq_id=0 untouched!
    llama_memory_seq_rm(mem, 1, -1, -1);

    res.raw_output = detokenize(res.generated_tokens);
    res.query_ms = elapsed_ms(t0);
    return res;
}

CLSUpdateDiffStats CLSV2Engine::update_diff(
    const std::vector<int32_t> & diff_tokens,
    const std::string & diff_text,
    const std::vector<size_t> * tok_char_starts,
    const std::vector<size_t> * tok_char_ends) {
    const auto t0 = Clock::now();
    CLSUpdateDiffStats st;
    st.diff_tokens = static_cast<int>(diff_tokens.size());

    // Run Stage 1 on seq_id=1 so seq_id=0 stays intact!
    std::vector<PerTokenRawSalience> raw;
    int nc = 0, nu = 0, nl = 0, gu = 0, cf = 0;
    double r_ms = 0.0, g_ms = 0.0;
    run_stage1_chunked_on_seq(
        /*seq_id=*/1,
        /*clear_all_memory=*/false,
        diff_tokens,
        /*force_cpu_reduce=*/false,
        raw,
        nc, nu, nl, r_ms, g_ms, gu, cf);

    TokenSalienceSignals sig = build_salience_signals(raw, diff_tokens, diff_text, n_vocab_, cfg_.salience);
    std::vector<CandidateSpan> cands;
    if (sig.is_calibrated) {
        auto ends_line = build_token_ends_line(diff_text, static_cast<int>(diff_tokens.size()), tok_char_starts, tok_char_ends);
        auto is_bp = build_token_is_boilerplate_line(diff_text, static_cast<int>(diff_tokens.size()), tok_char_starts, tok_char_ends, cfg_.salience.min_skel_len, 3);
        cands = extract_intrinsic_candidates(
            sig, diff_tokens, cfg_.salience,
            ends_line.empty() ? nullptr : &ends_line,
            is_bp.empty() ? nullptr : &is_bp,
            diff_text.empty() ? nullptr : &diff_text,
            tok_char_starts, tok_char_ends);
    }
    cands = demote_template_boilerplate(
        std::move(cands), diff_text, diff_tokens, tok_char_starts, tok_char_ends, cfg_.salience.min_skel_len, cfg_.salience.max_candidates);

    const auto prev_tokens = packed_.tokens;
    packed_ = merge_diff_pack_hippocampus(packed_, diff_tokens, cands, sig.is_noise, sig.noise_shed_ratio, cfg_.salience);
    st.hippo_tokens_after = static_cast<int>(packed_.tokens.size());

    // Check if new packed tokens are an exact append on top of prev_tokens
    const size_t n_prev = prev_tokens.size();
    const size_t n_new = packed_.tokens.size();
    if (n_new == n_prev && std::equal(prev_tokens.begin(), prev_tokens.end(), packed_.tokens.begin())) {
        st.kv_skipped_noise = true;
    } else if (session_materialized_ && n_new > n_prev
               && std::equal(prev_tokens.begin(), prev_tokens.end(), packed_.tokens.begin())) {
        std::vector<int32_t> tail(packed_.tokens.begin() + static_cast<ptrdiff_t>(n_prev), packed_.tokens.end());
        decode_sequence_batched(/*seq_id=*/0, tail, static_cast<llama_pos>(n_prev));
        st.kv_appended_only = true;
    } else {
        llama_memory_t mem = llama_get_memory(ctx_);
        llama_memory_seq_rm(mem, 0, -1, -1);
        if (!packed_.tokens.empty()) {
            decode_sequence_batched(/*seq_id=*/0, packed_.tokens, /*start_pos=*/0);
            ++hippo_prefill_calls_;
        }
        session_materialized_ = true;
        st.kv_rematerialized = true;
    }

    st.update_diff_ms = elapsed_ms(t0);
    return st;
}

CLSParityReport CLSV2Engine::run_gpu_cpu_parity_check(const std::vector<int32_t> & tokens, double tol) {
    CLSParityReport rep;
#ifndef CLS_V2_HAS_HIP
    (void) tokens;
    (void) tol;
    std::fprintf(stderr, "[cls-v2] Parity check requires HIP GPU reducer to be built (CLS_V2_HAS_HIP).\n");
    return rep;
#else
    if (!gpu_reducer_) {
        std::fprintf(stderr, "[cls-v2] Parity check requires HIP GPU reducer to be active.\n");
        return rep;
    }

    std::vector<PerTokenRawSalience> raw_cpu, raw_gpu;
    int nc_c = 0, nu_c = 0, nl_c = 0, gu_c = 0, cf_c = 0;
    double cpu_r_ms = 0.0, gpu_r_ms_unused = 0.0;

    const auto tc0 = Clock::now();
    run_stage1_chunked_on_seq(
        /*seq_id=*/0, /*clear_all_memory=*/true, tokens, /*force_cpu_reduce=*/true,
        raw_cpu, nc_c, nu_c, nl_c, cpu_r_ms, gpu_r_ms_unused, gu_c, cf_c);
    rep.cpu_total_ms = elapsed_ms(tc0);
    rep.cpu_reduce_ms = cpu_r_ms;

    int nc_g = 0, nu_g = 0, nl_g = 0;
    double cpu_r_ms_unused = 0.0, gpu_r_ms = 0.0;
    const auto tg0 = Clock::now();
    run_stage1_chunked_on_seq(
        /*seq_id=*/0, /*clear_all_memory=*/true, tokens, /*force_cpu_reduce=*/false,
        raw_gpu, nc_g, nu_g, nl_g, cpu_r_ms_unused, gpu_r_ms, rep.gpu_reduce_ubatches, rep.cpu_fallback_ubatches);
    rep.gpu_total_ms = elapsed_ms(tg0);
    rep.gpu_reduce_ms = gpu_r_ms;
    rep.num_rows = nl_g;

    const size_t n = std::min(raw_cpu.size(), raw_gpu.size());
    int printed = 0;
    int mismatch_rows = 0;
    for (size_t i = 0; i < n; ++i) {
        const PerTokenRawSalience & c = raw_cpu[i];
        const PerTokenRawSalience & g = raw_gpu[i];
        const double diffs[8] = {
            std::fabs(static_cast<double>(g.surprisal_bits)      - static_cast<double>(c.surprisal_bits)),
            std::fabs(static_cast<double>(g.entropy_bits)        - static_cast<double>(c.entropy_bits)),
            std::fabs(static_cast<double>(g.top2_mass)           - static_cast<double>(c.top2_mass)),
            std::fabs(static_cast<double>(g.topk_mass)           - static_cast<double>(c.topk_mass)),
            std::fabs(static_cast<double>(g.bimodal_fork)        - static_cast<double>(c.bimodal_fork)),
            std::fabs(static_cast<double>(g.oligomodal_fork)     - static_cast<double>(c.oligomodal_fork)),
            std::fabs(static_cast<double>(g.raw_fork_score)      - static_cast<double>(c.raw_fork_score)),
            std::fabs(static_cast<double>(g.raw_violation_ratio) - static_cast<double>(c.raw_violation_ratio)),
        };
        double row_max = 0.0;
        for (int f = 0; f < 8; ++f) {
            if (diffs[f] > row_max) row_max = diffs[f];
            if (diffs[f] > rep.max_abs_diff[f]) {
                rep.max_abs_diff[f] = diffs[f];
            }
            if (diffs[f] > rep.overall_max_abs_diff) {
                rep.overall_max_abs_diff = diffs[f];
            }
        }
        if (row_max >= tol) {
            ++mismatch_rows;
            if (printed < 10) {
                std::fprintf(stderr,
                    "[parity-diff] row=%zu cpu=(s=%.6f e=%.6f m2=%.6f mk=%.6f fbi=%.6f fol=%.6f fk=%.6f vr=%.6f) "
                    "gpu=(s=%.6f e=%.6f m2=%.6f mk=%.6f fbi=%.6f fol=%.6f fk=%.6f vr=%.6f)\n",
                    i,
                    c.surprisal_bits, c.entropy_bits, c.top2_mass, c.topk_mass, c.bimodal_fork, c.oligomodal_fork, c.raw_fork_score, c.raw_violation_ratio,
                    g.surprisal_bits, g.entropy_bits, g.top2_mass, g.topk_mass, g.bimodal_fork, g.oligomodal_fork, g.raw_fork_score, g.raw_violation_ratio);
                ++printed;
            }
        }
    }
    std::fprintf(stderr, "[parity-diff] mismatch_rows=%d / %zu\n", mismatch_rows, n);

    rep.passed = (rep.num_rows > 0)
        && (rep.gpu_reduce_ubatches > 0)
        && (rep.cpu_fallback_ubatches == 0)
        && (rep.overall_max_abs_diff < tol);
    return rep;
#endif
}

CLSChunkSalienceResult CLSV2Engine::extract_salient_chunk(
    const std::vector<int32_t> & tokens,
    const std::string & source_text,
    const std::vector<size_t> * tok_char_starts,
    const std::vector<size_t> * tok_char_ends,
    bool clear_all_memory) {
    CLSChunkSalienceResult res;
    if (tokens.empty()) {
        return res;
    }

    std::vector<PerTokenRawSalience> raw;
    int num_logits_rows = 0;
    run_stage1_chunked_on_seq(
        /*seq_id=*/clear_all_memory ? 0 : 1,
        /*clear_all_memory=*/clear_all_memory,
        tokens,
        /*force_cpu_reduce=*/false,
        raw,
        res.num_chunks,
        res.num_micro_batches,
        num_logits_rows,
        res.reduce_cpu_ms,
        res.reduce_gpu_ms,
        res.gpu_reduce_ubatches,
        res.cpu_fallback_ubatches);

    const auto tr1 = Clock::now();
    TokenSalienceSignals sig = build_salience_signals(raw, tokens, source_text, n_vocab_, cfg_.salience);
    res.is_calibrated = sig.is_calibrated;
    res.noise_shed_ratio = sig.noise_shed_ratio;

    if (sig.is_calibrated) {
        auto ends_line = build_token_ends_line(source_text, static_cast<int>(tokens.size()), tok_char_starts, tok_char_ends);
        auto is_bp = build_token_is_boilerplate_line(source_text, static_cast<int>(tokens.size()), tok_char_starts, tok_char_ends, cfg_.salience.min_skel_len, 3);
        res.candidates = extract_intrinsic_candidates(
            sig, tokens, cfg_.salience,
            ends_line.empty() ? nullptr : &ends_line,
            is_bp.empty() ? nullptr : &is_bp,
            source_text.empty() ? nullptr : &source_text,
            tok_char_starts, tok_char_ends);
    }
    res.is_noise = std::move(sig.is_noise);
    res.candidates = demote_template_boilerplate(
        std::move(res.candidates), source_text, tokens, tok_char_starts, tok_char_ends, cfg_.salience.min_skel_len, cfg_.salience.max_candidates);
    res.reduce_cpu_ms += elapsed_ms(tr1);
    return res;
}

double CLSV2Engine::reset_session_kv(const std::vector<int32_t> & prefix_tokens) {
    const auto t0 = Clock::now();
    llama_memory_t mem = llama_get_memory(ctx_);
    llama_memory_clear(mem, false);
    if (!prefix_tokens.empty()) {
        decode_sequence_batched(/*seq_id=*/0, prefix_tokens, /*start_pos=*/0);
        llama_synchronize(ctx_);
        ++hippo_prefill_calls_;
    }
    packed_.tokens = prefix_tokens;
    session_materialized_ = true;
    return elapsed_ms(t0);
}

double CLSV2Engine::append_session_kv(const std::vector<int32_t> & delta_tokens) {
    const auto t0 = Clock::now();
    if (!delta_tokens.empty()) {
        const llama_pos start_pos = static_cast<llama_pos>(packed_.tokens.size());
        decode_sequence_batched(/*seq_id=*/0, delta_tokens, start_pos);
        llama_synchronize(ctx_);
        packed_.tokens.insert(packed_.tokens.end(), delta_tokens.begin(), delta_tokens.end());
    }
    session_materialized_ = true;
    return elapsed_ms(t0);
}

CLSRawSalienceResult CLSV2Engine::compute_raw_salience(
    const std::vector<int32_t> & tokens,
    bool clear_all_memory) {
    CLSRawSalienceResult res;
    if (tokens.empty()) {
        return res;
    }
    const auto t0 = Clock::now();
    run_stage1_chunked_on_seq(
        /*seq_id=*/clear_all_memory ? 0 : 1,
        /*clear_all_memory=*/clear_all_memory,
        tokens,
        /*force_cpu_reduce=*/false,
        res.raw,
        res.num_chunks,
        res.num_micro_batches,
        res.num_logits_rows,
        res.reduce_cpu_ms,
        res.reduce_gpu_ms,
        res.gpu_reduce_ubatches,
        res.cpu_fallback_ubatches);
    res.stage1_ms = elapsed_ms(t0);
    return res;
}

CLSSessionKVSnapshot CLSV2Engine::save_session_kv_state() {
    CLSSessionKVSnapshot snap;
    llama_synchronize(ctx_);
    const auto t0 = Clock::now();
    const size_t sz = llama_state_seq_get_size(ctx_, /*seq_id=*/0);
    snap.state_bytes.resize(sz);
    const size_t written = llama_state_seq_get_data(ctx_, snap.state_bytes.data(), sz, /*seq_id=*/0);
    if (written == 0) {
        throw std::runtime_error("llama_state_seq_get_data returned 0 bytes for seq_id=0");
    }
    snap.state_bytes.resize(written);
    snap.prefix_tokens = packed_.tokens;
    snap.elapsed_ms = elapsed_ms(t0);
    return snap;
}

double CLSV2Engine::restore_session_kv_state(const CLSSessionKVSnapshot & snap) {
    const auto t0 = Clock::now();
    llama_memory_t mem = llama_get_memory(ctx_);
    llama_memory_clear(mem, false);
    const size_t nread = llama_state_seq_set_data(
        ctx_, snap.state_bytes.data(), snap.state_bytes.size(), /*dest_seq_id=*/0);
    if (nread == 0) {
        throw std::runtime_error("llama_state_seq_set_data returned 0 bytes for seq_id=0");
    }
    llama_synchronize(ctx_);
    packed_.tokens = snap.prefix_tokens;
    session_materialized_ = true;
    return elapsed_ms(t0);
}

} // namespace cls_v2
