#pragma once
// Forward-only Hybrid CLS-v2 Engine on top of llama.cpp public API (llama.h).
// Zero modifications to src/ or ggml/. Backend-agnostic (Vulkan / ROCm / CPU).

#include "cls_v2_salience.h"
#include "llama.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cls_v2 {

#ifdef CLS_V2_HAS_HIP
class HipLogitsReducer;
#endif

struct CLSV2EngineConfig {
    std::string model_path;
    std::string devices_csv = "Vulkan0"; // e.g. "Vulkan0" or "Vulkan1,Vulkan0"
    std::string tensor_split_csv;        // optional e.g. "70,30"
    int32_t main_gpu = 0;
    int32_t n_gpu_layers = 99;
    uint32_t n_ctx = 4096;
    int32_t chunk_size = 1024;
    int32_t micro_batch = 256;
    int32_t n_threads = 8;
    int bloom_bytes = 128;
    bool use_mmap = true;
    bool gpu_reduce = true; // Use HIP on-device logits reduction when CLS_V2_HAS_HIP is enabled
    bool kv_q4_0 = false;   // Experimental q4_0 K/V cache
    int flash_attn = -1;    // -1=auto, 0=off, 1=on
    SalienceConfig salience;
};

struct CLSPrefillStats {
    int context_tokens = 0;
    double prefill_ms = 0.0;
    double prefill_tok_per_s = 0.0;
    double reduce_cpu_ms = 0.0;
    double reduce_gpu_ms = 0.0;
    int num_chunks = 0;
    int num_micro_batches = 0;
    int num_logits_rows = 0;
    int gpu_reduce_ubatches = 0;
    int cpu_fallback_ubatches = 0;
    int retained_spans = 0;
    int evicted_candidates = 0;
    int evicted_symbols_tracked = 0;
    int hippo_tokens = 0;
    float noise_shed_ratio = 0.0f;
    bool is_calibrated = true;
    std::string spill_status;
    float bloom_fill_ratio = 0.0f;
};

struct CLSParityReport {
    int num_rows = 0;
    int gpu_reduce_ubatches = 0;
    int cpu_fallback_ubatches = 0;
    double cpu_reduce_ms = 0.0;
    double gpu_reduce_ms = 0.0;
    double cpu_total_ms = 0.0;
    double gpu_total_ms = 0.0;
    double max_abs_diff[8] = {};
    double overall_max_abs_diff = 0.0;
    bool passed = false;
};

struct CLSQueryResult {
    std::vector<int32_t> generated_tokens;
    std::string raw_output;
    double query_ms = 0.0;
    double ttft_ms = 0.0;
    int32_t first_token_id = -1;
    float first_token_logit = 0.0f;
    uint64_t top8_checksum = 0;
    SpillDecision spill;
};

struct CLSUpdateDiffStats {
    int diff_tokens = 0;
    double update_diff_ms = 0.0;
    bool kv_appended_only = false;
    bool kv_rematerialized = false;
    bool kv_skipped_noise = false;
    int hippo_tokens_after = 0;
};

struct CLSChunkSalienceResult {
    std::vector<CandidateSpan> candidates;
    std::vector<uint8_t> is_noise;
    float noise_shed_ratio = 0.0f;
    bool is_calibrated = true;
    double reduce_gpu_ms = 0.0;
    double reduce_cpu_ms = 0.0;
    int num_chunks = 0;
    int num_micro_batches = 0;
    int gpu_reduce_ubatches = 0;
    int cpu_fallback_ubatches = 0;
};

struct CLSRawSalienceResult {
    std::vector<PerTokenRawSalience> raw;
    double stage1_ms = 0.0;
    double reduce_cpu_ms = 0.0;
    double reduce_gpu_ms = 0.0;
    int num_chunks = 0;
    int num_micro_batches = 0;
    int num_logits_rows = 0;
    int gpu_reduce_ubatches = 0;
    int cpu_fallback_ubatches = 0;
};

struct CLSSessionKVSnapshot {
    std::vector<uint8_t> state_bytes;
    std::vector<int32_t> prefix_tokens;
    double elapsed_ms = 0.0;
};

class CLSV2Engine {
public:
    explicit CLSV2Engine(const CLSV2EngineConfig & cfg);
    ~CLSV2Engine();

    CLSV2Engine(const CLSV2Engine &) = delete;
    CLSV2Engine & operator=(const CLSV2Engine &) = delete;

    // Tokenize UTF-8 text while recording exact byte offset spans per token.
    std::vector<int32_t> tokenize_with_offsets(
        const std::string & text,
        bool add_special,
        bool parse_special,
        std::vector<size_t> & out_char_starts,
        std::vector<size_t> & out_char_ends) const;

    std::string detokenize(const std::vector<int32_t> & tokens) const;
    std::vector<int32_t> default_stop_tokens() const;

    // Stage 1 v2 chunked prefill + Stage 3/4 CPU packing.
    CLSPrefillStats prefill(
        const std::vector<int32_t> & tokens,
        const std::string & source_text,
        const std::vector<size_t> * tok_char_starts = nullptr,
        const std::vector<size_t> * tok_char_ends = nullptr);

    // Stage 3 once-per-session materialization into seq_id = 0 (strictly immutable after).
    double materialize_session();

    // Multi-query serving on seq_id = 1 via zero-copy seq_cp(0 -> 1) (SWA-safe).
    CLSQueryResult query(
        const std::vector<int32_t> & query_tokens,
        int max_new_tokens = 24,
        const std::vector<int32_t> & stop_tokens = {},
        const std::vector<std::string> & query_symbols = {});

    // Incremental O(|diff|) update without full re-prefill.
    CLSUpdateDiffStats update_diff(
        const std::vector<int32_t> & diff_tokens,
        const std::string & diff_text,
        const std::vector<size_t> * tok_char_starts = nullptr,
        const std::vector<size_t> * tok_char_ends = nullptr);

    // Compare on-device GPU reduction vs CPU reduction on the exact same tokens.
    CLSParityReport run_gpu_cpu_parity_check(const std::vector<int32_t> & tokens, double tol = 1e-5);

    // Purely additive session KV helpers for interactive/persona multi-turn simulators.
    CLSChunkSalienceResult extract_salient_chunk(
        const std::vector<int32_t> & tokens,
        const std::string & source_text,
        const std::vector<size_t> * tok_char_starts = nullptr,
        const std::vector<size_t> * tok_char_ends = nullptr,
        bool clear_all_memory = true);

    double reset_session_kv(const std::vector<int32_t> & prefix_tokens);
    double append_session_kv(const std::vector<int32_t> & delta_tokens);
    CLSRawSalienceResult compute_raw_salience(const std::vector<int32_t> & tokens, bool clear_all_memory = true);
    CLSSessionKVSnapshot save_session_kv_state();
    double restore_session_kv_state(const CLSSessionKVSnapshot & snap);
    int active_kv_tokens() const { return static_cast<int>(packed_.tokens.size()); }

    bool gpu_reduce_active() const;
    int hippocampus_prefill_calls() const { return hippo_prefill_calls_; }
    const PackedHippocampus & packed_hippocampus() const { return packed_; }
    const std::vector<CandidateSpan> & last_candidates() const { return last_candidates_; }
    int vocab_size() const { return n_vocab_; }
    llama_token bos_token() const { return bos_tok_; }
    const llama_vocab * vocab() const { return vocab_; }
    llama_model * model() const { return model_; }
    llama_context * context() const { return ctx_; }
    const std::string & loaded_devices() const { return loaded_devices_; }

private:
    bool decode_sequence_batched(
        llama_seq_id seq_id,
        const std::vector<int32_t> & toks,
        llama_pos start_pos);

    void run_stage1_chunked_on_seq(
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
        int & cpu_fallback_ubatches);

    CLSV2EngineConfig cfg_;
    llama_model * model_ = nullptr;
    llama_context * ctx_ = nullptr;
    const llama_vocab * vocab_ = nullptr;
    int n_vocab_ = 0;
    llama_token bos_tok_ = LLAMA_TOKEN_NULL;
    std::string loaded_devices_;
    std::vector<ggml_backend_dev_t> device_ptrs_;
#ifdef CLS_V2_HAS_HIP
    std::unique_ptr<HipLogitsReducer> gpu_reducer_;
#endif

    PackedHippocampus packed_;
    std::vector<CandidateSpan> last_candidates_;
    int hippo_prefill_calls_ = 0;
    bool session_materialized_ = false;
};

} // namespace cls_v2
