#include "cls_v2_engine.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {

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

int run_swa_smoke(cls_v2::CLSV2Engine & engine, int max_new_tokens) {
    std::printf("=== Running SWA Multi-Query Invariance Smoke Test ===\n");
    std::string ctx;
    ctx += "<bos><|turn>user\n";
    ctx += "Operational log archive.\n";
    for (int i = 0; i < 4; ++i) {
        ctx += "Routine maintenance entry " + std::to_string(i + 1) + ": all subsystems nominal and monitored.\n";
    }
    ctx += "CRITICAL RECORD ALPHA: The vault unlock passphrase is ALPHA-7391-ZETA.\n";
    for (int i = 0; i < 70; ++i) {
        ctx += "Routine maintenance entry " + std::to_string(i + 10) + ": standard backup completed with zero errors.\n";
    }
    ctx += "CRITICAL RECORD BETA: The backup relay endpoint code is BETA-4820-OMEGA.\n";
    for (int i = 0; i < 5; ++i) {
        ctx += "Routine maintenance entry " + std::to_string(i + 200) + ": closing telemetry snapshot recorded.\n";
    }

    std::vector<size_t> c0, c1;
    auto toks = engine.tokenize_with_offsets(ctx, /*add_special=*/false, /*parse_special=*/true, c0, c1);
    if (toks.size() > 1536) {
        toks.resize(1536);
    }
    std::printf("SWA smoke context tokens: %zu (bos_check=%d vs %d)\n",
                toks.size(), toks.empty() ? -1 : toks[0], static_cast<int>(engine.bos_token()));

    auto pstats = engine.prefill(toks, ctx, &c0, &c1);
    double mat_ms = engine.materialize_session();
    std::printf("Materialized seq_id=0 once: hippo_tokens=%d, prefill_calls=%d, prefill=%.1f ms, mat=%.1f ms, reduce_gpu=%.2f ms, reduce_cpu=%.2f ms, gpu_ubatches=%d, cpu_fallback=%d\n",
                pstats.hippo_tokens, engine.hippocampus_prefill_calls(), pstats.prefill_ms, mat_ms,
                pstats.reduce_gpu_ms, pstats.reduce_cpu_ms, pstats.gpu_reduce_ubatches, pstats.cpu_fallback_ubatches);

    const auto stops = engine.default_stop_tokens();
    std::string q_alpha = "\n\nWhat is the vault unlock passphrase from CRITICAL RECORD ALPHA? Respond with the exact code only.<turn|>\n<|turn>model\n";
    std::string q_beta = "\n\nWhat is the backup relay endpoint code from CRITICAL RECORD BETA? Respond with the exact code only.<turn|>\n<|turn>model\n";

    std::vector<size_t> qc0, qc1;
    auto qa_toks = engine.tokenize_with_offsets(q_alpha, false, true, qc0, qc1);
    auto qb_toks = engine.tokenize_with_offsets(q_beta, false, true, qc0, qc1);

    std::vector<cls_v2::CLSQueryResult> results;
    for (int i = 0; i < 5; ++i) {
        auto r = engine.query(qa_toks, max_new_tokens, stops);
        std::printf("  Q#%d (ALPHA): top1=%d logit=%.6f top8_hash=%016llx ms=%.1f out=%s\n",
                    i + 1, r.first_token_id, r.first_token_logit,
                    static_cast<unsigned long long>(r.top8_checksum), r.query_ms,
                    trim(strip_thought_tags(r.raw_output)).c_str());
        results.push_back(std::move(r));
    }

    auto rb = engine.query(qb_toks, max_new_tokens, stops);
    std::printf("  Q#6 (BETA ): top1=%d logit=%.6f top8_hash=%016llx ms=%.1f out=%s\n",
                rb.first_token_id, rb.first_token_logit,
                static_cast<unsigned long long>(rb.top8_checksum), rb.query_ms,
                trim(strip_thought_tags(rb.raw_output)).c_str());

    bool ok = (engine.hippocampus_prefill_calls() == 1);
    float max_diff = 0.0f;
    for (size_t i = 1; i < results.size(); ++i) {
        const float d = std::fabs(results[i].first_token_logit - results[0].first_token_logit);
        max_diff = std::max(max_diff, d);
        if (results[i].first_token_id != results[0].first_token_id
            || results[i].top8_checksum != results[0].top8_checksum
            || results[i].generated_tokens != results[0].generated_tokens) {
            ok = false;
        }
    }
    const bool alpha_hit = results[0].raw_output.find("ALPHA-7391-ZETA") != std::string::npos;
    const bool beta_hit = rb.raw_output.find("BETA-4820-OMEGA") != std::string::npos;

    std::printf("SWA Smoke Result: invariance=%s max_logit_diff=%.8f alpha_hit=%d beta_hit=%d prefill_calls=%d cpu_fallback_ubatches=%d\n",
                ok ? "PASS" : "FAIL", max_diff, alpha_hit ? 1 : 0, beta_hit ? 1 : 0,
                engine.hippocampus_prefill_calls(), pstats.cpu_fallback_ubatches);
    return (ok && alpha_hit && beta_hit && pstats.cpu_fallback_ubatches == 0) ? 0 : 1;
}

int run_parity_test(cls_v2::CLSV2Engine & engine) {
    std::printf("=== Running GPU vs CPU Logits Reduction Parity Test ===\n");
    std::string ctx;
    ctx += "<bos><|turn>user\n";
    ctx += "System architecture audit log for node cluster-delta-9.\n";
    for (int i = 0; i < 38; ++i) {
        ctx += "Entry " + std::to_string(i + 1) + ": router latency=1." + std::to_string((i * 7) % 90 + 10)
            + "ms, cache_hit=0.9" + std::to_string(i % 9) + ", code=SEC-" + std::to_string(1000 + i * 17)
            + ", status=nominal, queue_depth=" + std::to_string(i % 12) + ".\n";
    }
    ctx += "CRITICAL OVERRIDE: The emergency rotation key is Kestrel-9482-VX and fallback threshold is 0.625.\n";
    for (int i = 0; i < 16; ++i) {
        ctx += "Closing telemetry snapshot " + std::to_string(i + 1) + ": checksum=0x"
            + std::to_string(100000 + i * 913) + ", errors=0.\n";
    }

    std::vector<size_t> c0, c1;
    auto toks = engine.tokenize_with_offsets(ctx, /*add_special=*/false, /*parse_special=*/true, c0, c1);
    if (toks.size() > 1024) {
        toks.resize(1024);
    }
    std::printf("Parity chunk tokens: %zu\n", toks.size());

    auto rep = engine.run_gpu_cpu_parity_check(toks, 1e-5);
    static const char * kNames[8] = {
        "surprisal_bits",
        "entropy_bits",
        "top2_mass",
        "topk_mass",
        "bimodal_fork",
        "oligomodal_fork",
        "raw_fork_score",
        "raw_violation_ratio",
    };
    for (int f = 0; f < 8; ++f) {
        std::printf("  %-20s max_abs_diff = %.8e\n", kNames[f], rep.max_abs_diff[f]);
    }
    std::printf("Summary: rows=%d gpu_ubatches=%d cpu_fallback=%d overall_max_abs_diff=%.8e\n",
                rep.num_rows, rep.gpu_reduce_ubatches, rep.cpu_fallback_ubatches, rep.overall_max_abs_diff);
    std::printf("Timing : CPU total=%.1f ms (reduce=%.1f ms) | GPU total=%.1f ms (kernel+D2H=%.2f ms)\n",
                rep.cpu_total_ms, rep.cpu_reduce_ms, rep.gpu_total_ms, rep.gpu_reduce_ms);
    std::printf("Parity Result: %s (tol=1e-5)\n", rep.passed ? "PASS" : "FAIL");
    return rep.passed ? 0 : 1;
}

int run_fixture(
    cls_v2::CLSV2Engine & engine,
    const std::string & fixture_path,
    const std::string & output_path,
    const std::string & case_filter,
    int max_new_tokens) {
    std::ifstream ifs(fixture_path);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open fixture: %s\n", fixture_path.c_str());
        return 1;
    }
    json fix;
    ifs >> fix;

    const auto stops = engine.default_stop_tokens();
    json out;
#ifdef CLS_V2_HAS_HIP
    out["backend"] = engine.gpu_reduce_active()
        ? "llama.cpp-rdna-rocm-gpu-reduce"
        : "llama.cpp-rdna-rocm-cpu-reduce";
#else
    out["backend"] = "llama.cpp-forward-only";
#endif
    out["gpu_reduce"] = engine.gpu_reduce_active();
    out["devices"] = engine.loaded_devices();
    out["vocab_size"] = engine.vocab_size();
    out["bos_token"] = static_cast<int>(engine.bos_token());
    out["cases"] = json::array();

    for (const auto & cs : fix.at("cases")) {
        const std::string name = cs.at("name").get<std::string>();
        if (!case_filter.empty() && name != case_filter) {
            continue;
        }
        const std::string ctx_text = cs.at("context_text").get<std::string>();

        std::vector<size_t> c0, c1;
        auto toks = engine.tokenize_with_offsets(ctx_text, /*add_special=*/false, /*parse_special=*/true, c0, c1);

        std::printf("\n=== Case: %s (tokens=%zu, bytes=%zu) ===\n", name.c_str(), toks.size(), ctx_text.size());
        const int calls_before = engine.hippocampus_prefill_calls();
        auto pstats = engine.prefill(toks, ctx_text, &c0, &c1);
        double mat_ms = engine.materialize_session();
        const int calls_delta = engine.hippocampus_prefill_calls() - calls_before;

        std::printf("  prefill=%.1f ms (%.1f tok/s, reduce_gpu=%.1f ms, reduce_cpu=%.1f ms, gpu_ubatches=%d, cpu_fallback=%d, chunks=%d, ubatches=%d, logits_rows=%d)\n",
                    pstats.prefill_ms, pstats.prefill_tok_per_s, pstats.reduce_gpu_ms, pstats.reduce_cpu_ms,
                    pstats.gpu_reduce_ubatches, pstats.cpu_fallback_ubatches,
                    pstats.num_chunks, pstats.num_micro_batches, pstats.num_logits_rows);
        std::printf("  hippo_tok=%d spans=%d evicted=%d(tracked=%d) noise=%.4f spill=%s mat=%.1f ms calls=%d\n",
                    pstats.hippo_tokens, pstats.retained_spans, pstats.evicted_candidates,
                    pstats.evicted_symbols_tracked, pstats.noise_shed_ratio,
                    pstats.spill_status.c_str(), mat_ms, calls_delta);

        json jcase;
        jcase["name"] = name;
        jcase["context_tokens"] = pstats.context_tokens;
        jcase["prefill_ms"] = pstats.prefill_ms;
        jcase["prefill_tok_per_s"] = pstats.prefill_tok_per_s;
        jcase["reduce_cpu_ms"] = pstats.reduce_cpu_ms;
        jcase["reduce_gpu_ms"] = pstats.reduce_gpu_ms;
        jcase["gpu_reduce_ubatches"] = pstats.gpu_reduce_ubatches;
        jcase["cpu_fallback_ubatches"] = pstats.cpu_fallback_ubatches;
        jcase["num_chunks"] = pstats.num_chunks;
        jcase["num_micro_batches"] = pstats.num_micro_batches;
        jcase["num_logits_rows"] = pstats.num_logits_rows;
        jcase["materialize_ms"] = mat_ms;
        jcase["hippocampus_prefill_calls"] = calls_delta;
        jcase["hippo_tokens"] = pstats.hippo_tokens;
        jcase["retained_spans"] = pstats.retained_spans;
        jcase["evicted_candidates"] = pstats.evicted_candidates;
        jcase["evicted_symbols_tracked"] = pstats.evicted_symbols_tracked;
        jcase["noise_shed_ratio"] = pstats.noise_shed_ratio;
        jcase["is_calibrated"] = pstats.is_calibrated;
        jcase["spill_status"] = pstats.spill_status;
        jcase["bloom_fill_ratio"] = pstats.bloom_fill_ratio;
        jcase["probes"] = json::array();

        // Record retained spans text snippets for quick debugging if needed
        jcase["selected_spans"] = json::array();
        for (const auto & sp : engine.packed_hippocampus().selected_spans) {
            jcase["selected_spans"].push_back({sp.first, sp.second});
        }

        if (cs.contains("probes")) {
            for (const auto & pr : cs.at("probes")) {
                const std::string pid = pr.at("probe_id").get<std::string>();
                const std::string qtext = pr.at("query_text").get<std::string>();
                const std::string expected = pr.value("expected", "");
                const std::string atype = pr.value("answer_type", "exact_id");

                std::vector<size_t> qc0, qc1;
                auto qtoks = engine.tokenize_with_offsets(qtext, false, true, qc0, qc1);
                auto qr = engine.query(qtoks, max_new_tokens, stops);
                const std::string cleaned = trim(strip_thought_tags(qr.raw_output));

                std::printf("  [%s] q_ms=%.1f ttft=%.1f spill=%s out=%s (exp=%s)\n",
                            pid.c_str(), qr.query_ms, qr.ttft_ms, qr.spill.status.c_str(),
                            cleaned.c_str(), expected.c_str());

                json jpr;
                jpr["probe_id"] = pid;
                jpr["expected"] = expected;
                jpr["answer_type"] = atype;
                jpr["raw_output"] = qr.raw_output;
                jpr["cleaned_output"] = cleaned;
                jpr["query_ms"] = qr.query_ms;
                jpr["ttft_ms"] = qr.ttft_ms;
                jpr["first_token_id"] = qr.first_token_id;
                jpr["first_token_logit"] = qr.first_token_logit;
                jpr["spill_status"] = qr.spill.status;
                jpr["should_escalate"] = qr.spill.should_escalate_to_ol;
                jcase["probes"].push_back(std::move(jpr));
            }
        }

        out["cases"].push_back(std::move(jcase));
    }

    if (!output_path.empty()) {
        std::filesystem::path op(output_path);
        if (op.has_parent_path()) {
            std::filesystem::create_directories(op.parent_path());
        }
        std::ofstream ofs(output_path);
        ofs << out.dump(2) << "\n";
        std::printf("\nWrote benchmark JSON to %s\n", output_path.c_str());
    }
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    cls_v2::CLSV2EngineConfig cfg;
    bool swa_smoke = false;
    bool parity_test = false;
    std::string fixture_path;
    std::string output_path;
    std::string case_filter;
    int max_new_tokens = 24;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--model") {
            cfg.model_path = next();
        } else if (arg == "--device") {
            cfg.devices_csv = next();
        } else if (arg == "--tensor-split") {
            cfg.tensor_split_csv = next();
        } else if (arg == "--main-gpu") {
            cfg.main_gpu = std::stoi(next());
        } else if (arg == "--kv-q4") {
            cfg.kv_q4_0 = true;
        } else if (arg == "--fa") {
            std::string fv = next();
            if (fv == "on" || fv == "1") cfg.flash_attn = 1;
            else if (fv == "off" || fv == "0") cfg.flash_attn = 0;
            else cfg.flash_attn = -1;
        } else if (arg == "--ngl") {
            cfg.n_gpu_layers = std::stoi(next());
        } else if (arg == "--ctx") {
            cfg.n_ctx = static_cast<uint32_t>(std::stoul(next()));
        } else if (arg == "--chunk-size") {
            cfg.chunk_size = std::stoi(next());
        } else if (arg == "--micro-batch") {
            cfg.micro_batch = std::stoi(next());
        } else if (arg == "--max-hippo") {
            cfg.salience.max_hippocampus_tokens = std::stoi(next());
        } else if (arg == "--max-new-tokens") {
            max_new_tokens = std::stoi(next());
        } else if (arg == "--threads") {
            cfg.n_threads = std::stoi(next());
        } else if (arg == "--gpu-reduce") {
            cfg.gpu_reduce = true;
        } else if (arg == "--cpu-reduce") {
            cfg.gpu_reduce = false;
        } else if (arg == "--parity-test") {
            parity_test = true;
            cfg.gpu_reduce = true;
        } else if (arg == "--swa-smoke") {
            swa_smoke = true;
        } else if (arg == "--fixture") {
            fixture_path = next();
        } else if (arg == "--case") {
            case_filter = next();
        } else if (arg == "--output") {
            output_path = next();
        } else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: llama-cls-v2-bench --model PATH [--device ROCm0,ROCm1] [--gpu-reduce|--cpu-reduce] [--parity-test] [--swa-smoke] [--fixture JSON] [--case NAME] [--output JSON]\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", arg.c_str());
            return 2;
        }
    }

    if (cfg.model_path.empty()) {
        std::fprintf(stderr, "Error: --model is required\n");
        return 2;
    }

    try {
        cls_v2::CLSV2Engine engine(cfg);
        int rc = 0;
        if (parity_test) {
            rc |= run_parity_test(engine);
        }
        if (swa_smoke) {
            rc |= run_swa_smoke(engine, max_new_tokens);
        }
        if (!fixture_path.empty()) {
            rc |= run_fixture(engine, fixture_path, output_path, case_filter, max_new_tokens);
        }
        return rc;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "[cls-v2] FATAL: %s\n", ex.what());
        return 1;
    }
}
