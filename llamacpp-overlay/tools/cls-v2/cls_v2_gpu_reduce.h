#pragma once
// Optional on-device HIP logits reduction for Stage 1 salience extraction.
// Reduces FP32 t_logits [n_outputs, n_vocab] directly on the GPU into
// PerTokenRawSalience[n_outputs] (32 B/row), avoiding the multi-hundred-MiB
// PCIe D2H logits transfer per micro-batch.

#include "cls_v2_salience.h"

#include <cstdint>
#include <memory>

struct ggml_tensor;

namespace cls_v2 {

class HipLogitsReducer {
public:
    HipLogitsReducer();
    ~HipLogitsReducer();

    HipLogitsReducer(const HipLogitsReducer &) = delete;
    HipLogitsReducer & operator=(const HipLogitsReducer &) = delete;

    // Whether this binary was compiled with HIP logits reduction support.
    static bool available();

    // Prepare reducer for one llama_decode() call expected to produce `total_rows` output rows.
    void prepare(const int32_t * target_ids, int total_rows, int n_vocab, const SalienceConfig & cfg);

    // Callback invoked from llama-context when device-side `t_logits` is ready.
    // Returns true if the kernel was launched and host D2H copy should be skipped.
    bool on_logits_dev(struct ggml_tensor * t_logits, void * backend_res, int32_t n_outputs, int32_t n_outputs_prev);

    // Synchronize the HIP stream, read elapsed kernel+D2H time, and copy reduced rows into `out`.
    // Returns true iff all `expected_rows` were produced on device without fallback.
    bool finish(PerTokenRawSalience * out, int expected_rows, double & out_gpu_kernel_ms);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// C-ABI trampoline compatible with llama_logits_dev_cb.
bool hip_logits_dev_cb_trampoline(
    struct ggml_tensor * t_logits,
    void               * backend_res,
    int32_t              n_outputs,
    int32_t              n_outputs_prev,
    void               * user_data);

} // namespace cls_v2
