#include "cls_v2_gpu_reduce.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace cls_v2 {

namespace {

static_assert(sizeof(PerTokenRawSalience) == 8 * sizeof(float),
              "PerTokenRawSalience must be tightly packed 8 floats");

struct ReduceParams {
    int topk;
    float bimodal_power;
    float oligomodal_power;
    float fork_max_entropy_bits;
    float fork_min_p2;
    float violation_min_surprisal;
    float violation_entropy_floor;
};

// Note: keep all array indices compile-time constants (no dynamic top[pos] indexing)
// to prevent AMDGPU LLVM-21 register-array miscompilation and scratch memory spills.
__device__ __forceinline__ void insert_top8(float val, float & t0, float & t1, float & t2, float & t3,
                                            float & t4, float & t5, float & t6, float & t7) {
    if (val <= t7) {
        return;
    }
    if (val > t0)      { t7 = t6; t6 = t5; t5 = t4; t4 = t3; t3 = t2; t2 = t1; t1 = t0; t0 = val; }
    else if (val > t1) { t7 = t6; t6 = t5; t5 = t4; t4 = t3; t3 = t2; t2 = t1; t1 = val; }
    else if (val > t2) { t7 = t6; t6 = t5; t5 = t4; t4 = t3; t3 = t2; t2 = val; }
    else if (val > t3) { t7 = t6; t6 = t5; t5 = t4; t4 = t3; t3 = val; }
    else if (val > t4) { t7 = t6; t6 = t5; t5 = t4; t4 = val; }
    else if (val > t5) { t7 = t6; t6 = t5; t5 = val; }
    else if (val > t6) { t7 = t6; t6 = val; }
    else               { t7 = val; }
}

__device__ __forceinline__ void merge_top8(
    float & a0, float & a1, float & a2, float & a3, float & a4, float & a5, float & a6, float & a7,
    float   b0, float   b1, float   b2, float   b3, float   b4, float   b5, float   b6, float   b7) {
    insert_top8(b0, a0, a1, a2, a3, a4, a5, a6, a7);
    insert_top8(b1, a0, a1, a2, a3, a4, a5, a6, a7);
    insert_top8(b2, a0, a1, a2, a3, a4, a5, a6, a7);
    insert_top8(b3, a0, a1, a2, a3, a4, a5, a6, a7);
    insert_top8(b4, a0, a1, a2, a3, a4, a5, a6, a7);
    insert_top8(b5, a0, a1, a2, a3, a4, a5, a6, a7);
    insert_top8(b6, a0, a1, a2, a3, a4, a5, a6, a7);
    insert_top8(b7, a0, a1, a2, a3, a4, a5, a6, a7);
}

__global__ void cls_v2_reduce_logits_kernel(
    const float * __restrict__ logits,
    int64_t row_stride,
    int n_vocab,
    const int32_t * __restrict__ target_ids,
    PerTokenRawSalience * __restrict__ out,
    ReduceParams params) {

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int n_threads = static_cast<int>(blockDim.x);

    if (n_vocab <= 0) {
        if (tid == 0) {
            PerTokenRawSalience zero{};
            out[row] = zero;
        }
        return;
    }

    const int k = max(2, min(min(params.topk, 8), n_vocab));
    const float * row_ptr = logits + static_cast<int64_t>(row) * row_stride;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);

    // -------------------------------------------------------------------------
    // Pass 1: find max logit and exact top-8 logits (pure scalar registers)
    // -------------------------------------------------------------------------
    float t0 = -INFINITY, t1 = -INFINITY, t2 = -INFINITY, t3 = -INFINITY;
    float t4 = -INFINITY, t5 = -INFINITY, t6 = -INFINITY, t7 = -INFINITY;

    if (aligned16) {
        const int n_vec4 = n_vocab >> 2;
        const float4 * row4 = reinterpret_cast<const float4 *>(row_ptr);
        for (int i = tid; i < n_vec4; i += n_threads) {
            const float4 v = row4[i];
            insert_top8(v.x, t0, t1, t2, t3, t4, t5, t6, t7);
            insert_top8(v.y, t0, t1, t2, t3, t4, t5, t6, t7);
            insert_top8(v.z, t0, t1, t2, t3, t4, t5, t6, t7);
            insert_top8(v.w, t0, t1, t2, t3, t4, t5, t6, t7);
        }
        const int tail_start = n_vec4 << 2;
        for (int v = tail_start + tid; v < n_vocab; v += n_threads) {
            insert_top8(row_ptr[v], t0, t1, t2, t3, t4, t5, t6, t7);
        }
    } else {
        for (int v = tid; v < n_vocab; v += n_threads) {
            insert_top8(row_ptr[v], t0, t1, t2, t3, t4, t5, t6, t7);
        }
    }

    // Intra-warp shuffle reduction (wave-size agnostic: works for wave32 on gfx1200 and wave64).
    const int wsize = warpSize;
    const int lane = tid % wsize;
    const int warp_id = tid / wsize;
    const int n_warps = n_threads / wsize;

    for (int offset = wsize >> 1; offset > 0; offset >>= 1) {
        const float p0 = __shfl_down(t0, offset, wsize);
        const float p1 = __shfl_down(t1, offset, wsize);
        const float p2 = __shfl_down(t2, offset, wsize);
        const float p3 = __shfl_down(t3, offset, wsize);
        const float p4 = __shfl_down(t4, offset, wsize);
        const float p5 = __shfl_down(t5, offset, wsize);
        const float p6 = __shfl_down(t6, offset, wsize);
        const float p7 = __shfl_down(t7, offset, wsize);
        merge_top8(t0, t1, t2, t3, t4, t5, t6, t7, p0, p1, p2, p3, p4, p5, p6, p7);
    }

    __shared__ float s_warp_top[16][8];
    __shared__ float s_final_top[8];

    if (lane == 0 && warp_id < 16) {
        s_warp_top[warp_id][0] = t0;
        s_warp_top[warp_id][1] = t1;
        s_warp_top[warp_id][2] = t2;
        s_warp_top[warp_id][3] = t3;
        s_warp_top[warp_id][4] = t4;
        s_warp_top[warp_id][5] = t5;
        s_warp_top[warp_id][6] = t6;
        s_warp_top[warp_id][7] = t7;
    }
    __syncthreads();

    if (tid == 0) {
        float a0 = s_warp_top[0][0], a1 = s_warp_top[0][1], a2 = s_warp_top[0][2], a3 = s_warp_top[0][3];
        float a4 = s_warp_top[0][4], a5 = s_warp_top[0][5], a6 = s_warp_top[0][6], a7 = s_warp_top[0][7];
        for (int w = 1; w < n_warps; ++w) {
            merge_top8(a0, a1, a2, a3, a4, a5, a6, a7,
                       s_warp_top[w][0], s_warp_top[w][1], s_warp_top[w][2], s_warp_top[w][3],
                       s_warp_top[w][4], s_warp_top[w][5], s_warp_top[w][6], s_warp_top[w][7]);
        }
        s_final_top[0] = a0;
        s_final_top[1] = a1;
        s_final_top[2] = a2;
        s_final_top[3] = a3;
        s_final_top[4] = a4;
        s_final_top[5] = a5;
        s_final_top[6] = a6;
        s_final_top[7] = a7;
    }
    __syncthreads();

    const float max_z = s_final_top[0];

    // -------------------------------------------------------------------------
    // Pass 2: sum exp(z - max_z) and sum (z - max_z) * exp(z - max_z) in double
    // -------------------------------------------------------------------------
    double sum_exp = 0.0;
    double sum_z_exp = 0.0;

    if (aligned16) {
        const int n_vec4 = n_vocab >> 2;
        const float4 * row4 = reinterpret_cast<const float4 *>(row_ptr);
        for (int i = tid; i < n_vec4; i += n_threads) {
            const float4 v = row4[i];
            const float dz0 = v.x - max_z;
            const float e0  = expf(dz0);
            const float dz1 = v.y - max_z;
            const float e1  = expf(dz1);
            const float dz2 = v.z - max_z;
            const float e2  = expf(dz2);
            const float dz3 = v.w - max_z;
            const float e3  = expf(dz3);
            sum_exp   += static_cast<double>(e0) + static_cast<double>(e1)
                       + static_cast<double>(e2) + static_cast<double>(e3);
            sum_z_exp += static_cast<double>(dz0) * static_cast<double>(e0)
                       + static_cast<double>(dz1) * static_cast<double>(e1)
                       + static_cast<double>(dz2) * static_cast<double>(e2)
                       + static_cast<double>(dz3) * static_cast<double>(e3);
        }
        const int tail_start = n_vec4 << 2;
        for (int v = tail_start + tid; v < n_vocab; v += n_threads) {
            const float dz = row_ptr[v] - max_z;
            const float e  = expf(dz);
            sum_exp   += static_cast<double>(e);
            sum_z_exp += static_cast<double>(dz) * static_cast<double>(e);
        }
    } else {
        for (int v = tid; v < n_vocab; v += n_threads) {
            const float dz = row_ptr[v] - max_z;
            const float e  = expf(dz);
            sum_exp   += static_cast<double>(e);
            sum_z_exp += static_cast<double>(dz) * static_cast<double>(e);
        }
    }

    __shared__ double s_sum_e[256];
    __shared__ double s_sum_ze[256];
    s_sum_e[tid] = sum_exp;
    s_sum_ze[tid] = sum_z_exp;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum_e[tid]  += s_sum_e[tid + stride];
            s_sum_ze[tid] += s_sum_ze[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        constexpr double kLn2 = 0.693147180559945309417;
        const double total_e  = s_sum_e[0];
        const double total_ze = s_sum_ze[0];
        const double denom    = fmax(total_e, 1e-30);

        const double log_z    = log(denom);
        const double mean_dz  = total_ze / denom;
        const double ent_nats = fmax(0.0, log_z - mean_dz);
        const float  ent_bits = static_cast<float>(ent_nats / kLn2);

        const int tg = max(0, min(n_vocab - 1, static_cast<int>(target_ids[row])));
        const double surp_nats = fmax(0.0, log_z - static_cast<double>(row_ptr[tg] - max_z));
        const float  surp_bits = static_cast<float>(surp_nats / kLn2);

        float top_p[8];
        const double inv_sum = 1.0 / denom;
        for (int i = 0; i < k; ++i) {
            top_p[i] = static_cast<float>(exp(static_cast<double>(s_final_top[i] - max_z)) * inv_sum);
        }

        const float p1 = top_p[0];
        const float p2 = top_p[1];
        const float m2 = fmaxf(0.0f, fminf(1.0f, p1 + p2));
        float mk = 0.0f;
        for (int i = 0; i < k; ++i) {
            mk += top_p[i];
        }
        mk = fmaxf(0.0f, fminf(1.0f, mk));

        // Bimodal fork: F_bi = M_2^alpha * h_2(p_2 / M_2)
        float f_bi = 0.0f;
        if (p2 > 1e-6f) {
            const float q2 = fmaxf(1e-7f, fminf(1.0f - 1e-7f, p2 / fmaxf(m2, 1e-9f)));
            const float h2 = -(q2 * log2f(q2) + (1.0f - q2) * log2f(1.0f - q2));
            f_bi = powf(m2, params.bimodal_power) * h2;
        }

        // Oligomodal K-way fork: F_oligo = M_K^beta * H(topK / M_K) / log2(K)
        float f_ol = f_bi;
        if (k > 2) {
            const float mk_safe = fmaxf(mk, 1e-9f);
            float hk = 0.0f;
            for (int i = 0; i < k; ++i) {
                const float q = fmaxf(1e-9f, top_p[i] / mk_safe);
                hk -= q * log2f(q);
            }
            const float hk_norm = fmaxf(0.0f, hk) / log2f(static_cast<float>(k));
            f_ol = powf(mk, params.oligomodal_power) * hk_norm;
        }

        float raw_fork = fmaxf(f_bi, f_ol);
        if (!(ent_bits <= params.fork_max_entropy_bits && p2 >= params.fork_min_p2)) {
            raw_fork = 0.0f;
        }

        const float excess_s = fmaxf(0.0f, surp_bits - params.violation_min_surprisal);
        const float raw_viol = excess_s / fmaxf(ent_bits, params.violation_entropy_floor);

        PerTokenRawSalience dst;
        dst.surprisal_bits      = surp_bits;
        dst.entropy_bits        = ent_bits;
        dst.top2_mass           = m2;
        dst.topk_mass           = mk;
        dst.bimodal_fork        = f_bi;
        dst.oligomodal_fork     = f_ol;
        dst.raw_fork_score      = raw_fork;
        dst.raw_violation_ratio = raw_viol;
        out[row] = dst;
    }
}

void check_hip(hipError_t err, const char * msg) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("[cls-v2-hip] ") + msg + ": " + hipGetErrorString(err));
    }
}

} // namespace

struct HipLogitsReducer::Impl {
    int dev_id = -1;
    size_t capacity = 0;
    int32_t * d_targets = nullptr;
    PerTokenRawSalience * d_out = nullptr;
    int32_t * h_targets_pinned = nullptr;
    PerTokenRawSalience * h_out_pinned = nullptr;
    hipEvent_t ev_start = nullptr;
    hipEvent_t ev_end = nullptr;
    bool events_created = false;

    const int32_t * cur_targets = nullptr;
    int total_rows = 0;
    int n_vocab = 0;
    int consumed_rows = 0;
    bool recorded_start = false;
    bool warned_fallback = false;
    hipStream_t last_stream = nullptr;
    ReduceParams params{};

    void free_all() {
        if (dev_id >= 0) {
            (void) hipSetDevice(dev_id);
        }
        if (events_created) {
            if (ev_start) { (void) hipEventDestroy(ev_start); ev_start = nullptr; }
            if (ev_end)   { (void) hipEventDestroy(ev_end);   ev_end = nullptr; }
            events_created = false;
        }
        if (d_targets)        { (void) hipFree(d_targets);             d_targets = nullptr; }
        if (d_out)            { (void) hipFree(d_out);                 d_out = nullptr; }
        if (h_targets_pinned) { (void) hipHostFree(h_targets_pinned);  h_targets_pinned = nullptr; }
        if (h_out_pinned)     { (void) hipHostFree(h_out_pinned);      h_out_pinned = nullptr; }
        capacity = 0;
        dev_id = -1;
    }

    void ensure_capacity(int target_dev, size_t needed) {
        if (dev_id != target_dev) {
            free_all();
            dev_id = target_dev;
        }
        check_hip(hipSetDevice(dev_id), "hipSetDevice");
        if (!events_created) {
            check_hip(hipEventCreate(&ev_start), "hipEventCreate(start)");
            check_hip(hipEventCreate(&ev_end),   "hipEventCreate(end)");
            events_created = true;
        }
        if (capacity >= needed) {
            return;
        }
        if (d_targets)        { (void) hipFree(d_targets);             d_targets = nullptr; }
        if (d_out)            { (void) hipFree(d_out);                 d_out = nullptr; }
        if (h_targets_pinned) { (void) hipHostFree(h_targets_pinned);  h_targets_pinned = nullptr; }
        if (h_out_pinned)     { (void) hipHostFree(h_out_pinned);      h_out_pinned = nullptr; }

        const size_t new_cap = std::max<size_t>(needed, 512);
        check_hip(hipMalloc(&d_targets, new_cap * sizeof(int32_t)), "hipMalloc(d_targets)");
        check_hip(hipMalloc(&d_out, new_cap * sizeof(PerTokenRawSalience)), "hipMalloc(d_out)");
        check_hip(hipHostMalloc(&h_targets_pinned, new_cap * sizeof(int32_t), hipHostMallocDefault), "hipHostMalloc(targets)");
        check_hip(hipHostMalloc(&h_out_pinned, new_cap * sizeof(PerTokenRawSalience), hipHostMallocDefault), "hipHostMalloc(out)");
        capacity = new_cap;
    }

    ~Impl() {
        free_all();
    }
};

HipLogitsReducer::HipLogitsReducer() : impl_(std::make_unique<Impl>()) {}
HipLogitsReducer::~HipLogitsReducer() = default;

bool HipLogitsReducer::available() {
    return true;
}

void HipLogitsReducer::prepare(const int32_t * target_ids, int total_rows, int n_vocab, const SalienceConfig & cfg) {
    impl_->cur_targets = target_ids;
    impl_->total_rows = total_rows;
    impl_->n_vocab = n_vocab;
    impl_->consumed_rows = 0;
    impl_->recorded_start = false;
    impl_->last_stream = nullptr;
    impl_->params.topk = cfg.topk;
    impl_->params.bimodal_power = cfg.bimodal_power;
    impl_->params.oligomodal_power = cfg.oligomodal_power;
    impl_->params.fork_max_entropy_bits = cfg.fork_max_entropy_bits;
    impl_->params.fork_min_p2 = cfg.fork_min_p2;
    impl_->params.violation_min_surprisal = cfg.violation_min_surprisal;
    impl_->params.violation_entropy_floor = cfg.violation_entropy_floor;
}

bool HipLogitsReducer::on_logits_dev(struct ggml_tensor * t_logits, void * backend_res, int32_t n_outputs, int32_t n_outputs_prev) {
    if (!t_logits || !backend_res || !impl_->cur_targets || n_outputs <= 0) {
        return false;
    }
    if (n_outputs_prev < 0 || n_outputs_prev + n_outputs > impl_->total_rows) {
        return false;
    }
    if (t_logits->type != GGML_TYPE_F32 || t_logits->data == nullptr ||
        t_logits->ne[0] != impl_->n_vocab || t_logits->nb[0] != sizeof(float)) {
        if (!impl_->warned_fallback) {
            std::fprintf(stderr, "[cls-v2-hip] Fallback: unexpected t_logits layout (type=%d ne0=%lld nb0=%zu)\n",
                         static_cast<int>(t_logits->type), static_cast<long long>(t_logits->ne[0]), t_logits->nb[0]);
            impl_->warned_fallback = true;
        }
        return false;
    }
    if ((t_logits->nb[1] % sizeof(float)) != 0) {
        return false;
    }

    ggml_backend_t backend = static_cast<ggml_backend_t>(backend_res);
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) {
        return false;
    }

    using stream_fn_t = void * (*)(ggml_backend_t);
    auto stream_fn = reinterpret_cast<stream_fn_t>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_rank_stream"));
    hipStream_t stream = stream_fn ? reinterpret_cast<hipStream_t>(stream_fn(backend)) : nullptr;
    if (stream == nullptr) {
        if (!impl_->warned_fallback) {
            std::fprintf(stderr, "[cls-v2-hip] Fallback: ggml_backend_comm_rank_stream returned null\n");
            impl_->warned_fallback = true;
        }
        return false;
    }

    hipPointerAttribute_t attr{};
    hipError_t pattr_err = hipPointerGetAttributes(&attr, t_logits->data);
    if (pattr_err != hipSuccess || attr.type != hipMemoryTypeDevice) {
        // Clear any sticky error so subsequent HIP calls stay clean.
        (void) hipGetLastError();
        if (!impl_->warned_fallback) {
            std::fprintf(stderr, "[cls-v2-hip] Fallback: t_logits->data is not a HIP device pointer (err=%d type=%d)\n",
                         static_cast<int>(pattr_err), static_cast<int>(attr.type));
            impl_->warned_fallback = true;
        }
        return false;
    }

    const int dev_id = attr.device;
    impl_->ensure_capacity(dev_id, static_cast<size_t>(impl_->total_rows));

    // Wait-free cross-stream guard: single-ubatch Stage 1 always has one stream,
    // but if a split batch ever changed streams, serialize safely before recording ev_end.
    if (impl_->last_stream != nullptr && impl_->last_stream != stream) {
        check_hip(hipStreamSynchronize(impl_->last_stream), "hipStreamSynchronize(prev_stream)");
    }
    impl_->last_stream = stream;

    const int64_t row_stride = static_cast<int64_t>(t_logits->nb[1] / sizeof(float));
    std::memcpy(impl_->h_targets_pinned + n_outputs_prev,
                impl_->cur_targets + n_outputs_prev,
                static_cast<size_t>(n_outputs) * sizeof(int32_t));

    if (!impl_->recorded_start) {
        check_hip(hipEventRecord(impl_->ev_start, stream), "hipEventRecord(start)");
        impl_->recorded_start = true;
    }

    check_hip(hipMemcpyAsync(impl_->d_targets + n_outputs_prev,
                             impl_->h_targets_pinned + n_outputs_prev,
                             static_cast<size_t>(n_outputs) * sizeof(int32_t),
                             hipMemcpyHostToDevice,
                             stream),
              "hipMemcpyAsync(targets H2D)");

    cls_v2_reduce_logits_kernel<<<dim3(static_cast<unsigned int>(n_outputs)), dim3(256), 0, stream>>>(
        static_cast<const float *>(t_logits->data),
        row_stride,
        impl_->n_vocab,
        impl_->d_targets + n_outputs_prev,
        impl_->d_out + n_outputs_prev,
        impl_->params);
    check_hip(hipGetLastError(), "cls_v2_reduce_logits_kernel launch");

    check_hip(hipMemcpyAsync(impl_->h_out_pinned + n_outputs_prev,
                             impl_->d_out + n_outputs_prev,
                             static_cast<size_t>(n_outputs) * sizeof(PerTokenRawSalience),
                             hipMemcpyDeviceToHost,
                             stream),
              "hipMemcpyAsync(reduced D2H)");

    check_hip(hipEventRecord(impl_->ev_end, stream), "hipEventRecord(end)");
    impl_->consumed_rows += n_outputs;
    return true;
}

bool HipLogitsReducer::finish(PerTokenRawSalience * out, int expected_rows, double & out_gpu_kernel_ms) {
    out_gpu_kernel_ms = 0.0;
    if (expected_rows <= 0 || impl_->consumed_rows != expected_rows || !impl_->recorded_start || impl_->last_stream == nullptr) {
        return false;
    }
    check_hip(hipSetDevice(impl_->dev_id), "hipSetDevice(finish)");
    check_hip(hipStreamSynchronize(impl_->last_stream), "hipStreamSynchronize(finish)");
    float ms = 0.0f;
    check_hip(hipEventElapsedTime(&ms, impl_->ev_start, impl_->ev_end), "hipEventElapsedTime");
    out_gpu_kernel_ms = static_cast<double>(ms);
    std::memcpy(out, impl_->h_out_pinned, static_cast<size_t>(expected_rows) * sizeof(PerTokenRawSalience));
    impl_->consumed_rows = 0;
    impl_->recorded_start = false;
    impl_->last_stream = nullptr;
    return true;
}

bool hip_logits_dev_cb_trampoline(
    struct ggml_tensor * t_logits,
    void               * backend_res,
    int32_t              n_outputs,
    int32_t              n_outputs_prev,
    void               * user_data) {
    if (!user_data) {
        return false;
    }
    return static_cast<HipLogitsReducer *>(user_data)->on_logits_dev(t_logits, backend_res, n_outputs, n_outputs_prev);
}

} // namespace cls_v2
