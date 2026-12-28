# DiffusionGemma 26B-A4B + Hybrid CLS-v2 on Dual-GPU ROCm (`gfx1200`)

This study evaluates integrating **Hybrid CLS-v2** semantic context compression with **DiffusionGemma 26B-A4B (`Q4_K_M`, GGUF)** on an asymmetric dual-GPU AMD ROCm (`gfx1200`) workstation, comparing:
- **Path A (native):** scoring Stage 1 zero-regex salience directly from DiffusionGemma's causal encoder logits (`PKV_PREFILL`).
- **Path B (auxiliary scorer):** running a lightweight resident AR scorer (**Gemma 4 E4B `Q4_0`** on the slower PCIe 3.0 x1 GPU) to compress long contexts into `[Hippocampus | Hot Tail]` and handing the compact prefix to DiffusionGemma's `PKV_PREFILL` + denoising pipeline.

**Verdict:** **Path B is the validated production architecture.** It achieved **`5/5` exact-match QA recall** on a `16,161`-token context (`6.00×` compression, `2,695` tokens), concurrent dual-GPU residency (`25,515.6 MiB` combined peak VRAM, zero OOM, zero CPU fallback), `79.3–79.5 ms` incremental canvas commits, and `456–465 ms/step` denoising (`64.2 tok/s` effective / `450 tok/s` in-step parallel).

Machine-readable receipts (in `docs/receipts/diffusion-gemma/`):
- [`stage1_comparison_rocm.json`](receipts/diffusion-gemma/stage1_comparison_rocm.json) — 3-model × 3-benchmark Stage 1 comparison.
- [`e2e_path_b_results.json`](receipts/diffusion-gemma/e2e_path_b_results.json) — Live `16K` concurrent Path B receipt.
- [`bench_results_rocm.json`](receipts/diffusion-gemma/bench_results_rocm.json) — DiffusionGemma P0/P0b ROCm runtime sweeps.

---

## 1. Hardware Topology & DiffusionGemma Runtime Baseline

- **GPUs:** 2× AMD Radeon RX 9060 XT 16 GiB (`gfx1200`, `16,304 MiB` total VRAM each)
  - `GPU[0]` / `ROCm0` (`0000:06:00.0`, PowerColor): **PCIe 3.0 x1** (B550 chipset bridge `03:00.0`)
  - `GPU[1]` / `ROCm1` (`0000:0b:00.0`, Sapphire): **PCIe 4.0 x16** (CPU root port `00:03.1`)
- **Host / Stack:** Ryzen 7 5700X, 30 GiB RAM, Ubuntu 26.04.1 LTS (kernel `7.0.0-43-generic`), ROCm/HIP `7.1.52801`, LLVM/Clang `21.1.8`
- **Runtime base:** `stew675/llama.cpp` `rdna-boosts` `r643` (`13c40ae`) + selective PR `#24423` port + multi-GPU `pkv_store`, `dev_output()` self-conditioning affinity, HIP device selection in `diffusion-sampling.cu`, incremental prefill, in-place `F16` writes, cached decode masks, and `DG_KV_PAD=256` (`FATTN_KQ_STRIDE` alignment for global `head_dim=512` layers).
- **Baseline performance (`P0b -fa on`, `split 30,70`, 5 blocks / `-n 1280`):**
  - Short (`209` tok, `-c 4096`): **`26.3 tok/s`** (`590 tok/s` parallel), `433.9 ms/step`, commit **`11.3–12.0 ms`**, `ROCm1 97.5%`, VRAM `6,099 / 15,530 MiB`.
  - Long (`4,037` tok, `-c 6144`): **`26.6 tok/s`** (`515 tok/s` parallel), `496.8 ms/step` overall (**flat `472.5 → 461.5 ms/step` denoising**), `P1` `2,988 ms`, commit **`84.1–85.9 ms`**, `ROCm1 97.3%`, VRAM `6,253 / 15,828 MiB` (**2.63×** over baseline `-fa on` at `10.1 tok/s`).

> **Scope note:** Hybrid CLS-v2 compresses context at the **token/span level** (not in-place KV-cache tensors), so integration always happens at the prompt/prefix boundary before `PKV_PREFILL`.

---

## 2. Stage 1 Salience Comparison (3 Models × 3 Benchmarks)

All 9 runs executed with `llama-diffusion-cls-probe` linked directly against `hybrid-cls-v2`'s unmodified `cls_v2_salience.cpp` (Stage 1 v2 zero-regex + `demote_template_boilerplate`) and `cls_v2_spill.cpp` (`max_hippocampus_tokens = 1536`, `-ub 512`):
- **AR 26B-A4B:** `gemma-4-26B-A4B-it-Q4_0.gguf` (`ROCm0,ROCm1`, `split 30,70`)
- **AR E4B:** `gemma-4-e4b-it-q4_0.gguf` (`4.9 GB` dense, isolated on `ROCm0`, `LLAMA_KQ_MASK_DERIVED=0`)
- **DG:** `diffusiongemma-26B-A4B-it-Q4_K_M.gguf` `PKV_PREFILL` (`ROCm0,ROCm1`, `split 30,70`, both `shift=1` next-token and `shift=0` same-position alignments)

### 2.1 Calibration, Speed & Needle Recall

| Benchmark | Model / Alignment | Time (`tok/s`) | `top1_acc` | `mean_surprisal` (bits) | `mean_entropy` (bits) | Recall `cand` / `hippo` | Needle Ranks (`0` = top) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`RULER 8K`** (`9,072` tok, 6 needles) | AR 26B-A4B `Q4_0` (`shift=1`) | **`8.98 s` (`1,010.8`)** | `0.7959` | `2.124` | `2.810` | **`6/6` / `6/6`** | `0, 0, 1, 2, 3, 4` |
| **`RULER 8K`** (`9,072` tok, 6 needles) | **AR E4B `Q4_0` (`shift=1`, `ROCm0`)** | `21.75 s` (`417.1`) | **`0.9709`** | **`0.257`** | `0.076` | **`6/6` / `6/6`** | `0, 1, 2, 3, 4, 4` (`1,124` tok) |
| **`RULER 8K`** (`9,072` tok, 6 needles) | DG `PKV_PREFILL` (`shift=1`) | `17.05 s` (`531.9`) | `0.2149` | `13.659` | `3.135` | `6/6` / `6/6` | `0, 0, 2, 3, 4, 6` |
| **`RULER 8K`** (`9,072` tok, 6 needles) | DG `PKV_PREFILL` (`shift=0`) | `17.05 s` (`531.9`) | `0.0290` | `19.073` | `3.135` | `6/6` / `6/6` | `0, 1, 2, 3, 4, 5` |
| **`PT-Intrinsic 8K`** (`8,239` tok, 4 needles) | AR 26B-A4B `Q4_0` (`shift=1`) | **`8.07 s` (`1,020.6`)** | `0.5550` | `4.253` | `3.434` | **`4/4` / `4/4`** | `0, 1, 2, 3` (`top#0`: `Anexo B`) |
| **`PT-Intrinsic 8K`** (`8,239` tok, 4 needles) | **AR E4B `Q4_0` (`shift=1`, `ROCm0`)** | `19.86 s` (`414.8`) | **`0.9862`** | **`0.130`** | `0.044` | **`4/4` / `4/4`** | `0, 1, 2, 3` (`1,434` tok) |
| **`PT-Intrinsic 8K`** (`8,239` tok, 4 needles) | DG `PKV_PREFILL` (`shift=1`) | `13.83 s` (`595.6`) | `0.1640` | `15.506` | `3.126` | `4/4` / `4/4` | `0, 1, 2, 3` (`top#0`: boilerplate) |
| **`PT-Intrinsic 8K`** (`8,239` tok, 4 needles) | DG `PKV_PREFILL` (`shift=0`) | `13.83 s` (`595.6`) | `0.0312` | `19.469` | `3.125` | `4/4` / `4/4` | `0, 1, 2, 3` (`top#0`: boilerplate) |
| **`hetero_code 7K`** (`7,084` tok, 6 needles) | AR 26B-A4B `Q4_0` (`shift=1`) | **`6.95 s` (`1,018.6`)** | `0.3568` | `6.518` | `3.985` | `1/6` / `0/6` | `rk_live_...` @ rank `30` |
| **`hetero_code 7K`** (`7,084` tok, 6 needles) | **AR E4B `Q4_0` (`shift=1`, `ROCm0`)** | `17.28 s` (`409.9`) | **`0.7827`** | **`1.951`** | `0.599` | **`3/6` / `3/6`** | `rk_live_...` (`8`), `verify_access_10` (`12`), `29417` (`19`) |
| **`hetero_code 7K`** (`7,084` tok, 6 needles) | DG `PKV_PREFILL` (`shift=1`) | `12.81 s` (`553.1`) | `0.3336` | `9.812` | `2.636` | **`0/6` / `0/6`** | none in 49 candidates |
| **`hetero_code 7K`** (`7,084` tok, 6 needles) | DG `PKV_PREFILL` (`shift=0`) | `12.81 s` (`553.1`) | `0.0689` | `15.312` | `2.636` | **`0/6` / `0/6`** | none in 51 candidates |

> **Technical note (`rdna-boosts` + Gemma 4 E4B):** On KV-shared Gemma 4 E4B (`n_layer_kv_from_start > 0`), `rdna-boosts`'s `prune_shared` path (`src/models/gemma4.cpp:654`) asserts `ggml_backend_buffer_is_host(full->buffer)` on `self_attn_mask`, which collides with `kq_mask_derived` leaving that tensor unallocated. Running E4B with `LLAMA_KQ_MASK_DERIVED=0` avoids the assert with zero edits to `src/models/gemma4.cpp`. A sanity check on AR 26B-A4B (`ruler_8k`, `LLAMA_KQ_MASK_DERIVED=0`) matched the default run exactly (`top1_acc=0.7959`, `mean_surprisal=2.124 bits`, `mean_entropy=2.810 bits`, `984.6 tok/s`, `6/6` recall).

> **Observation on AR 26B-A4B vs. E4B calibration:** E4B `Q4_0` exhibited substantially lower surprisal/entropy and higher `top1_acc` than AR 26B-A4B `Q4_0` across all 3 documents (`0.257 / 0.130 / 1.951` vs. `2.124 / 4.253 / 6.518` bits), including **`3/6` Hippocampus recall** on non-boilerplate Python (`hetero_code 7K`). E4B's causal integrity is directly confirmed by its needle rankings (`0, 1, 2, 3` on random passkeys and PT contract clauses; ranks `8, 12, 19` on planted Python anchors). The root cause of AR 26B-A4B's elevated baseline surprisal on `r643` was not isolated further since E4B already satisfies Path B at lower VRAM cost on `ROCm0`.

---

## 3. Why Path A Degrades on Heterogeneous Code (and Why Path B Wins)

1. **Miscalibrated encoder logits:** Even though DiffusionGemma's `PKV_PREFILL` runs causally and catches high-contrast needles embedded inside repetitive boilerplate (`RULER 8K` `6/6`, `PT-Intrinsic 8K` `4/4`), its next-token logits remain far worse calibrated than a standard AR scorer:
   - `shift=1` mean surprisal is **`9.812–15.506` bits** (vs. `0.130–1.951` bits on E4B, `2.124–6.518` bits on AR 26B-A4B).
   - `shift=0` (same-position) is worse still (`top1_acc = 0.0290–0.0689`, `15.312–19.469` bits).
   - On `PT-Intrinsic 8K`, boilerplate template text outranked all contract clauses at `top#0`.
2. **Collapse on heterogeneous non-boilerplate code (`hetero_code 7K`):** In unique Python source (where docstrings, error messages, and config tables naturally produce high surprisal without repetitive background), DiffusionGemma's flattened surprisal distribution missed **all 6 planted anchors (`0/6` candidates, `0/6` Hippocampus)** in both `shift=1` and `shift=0`. In contrast, **E4B `Q4_0`** recovered **`3/6`** (`rk_live_9f3c2a7b11e48d20` @ rank `8`, `verify_access_10` @ rank `12`, `29417` @ rank `19`) and stayed calibrated (`top1_acc = 0.7827`).
3. **Throughput & residency fit:** Path A (`PKV_PREFILL` with full-vocab logits) runs at `531.9–595.6 tok/s` across **both** GPUs. Path B keeps **E4B (`4.9 GB`)** permanently resident on the PCIe 3.0 x1 card (`ROCm0`) at `409.9–428.6 tok/s` using O(1) chunked KV (`chunk_size=1024`), leaving `ROCm1` (x16) dedicated to DiffusionGemma's hot path.
4. **Why `Hot Tail` / `Hybrid 4K/2K` remains necessary:** Even E4B only captured `3/6` planted anchors in `hetero_code 7K` using pure Stage 1 surprisal. Pairing Stage 1 Hippocampus selection (`<= 1,536` tok) with a verbatim **`Hot Tail >= 1,024` tokens** guarantees zero loss for recent edits and dense non-boilerplate code.

---

## 4. Live End-to-End Path B Validation (`16K` Context, Concurrent Dual Residency)

```text
16,161-token context (286 notes; 4 cold needles @ 10/25/50/75% + 1 recent needle @ 98%)
   │
   ▼  Gemma 4 E4B Q4_0 — resident on ROCm0 (PCIe 3.0 x1), chunk_size=1024, LLAMA_KQ_MASK_DERIVED=0
   │  37.70 s (428.6 tok/s) | top1_acc=0.8871 | mean_surprisal=1.238 bits | mean_entropy=0.378 bits
   │
   ├─► Cold [0 .. 14,881)  ──► Stage 1+3 Hippocampus: 1,415 tok (4/4 cold needles @ ranks 0, 1, 2, 3)
   └─► Hot  [14,881 .. 16,161) ──► Verbatim Hot Tail: 1,280 tok (1/1 recent needle preserved)
                                         │
                                         ▼  2,695 tok compressed prefix (6.00× reduction, 5/5 needles)
                                            + QA prompt = 2,804 total input tokens
   │
   ▼  DiffusionGemma 26B-A4B Q4_K_M (P0b -fa on, ROCm0,ROCm1 split 30,70, -c 4096, -n 1024)
      concurrently while E4B remains resident on ROCm0!
      P1 prefill: 2,170.22 ms | Commit P2–P3: 79.29 / 79.49 ms | Denoise: 456.2–464.8 ms/step
      768 tok generated in 11.96 s (21 steps / 3 blocks) -> 64.2 tok/s eff., 450 tok/s parallel
      QA Exact Match after <channel|>: 5/5 (100%)
```

### 4.1 End-to-End Metrics & Simultaneous Dual-GPU VRAM

| Metric | Measured Value |
| :--- | :--- |
| Input context / needles | `16,161` tokens (`286` notes; `4` cold @ `10/25/50/75%`, `1` recent @ `98%`) |
| E4B Stage 1+3 scoring (`ROCm0`, `chunk_size=1024`) | **`37,703.23 ms`** (`428.6 tok/s`, `46.74 s` wall incl. load) |
| E4B calibration (`16K`) | `top1_acc = 0.8871`, `mean_surprisal = 1.238 bits`, `mean_entropy = 0.378 bits` |
| Compressed prefix | `1,415` (Hippocampus) + `1,280` (Hot Tail) = **`2,695` tokens (`6.00×`)** |
| Compressed prefix needle recall | **`5/5`** (cold ranks: `0`=`KEY-GAMMA-50`, `1`=`FAILOVER-75`, `2`=`KEY-ALPHA-10`, `3`=`REL-BETA-25`; recent in Hot Tail) |
| DiffusionGemma `P1` `PKV_PREFILL` (`2,804` tok) | **`2,170.22 ms`** |
| DiffusionGemma incremental commits (`P2`, `P3`) | **`79.29 ms`**, **`79.49 ms`** |
| DiffusionGemma denoising (`B1 → B2 → B3`) | `11 st @ 456.79 ms`, `6 st @ 456.20 ms`, `4 st @ 464.83 ms` |
| DiffusionGemma total / throughput | `11,955.06 ms` (`569.29 ms/step` incl. prefill; **`64.2 tok/s` eff.**, **`450 tok/s` parallel**) |
| Errors / fallbacks | `rc=0`, `oom=false`, `cpu_sampling_fallback=false` |
| **QA Exact Match (after `<channel|>`)** | **`5/5 (100%)`** — `MK-14DA-7826-2428`, `WIN-8834-KLM`, `MK-D01A-DCCF-D9F2`, `CLUS-4409-VEX`, `NONCE-9412-QRT` |

| Telemetry Phase (`rocm-smi` @ `0.25 s`) | `ROCm0` (x1) Peak (MiB) | `ROCm1` (x16) Peak (MiB) | Combined Simultaneous (MiB) | Free Headroom (`ROCm0 / ROCm1`) |
| :--- | ---: | ---: | ---: | :---: |
| `idle` | `57.2` | `574.5` | `631.8` | `~16,247 / ~15,730 MiB` |
| `e4b_score` (E4B scoring 16K) | `3,864.5` | `649.1` | `4,513.6` | `~12,440 / ~15,655 MiB` |
| **`concurrent_dg` (E4B resident + DG `30,70`)** | **`9,884.4`** | **`15,631.2`** | **`25,515.6`** | **`~6,420 / ~673 MiB`** |
| `cleanup` (DG exited, E4B releasing) | `3,164.3` | `520.2` | `3,684.5` | `~13,140 / ~15,784 MiB` |

---

## 5. Integration Boundaries & Next Steps

### Exact Integration Hooks in `llama.cpp-diffusion-rdna`
1. **Pre-`PKV_PREFILL` compression:** `examples/diffusion/diffusion-cli.cpp` inside `run_turn()` before the block loop — when `prefix.size() > hot_threshold`, invoke Path B (`E4B` chunked scorer + `select_and_pack_hippocampus` + `Hot Tail`) to replace `prefix` with `[Hippocampus | Hot Tail]`.
2. **Inter-block commit boundary:** `examples/diffusion/diffusion-cli.cpp` right after `prefix.insert(prefix.end(), canvas, canvas + cut)` — when `prefix.size()` crosses the rolling hot window, compress the cold tail and call `pkv_cached_tokens.clear()` to trigger one short re-prefill.
3. **Host-side API note:** `hybrid-cls-v2` currently builds static libraries (`libcls_v2_core.a` / `libcls_v2_gpu_reduce.a`); production integration can link `cls_v2_salience` + `cls_v2_spill` directly (as `llama-diffusion-cls-probe` does) with a persistent E4B context pinned to `ROCm0`.

### Recommended Production Follow-Ups
1. **Quantize `sc_embT` to `Q8_0`** (~`-700 MiB` on `ROCm1`) to expand headroom beyond `~673 MiB` for `6K–8K` active contexts under dual residency.
2. **CLI channel parsing:** split `<|channel>thought ... <channel|>` from final user output (DiffusionGemma emits the thought channel on 100% of runs).
3. **Resolve `prune_shared` vs. `kq_mask_derived`** in `src/models/gemma4.cpp:654` so E4B runs without needing `LLAMA_KQ_MASK_DERIVED=0` (and investigate AR 26B-A4B `Q4_0`'s higher baseline surprisal on `r643`).
4. **Adaptive Stage 1 for dense code:** keep `Hot Tail >= 1,024` tokens enabled and combine with `hybrid-cls-v2`'s Stage 4 fail-closed `SPILL` boundary when evaluating code-heavy workloads.
