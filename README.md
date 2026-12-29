# Hybrid CLS-v2 — ROCm/HIP & Vulkan Fork (`llama.cpp` + Gemma 4)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Backend: llama.cpp](https://img.shields.io/badge/Backend-llama.cpp%20(ROCm%20%7C%20Vulkan)-orange.svg)](llamacpp-overlay/README.md)
[![GPU: AMD RDNA4 gfx1200](https://img.shields.io/badge/GPU-AMD%20RDNA4%20gfx1200-ED1C24.svg)](README_ROCM.md)
[![Models: Gemma 4](https://img.shields.io/badge/Models-Gemma%204%20(E4B%20%7C%2012B%20%7C%2026B--A4B)-4285F4.svg)](RELATORIO_TESTES_GEMMA4_ROCM.md)

> **Fork Divergence Notice:** This repository forked from [`Symbolia-Assurance/hybrid-cls-v2`](https://github.com/Symbolia-Assurance/hybrid-cls-v2) (`v0.5.0`) and follows an **independent direction** focused on **native `llama.cpp` inference (Vulkan + ROCm/HIP `gfx1200`)** for AMD GPUs and **Gemma 4** models (text + multimodal vision). While upstream evolved into **`HKV-CUDA-L4 v1.3.1`** (`vLLM v1` + CUDA/Triton + NVMe L4 `O_DIRECT` on NVIDIA L40S 48 GB for `Qwen4-35B-A3B-TableFree`), this fork keeps everything **100% in RAM/VRAM** via forward-only Stage 1 compression (`ttt_steps=0`, `--gpu-reduce`), a bounded `ColdSpanPool`, and zero SSD wear — validated through **`m13`**.
>
> **Documentação em Português:** [README_ROCM.md](README_ROCM.md) · [RELATORIO_TESTES_GEMMA4_ROCM.md](RELATORIO_TESTES_GEMMA4_ROCM.md) · [llamacpp-overlay/README.md](llamacpp-overlay/README.md) · [llamacpp-overlay/PERSONA_HYBRID_MODE.md](llamacpp-overlay/PERSONA_HYBRID_MODE.md)

---

## Upstream (`HKV-CUDA-L4 v1.3.1`) vs. This Fork (`rocm-gemma4`)

| Dimension | Upstream (`Symbolia-Assurance/hybrid-cls-v2` — `HKV-CUDA-L4 v1.3.1`) | This Fork (`rocm-gemma4`) |
| :--- | :--- | :--- |
| **Stack / Backend** | `vLLM v1 (0.36.0rc1)` + CUDA/Triton (`MXFP4` Marlin, `DFlash 2`, `ReplaySSM`, 1-token static-prefix priming) on NVIDIA L40S 48 GB | **Native `llama.cpp`** (Vulkan + ROCm/HIP `gfx1200`), **`0` changes to `ggml/`** |
| **KV-Cache Strategy** | NVMe L4 `O_DIRECT` paging on SSD | **100% RAM/VRAM in-memory compression** via Stage 1 `--gpu-reduce` + `ColdSpanPool` (**Burst-Aware `4K/2K`**, zero SSD wear) |
| **Validated Models** | `Qwen4-35B-A3B-TableFree` | **Gemma 4** (`E4B`, `12B`, `26B-A4B`, text + vision `mmproj` + Dehydration A/B, **`m1`–`m13`**) |
| **Integration** | Python / vLLM / CUDA stack | **C++/HIP overlay** (`llamacpp-overlay/`) + shared library `libcls_v2.so` (`extern "C"` ABI) |
| **License** | MIT | **MIT** ([`LICENSE`](LICENSE)) |

---

## Technical Highlights (`m1`–`m13`)

- **Forward-only parity (`ttt_steps=0`):** Disabling runtime Online-TTT/LoRA preserved accuracy and KL on Gemma 4 while delivering **2.4× faster prefill** and unlocking pure inference integration inside `llama.cpp` with **zero changes to `ggml/`**.
- **On-device HIP logits reduction (`--gpu-reduce`):** A minimal `llama_set_logits_dev_cb` hook (`+49 / -15` lines in `include/llama.h` and `src/llama-context.{h,cpp}`) eliminates ~`262 GiB` of FP32 D2H transfers across a `256K` Gemma 4 (`vocab = 262,144`) prefill. Runs with **`cpu_fallback_ubatches = 0`**, **~`10–30 ms` GPU reduction per burst/compaction** (`2.44 s` total across `262,144` tokens), and **`9.54e-7`** max diff vs. CPU.
- **Zero-regex Stage 1 v2 (calibration-agnostic, `m9`):** Normalized line-skeleton boilerplate deduplication executed over an expanded pre-dedup pool **before** the `max_candidates=64` cap, combined with left sentence/line completion protecting numeric and monetary literals (e.g., `R$ 450.000,00`, `1.250`, `3.14`). Verified **`13/13 PASS`** in `llama-cls-v2-test` (including `m13` compactor tests) and **`11/11 (100%)`** on both **Gemma 4 12B (dense, 1× `ROCm1`)** and **Gemma 4 26B-A4B (MoE, 2× `ROCm0,ROCm1`)**.
- **Long Context (`256K`) with Constant Register Memory:** Gemma 4 26B-A4B `Q4_0` ingests **`262,144` tokens in `174.59 s` (`1,501.5 tok/s`, `5.43×` vs. PyTorch ROCm)** in `~15.2 GiB` total VRAM across 2× RX 9060 XT (`32 GiB` total), retaining a strictly bounded `1,536`-token Hippocampus (`seq_id=0`, SWA-safe) and `128 B` fail-closed Bloom `SPILL` filter (`FALSE_HOLDS == 0`).
- **Burst-Aware `4K/2K` Persona Mode (`m5`–`m7`):** Dual-route session manager keeping short chat turns (`<= 1,536` tok) literal in the `Hot Tail` (`~266–727 ms`/turn), while large bursts (`> 1,536` tok) bypass the `Hot Tail` into Stage 1 (`--gpu-reduce`) and a partitioned `ColdSpanPool` (`chat:12 / burst:12`). A `16,380`-token burst completes in **`12.61 s` (`1,299.3 tok/s`)** with the `Hot Tail` **100% intact (`2,340 → 2,340` tok)** and `61.9 tok/s` post-burst decode. Also validated in continuous **`90K`-token** sessions with a physical KV peak of **`9,581` tokens** inside `n_ctx=16384`.
- **Multimodal Vision (`mmproj` + Dehydration A/B, `m10`):** Both `mmproj` encoders run 100% on `ROCm1` (`gfx1200`) via `libmtmd` + `llama-mtmd-cli --jinja` (`0` shader crashes, `0` CPU fallback), hitting **`4/4` OCR** on UI screenshots (`26B-A4B`: `17.27 GiB` / `71.6–73.6 tok/s`; `12B`: `9.60 GiB` / `69.1 ms` UI encode, **`~10.9×` faster**). **Strategy A** dehydrates casual images (`<= 280` tok) to `[Memória Visual: ...]` anchors on `4K→2K` compaction (`264 → 63` tok, **`4.19×`**, up to **`~17.8×`** at `1,120` tok, `3/3` recall); **Strategy B** (*Visual Burst*) dehydrates heavy/multi-image turns immediately while leaving the `Hot Tail` intact (`1,194 → 1,194` tok, `3/3` recall). Post-image SWA invariance is bit-exact (**`max_logit_diff = 0.00000000`**) on both models.
- **Vulkan `70/30` Parity & `q4_0` KV (`m11`):** On `llama.cpp` Vulkan (`RADV GFX1200`, zero `src/`/`ggml/` edits, `q4_0` KV = **`495 MiB`**, `-fa on`), `ub=512` runs `pt_intrinsic_16k` in **`14.86 s` (`1,102.2 tok/s`, `4/4`)** vs. `18.16 s` at `ub=256`. In **`Burst-Aware 4K/2K`** with `output.weight` on `Vulkan0` (x16), normal turns average **`233.1 ms`**, `4K→2K` compaction completes in **`3.33 s`**, and the `16K` burst finishes in **`16.12 s`** (**`2.72×` faster** than placing `output.weight` on x1), keeping `Hot Tail 2,340→2,340`, `52.4 tok/s`, `14.90 GiB` VRAM, and **`3/3`** recall. Vision `m10` on Vulkan runs with **`0` shader crashes**, faster `mmproj` encode (**`512.6 ms`** UI / **`134.8 ms`** photo), **`4/4` OCR**, Dehydration B **`3/3`**, and **`max_logit_diff = 0.00000000`**.
- **Cartridge Density & RAM KV-State Swap (`m12`):** On `32K`/`64K` synthetic databases (`10/25/50` unique facts, `100%` pool→LLM conversion across all 12 configs), **`64K × 50`** achieves **`48/50` (`96%`) in `2K`** and **`50/50` (`100%`) in `4K`** (vs. `24/50` stock `24`-span cap). Full RAM swap `Present (2,955 tok) → RAM (72.53 MiB q4_0) → 4K Cartridge (85.96 ms, 18.9× faster than remat) → Filter (3/3) → Present + Inject` completes in **`1.59 s`** (`3/3` on both Q1 and Q2). SWA swap is bit-exact (`0.00000000`) below `n_swa=1,024`; above `1,024`, `kv_swa` pruning/shifting causes `0.0027` (`f16`) vs. `0.36` (`q4_0`) logit delta while preserving `top1`, `gen_exact=true`, and `3/3` recall.
- **`AmbientNoiseCompactor` + Marker Mask (`m13`):** Pure C++17 pre-Stage-1 filter (`cls_v2_noise_compactor.{h,cpp}`, built-in FIPS 180-4 SHA-256, zero external deps) replaces `base64`, `hex_dump`, `minified_json`, and `lockfile` blocks in **`1.13 ms`** CPU (`0` false positives on `25/25` facts), cutting a hostile `53.7K`-token doc (`40.5%` noise) to **`33.0K` tokens (`-38.6%`)** for **`1.61×`** faster Stage 1 (`48.77 s → 30.20 s`). Adding `build_noise_marker_token_mask()` eliminates the marker `sha256` surprisal trap (**`0` wasted spans / `0` tokens** vs. `28` naive / `24` control), lifting `2K`-pool recall from **`84% → 100%` (`25/25`)** and stock `m9` (`1,536` tok / `24` spans) from **`15/25 → 22/25` (`+28 pp`)**.

---

## Validated Benchmarks Summary (`m1`–`m13`, 2× RX 9060 XT `gfx1200`)

| Milestone | Runtime / Model | Key Configuration | Headline Result |
| :--- | :--- | :--- | :--- |
| **`m1`** | `llama.cpp` Vulkan · E4B `Q4_0` | `Vulkan0`, CPU-reduce | **`16/16` (`100%`)** (`RULER 16k–64k` + `PT 16k`), `1,275–1,348 tok/s` |
| **`m2`** | `llama.cpp` Vulkan · 26B-A4B `Q4_0` | `Vulkan1,Vulkan0`, `ub=256` | **`28/28` (`100%`)**, `256K` in `274.92 s` (`953.5 tok/s`), `~14.83 GiB` |
| **`m3`** | `rdna-boosts` ROCm · 26B-A4B `Q4_0` | `ROCm0,ROCm1`, CPU-reduce | `27/28`, `256K` in `271.40 s` (`965.9 tok/s`, `30.71 s` CPU reduction) |
| **`m4`** | `rdna-boosts` ROCm · 26B-A4B `Q4_0` | `ROCm0,ROCm1`, **`--gpu-reduce ub=512`** | `256K` in **`176.29 s` (`1,487.0 tok/s`)**, `2.43 s` GPU reduce, `fb=0` |
| **`m5`–`m6`** | `rdna-boosts` ROCm · 26B-A4B `Q4_0` | `Hybrid 4K/2K`, `n_ctx=8192` | `64K` (`64` turns): `100.75 s`, `726.6 ms` normal turn, `66.0 tok/s`, `16.07 GiB`, **`8/8`** |
| **`m7`** | `rdna-boosts` ROCm · 26B-A4B `Q4_0` | `Burst-Aware 4K/2K` (`thr=1536`) | `16.38K` burst in `12.63 s`, `Hot Tail 2,340→2,340`, `61.9 tok/s`, **`3/3`** |
| **`m8`→`m9`** | `rdna-boosts` ROCm · **12B Denso `Q4_0`** | `1× ROCm1`, `--gpu-reduce ub=512` | **`4/11 → 11/11` (`100%`, `+63.6 pp`)**, `9.43 GiB` (`n_ctx=8192`), `256K` `380.16 s` (`689.6 tok/s`) |
| **`m9`** | `rdna-boosts` ROCm · **26B-A4B `Q4_0`** | `2× ROCm0,ROCm1`, `--gpu-reduce ub=512` | **`11/11` (`100%`)**, **`256K` in `174.59 s` (`1,501.5 tok/s` record)**, `16K` burst `12.61 s` |
| **`m10`** | `rdna-boosts` ROCm + `libmtmd` | `26B-A4B` & `12B`, `n_ctx=8192` | **`4/4` OCR**, `12B` encode **`69.1 ms`** (`~10.9×`), Dehydration `4.19×` (`3/3`), SWA **`max_logit_diff=0.0`** |
| **`m11`** | `llama.cpp` Vulkan + `libmtmd` | `26B-A4B`, `70/30`, `q4_0` KV + `-fa on`, `ub=512` | `pt_16k` **`14.86 s` (`4/4`)**, `4K→2K` **`3.33 s`**, `16K` burst **`16.12 s` (`3/3`)**, `14.90 GiB`, Vision encode **`512.6 / 134.8 ms`** (`4/4` OCR, SWA `0.0`) — [`m11`](benchmarks/results/llama_cpp_vulkan_26b_a4b/m11_vulkan_m9_m10_70_30.json) |
| **`m12`** | `llama.cpp` Vulkan · `26B-A4B` | `70/30`, `q4_0` KV + `-fa on`, `ub=512`, `state_seq` | `64K×50`: **`48/50` (`96%`) in `2K`**, **`50/50` (`100%`) in `4K`**; RAM swap `72.5 MiB` → `4K` load **`85.96 ms` (`18.9×`)**, round-trip **`1.59 s`**, Q1/Q2 **`3/3`** — [`m12`](benchmarks/results/llama_cpp_vulkan_26b_a4b/m12_cartridge_density_and_swap.json) |
| **`m13`** | `llama.cpp` Vulkan · `26B-A4B` | `AmbientNoiseCompactor` + *marker mask*, `2K` pool | `1.13 ms` CPU, **`-38.6%` tokens** (`53.7K→33.0K`), **`1.61×`** Stage 1 (`30.20 s`), **`0` wasted spans**, recall **`84%→100%` (`25/25`)**, **`13/13 PASS`** — [`m13`](benchmarks/results/llama_cpp_vulkan_26b_a4b/m13_ambient_noise_compactor.json) |

> Detailed per-test receipts are stored in [`benchmarks/results/`](benchmarks/results/). Note that PyTorch ROCm streaming (`gemma4_q4_loader.py`) is also preserved in this repository (`24/24` on RULER `4k → 256K` in `947.20 s`, `~20.57 GiB` VRAM).

---

## Architecture Pattern: RAG as a Cartridge Router (`m12`–`m13`)

Vector RAG remains essential for large-scale indexing, but individual retrieved chunks are narrow and fragmented — while feeding massive raw documents directly to an LLM hits VRAM and latency ceilings. With **CLS-v2 (`m12` + `m13`)**, RAG acts as a **cartridge router**: instead of returning isolated snippets, it selects a cohesive **`32K–64K` token cartridge** that is already pre-filtered (`AmbientNoiseCompactor`, **`1.13 ms`**, **`0` noise-wasted spans**) and compacted into **`2K–4K` tokens** (**`48/50` to `50/50`** facts preserved with **`100%` pool→LLM conversion**).

At query time, the engine performs **RAM Context Swap** (`llama_state_seq_get_data` / `set_data` over `q4_0` KV): it snapshots the active session (**`~72.5 MiB`**), loads the target cartridge (**`85.96 ms`**, **`18.9×`** faster than token rematerialization), extracts only the relevant facts (**`3/3`**), and restores the original conversation while injecting the filtered summary — **`~1.59 s`** full round-trip, zero SSD wear, and an intact `Hot Tail`.

```text
Active Session (Hot Tail) ──[Swap Out: 72.5 MiB q4_0]──▶ RAM Snapshot
                                                             │
RAG Router ──▶ 32K–64K Cartridge (2K–4K KV, 85.96 ms) ──▶ Filter (3/3)
                                                             │
Active Session (Restored) ◀──[Swap In + Inject Summary: ~1.59 s total]
```

---

## Repository Structure & Quick Links

```text
.
├── llamacpp-overlay/                    # C++17 / HIP overlay for llama.cpp & rdna-boosts
│   ├── tools/cls-v2/                    # Stage 1 v2, Stage 3 SWA KV, Stage 4 Bloom, HIP kernel, hybrid sim, vision study
│   ├── patches/0001-gpu-logits-reduce.patch  # Optional minimal hook (0 lines in ggml/)
│   ├── scripts/apply-to-llamacpp.sh     # Idempotent installer (--with-gpu-reduce optional)
│   ├── PERSONA_HYBRID_MODE.md           # Burst-Aware 4K/2K & multimodal dehydration guide (PT-BR)
│   └── README.md                        # Vulkan & ROCm/HIP build instructions (PT-BR)
├── hybrid_cls_v2/                       # Original Python/PyTorch CLS-v2 core + Gemma 4 Q4_0 streaming loader
├── benchmarks/results/                  # Sanitized JSON receipts (PyTorch ROCm + m1–m13 llama.cpp)
├── README_ROCM.md                       # Consolidated ROCm & Gemma 4 summary (PT-BR)
├── RELATORIO_TESTES_GEMMA4_ROCM.md      # Full technical report (PT-BR)
└── LICENSE                              # Standard MIT License
```

### Quickstart

```bash
# Python unit tests (43 tests)
.venv/bin/pytest -q

# Apply C++/HIP overlay to llama-cpp-rdna-boosts (ROCm/HIP gfx1200)
./llamacpp-overlay/scripts/apply-to-llamacpp.sh /path/to/llama-cpp-rdna-boosts --with-gpu-reduce
```

For full Vulkan and ROCm/HIP build commands (including asymmetric multi-GPU `output.weight` placement and `--jinja` usage with `llama-mtmd-cli`), see [`llamacpp-overlay/README.md`](llamacpp-overlay/README.md) and [`llamacpp-overlay/PERSONA_HYBRID_MODE.md`](llamacpp-overlay/PERSONA_HYBRID_MODE.md).

---

## Roadmap (`m14+` — Portable Ideas for `llama.cpp` Vulkan/ROCm)

Completed and upcoming additions suited for consumer AMD GPUs (RAM/VRAM-only, zero SSD paging):

- [x] **`AmbientNoiseCompactor` (`m13`, done):** Pure C++17 pre-Stage-1 filter replacing high-entropy blobs (`base64`, `hex_dump`, `minified_json`, `lockfile`) with hashed markers + `build_noise_marker_token_mask()`, achieving **`0` wasted slots**, **`-38.6%` tokens**, **`1.61×`** Stage 1 speedup, and **`25/25` (`100%`)** recall.
- [ ] **Per-`source_id` Invalidation (`update_diff` in `ColdSpanPool`):** Update only the spans belonging to modified files without re-ingesting the entire document.
- [ ] **Session Cartridge Persistence (`ColdSpanPool` on disk):** Save and reload compacted span pools across sessions.

---

## Credits & License

- **Upstream Algorithm & Base (`v0.5.0`):** [`Symbolia-Assurance/hybrid-cls-v2`](https://github.com/Symbolia-Assurance/hybrid-cls-v2)
- **Inference Runtimes (not vendored here):** [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (Vulkan) and [`stew675/llama-cpp-rdna-boosts`](https://github.com/stew675/llama-cpp-rdna-boosts) (ROCm/HIP `gfx1200`)
- **License:** Released under the standard **MIT License** — see [`LICENSE`](LICENSE).
