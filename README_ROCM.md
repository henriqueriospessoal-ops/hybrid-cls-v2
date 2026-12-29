# Hybrid CLS-v2 — ROCm & Gemma 4 Fork

Este fork estende o repositório upstream [`Symbolia-Assurance/hybrid-cls-v2`](https://github.com/Symbolia-Assurance/hybrid-cls-v2) (`v0.5.0`, licença [`MIT`](LICENSE) preservada integralmente) para **GPUs AMD ROCm (`gfx1200`)** e modelos **Gemma 4** (denso **E4B-it BF16** e MoE **26B-A4B-it QAT `Q4_0`**).

> 📄 **Relatório completo em português:** [RELATORIO_TESTES_GEMMA4_ROCM.md](RELATORIO_TESTES_GEMMA4_ROCM.md)
> 🧩 **Overlay C++/HIP (`llama.cpp` & `rdna-boosts`, `MIT`):** [llamacpp-overlay/README.md](llamacpp-overlay/README.md)
> 📊 **Recibos JSON verificados:** [gemma4_e4b_rocm/](benchmarks/results/gemma4_e4b_rocm/) · [gemma4_26b_a4b_rocm/](benchmarks/results/gemma4_26b_a4b_rocm/) · [llama_cpp_vulkan_e4b/](benchmarks/results/llama_cpp_vulkan_e4b/) · [llama_cpp_vulkan_26b_a4b/](benchmarks/results/llama_cpp_vulkan_26b_a4b/) · [llama_cpp_rdna_boosts_26b_a4b/](benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/) · [llama_cpp_rdna_boosts_12b/](benchmarks/results/llama_cpp_rdna_boosts_12b/)

---

## Principais Descobertas

1. **Paridade forward-only (`ttt_steps=0`):** desligar o Online-TTT (Stage 2) manteve a mesma acurácia e KL no Gemma 4 E4B-it (`100%` no RULER `16k`, `100%` E2E no `code_qa 16k`) com prefill **2,4× mais rápido** e sem necessidade de autograd/AdamW em tempo de inferência — abrindo caminho direto para motores como `llama.cpp`.
2. **Stage 1 v2 (zero-regex):** a deduplicação por esqueleto normalizado de templates (`router.py`) eliminou a expulsão de âncoras únicas por *boilerplate* repetitivo, levando o E4B-it a **`100%` raw no `code_qa 16k`** (KL **1.133× menor**: `1.1918 → 0.001052`) e **`100%` no RULER `16k–128k`** com **0 escalações**.
3. **Gemma 4 26B-A4B `Q4_0` streaming (`4k → 256K`):** com o loader forward-only zero-`mmap` ([gemma4_q4_loader.py](hybrid_cls_v2/gemma4_q4_loader.py)), o modelo de `48,1 GiB` rodou em `16,5 GiB` sobre **2× RX 9060 XT (32 GiB totais)** atingindo **`24/24` (100%)** no RULER `4k → 262.144` tokens, **0 escalações**, registro fixo de **`21,92 MiB`** e VRAM plana de **`20,57–20,60 GiB`**.

---

## Ambiente Testado (ROCm `gfx1200`)

| Item | Especificação |
| :--- | :--- |
| GPUs | 2× **AMD Radeon RX 9060 XT 16 GiB** (`gfx1200`, `31,84 GiB` totais) |
| Software | Python `3.12.16`, `torch 2.13.0+rocm7.1`, `hip 7.1.52802`, `transformers 5.8.0`, `accelerate 1.11.0`, `peft 0.18.1`, `safetensors 0.8.0` |
| SDPA | `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` |
| Kernels externos | `flash_attn`, `fla` e `causal_conv1d` não utilizados (PyTorch/ROCm nativo) |

> **Atenção (`gfx1200`):** **NÃO** defina `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Essa flag causa `HSA_STATUS_ERROR_ILLEGAL_INSTRUCTION` (`0x2a`) e `HSA_STATUS_ERROR_EXCEPTION` (`0x1016`) nesta arquitetura.

---

## Resultados Resumidos (`ttt_steps=0`, Stage 1 v2 zero-regex)

| Suíte / Teste | E4B-it BF16 | 26B-A4B `Q4_0` | Full KV (26B-A4B `Q4_0`) |
| :--- | :---: | :---: | :---: |
| **RULER `4k–256K`** | `4/4` (`16k`, `32k`, `64k`, `128k`) | **`24/24` (`4k → 262.144`)**, `0` esc. | `4/4` (`4k`, `16k`), **OOM em `32k`** |
| **Registro CLS fixo** | `17,32 MiB` (`B=32 MiB`) | **`21,92 MiB`** (`B=32 MiB`) | `3,52 GiB` (`16k`) / `~55 GiB` est. (`256K`) |
| **VRAM de pico (prefill)** | `17,82–17,83 GiB` (`16k–128k`) | **`20,57–20,60 GiB` (`4k–256K`)** | `21,81 GiB` (`16k`) / OOM (`32k`) |
| **`code_qa 16k` (raw / E2E)** | **`100% / 100%`** (`3/3` flips, KL `0.001052`) | **`100% / 100%`** (`3/3` flips, KL `0.018399`) | `100%` (`3/3` flips) |
| **`document_qa 16k` (`update_diff`)** | **`8/8`** (`45,42×`, KL `0.0`) | **`8/8`** (`32,84×`, KL `1.1e-5`) | `8/8` |
| **Query p50 (`16k`)** | `178,4 ms` (`1,211×` vs Full)* | **`1.957,3 ms` (`1,158×` vs Full)** | `2.266,6 ms` |
| **`intrinsic_zero_regex 16k` (FR+SQL)** | **`6/6`**, KL `0.000058` | **`6/6`**, KL `0.055631` | `6/6` |
| **Overload SPILL (`10→100` secrets)** | `FALSE_HOLDS = 0` | **`FALSE_HOLDS = 0`** (`bloom=26,76%`) | — |
| **Português `16k` zero-regex (L6)** | **`4/4` (100%)**, KL `0.0150` | `3/4` (recusa honesta em `pt_liability_cap`) | `4/4` |

*\* Suite D do E4B medida no baseline `parity_5suite_4k_32k.json` (`10` queries, `ttt=1`).*

### Port Nativo Forward-Only (`llamacpp-overlay/` — Vulkan & ROCm/HIP `gfx1200`)

Com `ttt_steps=0` + Stage 1 v2 (expansão direita-primeiro com corte por `\n`), o overlay [`llamacpp-overlay/`](llamacpp-overlay/README.md) (`MIT`, **0 alterações em `ggml/`**) separa explicitamente **dois modos de uso** sobre [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (Vulkan, sem patch) e [`stew675/llama-cpp-rdna-boosts`](https://github.com/stew675/llama-cpp-rdna-boosts) (ROCm/HIP `gfx1200`, com kernel HIP de redução de logits na GPU):

#### Modo 1 — Ingestão de Documentos / Contexto Massivo (`llama-cls-v2-bench`)

Para ingerir documentos grandes de uma vez (até `256K` tokens, sem limitação de janela literal de `2K/4K`).

- **Gemma 4 E4B-it `Q4_0` (`Vulkan0`):** **`16/16` (100%)** (`RULER 16k–64k` + `PT 16k`), **`1.275–1.348 tok/s`** (`~1,33×` vs PyTorch BF16), `mat ~229 ms`, SWA `max_logit_diff = 0.00000000`.
- **Gemma 4 26B-A4B `Q4_0` — comparativo em `262.144` tokens (256K):**

| Runtime / Configuração | Prefill 256K | Throughput | VRAM total | Redução | `mat` / query | Acurácia |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch ROCm `Q4_0` | `947,20 s` (`15m 47s`) | `276,8 tok/s` | `~20,57 GiB` | — | `~3,46 s` / `~1.957 ms` | `27/28` (`4/4` em 256K) |
| `llama.cpp` Vulkan (`ub=256`) | `274,92 s` (`4m 35s`) | `953,5 tok/s` | `~14,83 GiB` | `30,71 s` CPU | `413 ms` / `310–389 ms` | **`28/28` (100%)** |
| `rdna-boosts` ROCm CPU-red (`ub=256`) | `271,40 s` (`4m 31s`) | `965,9 tok/s` | `~14,83 GiB` | `30,71 s` CPU | `845 ms` / `290–311 ms` | `27/28` (`4/4` em 256K) |
| `rdna-boosts` ROCm GPU-red (`ub=256`) | `233,07 s` (`3m 53s`) | `1.124,7 tok/s` | `~14,83 GiB` | **`2,64 s` GPU** + `0,06 s` CPU | `846 ms` / `296–310 ms` | `27/28` (`4/4` em 256K) |
| **`rdna-boosts` ROCm GPU-red (`ub=512`, destaque)** | **`174,59 s` (`2m 55s`)** *(m9; m4: `176,29 s`)* | **`1.501,5 tok/s` (`5,43×`)** | **`~15,21 GiB`** | **`2,44 s` GPU** + `0,08 s` CPU | **`506,2 ms`** / **`295–309 ms`** | **`4/4` (100% em 256K)** |

> **Nota (`ub=1024` A/B):** `ruler_262144` fechou em **`213,93 s`** (`1.225,4 tok/s`, `4/4`, mas `3/4` em `pt_intrinsic_16k`) porque o `<bos>` prepend nos chunks `c_start > 0` transforma `1024` tokens em **`1025`**, disparando `313` forwards extras de 1 token sem saída (`ubatches=628` em `ub=1024` e `943` em `ub=512`). Por isso, **`--micro-batch 512`** é o padrão recomendado.

#### Modo 2 — Sessão Contínua / Persona (`llama-cls-v2-hybrid-sim`)

Para chat/assistentes multi-turno (`0 → 64K`), preservando as últimas mensagens literais em janela quente com compactação SWA-safe dos turnos antigos. Veja o guia dedicado em [`llamacpp-overlay/PERSONA_HYBRID_MODE.md`](llamacpp-overlay/PERSONA_HYBRID_MODE.md).

| Perfil (`ROCm0,ROCm1`, `--gpu-reduce --micro-batch 512`) | `64K` total | Turno normal (`mean`) | Pausa compact. (`mean`) | Decode / TTFT (`64K`) | VRAM total | Probes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Always-On` (`n_ctx=4096`)** | **`96,16 s`** | — | **`~1,50 s`** | **`68,0 tok/s`** / **`51,8 ms`** | **`15,21 GiB`** | **`8/8` (`100%`)** |
| **`Hybrid 4K/2K` (`n_ctx=8192`, recomendado p/ persona)** ⭐ | `100,75 s` | **`726,6 ms`** (`43/64`) | `3,31 s` | **`66,0 tok/s`** / **`54,6 ms`** | `16,07 GiB` (`+0,86 GiB`) | **`8/8` (`100%`)** |
| `Hybrid 16K/12K` (`n_ctx=20480`) | `142,90 s` (`6,75 s` em `8K`) | `853,0 ms` (`54/64`) | `9,68 s` | `39,0 tok/s` / `90,1 ms` | `18,65 GiB` (`+3,44 GiB`) | `7/8` (trunc. 24 tok) |

- **Modo Burst-Aware (`--burst-threshold 1536`, `m7`):** chat curto (`<= 1.536` tok) vai direto à `Hot Tail` (`~265,6 ms`/turno) e rajadas grandes (`> 1.536` tok) seguem para Stage 1 (`--gpu-reduce`) entrando no `ColdSpanPool` particionado (`chat:12 / burst:12`). No teste `4K/2K + rajada 16K` (`pt_intrinsic_16k`), absorveu **`16.380` tok em `12,63 s`** (`10,79 s` Stage 1 + `1,83 s` remat., `1.297,3 tok/s`, `fb=0`), manteve a **`Hot Tail` intacta (`2.340 → 2.340`)**, decode **`61,5 → 61,9 tok/s`**, TTFT **`57,3 ms`**, **`16,07 GiB`** VRAM e **`3/3` (`100%`)** nos probes A/B/C.

#### Denso 12B (`1× ROCm1`) vs. MoE 26B-A4B (`2× ROCm0,ROCm1`) (`m8` → `m9`)

Comparativo direto com `--gpu-reduce --micro-batch 512` (`cpu_fallback_ubatches = 0` em ambos; 12B em `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf`, 48 camadas densas). Após as correções de saliência do **`m9`** (priorização de não-*boilerplate* + pool ampliado antes do corte `max_candidates=64` em `demote_template_boilerplate()` + `is_real_sentence_end_at()` / Pass 4 protegendo literais como `R$ 450.000,00`; `9/9 PASS` no `llama-cls-v2-test`), ambos os modelos atingem **`11/11` (`100%`)**:

| Métrica (`m9`) | Gemma 4 12B Denso (`1× ROCm1`) | Gemma 4 26B-A4B MoE (`2× ROCm0,ROCm1`) |
| :--- | :---: | :---: |
| **Arquitetura** | 48 camadas densas (`embd=3840`) | 30 camadas MoE (`~4B` ativos) |
| **`pt_intrinsic_16k` (`4` probes)** | **`4/4`** *(m8: `2/4`)* · `24,44 s` (`670,3 tok/s`) | **`4/4`** · **`11,75 s` (`1.394,3 tok/s`)** |
| **Prefill 256K (`ruler_262144`)** | **`4/4`** *(m8: `0/4`)* · `380,16 s` (`689,6 tok/s`) | **`4/4`** · **`174,59 s` (`1.501,5 tok/s`, `2,18×`)** ⭐ |
| **Rajada 16K (`burst-test`, `16.380` tok)** | **`3/3`** *(m8: `2/3`)* · `27,41 s` (`597,7 tok/s`) | **`3/3`** · **`12,61 s` (`1.299,3 tok/s`, `2,17×`)** |
| **TTFT / Decode (`burst-test` pós-rajada)** | `55,7 ms` / `33,8 tok/s` (`Hot Tail 2.340→2.340`) | `57,5 ms` / **`61,9 tok/s` (`1,83×`)** (`Hot Tail 2.340→2.340`) |
| **VRAM (`n_ctx=4096` / `n_ctx=8192`)** | **`8,12 GiB`** / **`9,43 GiB`** (`KV 2.688 MiB`) | `15,21 GiB` / `16,07 GiB` (`KV 1.760 MiB`, **`-34,5%`**) |
| **Paridade GPU vs. CPU (`--parity-test`)** | `PASS` (`0/1024`, `9.54e-7`) | `PASS` (`0/1024`, `9.54e-7`) |
| **Acurácia total (`11` probes)** | **`11/11` (`100%`, `+63,6 pp` vs `m8`)** | **`11/11` (`100%`, regressão zero)** |

> **Conclusão técnica:** o Stage 1 v2 corrigido (`m9`, overhead `< 0,2%`) tornou o algoritmo **agnóstico à calibração de logits** entre arquiteturas densas (48 camadas, 1 GPU) e MoE (30 camadas, 2 GPUs). O **12B denso** viabiliza portabilidade real em **1 única GPU de 12–16 GiB** (`9,43 GiB` no modo persona `4K/2K`, `11/11`), enquanto o **26B-A4B MoE** segue como o par mais veloz e eficiente (**`1.501,5 tok/s`** em 256K — novo recorde, `-34,5%` de KV cache e `~1,8×` no decode).

#### Visão Multimodal em ROCm (`gfx1200`) & Compressão `Burst-Aware 4K/2K` (`m10`)

Validado com `libmtmd` + `llama-mtmd-cli` (`--jinja`) e `llama-cls-v2-vision-study` (`if(TARGET mtmd)`), **`0` crashes e `0` fallback CPU no encoder**:

| Métrica (`n_ctx=8192`, `ub=512`) | Gemma 4 26B-A4B (`ROCm0,ROCm1`) | Gemma 4 12B (`ROCm1`) |
| :--- | :---: | :---: |
| **`mmproj` / VRAM total (`+Δ`)** | ViT 27L `1,14 GiB` · `17,27 GiB` (`+1,20 GiB`) | Unificado `167 MiB` (`vision+audio`) · **`9,60 GiB` (`+0,17 GiB`)** |
| **Encode UI (`1280×720`) / Foto (`640×488`)** | `754,7 ms` / `335,7 ms` | **`69,1 ms` / `35,9 ms` (`~10,9×` mais rápido)** |
| **Decode pós-imagem / OCR UI** | **`71,6–73,6 tok/s`** · **`4/4`** | `37,5–38,4 tok/s` · **`4/4`** |
| **Desidratação A (`4K→2K`) / B (*Visual Burst*)** | `4,19×` (`3/3`) / `2,74×` (`3/3`, `Hot Tail 1.194→1.194`) | `4,19×` (`3/3`) / `2,77×` (`3/3`, `Hot Tail 1.194→1.194`) |
| **Invariância SWA pós-imagem** | **`max_logit_diff = 0.00000000` (`PASS`)** | **`max_logit_diff = 0.00000000` (`PASS`)** |

#### Validação Vulkan `70/30` (`m11`, CPU-reduce, `q4_0` KV `495 MiB` + `-fa on`)

Com as novas flags opcionais (`--tensor-split`, `--main-gpu`, `--kv-q4`, `--fa on|off|auto`) no `llama.cpp` Vulkan (`0` alterações em `src/`, `ggml/` e `include/`), `gemma-4-26B-A4B-it-Q4_0.gguf` + `mmproj` `1,14 GiB`:

- **`pt_intrinsic_16k` (A/B `micro-batch`):** `ub=512` em **`14,86 s` (`1.102,2 tok/s`, `4/4`)** vs. `ub=256` em `18,16 s` (`902,2 tok/s`, `4/4`).
- **`Burst-Aware 4K/2K` (`output.weight` em `Vulkan0` x16 vs. `Vulkan1` x1):** turno normal **`233,1 ms`** (vs. `267,3 ms` ROCm), compactação `4K → 2K` em **`3,33 s`** (vs. `3,98 s` ROCm e `6,74 s` com `output.weight` na x1), rajada `16K` em **`16,12 s`** (**`2,72×`** mais rápida que `41,19 s` com `output.weight` na x1), **`Hot Tail 2.340 → 2.340`**, decode pós-rajada **`52,4 tok/s`** (`TTFT 69,1 ms`), **`14,90 GiB`** VRAM (`-1,17 GiB` vs. ROCm `f16` KV) e **`3/3` (`100%`)**.
- **Visão `m10` no Vulkan (`mmproj` em `Vulkan0`):** **`0` crashes de shader**, encode **`512,6 ms`** (UI) / **`134,8 ms`** (foto), **`4/4` OCR**, Desidratação A `2/3` / B **`3/3`** (`Hot Tail 1.194 → 1.194`) e invariância SWA pós-imagem **`max_logit_diff = 0.00000000` (`PASS`)**.

#### Densidade de Cartuchos & Swap via RAM (`m12`) e `AmbientNoiseCompactor` (`m13`) — Vulkan `70/30`

Ambos validados no `llama.cpp` Vulkan (`gemma-4-26B-A4B-it-Q4_0.gguf`, `Vulkan1,Vulkan0`, `70/30`, `output.weight` na `Vulkan0` x16, `kv=q4_0`, `-fa on`, `ub=512`, `n_ctx=8192`, `14,91 GiB` VRAM, **`0` linhas alteradas em `src/`, `ggml/` e `include/`**, **`13/13 PASS`** em `llama-cls-v2-test`):

- **`m12` — Densidade de Cartuchos (`32K`/`64K`) + Swap via RAM (`llama_state_seq_get/set_data`):**
  - **Retenção (`100%` conversão pool → LLM nas 12 combinações):** em `64K × 50` fatos únicos, alcançou **`48/50` (`96%`) em `2K`** e **`50/50` (`100%`) em `4K`** (vs. `24/50` no teto fixo de `24` spans do `m9` stock).
  - **Swap completo (`Present 2.955 tok → RAM → Cartucho → Filtro → Present + Injeção`):** snapshot `q4_0` de **`72,53 MiB`** (`148,4 ms` save / `80,2 ms` restore); carregamento do cartucho `4K` via `state_seq` em **`85,96 ms`** (**`18,9×`** mais rápido que `1.621,7 ms` de rematerialização); round-trip total em **`1,59 s`** (`3/3` em Q1 e Q2).
  - **Invariância SWA no swap:** bit-exact (**`0.00000000`**) abaixo de `n_swa=1.024`; acima de `1.024`, a poda/deslocamento de `kv_swa` gera desvio de `0.0027` (`f16`) vs. `0.36` (`q4_0`), preservando `top1`, `gen_exact=true` e `3/3` nas queries finais.
- **`m13` — `AmbientNoiseCompactor` (C++17 puro, SHA-256 FIPS 180-4 próprio) + `build_noise_marker_token_mask()`:**
  - Documento hostil de **`53.707` tokens** (`40,5%` de ruído em `36` blocos: `base64`, `hex_dump`, `minified_json`, `lockfile` + `25` fatos únicos): pré-filtro em **`1,13 ms`** em CPU (`0` falsos positivos, `25/25` fatos intactos), reduzindo para **`32.982` tokens (`-38,6%`)**.
  - **Stage 1 `1,61×` mais rápido** (`48,77 s → 30,20 s`, `fb=0`); com **`build_noise_marker_token_mask()`** eliminando o falso pico de surpresa do digest `sha256` nos marcadores `[noise_shed: ...]`, o desperdício cai de `24` spans / `1.269` tok (controle) e `28` spans / `1.171` tok (*naive*) para **`0` spans / `0` tok**, elevando o recall no pool `2K` de **`84% → 100%` (`25/25`)** e o `stock m9` (`1.536` tok / `24` spans) de **`15/25 → 22/25` (`+28 pp`)**.

- Recibos: [m1_e4b_q4_0_vulkan.json](benchmarks/results/llama_cpp_vulkan_e4b/m1_e4b_q4_0_vulkan.json) · [m2_26b_a4b_q4_0_vulkan.json](benchmarks/results/llama_cpp_vulkan_26b_a4b/m2_26b_a4b_q4_0_vulkan.json) · [m3_26b_a4b_q4_0_rdna_rocm.json](benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/m3_26b_a4b_q4_0_rdna_rocm.json) · [m4_26b_a4b_q4_0_rdna_gpu_reduce.json](benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/m4_26b_a4b_q4_0_rdna_gpu_reduce.json) · [m5_hybrid_vs_always_on_64k.json](benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/m5_hybrid_vs_always_on_64k.json) · [m6_hybrid_4k_2k_persona_64k.json](benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/m6_hybrid_4k_2k_persona_64k.json) · [m7_burst_aware_hybrid_persona.json](benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/m7_burst_aware_hybrid_persona.json) · [m8_12b_q4_0_single_gpu_rocm1.json](benchmarks/results/llama_cpp_rdna_boosts_12b/m8_12b_q4_0_single_gpu_rocm1.json) · [m9_salience_fix_12b_and_26b_regression.json](benchmarks/results/llama_cpp_rdna_boosts_12b/m9_salience_fix_12b_and_26b_regression.json) · [m10_vision_rocm_multimodal_study.json](benchmarks/results/m10_vision_rocm_multimodal_study.json) · [m11_vulkan_m9_m10_70_30.json](benchmarks/results/llama_cpp_vulkan_26b_a4b/m11_vulkan_m9_m10_70_30.json) · [m12_cartridge_density_and_swap.json](benchmarks/results/llama_cpp_vulkan_26b_a4b/m12_cartridge_density_and_swap.json) · [m13_ambient_noise_compactor.json](benchmarks/results/llama_cpp_vulkan_26b_a4b/m13_ambient_noise_compactor.json).

---

## Padrão Arquitetural: RAG como Roteador de Cartuchos (`m12`–`m13`)

O RAG vetorial continua essencial para indexação em larga escala, mas tem um limite prático de tamanho por bloco (*chunk*) recuperado — enquanto a LLM pura esbarra em custo e VRAM para digerir documentos massivos de uma só vez. Com o **CLS-v2 (`m12` + `m13`)**, o RAG atua como **roteador de cartuchos**: em vez de retornar apenas fragmentos isolados, ele aponta para um **cartucho coeso de `32K–64K` tokens** já pré-filtrado (`AmbientNoiseCompactor`, **`1,13 ms`**, **`0` spans desperdiçados com ruído**) e compactado em **`2K–4K` tokens** (**`48/50` a `50/50`** fatos preservados com **`100%` de conversão pool → LLM**).

Na hora da consulta, o motor faz **Swap de Contexto via RAM** (`llama_state_seq_get_data` / `set_data` em KV `q4_0`): salva a sessão ativa (**`~72,5 MiB`**), carrega o cartucho (**`85,96 ms`**, **`18,9×`** mais rápido que rematerializar tokens), extrai apenas os fatos relevantes (**`3/3`**) e restaura a conversa original injetando o resumo filtrado — tudo em **`~1,59 s`** de round-trip, sem desgastar SSD e sem poluir a `Hot Tail`.

```text
Sessão Ativa (Hot Tail) ──[Swap Out: 72,5 MiB q4_0]──▶ Snapshot em RAM
                                                            │
Roteador RAG ──▶ Cartucho 32K–64K (2K–4K KV, 85,96 ms) ──▶ Filtro (3/3)
                                                            │
Sessão Ativa (Restaurada) ◀──[Swap In + Injeção do Resumo: ~1,59 s total]
```

---

## Divergência do Upstream & Roadmap (`m14+`)

Enquanto o upstream [`Symbolia-Assurance/hybrid-cls-v2`](https://github.com/Symbolia-Assurance/hybrid-cls-v2) evoluiu para **`HKV-CUDA-L4 v1.3.1`** (`vLLM v1 0.36.0rc1` + CUDA/Triton + `MXFP4` Marlin / `DFlash 2` / `ReplaySSM` + NVMe L4 `O_DIRECT` em L40S 48 GB com `Qwen4-35B-A3B-TableFree`), este fork (`rocm-gemma4`) mantém foco 100% em **`llama.cpp` nativo (Vulkan + ROCm/HIP `gfx1200`)**, **0 alterações em `ggml/`**, **sem desgaste de SSD** e **Gemma 4** validado até o marco **`m13`** (veja tabela comparativa completa em [README.md](README.md)).

### Roadmap (`m14+` — Ideias portáveis para `llama.cpp` Vulkan/ROCm)

- [x] **`AmbientNoiseCompactor` (concluído em `m13`):** pré-filtro C++17 substituindo blobs de alta entropia (`base64`, `hex_dump`, `minified_json`, `lockfile`) por marcadores com hash + `build_noise_marker_token_mask()`, zerando desperdício de slots (`0` spans / `0` tok) e elevando o recall em `2K` para `25/25` (`100%`).
- [ ] **Invalidação por `source_id` (`update_diff` no `ColdSpanPool`):** atualizar apenas spans de arquivos modificados sem reingerir o documento inteiro.
- [ ] **Persistência de cartuchos de sessão (`ColdSpanPool` em disco):** salvar e recarregar pools compactados entre sessões.

---

## Quickstart (ROCm)

```bash
# 1. Rodar a suíte completa de testes unitários (43 testes)
.venv/bin/pytest -q

# 2. Exemplo de benchmark generativo (sem expandable_segments!)
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
  .venv/bin/python benchmarks/bench_generative_suite.py \
  --model /caminho/para/gemma-4-26B-A4B-it-q4_0-text-cache \
  --lengths 4096 16384 32768 \
  --suites ruler_niah code_qa \
  --ttt-steps 0 \
  --max-hippocampus-tokens 1536
```

Consulte [RELATORIO_TESTES_GEMMA4_ROCM.md](RELATORIO_TESTES_GEMMA4_ROCM.md) para detalhes completos de arquitetura, varredura de *Trust-Region* (`L5`), ablações (`L1–L6`) e próximos passos (port nativo para `llama.cpp`).
