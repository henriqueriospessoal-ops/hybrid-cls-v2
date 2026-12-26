# Hybrid CLS-v2 — `llama.cpp` Overlay (C++17 / HIP)

> **Licença:** Todo o código autoral neste diretório (`llamacpp-overlay/`) é distribuído sob a licença **`MITNC-1.0`** (`LicenseRef-MITNC-1.0`, veja [`../LICENSE`](../LICENSE)).
>
> **Créditos e Projetos Base (não incluídos aqui):**
> - [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) — runtime base para build **Vulkan** (zero alterações em `src/` ou `ggml/`).
> - [`stew675/llama-cpp-rdna-boosts`](https://github.com/stew675/llama-cpp-rdna-boosts) — fork **ROCm/HIP** otimizado para RDNA4 (`gfx1200`), base dos benchmarks `m3`/`m4`.

Este overlay empacota o motor **forward-only** do **Hybrid CLS-v2** (`ttt_steps=0`):
- **Stage 1 v2 (zero-regex):** prefill em chunks (`chunk_size=1024`), `<bos>` prepend em `c_start > 0`, deduplicação de *boilerplate* por esqueleto de linha e expansão balanceada direita-primeiro com corte por `\n`.
- **Redução de logits na GPU (opcional, HIP):** patch mínimo (`patches/0001-gpu-logits-reduce.patch`, **+49 / -15 linhas** em `include/llama.h` e `src/llama-context.{h,cpp}`, **0 linhas em `ggml/`**) + kernel HIP `cls_v2_gpu_reduce.hip` (registradores escalares puros `t0..t7`, contorno ao miscompile de indexação dinâmica do LLVM-21 em `gfx1200`).
- **Stage 3 (Hippocampus SWA-safe):** até `1.536` tokens / `24` spans em `seq_id=0` imutável (`swa_full=true`, `kv_unified=true`), clonado zero-copy via `seq_cp(0 -> 1)` por query (`max_logit_diff = 0.00000000`).
- **Stage 4 (Bloom SPILL):** filtro de Bloom de `128 B` (BLAKE2b, fusível em `50%`) em CPU, *fail-closed* (`FALSE_HOLDS == 0`).

---

## Estrutura e Separação de Modos

```text
llamacpp-overlay/
├── tools/cls-v2/                         # Código C++17 / HIP autocontido (14 arquivos)
│   ├── cls_v2_bench.cpp                  # Modo 1: ingestão em lote / docs até 256K (intacto)
│   ├── cls_v2_hybrid_sim.cpp             # Modo 2: sessões contínuas / persona (always-on & hybrid)
│   └── cls_v2_vision_study.cpp           # Opcional (if TARGET mtmd): estudo multimodal & SWA pós-imagem
├── patches/0001-gpu-logits-reduce.patch  # Hook opcional llama_set_logits_dev_cb (0 diff em ggml/)
├── scripts/apply-to-llamacpp.sh          # Instalador idempotente para llama.cpp / rdna-boosts
├── PERSONA_HYBRID_MODE.md                # Guia dedicado do Modo 2 (Hybrid 4K/2K)
└── README.md
```

- **Modo 1 — Ingestão de Documentos / Contexto Massivo (`llama-cls-v2-bench`):** ingere documentos grandes de uma vez (até `256K` tokens em **`174,59 s` / `1.501,5 tok/s`** com `--gpu-reduce --micro-batch 512`, `m9`), sem limitação de janela literal de `2K/4K`.
- **Modo 2 — Sessão Contínua / Persona (`llama-cls-v2-hybrid-sim`):** sessões multi-turno interativas (`0 → 64K`), mantendo as mensagens recentes literais em janela quente com compactação SWA-safe dos turnos antigos. Veja o guia completo em [`PERSONA_HYBRID_MODE.md`](PERSONA_HYBRID_MODE.md).

---

## 1. Build Vulkan (`ggml-org/llama.cpp`, sem patch)

Zero alterações em `src/` ou `ggml/` (usa redução CPU multithread):

```bash
chmod +x llamacpp-overlay/scripts/apply-to-llamacpp.sh
./llamacpp-overlay/scripts/apply-to-llamacpp.sh /caminho/para/llama.cpp

cd /caminho/para/llama.cpp
cmake -B build_vk -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build_vk --target llama-cls-v2-test llama-cls-v2-bench llama-cls-v2-hybrid-sim -j$(nproc)

./build_vk/bin/llama-cls-v2-test
```

> O `CMakeLists.txt` detecta automaticamente a ausência de `llama_set_logits_dev_cb` e compila apenas o modo CPU-reduce sem depender de HIP.

---

## 2. Build ROCm/HIP (`stew675/llama-cpp-rdna-boosts`, com GPU-reduce)

Aplica o patch mínimo `0001-gpu-logits-reduce.patch` e ativa o kernel HIP para eliminar a cópia D2H de FP32 (`[n_outputs, 262144]`) durante o Stage 1:

```bash
./llamacpp-overlay/scripts/apply-to-llamacpp.sh /caminho/para/llama-cpp-rdna-boosts --with-gpu-reduce

cd /caminho/para/llama-cpp-rdna-boosts
HIPCXX=/usr/lib/llvm-21/bin/clang HIP_PATH=/usr \
cmake -B build_hip -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS="gfx1200" -DAMDGPU_TARGETS="gfx1200" \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build_hip --target llama-cls-v2-test llama-cls-v2-bench llama-cls-v2-hybrid-sim -j$(nproc)

# 1) Testes unitários C++ (9/9 PASS)
./build_hip/bin/llama-cls-v2-test

# 2) Paridade numérica GPU vs. CPU + invariância SWA
./build_hip/bin/llama-cls-v2-bench \
  --model /caminho/para/gemma-4-26B-A4B-it-Q4_0.gguf \
  --device ROCm0,ROCm1 --parity-test --swa-smoke

# 3) Benchmark recomendado (gpu-reduce + micro-batch 512)
./build_hip/bin/llama-cls-v2-bench \
  --model /caminho/para/gemma-4-26B-A4B-it-Q4_0.gguf \
  --device ROCm0,ROCm1 --gpu-reduce --micro-batch 512 \
  --fixture /caminho/para/fixtures.json \
  --output /caminho/para/out.json
```

---

## 3. Posicionamento de `output.weight` em Multi-GPU PCIe Assimétrico

No Gemma 4 (`vocab = 262.144`), use sempre `--split-mode layer` (padrão quando 2 devices são passados em `--device`) e **posicione `output.weight` (`layer 30`) na GPU PCIe 4.0 x16** — a numeração Vulkan e ROCm pode estar invertida:

| Backend | Bus `0000:06:00.0` (PCIe 3.0 x1) | Bus `0000:0b:00.0` (PCIe 4.0 x16) | Flag recomendada |
| :--- | :---: | :---: | :--- |
| Vulkan | `Vulkan1` (`layers 0–15`) | `Vulkan0` (`layers 16–29 + output.weight`) | `--device Vulkan1,Vulkan0` |
| ROCm/HIP | `ROCm0` (`layers 0–15`) | `ROCm1` (`layers 16–29 + output.weight`) | `--device ROCm0,ROCm1` |

Confirme sempre via `--list-devices` e `/sys/bus/pci/devices/` antes de rodar benchmarks.

---

## 4. Resumo de Benchmarks (Gemma 4 26B-A4B `Q4_0`, `262.144` tokens)

| Configuração | Prefill 256K | Throughput | Redução | `mat` / query | Acurácia 256K |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch ROCm `Q4_0` | `947,20 s` (`15m 47s`) | `276,8 tok/s` | — | `~3,46 s` / `~1.957 ms` | `4/4` |
| `llama.cpp` Vulkan (`ub=256`) | `274,92 s` (`4m 35s`) | `953,5 tok/s` | `30,71 s` CPU | `413 ms` / `323–344 ms` | `4/4` (`28/28` total) |
| `rdna-boosts` CPU-red (`ub=256`) | `271,40 s` (`4m 31s`) | `965,9 tok/s` | `30,71 s` CPU | `845 ms` / `290–311 ms` | `4/4` (`27/28` total) |
| `rdna-boosts` GPU-red (`ub=256`) | `233,07 s` (`3m 53s`) | `1.124,7 tok/s` | `2,64 s` GPU + `0,06 s` CPU | `846 ms` / `296–310 ms` | `4/4` (`27/28` total) |
| **`rdna-boosts` GPU-red (`ub=512`, `m9`)** | **`174,59 s` (`2m 55s`)** *(m4: `176,29 s`)* | **`1.501,5 tok/s` (`5,43×`)** | `2,44 s` GPU + `0,08 s` CPU | **`506 ms`** / **`295–309 ms`** | **`4/4`** |
| `rdna-boosts` GPU-red (`ub=1024`, A/B) | `213,93 s` (`3m 34s`) | `1.225,4 tok/s` | `2,34 s` GPU + `0,07 s` CPU | `736 ms` / `297–309 ms` | `4/4` (`3/4` PT 16k) |

> **Nota (`ub=1024`):** em `chunk_size=1024`, o `<bos>` prepend nos chunks `c_start > 0` produz `1025` tokens, gerando `313` forwards extras de 1 único token sem saída (explicando `ubatches = 628` em `ub=1024` e `943` em `ub=512`). Mantenha **`--micro-batch 512`** como padrão; ajustar `chunk_size=1023` em iterações futuras elimina esse forward residual.

### Modo 2 — Sessão Contínua / Persona (`llama-cls-v2-hybrid-sim`, `64` turnos / `68.308` tokens)

Guia completo e comandos em [`PERSONA_HYBRID_MODE.md`](PERSONA_HYBRID_MODE.md).

| Perfil | `64K` total | Turno normal | Pausa compact. (`mean`) | Decode / TTFT (`64K`) | VRAM total | Probes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Always-On` (`n_ctx=4096`)** | **`96,16 s`** | — | **`~1,50 s`** | **`68,0 tok/s`** / **`51,8 ms`** | **`15,21 GiB`** | **`8/8`** |
| **`Hybrid 4K/2K` (`n_ctx=8192`)** ⭐ | `100,75 s` | **`726,6 ms`** (`43/64`) | `3,31 s` | **`66,0 tok/s`** / **`54,6 ms`** | `16,07 GiB` (`+0,86`) | **`8/8`** |
| `Hybrid 16K/12K` (`n_ctx=20480`) | `142,90 s` (`6,75 s` em `8K`) | `853,0 ms` (`54/64`) | `9,68 s` | `39,0 tok/s` / `90,1 ms` | `18,65 GiB` (`+3,44`) | `7/8` (trunc. 24 tok) |

- **Burst-Aware (`--burst-threshold 1536`, [`m7`](../benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/m7_burst_aware_hybrid_persona.json)):** chat curto (`<= 1.536` tok) vai para a `Hot Tail` (`~265,6 ms`/turno) e rajadas (`> 1.536` tok) vão direto ao Stage 1 (`--gpu-reduce`) com `ColdSpanPool` particionado (`chat:12 / burst:12`). No `--scenario burst-test`, absorveu **`16.380` tok em `12,63 s`** (`1.297,3 tok/s`, `fb=0`), manteve a `Hot Tail` **100% intacta (`2.340 → 2.340` tok)**, decode **`61,9 tok/s` / TTFT `57,3 ms`**, **`16,07 GiB`** VRAM e **`3/3` (`100%`)** nos probes A/B/C.

### Denso 12B (`1× ROCm1`) vs. MoE 26B-A4B (`2× ROCm0,ROCm1`) ([`m8`](../benchmarks/results/llama_cpp_rdna_boosts_12b/m8_12b_q4_0_single_gpu_rocm1.json) → [`m9`](../benchmarks/results/llama_cpp_rdna_boosts_12b/m9_salience_fix_12b_and_26b_regression.json))

Com as correções de saliência do **`m9`** (priorização de não-*boilerplate* e pool ampliado antes do corte `max_candidates=64` em `demote_template_boilerplate()`, além de `is_real_sentence_end_at()` + Pass 4 protegendo literais como `R$ 450.000,00`; `9/9 PASS` no `llama-cls-v2-test`, `cpu_fallback_ubatches = 0` em ambos):

| Métrica (`m9`, `--gpu-reduce --micro-batch 512`) | Gemma 4 12B Denso (`1× ROCm1`) | Gemma 4 26B-A4B MoE (`2× ROCm0,ROCm1`) |
| :--- | :---: | :---: |
| **`pt_intrinsic_16k`** | **`4/4`** *(m8: `2/4`)* · `24,44 s` (`670,3 tok/s`) | **`4/4`** · **`11,75 s` (`1.394,3 tok/s`)** |
| **Prefill 256K (`ruler_262144`)** | **`4/4`** *(m8: `0/4`)* · `380,16 s` (`689,6 tok/s`) | **`4/4`** · **`174,59 s` (`1.501,5 tok/s`, `2,18×`)** |
| **Rajada 16K (`burst-test`, `16.380` tok)** | **`3/3`** *(m8: `2/3`)* · `27,41 s` (`597,7 tok/s`) | **`3/3`** · **`12,61 s` (`1.299,3 tok/s`, `2,17×`)** |
| **VRAM (`n_ctx=4096` / `n_ctx=8192`)** | **`8,12 GiB`** / **`9,43 GiB`** (`KV 2.688 MiB`) | `15,21 GiB` / `16,07 GiB` (`KV 1.760 MiB`, **`-34,5%`**) |
| **Paridade GPU vs. CPU (`--parity-test`)** | `PASS` (`0/1024`, `9.5367e-07`) | `PASS` (`0/1024`, `9.5367e-07`) |
| **Acurácia total (`11` probes)** | **`11/11` (`100%`, `+63,6 pp`)** | **`11/11` (`100%`, regressão zero)** |

O Stage 1 corrigido é agora **agnóstico à calibração de logits** entre modelos densos (48 camadas, 1 GPU) e MoE (30 camadas, 2 GPUs), mantendo **`Hot Tail 2.340 → 2.340` intacta** e **`100%` de retenção** nos dois casos.

### Visão Multimodal em ROCm (`gfx1200`) & Desidratação ([`m10`](../benchmarks/results/m10_vision_rocm_multimodal_study.json))

Com `libmtmd` + `llama-mtmd-cli` (`--jinja`) e o alvo opcional `llama-cls-v2-vision-study` (`if(TARGET mtmd)` — não quebra builds text-only/Vulkan):

- **Estabilidade `gfx1200`:** `0` crashes de shader e `0` fallback CPU no encoder em ambos os modelos.
- **26B-A4B (`ROCm0,ROCm1`, `mmproj` ViT 27L `1,14 GiB`):** `17,27 GiB` VRAM total (`+1,20 GiB`), encode UI `754,7 ms` / Foto `335,7 ms`, decode pós-imagem **`71,6–73,6 tok/s`**, OCR **`4/4`**.
- **12B (`ROCm1`, `mmproj` unificado `167 MiB`, `vision+audio`):** **`9,60 GiB`** VRAM total (`+0,17 GiB`), encode UI **`69,1 ms`** / Foto **`35,9 ms`** (**`~10,9×` mais rápido**), decode pós-imagem `37,5–38,4 tok/s`, OCR **`4/4`**.
- **Desidratação Multimodal (Estratégia A + B):** Rota A (imagem casual `<= 280` tok) permanece literal na `Hot Tail` (`63,5 → 63,2 tok/s` no 26B com 3 imagens) e desidrata na compactação `4K→2K` (`264 → 63` tok, **`4,19×`**, até **`~17,8×`** em `1.120` tok, recall **`3/3`**); Rota B (*Visual Burst* `> 280` tok ou `>= 2` imagens) desidrata direto ao `ColdSpanPool` mantendo a `Hot Tail` **`1.194 → 1.194` intacta** (recall **`3/3`**).
- **Invariância SWA pós-imagem:** **`max_logit_diff = 0.00000000` (`PASS`)** em ambos via `reset_session_kv()`. Veja detalhes e comandos em [`PERSONA_HYBRID_MODE.md`](PERSONA_HYBRID_MODE.md).
