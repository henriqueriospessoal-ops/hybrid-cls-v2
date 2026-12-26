# Relatório Consolidado: Hybrid CLS-v2 no Gemma 4 (ROCm `gfx1200`)

> **Resumo executivo:** Este documento consolida a adaptação, diagnóstico de limites, correção estrutural do **Stage 1 v2** (zero-regex) e validação completa do **Hybrid CLS-v2** nos modelos **Gemma 4 E4B-it (BF16)** e **Gemma 4 26B-A4B-it QAT (`Q4_0` streaming forward-only)** em **2× AMD Radeon RX 9060 XT 16 GiB (`gfx1200`, ROCm 7.1)**.
>
> Os três principais resultados da campanha:
> 1. **`ttt_steps=0` (forward-only)** atingiu paridade integral com Online-TTT (`ttt_steps=1`) em acurácia e KL, com prefill **2,4× mais rápido**, eliminando a necessidade de autograd/AdamW em tempo de inferência e abrindo caminho direto para motores como `llama.cpp`.
> 2. **Deduplicação de esqueleto de templates (Stage 1 v2, zero-regex)** eliminou o congestionamento do Hippocampus por *boilerplate* repetitivo (`services/pipeline_XXXX.py` e `operational note N`), levando o **E4B** a **100% no `code_qa 16k`** (com redução de KL de **1.133×**) e **100% no RULER `16k–128k`** com **0 escalações falsas**.
> 3. **Gemma 4 26B-A4B `Q4_0` em 32 GiB totais de VRAM** rodou de **`4k` até `262.144` tokens (256K)** com **`24/24` (100%)** no RULER, **0 escalações**, registro fixo em **`21,92 MiB`** e VRAM de pico plana em **`20,57–20,60 GiB`** — enquanto o Full KV sofreu **OOM já em `32k`**.

---

## 1. Ambiente de Hardware e Software

| Componente | Especificação verificada |
| :--- | :--- |
| GPUs | 2× **AMD Radeon RX 9060 XT** (`15,92 GiB` / `17.095.983.104 B` cada; `~31,84 GiB` totais), arquitetura **`gfx1200`** |
| CPU / RAM / Swap | AMD Ryzen 7 5700X (8 cores), `30 GiB` RAM, `8 GiB` swap |
| Stack Python | `.venv` isolado (Python `3.12.16`) com `rocm_base.pth` → `torch 2.13.0+rocm7.1`, `hip 7.1.52802`, `transformers 5.8.0`, `accelerate 1.11.0`, `peft 0.18.1`, `safetensors 0.8.0` |
| Kernel rápido SDPA | `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` |
| Kernels externos | `flash_attn`, `fla` e `causal_conv1d` **ausentes** (rodando 100% em PyTorch/ROCm nativo) |

> [!WARNING]
> **Nota crítica de estabilidade no ROCm `gfx1200`:** **NÃO** defina `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Durante os testes no 26B A4B, essa flag provocou `HSA_STATUS_ERROR_ILLEGAL_INSTRUCTION` (`0x2a`) e `HSA_STATUS_ERROR_EXCEPTION` (`0x1016`). Sem essa variável, a bateria completa de ~59 min executou com zero falhas de HSA.

### Modelos Avaliados

| Propriedade | Gemma 4 E4B-it (BF16) | Gemma 4 26B-A4B-it QAT (`Q4_0` text-only) |
| :--- | :--- | :--- |
| Checkpoint fonte | `gemma-4-e4b-it` (`14,89 GiB` BF16) | `gemma-4-26B-A4B-it-qat-q4_0-unquantized` (`48,10 GiB` / 2 shards) |
| Cache runtime | BF16 direto (towers de visão/áudio em CPU) | **`gemma-4-26B-A4B-it-q4_0-text-cache`** (`16,5 GiB` / 2 shards: `8,9G` + `7,6G`) |
| Camadas | 42 (`35 sliding w=512`, `7 full`, `18 KV-shared`) | 30 (`25 sliding w=1024`, `5 full`: 5, 11, 17, 23, 29) |
| MoE / Roteadores | Denso (`num_experts=null`) | **128 experts, `top_k=8`**, `moe_intermediate_size=704` (`30` routers FP32) |
| `hidden_size` / `vocab_size` | `2560` / `262144` | `2816` / `262144` |
| `max_position_embeddings` | `131072` (128K) | `262144` (256K) |
| Alvos LoRA (texto) | `132` (`o/q: 42`, `k/v: 24`) | `115` (`o/k/q: 30`, `v: 25`) |
| Registro CLS (`B=32 MiB`, `r=32`) | **`18.160.820 B` (`17,32 MiB`)** | **`22.985.772 B` (`21,92 MiB`)** |
| Tokenizador / Stop IDs | `GemmaTokenizer` fast (`[1, 3, 50, 106]`) | `GemmaTokenizer` fast (`[1, 3, 106]`) |

---

## 2. Arquitetura Validada (`ttt_steps=0` + Stage 1 v2)

```mermaid
flowchart LR
    CTX["Contexto longo (4K–256K)"] --> CH["Prefill em chunks + BOS prepend + overlap seguro"]
    CH --> S1["Stage 1 v2: Salience intrínseca + deduplicação de esqueleto (zero-regex) + coalescência"]
    S1 --> S3["Stage 3: Hippocampus (até 1.536 tokens / 24 spans)"]
    S1 --> S4["Stage 4: Bloom Filter em CPU (SPILL fail-closed)"]
    S3 --> MAT["Materialização de KV da sessão (21,92 MiB de registro no 26B)"]
    S4 --> Q["Consulta / Decode"]
    MAT --> Q
```

### Adaptações e Arquivos Modificados no Repositório

> `hybrid_cls_v2/semantic_salience.py` foi mantido **estritamente intocado** (zero `regex` / zero `ast`).

| Arquivo | Mudança principal |
| :--- | :--- |
| [model_compat.py](hybrid_cls_v2/model_compat.py) | Correção de `estimate_chunk_forward_flops()` para `num_experts=None` (E4B) e suporte a `top_k_experts` / `moe_intermediate_size` (26B A4B). |
| [neocortex.py](hybrid_cls_v2/neocortex.py) | Suporte a roteadores compostos (`Gemma4TextRouter`) com promoção estrita para FP32 (`_is_composite_router_module`, `_promote_router_params_fp32`, `autocast(enabled=False)`); exclusão de `vision_tower`/`audio_tower` em `discover_lora_targets()`; segurança multi-GPU no loop TTT. |
| [hippocampus.py](hybrid_cls_v2/hippocampus.py) | `DeviceTaggedCacheSnapshot` (preserva GPU por camada + proxy `get_seq_length()`) e proteção de `_clone_cache_obj()` contra `TypeError: cannot pickle '_abc._abc_data' object` no `DynamicCache` do Gemma 4. |
| [engine.py](hybrid_cls_v2/engine.py) | Desempacotamento de adaptadores por device em `materialize_session()` e 4 métricas O(1) de telemetria TTT em `register.meta` (`ttt_chunks_habituated`, `ttt_eff_lr`, `ttt_trust_region_clamps`, `ttt_max_delta_fro_norm`). |
| [router.py](hybrid_cls_v2/router.py) | **Stage 1 v2:** floor seguro de overlap entre chunks, *BOS prepend* em chunks `c_start > 0`, deduplicação zero-regex de esqueletos (`_normalize_line_skeleton`, `_build_line_skeleton_table`, `_demote_template_boilerplate`) e coalescência estrutural (`_coalesce_structural_spans`). |
| [gemma4_q4_loader.py](hybrid_cls_v2/gemma4_q4_loader.py) | **Novo módulo:** quantização `Q4_0` assinada estilo GGML (`group_size=32`, escala BF16), `Q4_0Gemma4TextExperts` forward-only (substitui os tensores 3D que `bitsandbytes` ignora), leitor `_SafetensorsStreamReader` **zero-`mmap`**, gerador de cache em 2 shards e loader balanceado em 2 GPUs (`embed_scale`, `rotary_emb`, `lm_head` amarrado, 0 tensores `meta`). |
| [bench_generative_suite.py](benchmarks/bench_generative_suite.py) | Integração de `DeviceTaggedCacheSnapshot`, telemetria de pico VRAM por GPU e somada, stop tokens Gemma 4 (`<turn|>`, `<eos>`), limpeza de blocos `thought`, dispatch para cache `Q4_0`, `device_map` balanceado BF16, `--max-hippocampus-tokens` e `try/except` com cleanup OOM na Suite D. |
| [test_gemma4_compat.py](hybrid_cls_v2/tests/test_gemma4_compat.py) | **8 testes unitários** cobrindo roteadores FP32, exclusão de torres, estimador FLOPs, snapshot multi-GPU, deduplicação de esqueleto, coalescência e `Q4_0Gemma4TextExperts` (`T=1` e `T=16`). |

### Status dos Testes Unitários

- Suíte completa antes do 8º teste (`Q4_0`): **`41 passed in 88.38s`**.
- Após adição do teste `test_q4_0_quant_dequant_roundtrip_and_experts_forward`: **`test_gemma4_compat.py` `8 passed in 33.40s`**. *(Nenhum outro código-fonte foi alterado depois; a suíte completa de 42 testes não foi reexecutada após esse acréscimo.)*

---

## 3. Fase 1 — Baseline e Testes de Limite no Gemma 4 E4B-it (Stage 1 original)

### Paridade 5 Suítes (`4k–32k`, `ttt_steps=1`) e Limites `L1–L6`

Recibos: [parity_5suite_4k_32k.json](benchmarks/results/gemma4_e4b_rocm/parity_5suite_4k_32k.json), [limit_L1_64k_128k.json](benchmarks/results/gemma4_e4b_rocm/limit_L1_64k_128k.json), [limit_L3_hippo512.json](benchmarks/results/gemma4_e4b_rocm/limit_L3_hippo512.json), [limit_L5_ttt0.json](benchmarks/results/gemma4_e4b_rocm/limit_L5_ttt0.json), [limit_L2_budget8m.json](benchmarks/results/gemma4_e4b_rocm/limit_L2_budget8m.json), [limit_L4_spill_noise.json](benchmarks/results/gemma4_e4b_rocm/limit_L4_spill_noise.json).

- **RULER (`Stage 1 original`):**
  - `4k`: **`4/4` (100%)**, `esc=0`, KL `0.8894`, Full KV `4/4` (`124,0 MiB`), prefill CLS `10,7 s` vs Full `5,9 s`.
  - `16k`: **`4/4` (100%)**, `esc=4/4`, KL `0.3757`, Full KV `4/4` (`316,0 MiB`), prefill CLS `33,7 s` vs Full `10,4 s`.
  - `32k`: **`3/4` (75%)**, `esc=4/4`, Full KV `3/4` (`572,0 MiB`; ambos erraram `multihop_3hop`), prefill CLS `66,5 s` vs Full `102,7 s`.
  - `64k`: **`2/4` (50%)**, `esc=4/4`, Full KV `3/4` (`1.084,0 MiB`), prefill CLS `134,7 s` vs Full `156,4 s`.
  - `128k`: **`2/4` (50%)**, `esc=4/4`, prefill CLS `265,0 s`; **Full KV OOM** na GPU 1 (`17,45 GiB` pico antes da falha).
- **L3 (`max_hippocampus_tokens=512` vs `1536`):** cortar o buffer para `512` derrubou o RULER de `100% → 75%` em `16k` (KL `0.3757 → 2.5277`) e de `75% → 50%` em `32k`. **Conclusão:** mesmo com `sliding_window=512` nas camadas locais, as camadas globais aproveitam integralmente os `1.536` tokens.
- **L2 (`budget_bytes=8 MiB`):** registro caiu para **`7.382.196 B` (`7,04 MiB`)**, **`44,9×`** menor que o Full KV de `16k` (`316,0 MiB`), mantendo **`100%` no RULER `16k`** (KL `0.3657`) e **`100%` E2E no `code_qa 16k`** (KL `1.1956`).
- **L5 (`ttt_steps=0`):** manteve **`4/4` (100%) no RULER `16k`** (KL **`0.3559`** vs `0.3757`) e **`100%` E2E no `code_qa 16k`** (KL **`1.1799`** vs `1.1918`), com prefill **`13,9 s` vs `33,7 s` (`2,42×` mais rápido)** e pico de VRAM reduzido de **`24,67 GiB → 17,82 GiB`**.

### Varredura Decisiva L5: Trust-Region do Online-TTT (`16k`, E4B Stage 1 original)

Recibo: [limit_L5_trust_region_sweep.json](benchmarks/results/gemma4_e4b_rocm/limit_L5_trust_region_sweep.json).

| Config | `ttt_steps` / `lr` / `tr` | `eff_lr` | Clamps | `max_delta_fro` (RULER / Code) | RULER `16k` (KL) | Code raw (clean/defect) | Raw flips | Code mean KL | Prefill RULER |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ttt0` | `0 / 0.003 / 0.15` | `0.00075` | `0` | `0.0010 / 0.0010` | `100%` (`0.3559`) | `50% / 75%` | **`0/3`** | `1.1799` | **`13,8 s`** |
| `tr_0.15_default` | `1 / 0.003 / 0.15` | `0.00075` | `0` | `0.0436 / 0.0569–0.0573` | `100%` (`0.3757`) | `50% / 75%` | **`0/3`** | `1.1918` | `35,0 s` |
| `tr_0.35` | `1 / 0.003 / 0.35` | `0.00075` | `0` | `0.0436 / 0.0569–0.0573` | `100%` (`0.3757`) | `50% / 75%` | **`0/3`** | `1.1918` | `33,7 s` |
| `tr_0.50` | `1 / 0.003 / 0.50` | `0.00075` | `0` | `0.0436 / 0.0569–0.0573` | `100%` (`0.3757`) | `50% / 75%` | **`0/3`** | `1.1918` | `33,7 s` |
| `tr_0.50_boosted` | `1 / 0.010 / 0.50` (`ref=16`) | `0.01000` | `0` | `0.3509 / 0.4148–0.4207` | `100%` (**`0.0877`**) | `50% / 75%` | **`0/3`** | `1.0451` | `33,7 s` |

> [!IMPORTANT]
> **Por que essa tabela encerrou o debate do Stage 2:**
> - `tr_0.15_default`, `tr_0.35` e `tr_0.50` foram **bit a bit idênticos** (`0` clamps até mesmo em `tr=0.15`).
> - Mesmo empurrando a norma Frobenius **~7× acima** (`0.4207` em `tr_0.50_boosted`), o TTT recuperou **`0/3`** *logic flips* e ainda piorou o KL da chave exata (`exact_key_50_rate_limit`: `0.0084 → 0.0241`). Em compensação, no RULER `multihop_3hop` (que já estava retido no Hippocampus), o KL caiu de `1.5028 → 0.3508`.
> - **Diagnóstico de retenção no `code_qa 16k`:** todos os **3/3 *logic flips*** haviam sido **despejados** do Hippocampus (`False`), e apenas `exact_key_50_rate_limit` foi retido (`True`). O gargalo estava no **Stage 1**, não no Stage 2.

---

## 4. Fase 2 — Correção Stage 1 v2 (Zero-Regex) no E4B (`ttt_steps=0`)

A deduplicação por **esqueleto normalizado** (substituindo sequências de dígitos ASCII por `#` e colapsando espaços em branco, preservando letras/hex, isentando `secret_assignment` e `document_id`) fez com que linhas repetitivas como `services/pipeline_XXXX.py` e `operational note N` caíssem no mesmo balde de frequência e perdessem prioridade para âncoras únicas — sem nenhuma regex de domínio.

Recibos: [stage1_v2_parity_16k_32k.json](benchmarks/results/gemma4_e4b_rocm/stage1_v2_parity_16k_32k.json), [stage1_v2_ruler_64k_128k.json](benchmarks/results/gemma4_e4b_rocm/stage1_v2_ruler_64k_128k.json), [stage1_v2_spill_noise_pt.json](benchmarks/results/gemma4_e4b_rocm/stage1_v2_spill_noise_pt.json).

### Antes vs. Depois no Gemma 4 E4B-it

| Métrica (E4B-it) | Stage 1 original (`ttt=1`) | Stage 1 v2 (`ttt=0`) | Ganho |
| :--- | :---: | :---: | :--- |
| `code_qa 16k` raw (clean / defect) | `50% / 75%` (`0/3` flips) | **`100% / 100%` (`3/3` flips)** | **`+50 pp / +25 pp`** |
| `code_qa 16k` escalações falsas / KL | `CAPACITY_EXCEEDED` / `1.1918` | **`WITHIN_CAPACITY` / `0.001052`** | **`1.133×` menor KL** |
| RULER `16k` | `4/4` (`esc=4/4`), `33,7 s` | **`4/4` (`esc=0/4`), `16,8 s`** | `0` escalações, `2,0×` mais rápido |
| RULER `32k` | `3/4` (`esc=4/4`), `66,5 s` | **`4/4` (`esc=0/4`), `32,8 s`** | Supera Full KV (`3/4`) |
| RULER `64k` | `2/4` (`esc=4/4`), `134,7 s` | **`4/4` (`esc=0/4`), `65,0 s`** | Supera Full KV (`3/4`, `84,3 s`) |
| RULER `128k` | `2/4` (`esc=4/4`), `265,0 s` | **`4/4` (`esc=0/4`), `128,6 s`** | Full KV sofre OOM |
| `document_qa 16k` (`update_diff`) | `8/8`, speedup `30,54×` | **`8/8`, speedup `45,42×`** | KL `0.000001 → 0.000000` |
| `intrinsic_zero_regex 16k` (FR+SQL) | `6/6`, KL `0.000062` | **`6/6`, KL `0.000058`** | Paridade total |
| `PT 16k` zero-regex (L6) | `4/4`, KL `0.0266`, `34,0 s` | **`4/4`, KL `0.0150`, `16,7 s`** | `1,77×` menor KL, `2,04×` mais rápido |
| Overload `10→25→40→100` (retidos / `FALSE_HOLDS`) | `10/11/13/15` (`0`) | **`10/12/15/18` (`0`)** | Melhor retenção, `0` falsos passes |

---

## 5. Fase 3 — Gemma 4 26B-A4B-it `Q4_0` Streaming (`ttt_steps=0`, Stage 1 v2)

### Por que foi necessário um loader `Q4_0` customizado
No Gemma 4 26B-A4B, os experts MoE (`Gemma4TextExperts`) usam **tensores 3D `nn.Parameter`** (`gate_up_proj`, `down_proj`, representando ~90,6% dos parâmetros) — ignorados pela quantização 4-bit padrão do `bitsandbytes`. Além disso, o host tem `30 GiB` de RAM, impedindo `mmap` do shard principal de `49,9 GB` (`ENOMEM`).

O módulo [gemma4_q4_loader.py](hybrid_cls_v2/gemma4_q4_loader.py) resolve ambos os problemas:
- **Zero-`mmap`:** leitura via `seek()` + `readinto()` lendo o cabeçalho safetensors diretamente do disco.
- **Formato `Q4_0` assinado (`group_size=32`, escala BF16):** consistência cosseno `0.996341` em round-trip gaussiano; descarta `vision_tower` e `audio_tower`, mantendo os **30 `Gemma4TextRouter` em FP32**.
- **Cache gerado:** `49 GB` → **`16,5 GiB`** em `343,83 s` (`model_q4_0-00001-of-00002.safetensors` `8,9G` + `model_q4_0-00002-of-00002.safetensors` `7,6G`, `split_layer=15`). Tempo de carga: **`~20–25 s`** nas 2 GPUs.
- **Execução forward-only (`ttt_steps=0`):** *fast-path* vetorizado para `T == 1` e loop econômico de 1 expert por vez para `T > 1`.

### Escalonamento RULER `4k → 262.144` (256K) no 26B A4B `Q4_0`

Recibos: [parity_a_b_4k_32k.json](benchmarks/results/gemma4_26b_a4b_rocm/parity_a_b_4k_32k.json) e [limit_L1_64k_256k.json](benchmarks/results/gemma4_26b_a4b_rocm/limit_L1_64k_256k.json).

| Contexto | CLS-v2 | Escalações | Hippo tok | Registro CLS | Prefill+Mat CLS (tok/s) | Pico VRAM CLS | Full KV | KV Cache | KL médio (CLS vs Full) |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4.096` | **`4/4`** | `0/4` | `1.315` | `21,92 MiB` | `18,9 s` (`216,2`) | `20,60 GiB` | `4/4` (`16,4 s`, `18,82 GiB`) | `880,0 MiB` (`40,1×`) | `0.000228` |
| `16.384` | **`4/4`** | `0/4` | `1.207` | `21,92 MiB` | `63,9 s` (`256,2`) | `20,58 GiB` | `4/4` (`49,7 s`, `21,81 GiB`) | `3.520,0 MiB` (`160,6×`) | `0.013209` |
| `32.768` | **`4/4`** | `0/4` | `1.279` | `21,92 MiB` | `123,8 s` (`264,6`) | `20,59 GiB` | **`OOM`** (`25,54 GiB` pico) | `~7.040 MiB` est. | — |
| `65.536` | **`4/4`** | `0/4` | `1.240` | `21,92 MiB` | `246,7 s` (`265,6`) | `20,58 GiB` | skipped | `~14,1 GiB` est. | — |
| `131.072` | **`4/4`** | `0/4` | `1.180` | `21,92 MiB` | `479,3 s` (`273,5`) | `20,57 GiB` | skipped | `~28,1 GiB` est. | — |
| **`262.144`** | **`4/4`** | **`0/4`** | `1.146` | **`21,92 MiB`** | `947,2 s` (`276,8`) | **`20,57 GiB`** | skipped | `~55,0 GiB` est. (`~2.570×`) | — |

```mermaid
xychart-beta
    title "Gemma 4 26B A4B — Throughput de Prefill CLS-v2 (tok/s) vs. Contexto"
    x-axis ["4K", "16K", "32K", "64K", "128K", "256K"]
    y-axis "tokens/s" 0 --> 320
    bar [216.2, 256.2, 264.6, 265.6, 273.5, 276.8]
```

**Total acumulado no RULER `4k → 256K`:** **`24/24` (100%)**, **`0/24` escalações**, crescimento **estritamente linear** de tempo (`256–277 tok/s` constantes de `16K` a `256K`) e **VRAM absolutamente plana** (`20,57–20,60 GiB` em `31,84 GiB` disponíveis).

> Destaque de fidelidade no 26B: em `16k`, os probes MK-NIAH tiveram KL de `4e-6` a `1.7e-5`, e `multihop_3hop` caiu de `1.5028` (E4B baseline) para apenas **`0.0528`**.

---

## 6. Comparativo Geral Lado a Lado (E4B vs. 26B A4B vs. Full KV)

Recibos: [stage1_v2_parity_16k_32k.json](benchmarks/results/gemma4_e4b_rocm/stage1_v2_parity_16k_32k.json), [parity_a_b_4k_32k.json](benchmarks/results/gemma4_26b_a4b_rocm/parity_a_b_4k_32k.json), [parity_c_d_e_16k.json](benchmarks/results/gemma4_26b_a4b_rocm/parity_c_d_e_16k.json), [limit_L4_L6_spill_noise_pt.json](benchmarks/results/gemma4_26b_a4b_rocm/limit_L4_L6_spill_noise_pt.json).

| Suíte / Teste (`16k`, salvo indicado) | E4B-it BF16 (Stage 1 v2, `ttt=0`) | 26B-A4B `Q4_0` (Stage 1 v2, `ttt=0`) | Full KV (26B-A4B `Q4_0`) |
| :--- | :---: | :---: | :---: |
| **A. RULER (`4k–32k`)** | `4/4` (`16k`, `32k`) | **`4/4` (`4k`, `16k`, `32k`..`256k`)** | `4/4` (`4k`, `16k`), **OOM em `32k`** |
| **B. `code_qa 16k` raw / E2E** | **`100% / 100%`** (`3/3` flips) | **`100% / 100%`** (`3/3` flips) | `100%` (`3/3` flips) |
| **B. `code_qa 16k` mean KL / SPILL** | `0.001052` / `PASS` (`42` ev.) | `0.018399` / `PASS` (`41` ev.)* | ref. |
| **C. `document_qa 16k` (`update_diff`)** | **`8/8`** (`45,42×`, KL `0.0`) | **`8/8`** (`32,84×`, KL `1.1e-5`) | `8/8` (ref.) |
| **D. Latência query p50 (`16k`)** | `178,4 ms` (`1,211×` vs Full)** | **`1.957,3 ms` (`1,158×` vs Full)** | `2.266,6 ms` |
| **D. `materialize` / `session_kv`** | `790,1 ms` / `41,6 MiB`** | `3.463,6 ms` / `317,3 MiB` | `3.520,0 MiB` (`11,1×` maior) |
| **D. `update_diff` (`16k`, 87 tok)** | `716,2 ms` (`46,17×`)** | `2.134,0 ms` (`29,40×`) | prefill completo (`51,3 s`) |
| **D. Pico VRAM em query (`16k`)** | `14,40 GiB` (vs `15,06 GiB`)** | **`17,83 GiB`** (`9,07 + 8,76 GiB`) | `21,23 GiB` (`+3,40 GiB` mais VRAM) |
| **E. `intrinsic_zero_regex` (FR+SQL)** | **`6/6` (100%)**, KL `0.000058` | **`6/6` (100%)**, KL `0.055631` | `6/6` (Zero-Ctx `33,3%`) |
| **L4. Noise shedding (puro / limpo / misto)** | `100%` / `0%` / `79,58%` (`guard=True`) | **`100%` / `0%` / `79,58%` (`guard=True`)** | — |
| **L4. Overload `10→25→40→100` (`FALSE_HOLDS`)** | `10/12/15/18` (**`0`**) | **`10/13/15/17` (`0`, bloom `26,76%`)** | — |
| **L6. Português `16k` zero-regex** | **`4/4` (100%)**, KL `0.0150` | **`3/4` (75%)**, KL `1.9844`*** | `4/4` (100%) |

*\* No `code_qa 16k` do 26B, os 3 logic flips tiveram KL entre `7e-6` e `0.000177`; a média `0.018399` foi puxada quase inteiramente por `exact_key_50_rate_limit` na variante defect (`0.139909`), ainda com match exato `True`.*
*\*\* Números de Suite D do E4B referem-se à execução de baseline `parity_5suite_4k_32k.json` (`10` queries, `ttt=1`); a latência de query e `session_kv` são comparáveis, mas o prefill `ttt=0` cai para `~16,8 s`.*
*\*\*\* No `pt_liability_cap` (26B, modo zero-regex puro), o modelo recusou honestamente em vez de alucinar: `"O texto fornecido não contém a Cláusula 12.3 nem o valor do teto de responsabilidade"` (KL `7.9116`). Os outros 3 probes em português tiveram KL `0.000001`, `0.000000` e `0.026034`.*

---

## 7. Fase 4 — Port Nativo Forward-Only para `llama.cpp` (Vulkan `gfx1200`)

Com a validação de que **`ttt_steps=0`** dispensa autograd/AdamW em inferência, implementamos todo o pipeline (**Stage 1 v2 zero-regex + Stage 3 Hippocampus 1.536 tok + Stage 4 Bloom 128 B**) em C++17 autocontido em `tools/cls-v2/` (branch local `feat/cls-v2`, **apenas `+1` linha** em `tools/CMakeLists.txt` e **zero** alterações em `src/` ou `ggml/`):

- **Isolamento SWA-safe (`seq_id=0` imutável + `seq_cp` zero-copy → `seq_id=1`):** com `swa_full=true` e `kv_unified=true`, o prefixo do Hippocampus fica com `seq_count == 2` durante cada query, impedindo fisicamente a reciclagem de células SWA (`max_logit_diff = 0.00000000` nas 5 queries repetidas em ambos os modelos!).
- **Topologia PCIe no 26B-A4B (`--device Vulkan1,Vulkan0`):** como `Vulkan0` (`0b:00.0`) opera em PCIe 4.0 x16 e `Vulkan1` (`06:00.0`) em PCIe 3.0 x1, inverter a ordem força `output.weight` (`lm_head`, `vocab=262.144`) a ficar em **`Vulkan0`**. Alocação verificada: `Vulkan1` (`layers 0–15`: `7,42 GiB`) e `Vulkan0` (`layers 16–29 + layer 30 output.weight`: `7,41 GiB`) → **`~14,83 GiB` VRAM total** (`-5,74 GiB` vs. PyTorch/ROCm!).
- **Melhoria estrutural zero-regex (`adaptive_expand_span`, backportada para Python):** durante os testes em `32k–256K`, identificamos que a expansão esquerda-primeiro consumia todo o `max_span_tokens` em *boilerplate*, truncando passkeys/valores à direita. Aplicando expansão em **3 passagens (direita segura primeiro) + corte por quebra de linha (`\n`)**, `max_span_tokens=52` (C++) / `48` (Python), os testes subiram para **`7/7` (C++)** e **`43/43` (Python `pytest`)** — e a acurácia no `llama.cpp` Vulkan atingiu **`44/44` (100%)**!

### Resultados Verificados (`llama.cpp` Vulkan `Q4_0`, `100%` zero-regex)

| Modelo / Caso | Acurácia / Status | Prefill Vulkan (`tok/s`) | GPU / CPU red. | `mat` / `query` | PyTorch ROCm `Q4_0`/BF16 | Speedup prefill |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E4B `ruler_16384`** | **`4/4` (100%)** | `12,85 s` (`1.274,7`) | `10,31 s` / `2,55 s` | `228 ms` / `227–279 ms` | `4/4`, `16,79 s` (`976`) | **`1,31×`** |
| **E4B `ruler_32768`** | **`4/4` (100%)** | `24,73 s` (`1.325,2`) | `20,52 s` / `4,20 s` | `229 ms` / `215–287 ms` | `4/4`, `32,77 s` (`1.000`) | **`1,33×`** |
| **E4B `ruler_65536`** | **`4/4` (100%)** | `48,74 s` (`1.344,7`) | `40,88 s` / `7,86 s` | `229 ms` / `224–270 ms` | `4/4`, `64,95 s` (`1.009`) | **`1,33×`** |
| **E4B `pt_intrinsic_16k`** | **`4/4` (100%)** (`450.000`) | `12,16 s` (`1.347,9`) | `10,27 s` / `1,89 s` | `236 ms` / `46–271 ms` | `4/4`, `16,67 s` (`983`) | **`1,37×`** |
| **26B `ruler_4096`** | **`4/4` (100%)** | `4,25 s` (`963,1`) | `3,77 s` / `0,49 s` | `526 ms` / `310–346 ms` | `4/4`, `18,94 s` (`216`) | **`4,45×`** |
| **26B `ruler_16384`** | **`4/4` (100%)** | `17,25 s` (`950,0`) | `15,10 s` / `2,15 s` | `456 ms` / `325–389 ms` | `4/4`, `63,94 s` (`256`) | **`3,71×`** |
| **26B `ruler_32768`** | **`4/4` (100%)** | `38,88 s` (`842,8`)* | `29,72 s` / `9,16 s` | `483 ms` / `356–377 ms` | `4/4`, `123,83 s` (`265`) | **`3,19×`** |
| **26B `ruler_65536`** | **`4/4` (100%)** | `72,10 s` (`909,0`)* | `59,88 s` / `12,22 s` | `412 ms` / `328–352 ms` | `4/4`, `246,73 s` (`266`) | **`3,42×`** |
| **26B `ruler_131072`** | **`4/4` (100%)** | `138,44 s` (`946,8`) | `122,99 s` / `15,45 s` | `425 ms` / `327–349 ms` | `4/4`, `479,28 s` (`274`) | **`3,46×`** |
| **26B `ruler_262144`** | **`4/4` (100%)** | **`274,92 s`** (`953,5`) | `244,20 s` / `30,71 s` | **`413 ms`** / **`323–344 ms`** | `4/4`, `947,20 s` (`277`) | **`3,45×`** |
| **26B `pt_intrinsic_16k`** | **`4/4` (100%)** (`450.000,00`) | `16,96 s` (`966,1`) | `15,05 s` / `1,91 s` | `443 ms` / `106–306 ms` | `3/4`, `62,04 s` (`264`) | **`3,66×`** |
| **26B `l4_pure_noise`** | `noise=1.0000` (`NOISE_SHED`) | `12,46 s` (`999,3`) | `10,92 s` / `1,54 s` | `0,3 ms` (`calls=0`) | `NOISE_SHED` (`100%`) | — |
| **26B `l4_clean_code`** | `noise=0.0000` (`WITHIN_CAPACITY`) | `2,63 s` (`1.019,5`) | `2,33 s` / `0,30 s` | `278 ms` (`calls=1`) | `0.0%` false shed | — |

*\* `ruler_32768` e `ruler_65536` do 26B rodaram em paralelo com a suíte CPU `pytest` (`43` testes), reduzindo momentaneamente o `tok/s`; sem contenção de CPU, o 26B mantém `947–966 tok/s` constantes (`~88,8%` GPU / `~11,2%` redução CPU).*

---

## 8. Fase 5 — `llama-cpp-rdna-boosts` (ROCm/HIP `gfx1200`) + Kernel HIP de Redução de Logits (`m3` e `m4`)

Portando o mesmo módulo isolado em [`llamacpp-overlay/`](llamacpp-overlay/README.md) (`MITNC-1.0`) para o fork [`stew675/llama-cpp-rdna-boosts`](https://github.com/stew675/llama-cpp-rdna-boosts) (`v20-9c6a37dab-r643`, commit `13c40ae26`), compilado em ROCm/HIP 7.1 para **`gfx1200`** (`--device ROCm0,ROCm1`, com `output.weight` na **`ROCm1`**, PCIe 4.0 x16):

- **Baseline `rdna-boosts` CPU-reduce (`m3`):** já atingiu **`271,40 s` (`965,9 tok/s`)** em `262.144` tokens (`27/28 = 96,4%`; `4/4` em 256K; perda isolada em `ruler_131072 mk_niah_10`), mas ainda transferia **~262 GiB** de `t_logits` FP32 via PCIe e gastava **`30,71 s`** na redução em CPU.
- **Redução de logits na GPU (`m4`, `--gpu-reduce`):**
  - **Hook mínimo (`0001-gpu-logits-reduce.patch`):** apenas **`+49 / -15` linhas** em `include/llama.h` e `src/llama-context.{h,cpp}` (**`0` linhas em `ggml/`**) expondo `llama_set_logits_dev_cb()`, que consome `t_logits` direto na `ROCm1` e pula o `ggml_backend_tensor_get_async` durante o Stage 1 (Stage 3 / `query` permanecem inalterados).
  - **Kernel HIP (`cls_v2_gpu_reduce.hip`):** 1 bloco/token (`256` threads), redução wave32 via `__shfl_down` + soma `double` em LDS, devolvendo apenas `32 B/token` (~`8 KiB` por micro-batch de 256) ao host.
  - **Correção LLVM-21 (`gfx1200`):** o primeiro `--parity-test` flagrou um miscompile do AMDGPU LLVM-21 (`-O3`) em indexação dinâmica (`top[pos] = top[pos - 1]`). Reescrever `insert_top8` / `merge_top8` em registradores escalares puros (`t0..t7`) zerou o erro e evitou *scratch spill*: **`PASS (tol=1e-5)`**, **`mismatch_rows = 0 / 1024`**, **`overall_max_abs_diff = 9.5367e-07`**, `cpu_fallback_ubatches = 0` em todos os 9 casos.
  - **SWA Smoke Test (`--gpu-reduce`):** **`invariance=PASS`**, `max_logit_diff = 0.00000000`, `top8_hash = e594a400027894d3`, `alpha_hit=1`, `beta_hit=1`, `prefill_calls=1`, `cpu_fallback_ubatches=0`.

### Comparativo Completo — Gemma 4 26B-A4B `Q4_0` em `262.144` Tokens (256K)

| Configuração | Prefill 256K | Throughput | Speedup vs PyTorch | VRAM total | Redução | `mat` / query (pós-warmup) | Acurácia |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch ROCm `Q4_0`** | `947,20 s` (`15m 47s`) | `276,8 tok/s` | `1,00×` | `~20,57 GiB` | — | `~3,46 s` / `~1.957 ms` | `27/28` (`4/4` em 256K) |
| **`llama.cpp` Vulkan (`ub=256`)** | `274,92 s` (`4m 35s`) | `953,5 tok/s` | `3,45×` | `~14,83 GiB` | `30,71 s` CPU | `413,1 ms` / `323–344 ms` | **`28/28` (100%)** |
| **`rdna-boosts` CPU-red (`ub=256`)** | `271,40 s` (`4m 31s`) | `965,9 tok/s` | `3,49×` | `~14,83 GiB` | `30,71 s` CPU | `844,8 ms` / `290–311 ms` | `27/28` (`4/4` em 256K) |
| **`rdna-boosts` GPU-red (`ub=256`)** | `233,07 s` (`3m 53s`) | `1.124,7 tok/s` | `4,06×` | `~14,83 GiB` | **`2,64 s` GPU** + `0,06 s` CPU | `846,0 ms` / `296–310 ms` | `27/28` (`4/4` em 256K) |
| **`rdna-boosts` GPU-red (`ub=512`)** 🏆 | **`176,29 s` (`2m 56s`)** | **`1.487,0 tok/s`** | **`5,37×`** | **`~15,21 GiB`** | **`2,43 s` GPU** + `0,07 s` CPU | **`510,1 ms`** / **`296–308 ms`** | **`4/4` (100% em 256K)** |

> **Achado do A/B `--micro-batch 1024` (`213,93 s`, `1.225,4 tok/s`, `4/4` em 256K, `3/4` em `pt_intrinsic_16k`):**
> - Embora `gpu_ubatches == chunks == 315` (`cpu_fallback=0`), o `<bos>` prepend nos chunks `c_start > 0` transforma `1024` tokens em **`1025` tokens**, gerando **`313` forwards extras de 1 único token sem saída** (`ubatches = 628 = 315×2 − 2` em `ub=1024`, `943 = 315×3 − 2` em `ub=512` e `1.573 = 315×5 − 2` em `ub=256`).
> - Além disso, em `ub=1024` o compute buffer dobrou (`ROCm0`: `351,83 MiB`, `ROCm1`: `1.187,31 MiB`, `ROCm_Host`: `121,42 MiB`) — mantendo folga de ~`7,6–8,3 GiB` por GPU, mas perdendo eficiência contra **`ub=512`** (`ROCm0`: `175,98 MiB`, `ROCm1`: `593,74 MiB`, `ROCm_Host`: `60,77 MiB`). Por isso **`--micro-batch 512`** é o padrão recomendado.

---

## 9. Fase 6 — Modo 2 Interativo / Persona Multi-Turno (`0 → 64K`: `m5` e `m6`)

Enquanto o **Modo 1 (`llama-cls-v2-bench`)** foca em **ingestão de documentos / contexto massivo** (até `256K` tokens em **`176,29 s` / `1.487,0 tok/s`** com `ub=512`), o **Modo 2 (`llama-cls-v2-hybrid-sim`)** avalia sessões contínuas/persona de **64 turnos (`68.308` tokens)** com reset limpo SWA-safe (`[Cold Spans] + [Hot Tail]`), `ROCm0,ROCm1`, `--gpu-reduce --micro-batch 512` e **`cpu_fallback_ubatches = 0`** em todos os perfis. Guia dedicado: [`llamacpp-overlay/PERSONA_HYBRID_MODE.md`](llamacpp-overlay/PERSONA_HYBRID_MODE.md).

| Métrica (`64` turnos / `68.308` tok) | `Always-On` (`n_ctx=4096`) | **`Hybrid 4K/2K` (`n_ctx=8192`)** ⭐ | `Hybrid 16K/12K` (`n_ctx=20480`) |
| :--- | :---: | :---: | :---: |
| **Tempo acumulado (`8K` / `24K` / `64K`)** | `12,77` / `36,54` / **`96,16 s`** | `12,14` / **`36,34`** / `100,75 s` | **`6,75`** / `37,71` / `142,90 s` |
| **Turno normal (`mean`)** | — (`0/64`) | **`726,6 ms`** (`43/64` = `67,2%`) | `853,0 ms` (`54/64` = `84,4%`) |
| **Pausa de compactação (`mean` / `max`)** | **`1.502,6` / `2.083,5 ms`**\* | `3.309,7` / `3.434,0 ms` | `9.683,5` / `9.788,3 ms` |
| **TTFT (`8K` / `24K` / `64K`)** | `353,7`\*\* / **`52,2`** / **`51,8 ms`** | **`56,9`** / `62,4` / `54,6 ms` | `72,6` / `91,5` / `90,1 ms` |
| **Decode `tok/s` (`8K` / `24K` / `64K`)** | `39,0`\*\* / **`68,1`** / **`68,0`** | **`62,0`** / `59,0` / **`66,0`** | `50,3` / `38,6` / `39,0` |
| **VRAM total (`ROCm0` + `ROCm1`)** | **`15,21 GiB`** | **`16,07 GiB`** (`+0,86 GiB`) | `18,65 GiB` (`+3,44 GiB`) |
| **Acurácia (`8` probes: antigo, médio, sutil)** | **`8/8` (`100%`)** | **`8/8` (`100%`)** | `7/8` (`87,5%` estrito)† |

*\* Warmup nos turnos 1–2 (`1.897` / `2.083,5 ms`); os demais 62 turnos em `~1.490–1.515 ms`.*
*\*\* `decode_bench` em `T08` foi a 1ª query da sessão (warmup de captura do grafo HIP).*
*† No `m5` (`probe_max_tokens=24`), `T64 probe2` truncou em `"**lavender** and **"` antes de `rosemary`; no `m6`, `--probe-max-tokens` foi elevado para `48`.*

- **`Always-On`:** melhor opção para VRAM mínima (`15,21 GiB`) e pausas curtas uniformes (`~1,50 s`).
- **`Hybrid 4K/2K` (recomendado para persona):** `2/3` dos turnos em **`726,6 ms`**, pausa de **`3,31 s`** compatível com compactação em background, **`66,0 tok/s`** em `64K`, **`+0,86 GiB`** de VRAM e **`8/8` (`100%`)**.
- **`Hybrid 16K/12K`:** indicado apenas para sessões curtas (`<= 16K`) que exigem janela literal extensa (`6,75 s` em `8K` sem compactação).

### Rota Dupla Burst-Aware (`m7`, `--burst-threshold 1536`, `n_ctx = 8192`)

Para agentes/personas que recebem um documento grande (~16K) no meio da conversa: turnos curtos (`<= 1.536` tok) vão direto para a `Hot Tail` (`~265,6 ms`/turno em média), enquanto rajadas (`> 1.536` tok) passam pelo Stage 1 (`--gpu-reduce`) e entram no `ColdSpanPool` particionado (`chat:12 / burst:12`), mantendo a `Hot Tail` 100% intacta.

| Métrica (`m7_burst_aware_hybrid_persona.json`) | Resultado |
| :--- | :---: |
| **Rajada `16.380` tok (`pt_intrinsic_16k`)** | **`12,63 s`** (`10,79 s` Stage 1 + `1,83 s` remat. SWA-safe, **`1.297,3 tok/s`**, `cpu_fallback = 0`) |
| **`Hot Tail` (antes → depois da rajada)** | **`2.340 → 2.340` tokens (intacta)** |
| **`ColdSpanPool` (antes → depois)** | `956` (`chat:24 / burst:0`) → **`1.069` tok** (`chat:12 / burst:12`) |
| **Decode / TTFT** | Pré: `61,5 tok/s` → Pós: **`61,9 tok/s` / `57,3 ms`** → Final (`T15`): **`60,0 tok/s` / `59,8 ms`** |
| **VRAM total (`ROCm0` + `ROCm1`)** | **`16,07 GiB`** (`7,97 + 8,10 GiB`) |
| **Probes A (chat antigo) / B (prosa `Hot Tail`) / C (16K PT)** | **`3/3` (`100%`)** |

---

## 10. Fase 7 — Gemma 4 12B Denso (`1× ROCm1`) vs. 26B-A4B MoE (`2× ROCm0,ROCm1`) (`m8`)

Para avaliar a portabilidade do **Hybrid CLS-v2** em uma única GPU de 12–16 GiB, executamos o **Gemma 4 12B denso** (`gemma-4-12B-it-qat-UD-Q4_K_XL.gguf`, 48 camadas, `embd=3840`, `vocab=262144`, `swa=1024`) exclusivamente na **`ROCm1`** (PCIe 4.0 x16) com `--gpu-reduce --micro-batch 512`, comparando contra o **Gemma 4 26B-A4B MoE** (30 camadas, `~4B` ativos, `ROCm0,ROCm1`).

- **Validação SWA (`12B`):** `invariance=PASS`, `max_logit_diff = 0.00000000`, `alpha_hit=1`, `beta_hit=1`, `prefill_calls=1`, **`cpu_fallback_ubatches = 0`** em todas as execuções.
- **Alocação `ROCm1` (`12B`):** `model = 6.390,19 MiB` (`+ 540,00 MiB` `CPU_Mapped`), `compute = 579,78 MiB` (`+ 37,6 MiB` host), `KV = 1.344 MiB` (`n_ctx=4096`) / `2.688 MiB` (`n_ctx=8192`).

| Métrica (`--gpu-reduce --micro-batch 512`) | Gemma 4 12B Denso (`1× ROCm1`) | Gemma 4 26B-A4B MoE (`2× ROCm0,ROCm1`) | Razão / Δ |
| :--- | :---: | :---: | :---: |
| **Camadas / ativos** | 48 densas | 30 MoE (`~4B` ativos) | — |
| **Prefill 256K (`ruler_262144`)** | `380,09 s` (`689,7 tok/s`) | **`176,29 s` (`1.487,0 tok/s`)** | **`2,16×`** mais rápido |
| **Rajada 16K (`burst-test`, `16.380` tok)** | `27,27 s` (`600,6 tok/s`) | **`12,63 s` (`1.297,3 tok/s`)** | **`2,16×`** mais rápido |
| **TTFT / Decode (`burst-test` pós-rajada)** | `55,0 ms` / `34,1 tok/s` | `57,3 ms` / **`61,9 tok/s`** | **`1,81×`** decode |
| **VRAM total (`n_ctx=4096`)** | **`8,12 GiB`** (`8.313,97 MiB`) | `15,21 GiB` | 1 GPU |
| **VRAM total (`n_ctx=8192`)** | **`9,43 GiB`** (`9.657,97 MiB`) | `16,07 GiB` | 1 GPU |
| **Buffer KV (`n_ctx=8192`)** | `2.688 MiB` | **`1.760 MiB`** | **`-34,5%`** |
| **`cpu_fallback_ubatches`** | `0` | `0` | Paridade |
| **`ruler_262144` (`4` probes)** | `0/4` | **`4/4`** | — |
| **`pt_intrinsic_16k` (`4` probes)** | `2/4` (`180`, `Não`) | **`4/4`** (`m4 ub=256`) | — |
| **`burst-test` (`3` probes)** | `2/3` (`Hot Tail 2.340→2.340` intacta) | **`3/3`** (`Hot Tail 2.340→2.340`) | — |
| **Acurácia total (`11` probes)** | `4/11` (`36,4%`) | **`11/11` (`100%`)** | **`+63,6 pp`** |

### Detalhe do `burst-test` no 12B (`ROCm1`, `m8`)
- Turnos normais de chat: `531,8 ms` (`mean`), `13/15` turnos.
- Rajada de `16.380` tok (`T13`): `23,59 s` Stage 1 (`144,0 ms` GPU-reduce) + `3,69 s` remat. SWA-safe = **`27,27 s`** (`600,6 tok/s`, `fb=0`).
- `Hot Tail`: **`2.340 → 2.340` tokens (intacta)**; `ColdSpanPool`: `910` (`chat:24`) → `904` tok (`chat:12 / burst:12`).
- Probes: **Probe A** (`VAULT-K94X-7731-ZETA`) ✅, **Probe B** (`French press`, prosa sutil na `Hot Tail`) ✅, **Probe C** (retornou `VAULT-K94X-7731-ZETA` em vez de `CONTR-BR-8841-992X`) ❌.

### Diagnóstico e Correção de Saliência (`m8` → `m9`)

O diagnóstico com `--dump-spans` confirmou que **`6/6` falhas do Gemma 4 12B em `m8` eram Caso 1 (Corte/Ausência no Stage 1)**, não falha de extração no decode:
1. Em `ruler_262144`, os picos de *boilerplate* do 12B preencheram todos os `64` slots **antes** de `demote_template_boilerplate()` rodar (`0/64` candidatos continham qualquer agulha);
2. Em `pt_intrinsic_16k`, `Cláusula 4.1` ficou fora dos `62` candidatos e `Cláusula 12.3` (`R$ 450.000,00`) foi truncada à esquerda em `000,00` (`len=20` com folga até `52`).

**Correções aplicadas em `llamacpp-overlay/tools/cls-v2/` (`9/9 PASS` no `llama-cls-v2-test`):**
- `build_token_is_boilerplate_line()` + priorização de picos não-*boilerplate* + pool pré-deduplicação ampliado (`max(max_candidates * 16, 1024)`), movendo o corte final `max_candidates=64` para **depois** de `demote_template_boilerplate()` nos 3 pontos de chamada (`prefill`, `update_diff`, `extract_salient_chunk`);
- `is_real_sentence_end_at()` + **Pass 4** de completação à esquerda em `adaptive_expand_span()` (sem quebrar literais numéricos/monetários como `R$ 450.000,00`, `1.250`, `3.14`) e *clamp* de `right_ceil` em linhas longas (`>= 12` tokens).

#### Antes vs. Depois (`--gpu-reduce --micro-batch 512`, `cpu_fallback_ubatches = 0` em todos)

| Modelo / Teste | Antes (`m8` / `m4,m7`) | Depois (`m9`) | Prefill / Stage 1 (`m9`) | Status |
| :--- | :---: | :---: | :---: | :---: |
| **12B `pt_intrinsic_16k`** (`1× ROCm1`) | `2/4` (`24,38 s`) | **`4/4` (`100%`)** | `24,44 s` (`670,3 tok/s`) | `+2` agulhas (`CONTR-BR-8841-992X`, `R$ 450.000,00`) |
| **12B `ruler_262144`** (`1× ROCm1`) | `0/4` (`380,09 s`) | **`4/4` (`100%`)** | `380,16 s` (`689,6 tok/s`) | `+4` agulhas (overhead `+0,02%`) |
| **12B `burst-test`** (`1× ROCm1`) | `2/3` (`27,27 s`) | **`3/3` (`100%`)** | `27,41 s` (`597,7 tok/s`) | `Hot Tail 2.340→2.340`, `Probe C` ✅ |
| **12B Total (`11` probes)** | `4/11` (`36,4%`) | **`11/11` (`100%`)** | Overhead `< 0,2%` | **`+63,6 pp`**, paridade `9.5367e-07` (`0/1024`) |
| **26B-A4B `pt_intrinsic_16k`** (`2× GPUs`) | `4/4` (`14,46 s`, `ub=256`) | **`4/4` (`100%`)** | **`11,75 s` (`1.394,3 tok/s`)** | Regressão zero |
| **26B-A4B `ruler_262144`** (`2× GPUs`) | `4/4` (`176,29 s`, `1.487,0 tok/s`) | **`4/4` (`100%`)** | **`174,59 s` (`1.501,5 tok/s`)** | **Novo recorde 256K** |
| **26B-A4B `burst-test`** (`2× GPUs`) | `3/3` (`12,63 s`, `1.297,3 tok/s`) | **`3/3` (`100%`)** | **`12,61 s` (`1.299,3 tok/s`)** | `Hot Tail 2.340→2.340` |
| **26B-A4B Total (`11` probes)** | `11/11` (`100%`) | **`11/11` (`100%`)** | **`cpu_fallback = 0`** | **Regressão zero** |

### Conclusão Técnica
Com o Stage 1 v2 corrigido (`m9`), o **Hybrid CLS-v2** torna-se **agnóstico à calibração de logits** entre arquiteturas **densas (48 camadas, 1 GPU)** e **MoE (30 camadas, 2 GPUs)** — ambos atingem **`11/11` (`100%`)** sem *fallbacks* de CPU. O **Gemma 4 12B denso** viabiliza uso completo em **1 única GPU de 12–16 GiB** (`8,12 GiB` em `n_ctx=4096`, `9,43 GiB` em `n_ctx=8192`), enquanto o **Gemma 4 26B-A4B MoE** permanece a referência em throughput (**`1.501,5 tok/s` / `174,59 s`** em 256K, **`1,83×`** no decode e **`-34,5%`** de KV cache em `n_ctx=8192`).

---

## 11. Fase 8 — Visão Multimodal em ROCm (`gfx1200`) & Compressão no `Burst-Aware 4K/2K` (`m10`)

Validamos os dois módulos `mmproj` disponíveis sobre o motor ROCm (`libmtmd.so.1.2.0` + `llama-mtmd-cli` com **`--jinja`** e o binário condicional **`llama-cls-v2-vision-study`**, mantidos intactos `cls_v2_bench.cpp` e `cls_v2_hybrid_sim.cpp`; `llama-cls-v2-test`: **`9/9 PASS`**). Ambos os *vision encoders* rodaram **100% na `ROCm1` (`gfx1200`)** com **`0` crashes** e **`0` fallback para CPU**.

### 11.1 Benchmark de Visão em ROCm (`n_ctx=8192`, `ub=512`)

| Métrica | Gemma 4 26B-A4B (`ROCm0,ROCm1`, `mmproj: ROCm1`) | Gemma 4 12B (`ROCm1`, `mmproj: ROCm1`) |
| :--- | :---: | :---: |
| **Projector (`mmproj`)** | `gemma4v` (ViT 27 camadas, `1.137,8 MiB`) | `gemma4uv + gemma4ua` (`167,0 MiB`, **`vision+audio`**) |
| **VRAM base → total (`+Δ mmproj`)** | `16,07 GiB` → `17,27 GiB` (`+1,20 GiB`)* | `9,43 GiB` → **`9,60 GiB` (`+0,17 GiB`)** |
| **Load `mmproj`** | `222,3 ms` | **`173,0 ms`** |
| **`n_img_tokens` (UI `1280×720` / Foto `640×488`)** | `264` / `130` tok *(teto padrão `280`, máx `1.120`)* | `264` / `130` tok *(teto padrão `280`, máx `1.120`)* |
| **Encode UI / Foto** | `754,7 ms` / `335,7 ms` | **`69,1 ms` / `35,9 ms` (`~10,9×` mais rápido)** |
| **TTFT UI / Foto** | `2.572,4 ms` / `455,9 ms` | **`881,6 ms` / `247,3 ms`** |
| **Decode pós-imagem (UI / Foto)** | **`71,6` / `73,6 tok/s`** | `37,5` / `38,4 tok/s` |
| **OCR UI (`CONTR` / `R$` / `STATUS` / `VAULT`)** | **`4/4` exato** | **`4/4` exato** |
| **Descrição da Foto** | Correta (NYT, 21 jul 1969, Apollo 11) | Correta (NYT, 21 jul 1969, Apollo 11) |

*\* No 26B-A4B, `+1.227,44 MiB` inclui `1.137,77 MiB` de pesos + `11,00 MiB` de saída + `78,67 MiB` de delta no `compute` non-causal da `ROCm0`.*

### 11.2 Escala na `Hot Tail` (`0 → 3` imagens no KV) e Estratégias A + B

| Imagens no KV | `kv_used` (Δ) | 26B-A4B: TTFT / Decode | 12B: TTFT / Decode |
| :---: | :---: | :---: | :---: |
| **`0`** | `284` tok | `43,2 ms` / `63,5 tok/s` | `39,8 ms` / `34,9 tok/s` |
| **`1` (UI)** | `574` (`+290` tok) | `73,8 ms` / `64,7 tok/s` | `72,4 ms` / `34,2 tok/s` |
| **`2` (+Foto)** | `730` (`+156` tok) | `77,8 ms` / `62,3 tok/s` | `71,8 ms` / `34,4 tok/s` |
| **`3` (+UI)** | `1.020` (`+290` tok) | `81,5 ms` / `63,2 tok/s` | `76,5 ms` / `33,6 tok/s` |

- **Capacidade antes de `hot_trigger = 4096`:** ~13 prints UI (`290` tok/turno) ou ~24 fotos (`156` tok/turno) no teto padrão (`280`); em alta resolução (`--image-max-tokens 1120`), **3 prints pesados** já disparam compactação.

| Estratégia Multimodal (`--gpu-reduce`) | Modelo | Visual → Âncora | Compressão | `gpu_r` / `fb` / `remat` | `Hot Tail` | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A — Desidratação na compactação (`4K→2K`)** | 26B-A4B | `264 → 63` tok | **`4,19×`** *(~`17,8×` em `1.120`)* | `19,9 ms` / `0` / `892,4 ms` | — | **`3/3`** |
| **A — Desidratação na compactação (`4K→2K`)** | 12B | `264 → 63` tok | **`4,19×`** *(~`17,8×` em `1.120`)* | `19,0 ms` / `0` / `1.866,4 ms` | — | **`3/3`** |
| **B — *Visual Burst* imediato (`2` imagens)** | 26B-A4B | `394 → 144` tok | **`2,74×`** | `10,1 ms` / `0` / `958,4 ms` | **`1.194→1.194`** ✅ | **`3/3`** |
| **B — *Visual Burst* imediato (`2` imagens)** | 12B | `394 → 142` tok | **`2,77×`** | `9,5 ms` / `0` / `1.941,2 ms` | **`1.194→1.194`** ✅ | **`3/3`** |

### 11.3 Invariância SWA Pós-Imagem (`mtmd` non-causal → `reset_session_kv()`)
- **26B-A4B:** `ref_tok=31761 (25.300034, 08cc9e5b709e718e)` vs `post_tok=31761 (25.300034, 08cc9e5b709e718e)` → **`max_logit_diff = 0.00000000` (`PASS`)**.
- **12B:** `ref_tok=31761 (25.783730, 430deb2715f1bf0c)` vs `post_tok=31761 (25.783730, 430deb2715f1bf0c)` → **`max_logit_diff = 0.00000000` (`PASS`)**.

**Recomendação arquitetural:** adotar política dupla no `Burst-Aware 4K/2K` — **Rota A** (imagem casual `<= 280` tok literal na `Hot Tail`, desidratando para `[Memória Visual: ...]` na compactação `4K→2K`) + **Rota B** (*Visual Burst* para prints pesados `> 280` tok ou `>= 2` imagens, desidratação imediata ao `ColdSpanPool` mantendo `Hot Tail` intacta), sempre com `reset_session_kv()` após `mtmd`.

---

## 12. Índice de Artefatos e Recibos JSON

### Overlay C++/HIP (`llamacpp-overlay/`, `MITNC-1.0`)
- [llamacpp-overlay/README.md](llamacpp-overlay/README.md) — Modo 1 (ingestão até 256K), build Vulkan / ROCm-HIP e créditos
- [llamacpp-overlay/PERSONA_HYBRID_MODE.md](llamacpp-overlay/PERSONA_HYBRID_MODE.md) — Modo 2 (sessão contínua / persona `Hybrid 4K/2K`)
- [llamacpp-overlay/patches/0001-gpu-logits-reduce.patch](llamacpp-overlay/patches/0001-gpu-logits-reduce.patch) — patch mínimo `llama_set_logits_dev_cb` (`+49 / -15`, `0` em `ggml/`)
- [llamacpp-overlay/scripts/apply-to-llamacpp.sh](llamacpp-overlay/scripts/apply-to-llamacpp.sh) — instalador idempotente

### Gemma 4 E4B-it (`benchmarks/results/gemma4_e4b_rocm/`)
- [parity_5suite_4k_32k.json](benchmarks/results/gemma4_e4b_rocm/parity_5suite_4k_32k.json) — baseline 5 suítes (`4k–32k`, `ttt=1`, Stage 1 original)
- [limit_L1_64k_128k.json](benchmarks/results/gemma4_e4b_rocm/limit_L1_64k_128k.json) — RULER `64k/128k` (Stage 1 original)
- [limit_L2_budget8m.json](benchmarks/results/gemma4_e4b_rocm/limit_L2_budget8m.json) — orçamento de registro `8 MiB` (`7,04 MiB` reais)
- [limit_L3_hippo512.json](benchmarks/results/gemma4_e4b_rocm/limit_L3_hippo512.json) — ablação `max_hippocampus_tokens=512`
- [limit_L4_spill_noise.json](benchmarks/results/gemma4_e4b_rocm/limit_L4_spill_noise.json) — noise shedding, overload `10→100` e PT `16k` (Stage 1 original)
- [limit_L5_ttt0.json](benchmarks/results/gemma4_e4b_rocm/limit_L5_ttt0.json) — `ttt_steps=0` (Stage 1 original)
- [limit_L5_trust_region_sweep.json](benchmarks/results/gemma4_e4b_rocm/limit_L5_trust_region_sweep.json) — varredura de 5 configs do Trust-Region + diagnóstico de retenção
- [stage1_v2_parity_16k_32k.json](benchmarks/results/gemma4_e4b_rocm/stage1_v2_parity_16k_32k.json) — paridade completa Stage 1 v2 (`ttt=0`)
- [stage1_v2_ruler_64k_128k.json](benchmarks/results/gemma4_e4b_rocm/stage1_v2_ruler_64k_128k.json) — RULER `64k/128k` Stage 1 v2 (`ttt=0`)
- [stage1_v2_spill_noise_pt.json](benchmarks/results/gemma4_e4b_rocm/stage1_v2_spill_noise_pt.json) — noise, overload e PT `16k` Stage 1 v2 (`ttt=0`)

### Gemma 4 26B-A4B `Q4_0` (`benchmarks/results/gemma4_26b_a4b_rocm/`)
- [parity_a_b_4k_32k.json](benchmarks/results/gemma4_26b_a4b_rocm/parity_a_b_4k_32k.json) — RULER `4k/16k/32k` e `code_qa 16k`
- [parity_c_d_e_16k.json](benchmarks/results/gemma4_26b_a4b_rocm/parity_c_d_e_16k.json) — `document_qa`, `throughput_and_latency` (`5` queries) e `intrinsic_zero_regex`
- [limit_L1_64k_256k.json](benchmarks/results/gemma4_26b_a4b_rocm/limit_L1_64k_256k.json) — RULER `64k/128k/256k` (`--full-kv-max-length 32768`)
- [limit_L4_L6_spill_noise_pt.json](benchmarks/results/gemma4_26b_a4b_rocm/limit_L4_L6_spill_noise_pt.json) — noise shedding, overload `10→100` e PT `16k` zero-regex

### `llama.cpp` Vulkan Forward-Only (`benchmarks/results/llama_cpp_vulkan_*/`)
- [m1_e4b_q4_0_vulkan.json](benchmarks/results/llama_cpp_vulkan_e4b/m1_e4b_q4_0_vulkan.json) — E4B `Q4_0` (`Vulkan0`, `16/16` em `RULER 16k–64k` + `PT 16k`, `L4`, SWA smoke)
- [m2_26b_a4b_q4_0_vulkan.json](benchmarks/results/llama_cpp_vulkan_26b_a4b/m2_26b_a4b_q4_0_vulkan.json) — 26B-A4B `Q4_0` (`Vulkan1,Vulkan0`, `28/28` em `RULER 4k–256K` + `PT 16k`, `L4`, SWA smoke + split GPU)

### `llama-cpp-rdna-boosts` ROCm/HIP (`benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/`)
- [m3_26b_a4b_q4_0_rdna_rocm.json](benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/m3_26b_a4b_q4_0_rdna_rocm.json) — 26B-A4B `Q4_0` (`ROCm0,ROCm1`, CPU-reduce, `27/28`, `271,40 s` em 256K)
- [m4_26b_a4b_q4_0_rdna_gpu_reduce.json](benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/m4_26b_a4b_q4_0_rdna_gpu_reduce.json) — 26B-A4B `Q4_0` (`ROCm0,ROCm1`, GPU-reduce HIP: `ub=256`, A/B `ub=512` **`176,29 s` / `1.487,0 tok/s`**, A/B `ub=1024` `213,93 s`, paridade `9.54e-7`, SWA smoke)
- [m5_hybrid_vs_always_on_64k.json](benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/m5_hybrid_vs_always_on_64k.json) — Modo 2 (`Always-On` vs `Hybrid 16K/12K`, `64` turnos / `68.308` tok)
- [m6_hybrid_4k_2k_persona_64k.json](benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/m6_hybrid_4k_2k_persona_64k.json) — Modo 2 (`Hybrid 4K/2K`, `n_ctx=8192`, `8/8`, comparativo de 3 perfis)
- [m7_burst_aware_hybrid_persona.json](benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/m7_burst_aware_hybrid_persona.json) — Modo 2 Burst-Aware (`4K/2K` + rajada `16.380` tok, `Hot Tail` intacta, `3/3`)

### `llama-cpp-rdna-boosts` ROCm/HIP — Gemma 4 12B Denso (`benchmarks/results/llama_cpp_rdna_boosts_12b/`)
- [m8_12b_q4_0_single_gpu_rocm1.json](benchmarks/results/llama_cpp_rdna_boosts_12b/m8_12b_q4_0_single_gpu_rocm1.json) — 12B `Q4_0` baseline pré-correção (`1× ROCm1`, GPU-reduce `ub=512`, `4/11`, `380,09 s` em 256K, `burst-test` `27,27 s`, `9,43 GiB` VRAM)
- [m9_salience_fix_12b_and_26b_regression.json](benchmarks/results/llama_cpp_rdna_boosts_12b/m9_salience_fix_12b_and_26b_regression.json) — pós-correção de saliência (`9/9 PASS` testes unitários): **12B `11/11` (`100%`, `+63,6 pp`)** + **26B-A4B `11/11` (`100%`, novo recorde `174,59 s` / `1.501,5 tok/s` em 256K)**

### Visão Multimodal em ROCm (`benchmarks/results/`)
- [m10_vision_rocm_multimodal_study.json](benchmarks/results/m10_vision_rocm_multimodal_study.json) — `mmproj` 26B-A4B vs 12B em `gfx1200`, escala `Hot Tail` (`0→3` imagens), estratégias A + B de desidratação e invariância SWA pós-imagem (`max_logit_diff = 0.00000000`)
- [cls_v2_vision_study.cpp](llamacpp-overlay/tools/cls-v2/cls_v2_vision_study.cpp) — harness opcional (`if(TARGET mtmd)`)

---

## 13. Próximos Passos Recomendados

1. **Eliminar os 313 forwards residuais de 1 token:** ajustar `chunk_size=1023` (ou alinhar o tamanho com `prepend_bos`) para que cada chunk caiba em exatamente `1024` tokens (`ubatches = 315` em `ub=1024` e `630` em `ub=512`).
2. **Publicar a branch `rocm-gemma4` com o overlay `MITNC-1.0`** e testar também a redução de logits na GPU no **Gemma 4 E4B-it `Q4_0`** e em outros modelos de vocabulário largo (`vocab >= 128k`).
3. **~~Investigar o `0/4` do Gemma 4 12B em `ruler_262144`~~ (Resolvido em `m9`):** deduplicação de *boilerplate* antes do corte `max_candidates=64` + Pass 4 de completação à esquerda levaram o 12B de `4/11` para **`11/11` (`100%`)**, com regressão zero no 26B-A4B (`1.501,5 tok/s`).
4. **Suíte `pytest` completa atualizada:** `43/43` aprovados após o backport de `_adaptive_expand_span` (direita-primeiro + corte por `\n`) em [semantic_salience.py](hybrid_cls_v2/semantic_salience.py) e [router.py](hybrid_cls_v2/router.py).
