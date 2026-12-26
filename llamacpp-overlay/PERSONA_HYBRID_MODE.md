# Modo 2 — Sessão Contínua / Persona (`llama-cls-v2-hybrid-sim`)

> **Licença:** [`MITNC-1.0`](../LICENSE) (`LicenseRef-MITNC-1.0`).
> Este guia cobre o **Modo 2 (sessões multi-turno interativas / persona)**. Para ingestão em lote de documentos longos (até `256K` tokens), veja o **Modo 1 (`llama-cls-v2-bench`)** em [`README.md`](README.md).

---

## Como funciona a arquitetura Híbrida (`Cold Spans + Hot Tail`)

Em conversas contínuas (chat, assistentes, persona), os últimos turnos precisam permanecer **literais e imediatos** no KV cache, enquanto fatos críticos mais antigos podem ser compactados em *cold spans* pelo Stage 1 v2 zero-regex:

1. **Turnos normais (`kv_used < hot_trigger`):** apenas `append_session_kv(delta)` via `llama_decode` (`ub=512`), **zero** Stage 1, **zero** redução de saliência, latência muito baixa (`~727 ms` no `4K/2K`).
2. **Turno de compactação (`kv_used >= hot_trigger`):**
   - Retira os turnos mais antigos da frente até restar `hot_keep` tokens na cauda quente.
   - Roda o Stage 1 v2 (`--gpu-reduce` em ROCm/HIP ou fallback CPU em Vulkan) apenas sobre o bloco despejado.
   - Atualiza o `ColdSpanPool` (até `24` spans / `1.536` tokens, com rebaixamento de *boilerplate* por `global_skel_freq >= 3`).
   - Faz **reset limpo do KV** e rematerializa `[<bos>] + [Cold Spans] + [sep] + [Hot Tail]` via `llama_decode` (`ub=512`), preservando **invariância estrita do Sliding Window Attention (SWA)** do Gemma 4 (sem `kv_seq_rm`/`kv_seq_add` parciais).

---

## Comparativo de 3 Perfis (`Gemma 4 26B-A4B Q4_0`, `64` turnos / `68.308` tokens)

Medido em `ROCm0,ROCm1` (`--gpu-reduce --micro-batch 512`, `cpu_fallback_ubatches = 0` em todos os perfis).
Recibos: [`m5_hybrid_vs_always_on_64k.json`](../benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/m5_hybrid_vs_always_on_64k.json) · [`m6_hybrid_4k_2k_persona_64k.json`](../benchmarks/results/llama_cpp_rdna_boosts_26b_a4b/m6_hybrid_4k_2k_persona_64k.json).

| Métrica | `Always-On` (`n_ctx=4096`) | **`Hybrid 4K/2K` (`n_ctx=8192`)** ⭐ | `Hybrid 16K/12K` (`n_ctx=20480`) |
| :--- | :---: | :---: | :---: |
| **Tempo acumulado — `8K`** | `12,77 s` (`8` compact.) | `12,14 s` (`2` compact.) | **`6,75 s`** (`0` compact.) |
| **Tempo acumulado — `24K`** | `36,54 s` (`24` compact.) | **`36,34 s`** (`7` compact.) | `37,71 s` (`2` compact.) |
| **Tempo acumulado — `64K`** | **`96,16 s`** (`64` compact.) | `100,75 s` (`21` compact., `+4,8%`) | `142,90 s` (`10` compact.) |
| **Turno normal (`mean`)** | — (`0/64`) | **`726,6 ms`** (`43/64` = `67,2%`) | `853,0 ms` (`54/64` = `84,4%`) |
| **Pausa de compactação (`mean` / `max`)** | **`1.502,6` / `2.083,5 ms`**\* | `3.309,7` / `3.434,0 ms` | `9.683,5` / `9.788,3 ms` |
| **TTFT (`8K` / `24K` / `64K`)** | `353,7`\*\* / **`52,2`** / **`51,8 ms`** | **`56,9`** / `62,4` / `54,6 ms` | `72,6` / `91,5` / `90,1 ms` |
| **Decode `tok/s` (`8K` / `24K` / `64K`)** | `39,0`\*\* / **`68,1`** / **`68,0`** | **`62,0`** / `59,0` / **`66,0`** | `50,3` / `38,6` / `39,0` |
| **KV ativo (`8K` / `24K` / `64K`)** | `1.536` / `1.534` / **`1.530`** | `3.285` / `4.405` / `2.198` | `8.459` / `16.129` / `15.949` |
| **VRAM total (`ROCm0` + `ROCm1`)** | **`15,21 GiB`** (`7,50 + 7,71`) | **`16,07 GiB`** (`7,97 + 8,10`, `+0,86 GiB`) | `18,65 GiB` (`9,37 + 9,27`, `+3,44 GiB`) |
| **Acurácia (`8` probes)** | **`8/8` (`100%`)** | **`8/8` (`100%`)** | `7/8` (`87,5%` estrito)† |

*\* No `Always-On`, os picos `1.897 ms` (T01) e `2.083,5 ms` (T02) foram warmup; os demais 62 turnos ficaram em `~1.490–1.515 ms`.*
*\*\* Em `T08`, o `decode_bench` do `Always-On` foi a 1ª query da sessão (warmup do grafo HIP).*
*† No `m5` (`probe_max_tokens=24`), o `T64 probe2` do `16K/12K` truncou em `"**lavender** and **"` antes de `rosemary`; no `m6`, `--probe-max-tokens` foi elevado para `48`.*

### Qual perfil escolher?
- **`Always-On` (`n_ctx=4096`):** menor VRAM (`15,21 GiB`), decode máximo (`68,0 tok/s`) e pausas curtas uniformes (`~1,50 s`). Ideal quando a memória e a previsibilidade por turno são prioridade absoluta.
- **`Hybrid 4K/2K` (`n_ctx=8192`, recomendado para persona):** entrega **2/3 dos turnos em `726,6 ms`**, mantém `66,0 tok/s` / TTFT `54,6 ms`, gasta apenas **`+0,86 GiB`**, preserva literalmente as últimas mensagens e fecha a compactação em **`3,31 s`** (`2,10 s` Stage 1 + `1,21 s` remat.) — curto o bastante para rodar em background.
- **`Hybrid 16K/12K` (`n_ctx=20480`):** imbatível até `8K–16K` (`6,75 s` em `8K` sem compactar), porém acima de `16K` a rematerialização SWA-safe salta para `~9,68 s`, o decode cai para `39,0 tok/s` e a VRAM sobe `+3,44 GiB`.

---

## Modo Burst-Aware (`--burst-threshold 1536`, Rota Dupla)

Para agentes/personas que conversam normalmente mas precisam ingerir um bloco grande no meio do papo (página web, notícia ou log de ~16K tokens) **sem expulsar a conversa recente da `Hot Tail`**:

- **Rota 1 — Chat normal (`turn_tokens <= 1.536`):** append direto na `Hot Tail` (`4K/2K`) sem compactar (`~265,6 ms` por turno no cenário `m7`). Quando a `Hot Tail` cruza `4.096`, os `2.048` tokens mais antigos descem para o `ColdSpanPool`.
- **Rota 2 — Rajada de Agente (`turn_tokens > 1.536`):** o bloco **não entra na `Hot Tail`**. Ele segue direto para o Stage 1 (`--gpu-reduce`, `ub=512`), seus melhores spans entram no `ColdSpanPool` com **particionamento protegido (`chat:12 / burst:12` slots e metade do orçamento de tokens para cada lado)** e um único `reset_session_kv` SWA-safe remonta `[<bos>] + [Cold (chat + rajada)] + [sep] + [Hot Tail intacta]`.

### Resultado Validado (`m7_burst_aware_hybrid_persona.json`, Gemma 4 26B-A4B `Q4_0`, `n_ctx = 8192`)

| Métrica | Valor |
| :--- | :---: |
| **Rajada `16.380` tok (`pt_intrinsic_16k`)** | **`12,63 s`** (`10,79 s` Stage 1 + `1,83 s` remat. SWA-safe, **`1.297,3 tok/s`**, `cpu_fallback = 0`) |
| **`Hot Tail` (antes → depois da rajada)** | **`2.340 → 2.340` tokens (100% preservada)** |
| **`ColdSpanPool` (antes → depois)** | `956` (`chat:24 / burst:0`) → **`1.069` tok** (`chat:12 / burst:12`) |
| **Decode (`tok/s`) / TTFT (`ms`)** | Pré: `61,5` (`836,8` warmup) → Pós: **`61,9` / `57,3 ms`** → Final (`T15`): **`60,0` / `59,8 ms`** |
| **Turnos normais (`13`× chat curto)** | **`265,6 ms`** em média |
| **VRAM total (`ROCm0` + `ROCm1`)** | **`16,07 GiB`** (`7,97 + 8,10 GiB`) |
| **Probes (`A` chat antigo / `B` prosa na `Hot Tail` / `C` 16K PT)** | **`3/3` (`100%`)** (`VAULT-K94X-7731-ZETA`, `French press`, `CONTR-BR-8841-992X`) |

---

## Como Compilar e Executar

O `CMakeLists.txt` compila `llama-cls-v2-hybrid-sim` separado de `llama-cls-v2-bench`:

```bash
cmake --build build_hip --target llama-cls-v2-hybrid-sim -j$(nproc)

# Perfil recomendado (Hybrid 4K/2K, n_ctx=8192 automático)
./build_hip/bin/llama-cls-v2-hybrid-sim \
  --model /caminho/para/gemma-4-26B-A4B-it-Q4_0.gguf \
  --device ROCm0,ROCm1 \
  --mode hybrid --hot-trigger 4096 --hot-keep 2048 \
  --gpu-reduce --micro-batch 512 \
  --probe-max-tokens 48 \
  --fixture /caminho/para/fixtures_26b_m2.json \
  --output /caminho/para/saida_4k_2k.json

# Teste Burst-Aware (chat 4K/2K + rajada 16K preservando Hot Tail)
./build_hip/bin/llama-cls-v2-hybrid-sim \
  --model /caminho/para/gemma-4-26B-A4B-it-Q4_0.gguf \
  --device ROCm0,ROCm1 \
  --mode hybrid --scenario burst-test \
  --hot-trigger 4096 --hot-keep 2048 --burst-threshold 1536 \
  --gpu-reduce --micro-batch 512 \
  --probe-max-tokens 48 \
  --fixture /caminho/para/fixtures_26b_m2.json \
  --output /caminho/para/saida_burst_test.json

# Perfil Always-On (n_ctx=4096 automático)
./build_hip/bin/llama-cls-v2-hybrid-sim \
  --model /caminho/para/gemma-4-26B-A4B-it-Q4_0.gguf \
  --device ROCm0,ROCm1 \
  --mode always-on \
  --gpu-reduce --micro-batch 512 \
  --probe-max-tokens 48 \
  --fixture /caminho/para/fixtures_26b_m2.json \
  --output /caminho/para/saida_always_on.json
```

> Em builds Vulkan (sem `0001-gpu-logits-reduce.patch`), o mesmo binário compila limpo usando redução CPU automaticamente.

---

## Visão Multimodal em ROCm (`gfx1200`) & Compressão no `Burst-Aware 4K/2K` (`m10`)

Validado com `libmtmd.so.1.2.0` + `llama-mtmd-cli` (**com `--jinja`** para o template Gemma 4) e o binário condicional `llama-cls-v2-vision-study` (`if(TARGET mtmd)` no `CMakeLists.txt`). **0 crashes de shader e 0 fallbacks CPU no encoder** em `ROCm1` (`gfx1200`). Recibo completo: [`m10_vision_rocm_multimodal_study.json`](../benchmarks/results/m10_vision_rocm_multimodal_study.json).

### Benchmark Comparativo (`n_ctx = 8192`, `ub = 512`)

| Métrica | Gemma 4 26B-A4B (`ROCm0,ROCm1`, `mmproj: ROCm1`) | Gemma 4 12B (`ROCm1`, `mmproj: ROCm1`) |
| :--- | :---: | :---: |
| **Projector (`mmproj`)** | `gemma4v` (ViT 27 camadas, `1.137,8 MiB`) | `gemma4uv + gemma4ua` (`167,0 MiB`, **`vision+audio`**) |
| **VRAM total (`+Δ mmproj`)** | `17,27 GiB` (`+1,20 GiB`) | **`9,60 GiB` (`+0,17 GiB`)** |
| **Encode UI (`1280×720`, `264` tok) / Foto (`640×488`, `130` tok)** | `754,7 ms` / `335,7 ms` | **`69,1 ms` / `35,9 ms` (`~10,9×` mais rápido)** |
| **Decode pós-imagem (UI / Foto)** | **`71,6–73,6 tok/s`** | `37,5–38,4 tok/s` |
| **OCR UI (`CONTR` / `R$` / `STATUS` / `VAULT`)** | **`4/4`** | **`4/4`** |
| **Invariância SWA pós-imagem** | **`max_logit_diff = 0.00000000` (`PASS`)** | **`max_logit_diff = 0.00000000` (`PASS`)** |

### Política Dupla de Compressão Multimodal (Estratégia A + Estratégia B)

Como embeddings visuais não possuem `token_id` discreto para o *surprisal* do Stage 1 (`--gpu-reduce`), combinamos duas rotas no `Burst-Aware 4K/2K`:

- **Escala na `Hot Tail` (`0 → 3` imagens no KV):** decode quase inalterado (`63,5 → 63,2 tok/s` no 26B; `34,9 → 33,6 tok/s` no 12B). No teto padrão (`image_max_tokens = 280`), cabem **~13 prints UI** (`290` tok/turno) ou **~24 fotos** (`156` tok/turno) antes de `4.096` tok; em alta resolução (`--image-max-tokens 1120`), **3 prints pesados** já disparam compactação.
- **Rota A — Desidratação Semântica na Compactação (imagem casual `<= 280` tok):** mantém embeddings literais na `Hot Tail` enquanto ativa; ao compactar `4K → 2K`, descarta os patches visuais e passa a âncora textual `[Memória Visual #N: ...]` pelo Stage 1 (`--gpu-reduce`) → `ColdSpanPool`. Reduz **`264 → 63` tok (`4,19×`; até `~17,8×` em `1.120` tok)** com **`cpu_fallback = 0`** e recall **`3/3`** em ambos os modelos.
- **Rota B — *Visual Burst* Imediato (`> 280` tok ou `>= 2` imagens):** extrai imediatamente OCR/resumo estruturado, injeta direto no `ColdSpanPool` (`chat/burst`), descarta os patches logo após a resposta e rematerializa via `reset_session_kv()`. Com 2 imagens (`394 → 142–144` tok, **`2,74–2,77×`**), manteve a **`Hot Tail` 100% intacta (`1.194 → 1.194` tok)**, `cpu_fallback = 0` e recall **`3/3`** nos dois modelos.
- **Segurança SWA:** como `mtmd` alterna `llama_set_causal_attn(false) → true`, toda rematerialização após turno multimodal deve usar `reset_session_kv()` (verificado **`max_logit_diff = 0.00000000`** no 26B-A4B e no 12B).

```bash
# Compilar e rodar o estudo multimodal (requer target mtmd habilitado)
cmake --build build_hip --target mtmd llama-mtmd-cli llama-cls-v2-vision-study -j$(nproc)

./build_hip/bin/llama-cls-v2-vision-study \
  --model /caminho/para/gemma-4-26B-A4B-it-Q4_0.gguf \
  --mmproj /caminho/para/mmproj-F16gemma-4-26B-A4B-it-qat-UD-Q4_K.gguf \
  --device ROCm0,ROCm1 --mmproj-device ROCm1 --ctx 8192 --micro-batch 512 \
  --image-ui /caminho/para/ui.png --image-photo /caminho/para/photo.jpg \
  --output /caminho/para/m10_out.json
```
