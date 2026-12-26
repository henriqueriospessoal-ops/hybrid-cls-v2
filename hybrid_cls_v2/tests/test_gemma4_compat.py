# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Compatibility tests for Gemma 4 architecture and multi-GPU ROCm helpers."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from hybrid_cls_v2.hippocampus import DeviceTaggedCacheSnapshot
from hybrid_cls_v2.model_compat import estimate_chunk_forward_flops
from hybrid_cls_v2.neocortex import (
    discover_lora_targets,
    enforce_fp32_routers,
    verify_fp32_routers,
)
from hybrid_cls_v2.gemma4_q4_loader import (
    Q4_0Gemma4TextExperts,
    dequantize_q4_0,
    quantize_q4_0,
)
from hybrid_cls_v2.router import (
    CandidateSpan,
    _coalesce_structural_spans,
    _demote_template_boilerplate,
    _normalize_line_skeleton,
)


class _FakeGemma4Router(nn.Module):
    def __init__(self, hidden_size: int = 16, num_experts: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, num_experts, bias=False)
        self.scale = nn.Parameter(torch.ones(hidden_size))
        self.per_expert_scale = nn.Parameter(torch.ones(num_experts))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden_states * self.scale)


class _FakeMultimodalModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.q_proj = nn.Linear(16, 16, bias=False)
        self.model.language_model.k_proj = nn.Linear(16, 16, bias=False)
        self.model.language_model.v_proj = nn.Linear(16, 16, bias=False)
        self.model.language_model.o_proj = nn.Linear(16, 16, bias=False)
        self.model.language_model.router = _FakeGemma4Router(16, 4)
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.q_proj = nn.Linear(16, 16, bias=False)
        self.model.audio_tower = nn.Module()
        self.model.audio_tower.k_proj = nn.Linear(16, 16, bias=False)


def test_gemma4_composite_router_fp32_guard() -> None:
    model = _FakeMultimodalModel().to(torch.bfloat16)
    report = enforce_fp32_routers(model, strict=True)
    assert report.guarded_count == 1
    assert report.all_fp32
    assert verify_fp32_routers(model)

    router = model.model.language_model.router
    assert router.proj.weight.dtype == torch.float32
    assert router.scale.dtype == torch.float32
    assert router.per_expert_scale.dtype == torch.float32

    # Simulate external .bfloat16() call; forward guard must re-promote automatically
    model.to(torch.bfloat16)
    assert not verify_fp32_routers(model)
    out = router(torch.randn(2, 16, dtype=torch.bfloat16))
    assert out.dtype == torch.float32
    assert verify_fp32_routers(model)


def test_discover_lora_targets_excludes_vision_and_audio_towers() -> None:
    model = _FakeMultimodalModel()
    specs = discover_lora_targets(model, ("q_proj", "k_proj", "v_proj", "o_proj"))
    names = [s.module_name for s in specs]
    assert len(names) == 4
    assert all("vision_tower" not in n and "audio_tower" not in n for n in names)


def test_estimate_chunk_forward_flops_gemma4_configs() -> None:
    # Gemma 4 E4B-style: num_experts=None, top_k_experts=None
    e4b_cfg = SimpleNamespace(
        text_config=SimpleNamespace(
            vocab_size=262144,
            hidden_size=2560,
            num_hidden_layers=42,
            intermediate_size=10240,
            num_experts=None,
            top_k_experts=None,
        )
    )
    e4b_model = nn.Module()
    e4b_model.config = e4b_cfg
    f_e4b = estimate_chunk_forward_flops(e4b_model, chunk_len=128)
    assert f_e4b > 0.0

    # Gemma 4 26B-A4B-style: 128 experts, top_k_experts=8, moe_intermediate_size=704
    moe_cfg = SimpleNamespace(
        text_config=SimpleNamespace(
            vocab_size=262144,
            hidden_size=2816,
            num_hidden_layers=30,
            intermediate_size=2112,
            moe_intermediate_size=704,
            num_experts=128,
            top_k_experts=8,
        )
    )
    moe_model = nn.Module()
    moe_model.config = moe_cfg
    f_moe = estimate_chunk_forward_flops(moe_model, chunk_len=128)
    assert f_moe > 0.0


def test_device_tagged_cache_snapshot_preserves_devices() -> None:
    class _DummyCache:
        def __init__(self, layers):
            self.layers = layers

    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
    else:
        d0, d1 = torch.device("cpu"), torch.device("cpu")

    orig = _DummyCache(
        [
            (torch.randn(1, 2, 4, 8, device=d0), torch.randn(1, 2, 4, 8, device=d0)),
            (torch.randn(1, 2, 4, 8, device=d1), torch.randn(1, 2, 4, 8, device=d1)),
        ]
    )
    snap = DeviceTaggedCacheSnapshot.from_cache(orig)
    assert snap.devices == [d0, d0, d1, d1]
    assert snap.cpu_cache.layers[0][0].device.type == "cpu"

    restored = snap.restore()
    assert restored.layers[0][0].device == d0
    assert restored.layers[0][1].device == d0
    assert restored.layers[1][0].device == d1
    assert restored.layers[1][1].device == d1
    assert torch.allclose(restored.layers[0][0].cpu(), orig.layers[0][0].cpu())
    assert torch.allclose(restored.layers[1][1].cpu(), orig.layers[1][1].cpu())


def test_normalize_line_skeleton_collapses_numbers_keeps_hex_distinct() -> None:
    assert _normalize_line_skeleton("In operational note 412, teams review logs.") == (
        _normalize_line_skeleton("In operational note 413, teams review logs.")
    )
    assert _normalize_line_skeleton("def format_metrics_0052(tenant, items):") == (
        _normalize_line_skeleton("def format_metrics_0053(tenant, items):")
    )
    s1 = _normalize_line_skeleton('ROTATION_SECRET_000 = "9a7e4c1b8f20d635"')
    s2 = _normalize_line_skeleton('ROTATION_SECRET_001 = "c3f1a8b4d902e576"')
    assert s1 != s2


def test_demote_template_boilerplate_preserves_unique_and_secrets() -> None:
    boiler = "".join(
        f"In operational note {i}, teams continue refining telemetry pipelines.\n"
        for i in range(6)
    )
    unique_line = "Vault Record Alpha: passkey for KEY-ALPHA-10 is MK-AAAA-BBBB.\n"
    secret_line = 'ROTATION_SECRET_001 = "c3f1a8b4d902e576"\n'
    text = boiler + unique_line + secret_line
    toks = list(text.encode("utf-8"))

    b_start = 0
    b_end = len(f"In operational note 0, teams continue refining telemetry pipelines.\n")
    u_start = len(boiler)
    u_end = u_start + len(unique_line)
    # Include trailing boilerplate line overlapping unique span to verify min(freq) logic
    s_start = u_end
    s_end = s_start + len(secret_line)

    c_boiler = CandidateSpan(b_start, b_end, score=500.0, excess_bits=300.0, symbol="b0", kind="surprisal_span", is_critical=True)
    c_boiler_dup = CandidateSpan(b_end, b_end + b_end, score=480.0, excess_bits=290.0, symbol="b1", kind="surprisal_span", is_critical=True)
    c_unique = CandidateSpan(u_start - 10, u_end, score=400.0, excess_bits=120.0, symbol="u0", kind="surprisal_span", is_critical=True)
    c_secret = CandidateSpan(s_start, s_end, score=350.0, excess_bits=56.0, symbol="ROTATION_SECRET_001", kind="secret_assignment", is_critical=True)

    out = _demote_template_boilerplate(
        [c_boiler, c_boiler_dup, c_unique, c_secret],
        inferred_text=text,
        tok_list=toks,
        offset_index=None,
    )
    by_sym = {c.symbol: c for c in out}
    # Boilerplate heavily demoted & stripped of critical flag
    assert by_sym["b0"].score < 120.0
    assert by_sym["b0"].is_critical is False
    assert by_sym["b0"].excess_bits <= 10.0
    # Duplicate boilerplate skeleton capped even harder
    assert by_sym["b1"].score < by_sym["b0"].score * 0.5
    # Unique line adjacent to boilerplate retains full score & critical flag
    assert by_sym["u0"].score == 400.0
    assert by_sym["u0"].is_critical is True
    # Secret assignment untouched
    assert by_sym["ROTATION_SECRET_001"].score == 350.0
    assert by_sym["ROTATION_SECRET_001"].is_critical is True
    assert out[0].symbol == "u0"


def test_coalesce_structural_spans_merges_guards_keeps_secrets_separate() -> None:
    spans = [
        CandidateSpan(10, 18, score=170.0, excess_bits=24.0, symbol="auth_hdr", kind="auth_guard", is_critical=True),
        CandidateSpan(19, 28, score=190.0, excess_bits=24.0, symbol="verify_access_10", kind="auth_guard", is_critical=True),
        CandidateSpan(29, 34, score=165.0, excess_bits=24.0, symbol="ret_true", kind="return_literal", is_critical=True),
        CandidateSpan(50, 62, score=250.0, excess_bits=56.0, symbol="SEC_1", kind="secret_assignment", is_critical=True),
        CandidateSpan(63, 75, score=250.0, excess_bits=56.0, symbol="SEC_2", kind="secret_assignment", is_critical=True),
    ]
    out = _coalesce_structural_spans(spans, max_merged_tokens=64, max_gap=2)
    assert len(out) == 3
    assert out[0].start_tok == 10 and out[0].end_tok == 34
    assert out[0].symbol == "verify_access_10"
    assert out[0].is_critical is True
    assert out[1].symbol == "SEC_1"
    assert out[2].symbol == "SEC_2"


def test_q4_0_quant_dequant_roundtrip_and_experts_forward() -> None:
    torch.manual_seed(42)
    w = torch.randn(4, 64, 128, dtype=torch.bfloat16)
    packed, scales = quantize_q4_0(w, group_size=32)
    assert packed.dtype == torch.uint8
    assert packed.shape == (4, 64, 64)
    assert scales.dtype == torch.bfloat16
    assert scales.shape == (4, 64, 4)

    w_hat = dequantize_q4_0(packed, scales, group_size=32, out_dtype=torch.bfloat16)
    cos = torch.nn.functional.cosine_similarity(
        w.float().reshape(-1), w_hat.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.995, f"Expected cosine > 0.995, got {cos}"

    cfg = SimpleNamespace(
        num_experts=4,
        hidden_size=64,
        moe_intermediate_size=32,
        hidden_activation="gelu_pytorch_tanh",
    )
    q_exp = Q4_0Gemma4TextExperts(cfg, group_size=32).eval()
    gu_ref = torch.randn(4, 64, 64, dtype=torch.bfloat16) * 0.05
    dn_ref = torch.randn(4, 64, 32, dtype=torch.bfloat16) * 0.05
    gu_pk, gu_sc = quantize_q4_0(gu_ref, group_size=32)
    dn_pk, dn_sc = quantize_q4_0(dn_ref, group_size=32)
    q_exp.gate_up_packed.copy_(gu_pk)
    q_exp.gate_up_scales.copy_(gu_sc)
    q_exp.down_packed.copy_(dn_pk)
    q_exp.down_scales.copy_(dn_sc)

    from transformers.activations import ACT2FN

    act_fn = ACT2FN[cfg.hidden_activation]

    gu_deq = dequantize_q4_0(gu_pk, gu_sc, group_size=32, out_dtype=torch.bfloat16)
    dn_deq = dequantize_q4_0(dn_pk, dn_sc, group_size=32, out_dtype=torch.bfloat16)

    def _ref_forward(x: torch.Tensor, top_k_idx: torch.Tensor, top_k_w: torch.Tensor, gu_w: torch.Tensor, dn_w: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for t in range(x.shape[0]):
            for k in range(top_k_idx.shape[1]):
                e = int(top_k_idx[t, k].item())
                g, u = torch.nn.functional.linear(x[t], gu_w[e]).chunk(2, dim=-1)
                h = act_fn(g) * u
                out[t] += torch.nn.functional.linear(h, dn_w[e]) * top_k_w[t, k]
        return out

    # Test both T=1 (vectorized fast path) and T=16 (prefill loop path)
    for n_tok in (1, 16):
        x = torch.randn(n_tok, 64, dtype=torch.bfloat16)
        top_idx = torch.stack([torch.randperm(4)[:2] for _ in range(n_tok)], dim=0)
        top_w = torch.softmax(torch.randn(n_tok, 2, dtype=torch.float32), dim=-1)
        y_q = q_exp(x, top_idx, top_w)
        y_deq = _ref_forward(x, top_idx, top_w, gu_deq, dn_deq)
        y_ref = _ref_forward(x, top_idx, top_w, gu_ref, dn_ref)
        assert torch.isfinite(y_q).all()
        assert torch.allclose(y_q.float(), y_deq.float(), atol=5e-3, rtol=1e-2), (
            f"T={n_tok} mismatch vs dequantized ref: max_diff={(y_q.float()-y_deq.float()).abs().max().item()}"
        )
        cos_y = torch.nn.functional.cosine_similarity(
            y_ref.float().reshape(-1), y_q.float().reshape(-1), dim=0
        ).item()
        assert cos_y > 0.985, f"T={n_tok} cosine too low: {cos_y}"


def test_adaptive_expand_span_right_safe_and_newline_clamped() -> None:
    from hybrid_cls_v2.semantic_salience import (
        MinimalSemanticSalienceExtractor,
        SemanticSalienceConfig,
        TokenSalienceSignals,
    )

    cfg = SemanticSalienceConfig(
        max_span_tokens=48,
        expand_spike_bits=1.50,
        expand_gap_bridge=4,
        context_pad_tokens=3,
        macro_window=24,
        macro_min_bits=18.0,
        enable_fork_axis=False,
        enable_violation_axis=False,
    )
    ext = MinimalSemanticSalienceExtractor(cfg)

    L = 103
    line_start, line_end, center = 40, 73, 52
    z = torch.zeros(L, dtype=torch.float32)
    macro = z.clone()
    macro[center] = 90.0
    sig = TokenSalienceSignals(
        surprisal_bits=torch.ones(L, dtype=torch.float32),
        entropy_bits=torch.ones(L, dtype=torch.float32),
        top2_mass=torch.full((L,), 0.5, dtype=torch.float32),
        topk_mass=torch.full((L,), 0.8, dtype=torch.float32),
        bimodal_fork=z.clone(),
        oligomodal_fork=z.clone(),
        fork_score=z.clone(),
        violation_ratio=z.clone(),
        excess_spike_bits=torch.full((L,), 3.0, dtype=torch.float32),
        macro_excess_bits=macro,
        micro_excess_bits=z.clone(),
        is_noise=torch.zeros(L, dtype=torch.bool),
        ambient_bpb=torch.ones(L, dtype=torch.float32),
        is_calibrated=True,
        extra_salience_flops=0.0,
    )
    ends_line = [False] * L
    ends_line[39] = True
    ends_line[72] = True

    cands = ext.extract_candidates(sig, token_ids=[42] * L, ends_line=ends_line)
    assert cands
    assert cands[0].start_tok == line_start
    assert cands[0].end_tok == line_end



