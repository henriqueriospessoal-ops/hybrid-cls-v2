# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Streaming Q4_0 (group_size=32) forward-only loader for Gemma 4 MoE checkpoints.

Designed for memory-constrained hosts (e.g., 30 GiB system RAM, 2x 16 GiB ROCm GPUs)
running `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` in `ttt_steps=0` mode:
  - Streams BF16 safetensors shards tensor-by-tensor (zero full-model CPU copy).
  - Drops unused multimodal towers (`vision_tower`, `audio_tower`) cleanly.
  - Quantizes 3D `Gemma4TextExperts` tensors (`gate_up_proj`, `down_proj`, ~90.6% of
    parameters) into symmetric Q4_0 (2 nibbles/uint8 + BF16 scale per 32 weights).
  - Preserves all 30 `Gemma4TextRouter` modules in FP32 and wraps them with
    `enforce_fp32_routers(model, strict=True)`.
  - Saves a 2-shard text-only Q4_0 cache (~15.5 GB total) for fast reloads.
"""

from __future__ import annotations

import gc
import json
import shutil
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .neocortex import enforce_fp32_routers

CACHE_META_FILENAME = "q4_0_cache_meta.json"
CACHE_FORMAT_ID = "gemma4_q4_0_text_v1"
_SKIP_PREFIXES = (
    "model.vision_tower.",
    "model.embed_vision.",
    "model.audio_tower.",
    "model.embed_audio.",
)
_COPY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "special_tokens_map.json",
)


def quantize_q4_0(
    weight: torch.Tensor,
    group_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize floating-point tensor `[..., K]` to symmetric Q4_0 (16 levels `[-8, +7]`).

    Returns:
        packed: `uint8` tensor `[..., K // 2]` (low nibble = even idx, high nibble = odd idx).
        scales: `bfloat16` tensor `[..., K // group_size]`.
    """
    if weight.shape[-1] % group_size != 0:
        raise ValueError(
            f"Last dim {weight.shape[-1]} must be divisible by group_size={group_size}"
        )
    orig_prefix = weight.shape[:-1]
    k = weight.shape[-1]
    n_groups = k // group_size

    w = weight.detach().to(dtype=torch.float32).reshape(*orig_prefix, n_groups, group_size)
    # GGML Q4_0 signed-max scale: d = max_signed / -8.0 maps the largest magnitude to -8 cleanly
    idx = w.abs().argmax(dim=-1, keepdim=True)
    max_signed = w.gather(dim=-1, index=idx)
    d = max_signed / -8.0
    nonzero = d != 0
    inv_d = torch.where(nonzero, 1.0 / torch.where(nonzero, d, torch.ones_like(d)), torch.zeros_like(d))

    q = torch.round(w * inv_d).clamp(-8.0, 7.0).to(torch.int16) + 8  # [0, 15]
    q_flat = q.reshape(*orig_prefix, k).to(torch.uint8)
    lo = q_flat[..., 0::2] & 0x0F
    hi = q_flat[..., 1::2] & 0x0F
    packed = (lo | (hi << 4)).contiguous()
    scales = d.squeeze(-1).to(torch.bfloat16).contiguous()
    return packed, scales


def dequantize_q4_0(
    packed: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 32,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize Q4_0 `(packed, scales)` back to `[..., K]` in `out_dtype`."""
    orig_prefix = packed.shape[:-1]
    k = packed.shape[-1] * 2
    n_groups = k // group_size

    lo = (packed & 0x0F).to(dtype=out_dtype) - 8.0
    hi = ((packed >> 4) & 0x0F).to(dtype=out_dtype) - 8.0
    unpacked = torch.stack((lo, hi), dim=-1).reshape(*orig_prefix, n_groups, group_size)
    deq = unpacked * scales.to(device=packed.device, dtype=out_dtype).unsqueeze(-1)
    return deq.reshape(*orig_prefix, k)


class Q4_0Gemma4TextExperts(nn.Module):
    """Drop-in Q4_0 forward-only replacement for `Gemma4TextExperts`."""

    def __init__(self, config: Any, group_size: int = 32) -> None:
        super().__init__()
        from transformers.activations import ACT2FN

        self.num_experts = int(config.num_experts)
        self.hidden_dim = int(config.hidden_size)
        self.intermediate_dim = int(config.moe_intermediate_size)
        self.group_size = int(group_size)
        self.act_fn = ACT2FN[config.hidden_activation]

        self.register_buffer(
            "gate_up_packed",
            torch.empty(
                (self.num_experts, 2 * self.intermediate_dim, self.hidden_dim // 2),
                dtype=torch.uint8,
            ),
        )
        self.register_buffer(
            "gate_up_scales",
            torch.empty(
                (self.num_experts, 2 * self.intermediate_dim, self.hidden_dim // self.group_size),
                dtype=torch.bfloat16,
            ),
        )
        self.register_buffer(
            "down_packed",
            torch.empty(
                (self.num_experts, self.hidden_dim, self.intermediate_dim // 2),
                dtype=torch.uint8,
            ),
        )
        self.register_buffer(
            "down_scales",
            torch.empty(
                (self.num_experts, self.hidden_dim, self.intermediate_dim // self.group_size),
                dtype=torch.bfloat16,
            ),
        )

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        out_dtype = hidden_states.dtype
        work_dtype = torch.bfloat16 if hidden_states.device.type == "cuda" else out_dtype
        n_tokens = int(hidden_states.shape[0])

        # Vectorized decode fast-path for single-token autoregressive steps
        if n_tokens == 1:
            e_ids = top_k_index[0]
            w_gu = dequantize_q4_0(
                self.gate_up_packed[e_ids],
                self.gate_up_scales[e_ids],
                group_size=self.group_size,
                out_dtype=work_dtype,
            )  # [K, 2*I, D]
            h = hidden_states[0].to(dtype=work_dtype).unsqueeze(-1)  # [D, 1]
            gu = torch.matmul(w_gu, h).squeeze(-1)  # [K, 2*I]
            gate, up = gu.chunk(2, dim=-1)
            act = self.act_fn(gate) * up  # [K, I]
            w_dn = dequantize_q4_0(
                self.down_packed[e_ids],
                self.down_scales[e_ids],
                group_size=self.group_size,
                out_dtype=work_dtype,
            )  # [K, D, I]
            out_k = torch.bmm(w_dn, act.unsqueeze(-1)).squeeze(-1)  # [K, D]
            weights = top_k_weights[0].to(device=out_k.device, dtype=work_dtype).unsqueeze(-1)
            return (out_k * weights).sum(dim=0, keepdim=True).to(dtype=out_dtype)

        # Memory-safe prefill path: dequantize 1 active expert at a time (~8 MB BF16 temp)
        final_hidden_states = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur_state = hidden_states[token_idx].to(dtype=work_dtype)
            w_gu = dequantize_q4_0(
                self.gate_up_packed[e],
                self.gate_up_scales[e],
                group_size=self.group_size,
                out_dtype=work_dtype,
            )
            gate, up = F.linear(cur_state, w_gu).chunk(2, dim=-1)
            cur_h = self.act_fn(gate) * up
            w_dn = dequantize_q4_0(
                self.down_packed[e],
                self.down_scales[e],
                group_size=self.group_size,
                out_dtype=work_dtype,
            )
            cur_out = F.linear(cur_h, w_dn)
            cur_out = cur_out * top_k_weights[token_idx, top_k_pos, None].to(
                device=cur_out.device, dtype=work_dtype
            )
            final_hidden_states.index_add_(0, token_idx, cur_out.to(dtype=out_dtype))

        return final_hidden_states


def _quantize_expert_3d_streaming(
    tensor_cpu: torch.Tensor,
    group_size: int = 32,
    slice_size: int = 16,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[E, Out, In]` 3D expert tensor in small slices to cap RAM/VRAM."""
    q_dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    n_exp, d_out, d_in = tensor_cpu.shape
    packed_out = torch.empty((n_exp, d_out, d_in // 2), dtype=torch.uint8)
    scales_out = torch.empty((n_exp, d_out, d_in // group_size), dtype=torch.bfloat16)

    for s0 in range(0, n_exp, slice_size):
        s1 = min(n_exp, s0 + slice_size)
        blk = tensor_cpu[s0:s1].to(device=q_dev, non_blocking=False)
        pk, sc = quantize_q4_0(blk, group_size=group_size)
        packed_out[s0:s1] = pk.to(device="cpu")
        scales_out[s0:s1] = sc.to(device="cpu")
        del blk, pk, sc

    if q_dev.type == "cuda":
        torch.cuda.empty_cache()
    return packed_out, scales_out


_SAFETENSORS_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


class _SafetensorsStreamReader:
    """Zero-mmap streaming reader for huge safetensors shards (> system RAM).

    Reads the 8-byte length prefix + JSON header, then seeks directly to each tensor's
    byte range so peak CPU RAM stays bounded by a single tensor (~1 GB) instead of
    mmapping the entire 47 GB file.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fp: Any = None
        self._data_offset = 0
        self.header: Dict[str, Any] = {}

    def __enter__(self) -> "_SafetensorsStreamReader":
        self._fp = open(self.path, "rb")
        (hdr_len,) = struct.unpack("<Q", self._fp.read(8))
        raw_hdr = self._fp.read(hdr_len)
        self.header = json.loads(raw_hdr.decode("utf-8"))
        self._data_offset = 8 + hdr_len
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def keys(self) -> List[str]:
        return [k for k in self.header.keys() if k != "__metadata__"]

    def get_tensor(self, key: str) -> torch.Tensor:
        info = self.header[key]
        dtype = _SAFETENSORS_DTYPES[info["dtype"]]
        shape = tuple(int(d) for d in info["shape"])
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        nbytes = end - start
        self._fp.seek(self._data_offset + start)
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        read_total = 0
        while read_total < nbytes:
            n = self._fp.readinto(mv[read_total:])
            if not n:
                raise IOError(f"Unexpected EOF reading tensor {key} from {self.path}")
            read_total += n
        return torch.frombuffer(buf, dtype=dtype).reshape(shape)


def build_gemma4_q4_0_cache(
    src_dir: Path,
    dst_dir: Path,
    group_size: int = 32,
) -> Path:
    """Stream BF16 Gemma 4 MoE safetensors into a compact 2-shard text-only Q4_0 cache."""
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    full_cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    if full_cfg.get("model_type") != "gemma4":
        raise ValueError(f"Expected model_type='gemma4', got {full_cfg.get('model_type')!r}")
    text_cfg = full_cfg["text_config"]
    if not text_cfg.get("enable_moe_block"):
        raise ValueError("build_gemma4_q4_0_cache requires enable_moe_block=True")

    n_layers = int(text_cfg["num_hidden_layers"])
    split_layer = n_layers // 2

    index_path = src_dir / "model.safetensors.index.json"
    if index_path.is_file():
        wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        # Invert shard -> keys
        shard_to_keys: Dict[str, List[str]] = {}
        for k, shard in wm.items():
            shard_to_keys.setdefault(shard, []).append(k)
    else:
        shard_to_keys = {}
        with _SafetensorsStreamReader(src_dir / "model.safetensors") as f:
            shard_to_keys["model.safetensors"] = list(f.keys())

    # Organize keys into 2 target shards so peak RAM stays well below 10 GiB
    # shard 0: embeddings + layers 0..split_layer-1
    # shard 1: layers split_layer..n_layers-1 + norm
    target_key_map: List[Dict[str, str]] = [{}, {}]  # {src_key: src_shard}
    for shard, keys in shard_to_keys.items():
        for k in keys:
            if any(k.startswith(pfx) for pfx in _SKIP_PREFIXES):
                continue
            if not k.startswith("model.language_model."):
                continue
            dst_idx = 0
            rest = k[len("model.language_model.") :]
            if rest.startswith("layers."):
                li = int(rest.split(".")[1])
                dst_idx = 0 if li < split_layer else 1
            elif rest.startswith("norm."):
                dst_idx = 1
            target_key_map[dst_idx][k] = shard

    q_dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    weight_map_out: Dict[str, str] = {}

    for dst_idx in (0, 1):
        out_name = f"model_q4_0-0000{dst_idx + 1}-of-00002.safetensors"
        out_path = dst_dir / out_name
        keys_by_shard: Dict[str, List[str]] = {}
        for k, sh in target_key_map[dst_idx].items():
            keys_by_shard.setdefault(sh, []).append(k)

        out_tensors: Dict[str, torch.Tensor] = {}
        n_q = 0
        for sh_name, keys in sorted(keys_by_shard.items()):
            sh_path = src_dir / sh_name
            with _SafetensorsStreamReader(sh_path) as f:
                for k in sorted(keys):
                    new_k = "model." + k[len("model.language_model.") :]
                    t = f.get_tensor(k)
                    if new_k.endswith(".experts.gate_up_proj") or new_k.endswith(".experts.down_proj"):
                        base = new_k[: -len("_proj")]
                        pk, sc = _quantize_expert_3d_streaming(
                            t, group_size=group_size, slice_size=16, device=q_dev
                        )
                        out_tensors[base + "_packed"] = pk
                        out_tensors[base + "_scales"] = sc
                        weight_map_out[base + "_packed"] = out_name
                        weight_map_out[base + "_scales"] = out_name
                        n_q += 1
                    elif ".router." in new_k:
                        out_tensors[new_k] = t.to(dtype=torch.float32).contiguous()
                        weight_map_out[new_k] = out_name
                    else:
                        out_tensors[new_k] = t.contiguous()
                        weight_map_out[new_k] = out_name
                    del t
            gc.collect()

        print(
            f"[q4_0_cache] Saving shard {dst_idx + 1}/2 ({len(out_tensors)} tensors, "
            f"{n_q} 3D expert tensors quantized) -> {out_path}",
            flush=True,
        )
        save_file(out_tensors, str(out_path), metadata={"format": "pt"})
        del out_tensors
        gc.collect()

    # Write index, text-only config, meta, and copy tokenizer files
    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"format": CACHE_FORMAT_ID}, "weight_map": weight_map_out}, indent=2) + "\n",
        encoding="utf-8",
    )
    text_cfg_out = dict(text_cfg)
    text_cfg_out["architectures"] = ["Gemma4ForCausalLM"]
    text_cfg_out["eos_token_id"] = full_cfg.get("eos_token_id", text_cfg.get("eos_token_id", 1))
    (dst_dir / "config.json").write_text(json.dumps(text_cfg_out, indent=2) + "\n", encoding="utf-8")
    (dst_dir / CACHE_META_FILENAME).write_text(
        json.dumps(
            {
                "format": CACHE_FORMAT_ID,
                "group_size": int(group_size),
                "source_dir": str(src_dir),
                "num_hidden_layers": n_layers,
                "split_layer": split_layer,
                "created_in_seconds": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for fn in _COPY_FILES:
        s_file = src_dir / fn
        if s_file.is_file():
            shutil.copy2(s_file, dst_dir / fn)

    print(
        f"[q4_0_cache] DONE in {time.perf_counter() - t0:.1f}s -> {dst_dir}",
        flush=True,
    )
    return dst_dir


def _set_nested_tensor(root: nn.Module, dotted_name: str, tensor: torch.Tensor, device: torch.device) -> None:
    """Assign a tensor parameter or buffer directly onto its owning module on `device`."""
    parts = dotted_name.split(".")
    mod = root
    for p in parts[:-1]:
        mod = getattr(mod, p)
    leaf = parts[-1]
    t_dev = tensor.to(device=device, non_blocking=False)
    if leaf in mod._parameters:
        is_req = False
        mod._parameters[leaf] = nn.Parameter(t_dev, requires_grad=is_req)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = t_dev
    else:
        mod.register_buffer(leaf, t_dev)


def load_gemma4_q4_0_model(
    cache_dir: Path,
) -> Tuple[nn.Module, Any, str]:
    """Load a pre-converted 2-shard text-only Gemma 4 Q4_0 cache across available ROCm GPUs."""
    from accelerate import dispatch_model
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4ForCausalLM,
        Gemma4TextRotaryEmbedding,
    )

    t0 = time.perf_counter()
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / CACHE_META_FILENAME).read_text(encoding="utf-8"))
    group_size = int(meta.get("group_size", 32))

    raw_cfg = json.loads((cache_dir / "config.json").read_text(encoding="utf-8"))
    if "text_config" in raw_cfg:
        raw_cfg = raw_cfg["text_config"]
    text_cfg = Gemma4TextConfig(**raw_cfg)
    n_layers = int(text_cfg.num_hidden_layers)

    tokenizer = AutoTokenizer.from_pretrained(str(cache_dir), trust_remote_code=True)

    with torch.device("meta"):
        model = Gemma4ForCausalLM(text_cfg)
        for li in range(n_layers):
            model.model.layers[li].experts = Q4_0Gemma4TextExperts(text_cfg, group_size=group_size)

    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if num_gpus >= 2:
        # Balance: embed_tokens (1.37 GiB) + layers 0..13 (~6.8 GiB) = ~8.2 GiB on GPU 0
        #          layers 14..29 (~7.7 GiB) + norm = ~7.7 GiB on GPU 1
        split_at = 14 if n_layers == 30 else (n_layers // 2)
        dmap: Dict[str, Any] = {
            "model.embed_tokens": 0,
            "model.rotary_emb": 0,
            "lm_head": 0,
        }
        for li in range(n_layers):
            dmap[f"model.layers.{li}"] = 0 if li < split_at else 1
        dmap["model.norm"] = 1
    elif num_gpus == 1:
        split_at = n_layers
        dmap = {"": 0}
    else:
        split_at = n_layers
        dmap = {"": "cpu"}

    def _dev_for_key(k: str) -> torch.device:
        if num_gpus == 0:
            return torch.device("cpu")
        if num_gpus == 1:
            return torch.device("cuda:0")
        if k.startswith("model.layers."):
            li = int(k.split(".")[2])
            return torch.device(f"cuda:{0 if li < split_at else 1}")
        if k.startswith("model.norm."):
            return torch.device("cuda:1")
        return torch.device("cuda:0")

    idx = json.loads((cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm: Dict[str, str] = idx["weight_map"]
    by_shard: Dict[str, List[str]] = {}
    for k, sh in wm.items():
        by_shard.setdefault(sh, []).append(k)

    for sh_name, keys in sorted(by_shard.items()):
        with safe_open(str(cache_dir / sh_name), framework="pt", device="cpu") as f:
            for k in sorted(keys):
                dev = _dev_for_key(k)
                t = f.get_tensor(k)
                _set_nested_tensor(model, k, t, device=dev)
                del t
        gc.collect()

    # Materialize non-persistent buffers left on meta (`rotary_emb`, `embed_scale`)
    rot_dev = torch.device("cuda:0") if num_gpus >= 1 else torch.device("cpu")
    model.model.rotary_emb = Gemma4TextRotaryEmbedding(text_cfg).to(device=rot_dev)
    emb = model.model.embed_tokens
    if hasattr(emb, "embed_scale") and emb.embed_scale.is_meta:
        emb.register_buffer(
            "embed_scale",
            torch.tensor(float(text_cfg.hidden_size) ** 0.5, dtype=torch.bfloat16, device=rot_dev),
            persistent=False,
        )

    # Tie lm_head.weight to model.embed_tokens.weight (both on GPU 0)
    model.tie_weights()

    # Check no other buffers/params remain on meta
    meta_left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if meta_left:
        raise RuntimeError(f"Unmaterialized meta tensors remaining before dispatch: {meta_left[:10]}")

    if num_gpus >= 2:
        model = dispatch_model(model, device_map=dmap)

    router_report = enforce_fp32_routers(model, strict=True)
    model.eval()
    label = f"gemma4-q4_0({cache_dir.name},routers={router_report.guarded_count})"
    print(
        f"[q4_0_loader] Loaded {label} in {time.perf_counter() - t0:.1f}s "
        f"(routers_fp32={router_report.guarded_count}, all_fp32={router_report.all_fp32})",
        flush=True,
    )
    return model, tokenizer, label
