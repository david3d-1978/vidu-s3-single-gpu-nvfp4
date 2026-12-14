"""Experimental PyTorch loader for LocAvatar's T5Gemma W4A16 encoder cache.

The source format is `vidu-t5gemma-w4a16-v1`: groupwise signed INT4 weights,
two nibbles per uint8, one FP16 scale per 128 input columns. This loader keeps
weights packed in memory and unpacks each projection transiently during forward,
matching LocAvatar's native runtime behavior.
"""
from __future__ import annotations

import gc
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import safe_open
from transformers import AutoConfig, AutoTokenizer


def unpack_int4_weight(packed: torch.Tensor, scales: torch.Tensor, *, dtype=torch.bfloat16, row_chunk: int = 512) -> torch.Tensor:
    """Unpack LocAvatar signed INT4 weights exactly as the native CUDA kernel does."""
    if packed.dtype != torch.uint8 or packed.ndim != 2:
        raise ValueError("packed weight must be uint8 [rows, columns/2]")
    rows, packed_columns = packed.shape
    columns = packed_columns * 2
    if columns % 128:
        raise ValueError("W4A16 input width must be divisible by 128")
    groups = columns // 128
    if scales.shape != (rows, groups) or scales.dtype != torch.float16:
        raise ValueError(f"scale must be fp16 [{rows}, {groups}], got {scales.dtype} {tuple(scales.shape)}")
    out = torch.empty((rows, columns), dtype=dtype, device=packed.device)
    for start in range(0, rows, row_chunk):
        end = min(rows, start + row_chunk)
        part = packed[start:end]
        low = (part & 0x0F) ^ 0x08
        high = (part >> 4) ^ 0x08
        # low nibble is the even column and high nibble the odd column.
        values = torch.stack((low, high), dim=-1).to(torch.int16) - 8
        values = values.reshape(end - start, groups, 128).float()
        factor = scales[start:end].float().unsqueeze(-1)
        out[start:end] = (values * factor).to(dtype).reshape(end - start, columns)
    return out


class W4A16Linear(nn.Module):
    """Memory-resident W4A16 linear; unpacks transiently for each forward call."""

    def __init__(self, packed: torch.Tensor, scales: torch.Tensor, *, dtype=torch.bfloat16):
        super().__init__()
        self.out_features, packed_columns = packed.shape
        self.in_features = packed_columns * 2
        self.register_buffer("packed_weight", packed, persistent=False)
        self.register_buffer("weight_scale", scales, persistent=False)
        self.weight_dtype = dtype

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = unpack_int4_weight(self.packed_weight, self.weight_scale, dtype=self.weight_dtype)
        return F.linear(input, weight)


def _set_module(model: nn.Module, name: str, replacement: nn.Module) -> None:
    parts = name.split(".")
    parent = model.get_submodule(".".join(parts[:-1])) if len(parts) > 1 else model
    setattr(parent, parts[-1], replacement)


def load_t5gemma_w4a16_encoder(path: str | Path, *, device="cuda", dtype=torch.bfloat16):
    """Build the HF T5Gemma encoder skeleton and populate it from the INT4 cache."""
    from engine.text_encoder.t5gemma import _EncoderOnlyModel

    path = Path(path)
    weights_path = path / "vidu_s3_t5gemma_9b_int4.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing T5Gemma INT4 weights: {weights_path}")
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    config.is_encoder_decoder = False
    with torch.device("meta"):
        wrapper = _EncoderOnlyModel(config)
    encoder = wrapper.encoder
    del wrapper

    with safe_open(str(weights_path), framework="pt", device=str(torch.device(device))) as weights:
        names = set(weights.keys())
        linear_names = []
        for name, module in list(encoder.named_modules(remove_duplicate=False)):
            if isinstance(module, nn.Linear):
                key = f"{name}.weight"
                if key not in names:
                    raise ValueError(f"Missing quantized T5Gemma projection {key}")
                linear_names.append(name)
                packed = weights.get_tensor(key)
                scales = weights.get_tensor(f"{name}.weight_scale")
                _set_module(encoder, name, W4A16Linear(packed, scales, dtype=dtype))

        expected_bf16 = {"embed_tokens.weight", "norm.weight"}
        for layer in range(len(encoder.layers)):
            for leaf in ("pre_self_attn_layernorm", "post_self_attn_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                expected_bf16.add(f"layers.{layer}.{leaf}.weight")
        missing = sorted(expected_bf16 - names)
        if missing:
            raise ValueError(f"Missing T5Gemma BF16 tensors: {missing[:8]}")

        def assign(name: str):
            target = encoder.get_parameter(name)
            tensor = weights.get_tensor(name)
            if tuple(tensor.shape) != tuple(target.shape):
                raise ValueError(f"T5Gemma tensor shape mismatch {name}: {tuple(tensor.shape)} vs {tuple(target.shape)}")
            parent_name, leaf = name.rsplit(".", 1)
            parent = encoder.get_submodule(parent_name) if parent_name else encoder
            setattr(parent, leaf, nn.Parameter(tensor.to(dtype), requires_grad=False))

        for name in sorted(expected_bf16):
            assign(name)

    # inv_freq is a deterministic non-persistent buffer and is absent from the
    # checkpoint. Rebuild the rotary module rather than copying meta memory.
    encoder.rotary_emb = type(encoder.rotary_emb)(encoder.config, device=torch.device(device))
    if any(tensor.is_meta for tensor in (*encoder.parameters(), *encoder.buffers())):
        raise ValueError("T5Gemma INT4 encoder still has meta tensors after restore")
    return encoder.eval().requires_grad_(False)


class T5GemmaW4A16TextEncoder:
    """Drop-in subset of engine.text_encoder.T5GemmaTextEncoder for experiments."""

    def __init__(self, path: str, device: str | int = "cuda", dtype: str | torch.dtype = "bf16", max_length: int = 4096, **_kwargs) -> None:
        self.device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype.lower()] if isinstance(dtype, str) else dtype
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tokenizer.padding_side = "right"
        self.encoder = load_t5gemma_w4a16_encoder(path, device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def encode(self, text: str | list[str], max_length: int | None = None, return_attention_mask: bool = False):
        single = isinstance(text, str)
        batch = self.tokenizer(
            [text] if single else list(text),
            truncation=True,
            max_length=max_length or self.max_length,
            padding=not single,
            return_tensors="pt",
        )
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if return_attention_mask:
            return hidden, attention_mask
        return hidden

    def __call__(self, text: str | list[str], **kwargs):
        return self.encode(text, **kwargs)

    @property
    def hidden_size(self) -> int:
        return self.encoder.config.hidden_size

    def release(self) -> None:
        self.encoder = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
