"""Experimental direct loader for LocAvatar NVFP4 weight caches.

This is intentionally separate from the official INT8 -> NVFP4 conversion path.
Enable it only for comparison experiments.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import safe_open

from .quant_backends import Nvfp4Linear, _construct_dense, _prepare_skeleton, _slot


def env_path(kind: str) -> Path | None:
    value = os.getenv(f"VIDU_S3_LOCRAFT_{kind.upper()}")
    return Path(value).expanduser() if value else None


def _remote_quant_modules(keys) -> set[str]:
    return {k[:-len(".nvfp4_global_scale")] for k in keys if k.endswith(".nvfp4_global_scale")}


def _dead_backbone_tail(name: str) -> bool:
    # The final block's updated audio state is not consumed by another block. LocAvatar
    # prunes these output-side audio tensors; zero NVFP4 weights preserve shapes without
    # affecting the generated video.
    return name in {
        "vidu_blocks.23.a_mlp.linear_fc1",
        "vidu_blocks.23.a_mlp.linear_fc2",
        "vidu_blocks.23.self_attention.a_proj",
    }


def _quant_specs(model, quant_names):
    specs = {}
    for name in sorted(quant_names):
        source = model.get_submodule(name)
        shape = tuple(source.weight.shape)
        specs[name] = {
            "class": "Nvfp4Linear",
            "out_features": shape[0],
            "in_features": shape[1],
            "has_bias": source.bias is not None,
        }
    return specs


def _non_persistent(model, kind: str) -> set[str]:
    names = {"final_layer.scale"}
    for index in range(len(model.vidu_blocks)):
        names.add(f"vidu_blocks.{index}.x_modulation")
        names.add(f"vidu_blocks.{index}.a_modulation")
        if kind == "backbone":
            names.add(f"vidu_blocks.{index}.c_modulation")
    return names


def _view_fp4(tensor):
    return tensor.view(torch.float4_e2m1fn_x2)


def _load_modulation(remote, key, target, kind: str):
    parts = key.split(".")
    block = parts[1]
    branch = parts[-1].removesuffix("_modulation")
    if kind == "backbone":
        source = f"__cache__.vidu_blocks.{block}.{branch}.params"
        return remote.get_tensor(source).reshape(target.shape), source
    sources = [f"__cache__.vidu_blocks.{block}.{branch}.mod.{i}" for i in range(4)]
    pieces = [remote.get_tensor(name) for name in sources]
    if branch == "x":
        # LocAvatar stores modulation-type-major [time,H] slices. Runtime expects
        # time-major [time,type,H].
        return torch.stack(pieces, dim=1), ",".join(sources)
    return torch.stack([x.squeeze(0) for x in pieces], dim=0), ",".join(sources)


def _folded_target(key: str, kind: str, device):
    dtype = torch.bfloat16 if kind == "backbone" else torch.float32
    if key == "final_layer.scale":
        shape = (4, 4096) if kind == "backbone" else (2, 4096)
    elif key.endswith(".x_modulation"):
        shape = (4, 4, 4096) if kind == "backbone" else (2, 4, 4096)
    else:
        shape = (4, 4096)
    return torch.empty(shape, dtype=dtype, device=device)


def _restore_direct(model, weights_path: Path, non_persistent: set[str], device, kind: str):
    device = torch.device(device)
    params = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    slots = params | buffers
    expected = slots.keys() | non_persistent
    missing, unexpected, mismatches = [], [], []
    values = {}

    with safe_open(str(weights_path), framework="pt", device=str(device)) as remote:
        remote_keys = set(remote.keys())
        remote_quant = _remote_quant_modules(remote_keys)

        for key in sorted(expected):
            target = slots.get(key)
            if target is None:
                if key not in non_persistent:
                    missing.append((key, "shape unavailable"))
                    continue
                target = _folded_target(key, kind, device)

            tensor = None
            if key.endswith(".weight_fp4"):
                base = key[:-len(".weight_fp4")]
                source = base + ".weight"
                if source in remote_keys:
                    tensor = _view_fp4(remote.get_tensor(source))
                elif _dead_backbone_tail(base):
                    tensor = torch.zeros(target.shape, dtype=torch.uint8, device=device).view(torch.float4_e2m1fn_x2)
                else:
                    missing.append((key, source))
                    continue
            elif key.endswith(".weight_scale"):
                base = key[:-len(".weight_scale")]
                source = base + ".weight_scale"
                if source in remote_keys:
                    tensor = remote.get_tensor(source).reshape(target.shape)
                elif _dead_backbone_tail(base):
                    tensor = torch.ones(target.shape, dtype=target.dtype, device=device)
                else:
                    missing.append((key, source))
                    continue
            elif key.endswith(".weight_global_scale"):
                base = key[:-len(".weight_global_scale")]
                source = base + ".nvfp4_global_scale"
                if source in remote_keys:
                    tensor = remote.get_tensor(source).reshape(target.shape)
                elif _dead_backbone_tail(base):
                    tensor = torch.ones(target.shape, dtype=target.dtype, device=device)
                else:
                    missing.append((key, source))
                    continue
            elif key == "final_layer.scale":
                source = "__cache__.final_scale"
                if source not in remote_keys:
                    missing.append((key, source))
                    continue
                tensor = remote.get_tensor(source)
            elif key.endswith(("_modulation",)) and key.startswith("vidu_blocks."):
                tensor, source = _load_modulation(remote, key, target, kind)
            elif key == "c_embed.y_embedding":
                # This table is only used for caption capacity validation in the current
                # Python pipeline; its values are not read by the forward pass.
                tensor = torch.zeros(target.shape, dtype=target.dtype, device=device)
                source = "synthesized-zero"
            else:
                source = key
                if source not in remote_keys:
                    missing.append((key, source))
                    continue
                tensor = remote.get_tensor(source)

            if tuple(tensor.shape) != tuple(target.shape) or tensor.dtype != target.dtype:
                mismatches.append((key, str(tensor.dtype), tuple(tensor.shape), str(target.dtype), tuple(target.shape), source))
                continue
            values[key] = tensor.contiguous()

        if missing or mismatches:
            details = [f"missing={missing[:12]}", f"mismatches={mismatches[:12]}"]
            raise ValueError("LocAvatar direct restore mismatch: " + " ".join(details))

        tied = {}
        for name in params:
            tensor = values[name]
            if id(tensor) not in tied:
                tied[id(tensor)] = nn.Parameter(tensor, requires_grad=False)
        for name, tensor in values.items():
            parent, leaf = _slot(model, name)
            tensor = tied.get(id(tensor), tensor)
            if name in params:
                setattr(parent, leaf, tensor)
            else:
                parent.register_buffer(leaf, tensor, persistent=name not in non_persistent)

    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("A parameter or buffer remained on meta after LocAvatar restore")
    return model


def load_loccraft_dense(kind: str, cls, options: dict, weights_path: Path, device):
    """Build a warm upstream skeleton and populate it directly from a LocAvatar cache."""
    model = _construct_dense(cls, options, warm=True)

    with safe_open(str(weights_path), framework="pt", device="cpu") as remote:
        remote_quant = _remote_quant_modules(set(remote.keys()))

    # Quantize every upstream INT8 linear plus LocAvatar's additional caption-path
    # projections. The caption c_qkv/c_proj modules are nn.Linear upstream, but
    # Nvfp4Linear is a drop-in forward replacement with the same input/output contract.
    from engine.transformer.modules.quantized import Int8Linear
    upstream_quant = {name for name, module in model.named_modules(remove_duplicate=False) if isinstance(module, Int8Linear)}
    quant_names = upstream_quant | remote_quant
    non_persistent = _non_persistent(model, kind)
    specs = _quant_specs(model, quant_names)
    model = _prepare_skeleton(model, specs, non_persistent)
    model = _restore_direct(model, weights_path, non_persistent, torch.device(device), kind)
    if hasattr(model, "device"):
        model.device = torch.device(device)
    model.reset()
    return model.eval().requires_grad_(False)


def load_loccraft_backbone(checkpoint_dir: Path, *, device, task="avatar", timesteps=None, **kwargs):
    import importlib
    module = importlib.import_module("engine.transformer.models.dense_backbone")
    cls = module.ViduS3DenseBackbone
    if timesteps is None:
        timesteps = (0.0, 0.75, 0.953125, 1.0) if task == "avatar" else (0.0, 0.75, 1.0)
    options = dict(kwargs, path=Path(checkpoint_dir).expanduser(), task=task, device=torch.device(device), gemm_backend="int8", timesteps=list(map(float, timesteps)))
    weights_path = env_path("backbone")
    if weights_path is None:
        raise ValueError("VIDU_S3_LOCRAFT_BACKBONE is not set")
    return load_loccraft_dense("backbone", cls, options, weights_path, device)


def load_loccraft_refiner(checkpoint_dir: Path, *, device, task="avatar", **kwargs):
    import importlib
    module = importlib.import_module("engine.transformer.models.dense_refiner")
    cls = module.ViduS3DenseRefiner
    options = dict(kwargs, path=Path(checkpoint_dir).expanduser(), task=task, device=torch.device(device), gemm_backend="int8")
    weights_path = env_path("refiner")
    if weights_path is None:
        raise ValueError("VIDU_S3_LOCRAFT_REFINER is not set")
    return load_loccraft_dense("refiner", cls, options, weights_path, device)
