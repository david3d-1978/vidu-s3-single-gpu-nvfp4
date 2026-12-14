"""Native Blackwell linear layers for the published Vidu INT8 checkpoint (torch 2.11)."""

from __future__ import annotations

from collections.abc import Sequence

from ._flock_compat import flock
from contextlib import ExitStack, contextmanager
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile
import time
from types import FunctionType
import warnings
from weakref import WeakKeyDictionary

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cuda_graph import AvatarCudaGraphRunner, enable_avatar_cuda_graph
from .models import INDEX, SINGLE, atomic_json

__all__ = [
    "AvatarCudaGraphRunner", "enable_avatar_cuda_graph", "convert_backbone_quant", "convert_quantized_model",
    "Fp8RowwiseLinear", "Nvfp4Linear", "quantize_fp8_rowwise", "quantize_nvfp4_swizzled",
    "nvfp4_quantize_ref", "swizzle_32_4_4", "checkpoint_fingerprint", "quant_cache_key",
    "save_quant_cache", "restore_quant_cache_into_skeleton", "load_or_convert_backbone", "load_or_convert_refiner",
]


def _kernels():
    from . import _quant_triton
    return _quant_triton


def _ceil_multiple(n: int, multiple: int) -> int:
    return (n + multiple - 1) // multiple * multiple


def swizzle_32_4_4(scales: Tensor) -> Tensor:
    """Pad logical [rows, K/16] scales and rearrange their bytes for scaled_mm."""
    m, blocks = scales.shape
    rows, cols = _ceil_multiple(m, 128), _ceil_multiple(blocks, 4)
    padded = F.pad(scales.view(torch.uint8), (0, cols - blocks, 0, rows - m))
    tiles = padded.view(rows // 128, 4, 32, cols // 4, 4)
    return tiles.permute(0, 3, 2, 1, 4).contiguous().view(rows, cols).view(scales.dtype)


def _global_scale(x: Tensor) -> Tensor:
    if x.numel() == 0:
        return torch.full((), 1e-12, dtype=torch.float32, device=x.device)
    # Cast the scalar before the division to preserve its dynamic range for BF16/FP16 x.
    return (x.abs().amax().float() / (6.0 * 448.0)).clamp_min_(1e-12)


def _pack_e2m1(values: Tensor) -> Tensor:
    """Finite values, saturating nearest-even, two consecutive columns per byte."""
    mag = values.abs()
    midpoints = mag.new_tensor((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0))
    lower = torch.bucketize(mag, midpoints, out_int32=True)
    round_up_on_tie = (mag == 0.75) | (mag == 1.75) | (mag == 3.5)
    codes = (lower + round_up_on_tie).to(torch.uint8) | (values.signbit().to(torch.uint8) << 3)
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def _nvfp4_blocks_ref(x: Tensor, global_scale: Tensor) -> tuple[Tensor, Tensor]:
    m, k = x.shape
    norm = (x.float() / global_scale).view(m, k // 16, 16)
    scales = (norm.abs().amax(dim=-1) / 6.0).clamp_(1e-6, 448.0).to(torch.float8_e4m3fn)
    decoded = scales.float().unsqueeze(-1)
    # The scale floor itself rounds to zero in E4M3. Canonicalize those blocks.
    divided = norm / torch.where(decoded > 0, decoded, 1.0)
    packed = _pack_e2m1(torch.where(decoded > 0, divided, 0.0))
    return packed.reshape(m, k // 2), scales


def nvfp4_quantize_ref(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Pure PyTorch oracle. Return packed FP4, swizzled E4M3 and scalar FP32 decode scale."""
    if x.ndim != 2 or x.shape[1] == 0 or x.shape[1] % 16:
        raise ValueError("NVFP4 requires a matrix with a positive width divisible by 16")
    scale = _global_scale(x)
    packed, blocks = _nvfp4_blocks_ref(x.contiguous(), scale)
    return packed.view(torch.float4_e2m1fn_x2), swizzle_32_4_4(blocks), scale


def _activation_matrix(x: Tensor) -> Tensor:
    if not x.is_cuda or x.ndim != 2 or x.shape[1] == 0:
        raise ValueError("Activation quantization requires a CUDA matrix of positive width")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("Expected BF16, FP16 or FP32 activations")
    return x.contiguous()


def quantize_fp8_rowwise(x: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize [M,K] in one launch and return [M,1] FP32 decode scales."""
    flat = _activation_matrix(x)
    m, k = flat.shape
    quant = torch.empty_like(flat, dtype=torch.float8_e4m3fn)
    scales = torch.empty((m, 1), dtype=torch.float32, device=flat.device)
    if m:
        kernels = _kernels()
        with torch.cuda.device(flat.device):
            kernels.fp8_rows[(m,)](flat, quant, scales, k, 1 << (k - 1).bit_length())
    return quant, scales


def quantize_nvfp4_swizzled(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Device reduction followed by fused block quantization, packing and scale stores."""
    flat = _activation_matrix(x)
    m, k = flat.shape
    if k % 16:
        raise ValueError("NVFP4 activation width must be divisible by 16")
    scale = _global_scale(flat)
    rows, blocks = _ceil_multiple(m, 128), _ceil_multiple(k // 16, 4)
    packed = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    swizzled = torch.empty((rows, blocks), dtype=torch.float8_e4m3fn, device=x.device)
    if m:
        kernels = _kernels()
        with torch.cuda.device(x.device):
            kernels.nvfp4_blocks[(rows // 8, (blocks + 15) // 16)](
                flat, packed, swizzled, scale, m, k, blocks, 8, 16,
            )
    return packed.view(torch.float4_e2m1fn_x2), swizzled, scale


def _dequant_int8_cpu(layer: nn.Module) -> Tensor:
    weight = layer.weight.detach().cpu()
    scales = layer.weight_scale.detach().cpu()
    n, k = weight.shape
    groups = scales.shape[1]
    if weight.dtype != torch.int8 or scales.dtype != torch.float32 or scales.shape[0] != n or not groups or k % groups:
        raise ValueError("Expected INT8 [N,K] and groupwise FP32 [N,K/group_size] weights")
    # Upstream multiplies each group dot by scale[row, group]. Broadcasting
    # over that same K group avoids allocating a repeated [N,K] scale matrix.
    return weight.float().view(n, groups, k // groups).mul_(scales.unsqueeze(-1)).view(n, k)


def _bias(layer: nn.Module, device: torch.device) -> Tensor | None:
    return None if layer.bias is None else layer.bias.detach().to(device=device, copy=True)


class Fp8RowwiseLinear(nn.Module):
    """E4M3 [N,K] weights with contiguous FP32 [1,N] decode scales."""

    def __init__(self, weight_fp8: Tensor, weight_scale: Tensor, bias: Tensor | None = None):
        super().__init__()
        self.out_features, self.in_features = weight_fp8.shape
        self.register_buffer("weight_fp8", weight_fp8)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("bias", bias)

    @classmethod
    def from_int8(cls, layer: nn.Module, device: torch.device) -> Fp8RowwiseLinear:
        weight = _dequant_int8_cpu(layer)
        scale = (weight.abs().amax(dim=1, keepdim=True) / 448.0).clamp_min_(1e-12)
        quant = weight.div_(scale).to(torch.float8_e4m3fn)
        return cls(quant.to(device), scale.t().contiguous().to(device), _bias(layer, device))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input features")
        shape = (*x.shape[:-1], self.out_features)
        if not x.numel():
            out = x.new_empty(shape)
            return out if self.bias is None else out + self.bias
        flat, scale = quantize_fp8_rowwise(x.reshape(-1, self.in_features))
        # The torch 2.11 SM120 CUTLASS rowwise path instantiates BF16 output
        # when called without a fused bias. Mini uses BF16 activations.
        out = F.scaled_mm(flat, self.weight_fp8.t(), scale_a=scale, scale_recipe_a=F.ScalingType.RowWise,
                          scale_b=self.weight_scale, scale_recipe_b=F.ScalingType.RowWise,
                          output_dtype=torch.bfloat16).to(x.dtype)
        # Separate add preserves the checkpoint bias even on kernels without a bias epilogue.
        return (out if self.bias is None else out + self.bias).reshape(shape)


class Nvfp4Linear(nn.Module):
    """Packed E2M1 [N,K/2] weights, swizzled E4M3 block scales and one FP32 gain."""

    def __init__(self, weight_fp4: Tensor, weight_scale: Tensor, weight_global_scale: Tensor, bias: Tensor | None = None):
        super().__init__()
        self.out_features, packed_k = weight_fp4.shape
        self.in_features = 2 * packed_k
        self.register_buffer("weight_fp4", weight_fp4)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("weight_global_scale", weight_global_scale)
        self.register_buffer("bias", bias)

    @classmethod
    def from_int8(cls, layer: nn.Module, device: torch.device) -> Nvfp4Linear:
        weight = _dequant_int8_cpu(layer)
        n, k = weight.shape
        if k % 16:
            raise ValueError("NVFP4 weight width must be divisible by 16")
        # One global scale per whole matrix, including across CPU packing tiles.
        global_scale = _global_scale(weight)
        packed = torch.empty((n, k // 2), dtype=torch.uint8, device="cpu")
        blocks = torch.empty((n, k // 16), dtype=torch.float8_e4m3fn, device="cpu")
        for start in range(0, n, 256):
            rows = slice(start, start + 256)
            packed[rows], blocks[rows] = _nvfp4_blocks_ref(weight[rows], global_scale)
        return cls(packed.to(device).view(torch.float4_e2m1fn_x2), swizzle_32_4_4(blocks).to(device),
                   global_scale.to(device), _bias(layer, device))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input features")
        shape = (*x.shape[:-1], self.out_features)
        if not x.numel():
            out = x.new_empty(shape)
            return out if self.bias is None else out + self.bias
        flat, blocks, scale = quantize_nvfp4_swizzled(x.reshape(-1, self.in_features))
        recipe, swizzle = F.ScalingType.BlockWise1x16, F.SwizzleType.SWIZZLE_32_4_4
        out = F.scaled_mm(flat, self.weight_fp4.t(), scale_a=blocks, scale_recipe_a=recipe,
                          scale_b=self.weight_scale, scale_recipe_b=recipe, swizzle_a=swizzle, swizzle_b=swizzle,
                          output_dtype=torch.bfloat16)
        gain = scale * self.weight_global_scale
        if x.dtype == torch.bfloat16:
            out.mul_(gain.to(torch.bfloat16))
        else:
            out = (out.float() * gain).to(x.dtype)
        return (out if self.bias is None else out + self.bias).reshape(shape)


@torch.no_grad()
def convert_quantized_model(model: nn.Module, backend: str, device: torch.device) -> nn.Module:
    """Convert grouped INT8 linears before inference, including a bare root linear.

    Both dense models load weights and fold AdaLN on CPU. Deferring their
    final device move limits GPU storage to converted weights and retained
    native parameters and buffers.
    """
    device = torch.device(device)
    if backend not in ("int8", "fp8", "nvfp4"):
        raise ValueError(f"Unknown quantization backend {backend!r}")
    if backend != "int8":
        from engine.transformer.modules.quantized import Int8Linear

        factory = Fp8RowwiseLinear if backend == "fp8" else Nvfp4Linear
        replacements = WeakKeyDictionary()

        def replace(module):
            if isinstance(module, Int8Linear):
                if module not in replacements:
                    replacements[module] = factory.from_int8(module, device).train(module.training)
                return replacements[module]
            # Iterate names. A snapshot of all modules would pin original weights.
            for name in module._modules:
                child = module._modules[name]
                if child is not None:
                    setattr(module, name, replace(child))
                    del child
            return module

        model = replace(model.cpu())
    model.to(device)
    if "device" in vars(model):
        model.device = device  # Used explicitly by prepare_audio, RoPE and noise initialization.
    return model


convert_backbone_quant = convert_quantized_model


_FORMAT_VERSION = 1
_BYTE_DTYPES = {"float4_e2m1fn_x2": torch.float4_e2m1fn_x2, "float8_e4m3fn": torch.float8_e4m3fn}
_QUANT_CLASSES = {"Nvfp4Linear": Nvfp4Linear, "Fp8RowwiseLinear": Fp8RowwiseLinear}


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def checkpoint_fingerprint(checkpoint_dir: Path) -> str:
    """Identify an export by its descriptors. Indexed exports need no shard opens."""
    directory = Path(checkpoint_dir)
    digest = hashlib.sha256()

    def include(name, data):
        digest.update(name.encode() + b"\0" + len(data).to_bytes(8, "little") + data)

    include("config.json", (directory / "config.json").read_bytes())
    manifest = directory / "export_manifest.json"
    if manifest.is_file():
        include(manifest.name, manifest.read_bytes())
    index = directory / INDEX
    if index.is_file():
        include(INDEX, index.read_bytes())
    else:
        with (directory / SINGLE).open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length <= min(size - 8, 100_000_000):
                raise ValueError(f"Invalid safetensors header in {stream.name}")
            include(SINGLE, stream.read(length))
            include("file_size", size.to_bytes(8, "little"))
    return digest.hexdigest()


def quant_cache_key(*, kind: str, task: str, backend: str, source_fingerprint: str,
                    timesteps: Sequence[float] | None = None, extra: dict | None = None) -> str:
    if kind not in ("backbone", "refiner") or task not in ("avatar", "editing") or backend not in ("nvfp4", "fp8"):
        raise ValueError(f"Invalid quantized cache identity: {kind!r}, {task!r}, {backend!r}")
    identity = dict(format_version=_FORMAT_VERSION, kind=kind, task=task, backend=backend,
                    source_fingerprint=source_fingerprint, extra=extra or {},
                    timesteps=None if timesteps is None else list(map(float, timesteps)))
    return hashlib.sha256(_json_bytes(identity)).hexdigest()[:16]


def _slot(model, name):
    parent, _, leaf = name.rpartition(".")
    return model.get_submodule(parent), leaf


def _tensor_snapshot(model):
    parameters = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    non_persistent = []
    for name in buffers:
        parent, leaf = _slot(model, name)
        if leaf in parent._non_persistent_buffers_set:
            non_persistent.append(name)
    quantized = {
        name: {"class": type(layer).__name__, "out_features": layer.out_features,
               "in_features": layer.in_features, "has_bias": layer.bias is not None}
        for name, layer in model.named_modules(remove_duplicate=False)
        if isinstance(layer, (Nvfp4Linear, Fp8RowwiseLinear))
    }
    tensors, overrides, aliases, views, shared_storage = {}, {}, {}, {}, {}
    by_storage = {}
    for name, value in (parameters | buffers).items():
        if value.is_meta:
            raise ValueError(f"Cannot save unmaterialized tensor {name}")
        key = (value.device, value.untyped_storage())
        by_storage.setdefault(key, []).append((name, value))
        dtype = str(value.dtype).removeprefix("torch.")
        if dtype in _BYTE_DTYPES:
            overrides[name] = dtype

    for group in by_storage.values():
        # A dense covering tensor can also back transposes, slices and reshapes
        # on restore. Overlapping views without such an anchor are stored as
        # separate contiguous values with their original offsets and strides.
        group.sort(key=lambda item: (item[1].is_contiguous(), item[1].numel()), reverse=True)
        layouts, anchors, stored_views = {}, [], {}
        for name, value in group:
            layout = (value.dtype, value.storage_offset(), tuple(value.shape), value.stride())
            if layout in layouts:
                aliases[name] = layouts[layout]
                continue
            layouts[layout] = name
            offset = value.storage_offset()
            end = offset + (1 + sum((n - 1) * s for n, s in zip(value.shape, value.stride())) if value.numel() else 0)
            for base_name, base in anchors:
                start = base.storage_offset()
                if base.dtype == value.dtype and start <= offset and end <= start + base.numel():
                    aliases[name] = base_name
                    views[name] = dict(offset=offset - start, shape=list(value.shape), stride=list(value.stride()))
                    break
            else:
                cpu = value.detach().cpu()
                if name in overrides:
                    cpu = cpu.view(torch.uint8)
                # Disjoint/partially overlapping slices of one CPU storage must
                # have independent buffers when both are written by safetensors.
                tensors[name] = cpu.clone(memory_format=torch.contiguous_format) if len(group) > 1 else cpu.contiguous()
                stored_views[name] = {"byte_offset": offset * value.element_size(), "stride": list(value.stride())}
                if value.is_contiguous():
                    anchors.append((name, value))
        if len(stored_views) > 1:
            base_name = next(iter(stored_views))
            shared_storage[base_name] = stored_views
            aliases.update({name: base_name for name in stored_views if name != base_name})
    return tensors, dict(quantized_modules=quantized, non_persistent_buffers=sorted(non_persistent),
                         dtype_overrides=overrides, tensor_aliases=aliases, tensor_views=views,
                         shared_storage=shared_storage)


def _file_stamp(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def _cache_lock(weights_path, *, write):
    path = weights_path.with_name(f".{weights_path.name}.lock")
    try:
        stream = path.open("ab" if write else "rb")
    except FileNotFoundError:
        if write:
            raise
        # Also support read-only cache copies that contain just the published pair.
        yield
        return
    with stream:
        flock(stream.fileno(), write)
        yield


def _restore_overlapping_views(specs, values):
    """Rebuild a shared storage using only registered values, including mixed-dtype views."""
    alignment = max(values[name].element_size() for name in specs)
    start = min(spec["byte_offset"] for spec in specs.values()) // alignment * alignment
    end = start
    for name, spec in specs.items():
        t = values[name]
        length = 1 + sum((n - 1) * s for n, s in zip(t.shape, spec["stride"], strict=True)) if t.numel() else 0
        end = max(end, spec["byte_offset"] + length * t.element_size())
    raw = torch.zeros(_ceil_multiple(end - start, alignment), device=values[next(iter(specs))].device, dtype=torch.uint8)
    for name, spec in specs.items():
        src = values[name]
        offset = (spec["byte_offset"] - start) // src.element_size()
        view = raw.view(src.dtype).as_strided(src.shape, spec["stride"], offset)
        dest = view
        # A broadcast dimension has only one writable element along that axis.
        for axis, stride in enumerate(view.stride()):
            if stride == 0 and view.shape[axis] > 1:
                dest, src = dest.narrow(axis, 0, 1), src.narrow(axis, 0, 1)
        dest.copy_(src)
        values[name] = view


def save_quant_cache(model: nn.Module, weights_path: Path, meta_path: Path, *, metadata: dict) -> None:
    """Publish the safetensors payload first; the JSON sidecar commits the pair."""
    from safetensors.torch import save_file

    weights_path, meta_path = Path(weights_path), Path(meta_path)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tensors, layout = _tensor_snapshot(model)
    metadata = dict(metadata)
    if metadata.pop("format_version", _FORMAT_VERSION) != _FORMAT_VERSION:
        raise ValueError("Unsupported quantized cache format")
    if metadata.keys() & (layout.keys() | {"file_stamp", "weights_sha256"}):
        raise ValueError("Cache metadata collides with a reserved field")
    manifest = dict(format_version=_FORMAT_VERSION, **metadata, **layout)
    manifest_hash = hashlib.sha256(_json_bytes(manifest)).hexdigest()
    fd, tmp = tempfile.mkstemp(prefix=f".{weights_path.name}.", dir=weights_path.parent)
    os.close(fd)
    tmp = Path(tmp)
    backup = tmp.with_suffix(tmp.suffix + ".previous")
    try:
        save_file(tensors, str(tmp), metadata={"manifest_sha256": manifest_hash})
        del tensors
        checksum = _file_sha256(tmp)
        with _cache_lock(weights_path, write=True):
            if weights_path.exists():
                os.link(weights_path, backup)
            os.replace(tmp, weights_path)
            try:
                atomic_json(meta_path, dict(manifest, weights_sha256=checksum, file_stamp=_file_stamp(weights_path)))
            except BaseException:
                if backup.exists():
                    os.replace(backup, weights_path)
                else:
                    weights_path.unlink(missing_ok=True)
                raise
    finally:
        tmp.unlink(missing_ok=True)
        backup.unlink(missing_ok=True)


def _linear_skeleton(source, spec):
    name, n, k = spec["class"], spec["out_features"], spec["in_features"]
    if name not in _QUANT_CLASSES or type(n) is not int or type(k) is not int or min(n, k) < 1:
        raise ValueError(f"Invalid quantized layer specification {spec!r}")
    shape = ((source.out_features, source.in_features) if isinstance(source, (Fp8RowwiseLinear, Nvfp4Linear))
             else tuple(source.weight.shape))
    if shape != (n, k) or spec["has_bias"] is not (source.bias is not None):
        raise ValueError(f"Cached layer {spec!r} disagrees with the checkpoint architecture")
    with torch.device("meta"):
        bias = torch.empty(n, dtype=source.bias.dtype) if source.bias is not None else None
        if name == "Nvfp4Linear":
            if k % 16:
                raise ValueError("Invalid NVFP4 input width")
            scales = torch.empty(_ceil_multiple(n, 128), _ceil_multiple(k // 16, 4), dtype=torch.float8_e4m3fn)
            return Nvfp4Linear(torch.empty(n, k // 2, dtype=torch.float4_e2m1fn_x2),
                               scales, torch.empty((), dtype=torch.float32), bias)
        return Fp8RowwiseLinear(torch.empty(n, k, dtype=torch.float8_e4m3fn),
                                torch.empty(1, n, dtype=torch.float32), bias)


def _prepare_skeleton(model, specs, non_persistent):
    original = dict(model.named_modules(remove_duplicate=False))
    replacements = {}
    for name, spec in specs.items():
        layer = original[name]
        if layer not in replacements:
            replacements[layer] = _linear_skeleton(layer, spec)
        if name:
            parent, leaf = _slot(model, name)
            setattr(parent, leaf, replacements[layer])
        else:
            model = replacements[layer]

    if hasattr(model, "timestep_embed"):
        model.timestep_embed = None
    folded = {"x_adamod": "x_modulation", "a_adamod": "a_modulation",
              "c_adamod": "c_modulation", "adaln_modulation": "scale"}
    for name, module in model.named_modules():
        for source, target in folded.items():
            if module._modules.get(source) is not None:
                key = f"{name}.{target}" if name else target
                if key not in non_persistent:
                    raise ValueError(f"Missing folded AdaLN buffer {key}")
                setattr(module, source, None)
    return model


def restore_quant_cache_into_skeleton(model: nn.Module, weights_path: Path, meta: dict,
                                      device: torch.device) -> nn.Module:
    """Restore named parameters and all buffers, including buffers omitted from state_dict."""
    from safetensors.torch import safe_open

    device, weights_path = torch.device(device), Path(weights_path)
    if meta["format_version"] != _FORMAT_VERSION:
        raise ValueError("Unsupported quantized cache format")
    stamp = _file_stamp(weights_path)
    if stamp != meta["file_stamp"] and _file_sha256(weights_path) != meta["weights_sha256"]:
        raise ValueError("Quantized weights checksum mismatch")
    manifest = {k: v for k, v in meta.items() if k not in ("file_stamp", "weights_sha256")}
    digest = hashlib.sha256(_json_bytes(manifest)).hexdigest()
    with safe_open(str(weights_path), framework="pt", device=str(device)) as src:
        if (src.metadata() or {}).get("manifest_sha256") != digest:
            raise ValueError("Quantized weights and JSON sidecar disagree")
        non_persistent = set(meta["non_persistent_buffers"])
        model = _prepare_skeleton(model, meta["quantized_modules"], non_persistent)
        params = dict(model.named_parameters(remove_duplicate=False))
        buffers = dict(model.named_buffers(remove_duplicate=False))
        slots = params | buffers
        aliases, overrides, views = meta["tensor_aliases"], meta["dtype_overrides"], meta["tensor_views"]
        expected = slots.keys() | non_persistent
        ordered_keys = src.offset_keys() if hasattr(src, "offset_keys") else src.keys()
        stored = set(ordered_keys)
        shared = meta.get("shared_storage", {})
        stored_aliases = {name for base, group in shared.items() for name in group if name != base}
        if stored & aliases.keys() != stored_aliases or stored | aliases.keys() != expected:
            raise ValueError("Missing or unexpected tensor names in quantized cache")
        if non_persistent & params.keys() or not overrides.keys() <= expected or not views.keys() <= aliases.keys():
            raise ValueError("Invalid buffer, dtype or alias declaration")

        values = {}
        for key in ordered_keys:
            tensor = src.get_tensor(key)
            if key in overrides:
                if tensor.dtype != torch.uint8 or overrides[key] not in _BYTE_DTYPES:
                    raise ValueError(f"Invalid byte encoding for {key}")
                tensor = tensor.view(_BYTE_DTYPES[overrides[key]])
            values[key] = tensor
        for group in shared.values():
            _restore_overlapping_views(group, values)
        # JSON object order is not part of the format. Resolve view aliases
        # before exact ties to those views, independently of sidecar ordering.
        for name, view in views.items():
            base = values[aliases[name]]
            values[name] = base.as_strided(view["shape"], view["stride"], base.storage_offset() + view["offset"])
        for name, base in aliases.items():
            if name not in values:
                values[name] = values[base]

        # A buffer can also be registered as a parameter under another path.
        tied_parameters = {}
        for name in params:
            tensor = values[name]
            if id(tensor) not in tied_parameters:
                tied_parameters[id(tensor)] = nn.Parameter(tensor, requires_grad=False)
        for name, tensor in values.items():
            target = slots.get(name)
            if target is not None and (target.shape != tensor.shape or target.dtype != tensor.dtype):
                raise ValueError(f"Cached tensor shape or dtype mismatch for {name}")
            parent, leaf = _slot(model, name)
            tensor = tied_parameters.get(id(tensor), tensor)
            if name in params:
                setattr(parent, leaf, tensor)
            else:
                parent.register_buffer(leaf, tensor, persistent=name not in non_persistent)
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("A parameter or buffer remained on meta after cache restore")
    if hasattr(model, "device"):
        model.device = device
    return model.eval().requires_grad_(False)


def _construct_dense(cls, options, *, warm=False, defer_move=False):
    """Run upstream's complete constructor, with initialization hooks local to this instance."""
    if not (warm or defer_move):
        return cls(**options)

    model = cls.__new__(cls)
    init = cls.__init__
    with ExitStack() as cleanup:
        # Refiner validates a real CUDA target, even when its INT8 input should
        # stay on CPU. Both constructors do their final move through self.to().
        model.to = lambda *args, **kwargs: model
        cleanup.callback(delattr, model, "to")

        if warm:
            def skip_weights(instance, path, **kwargs):
                # At this point ALL the actual submodules already exist on meta.
                # Only the embedding calls and AdaLN folds need to be skipped.
                instance.timestep_embed = nn.Identity()
                for block in (*instance.vidu_blocks, instance.final_layer):
                    block.precompute_adaln = lambda embeddings: None
                    cleanup.callback(delattr, block, "precompute_adaln")

            # A private globals dictionary substitutes just the imported loader.
            # Ordinary upstream constructors in other threads keep their loader.
            # Preserve the closure for zero-argument super() and keyword defaults.
            original = init
            init = FunctionType(original.__code__, {**original.__globals__, "load_weights": skip_weights},
                                original.__name__, original.__defaults__, original.__closure__)
            init.__kwdefaults__ = original.__kwdefaults__
        init(model, **options)
    return model


def _elapsed_ms(start, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000


def _cached_model(cls, options, weights_path, meta_path, identity, device):
    from safetensors import SafetensorError

    if not (meta_path.is_file() and weights_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_bytes())
        if meta["format_version"] != _FORMAT_VERSION or any(meta[k] != v for k, v in identity.items()):
            raise ValueError("Quantization cache identity mismatch")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        warnings.warn(f"Ignoring invalid cache {meta_path.name}: {exc}", stacklevel=3)
        return None
    model = _construct_dense(cls, options, warm=True)
    try:
        model = restore_quant_cache_into_skeleton(model, weights_path, meta, device)
    except torch.OutOfMemoryError:
        raise
    except (SafetensorError, ValueError, KeyError, AttributeError, TypeError, OSError, RuntimeError, IndexError) as exc:
        warnings.warn(f"Ignoring invalid cache {weights_path.name}: {exc}", stacklevel=3)
        return None
    model.reset()
    return model


def _load_dense(kind, checkpoint_dir, backend, device, task, timesteps, cache_dir, load_cache, save_cache, kwargs):
    start = time.perf_counter()
    device = torch.device(device)
    if backend not in ("int8", "fp8", "nvfp4") or task not in ("avatar", "editing"):
        raise ValueError(f"Unknown backend {backend!r} or task {task!r}")
    if kwargs.pop("gemm_backend", None) not in (None, "int8"):
        raise ValueError("Quantization uses the upstream INT8 export")
    cp_group = kwargs.get("cp_group")
    if backend != "int8" and cp_group is not None and torch.distributed.get_world_size(cp_group) > 1:
        raise ValueError("Converted linears require single-device execution for each model")

    module = importlib.import_module(f"engine.transformer.models.dense_{kind}")
    cls = module.ViduS3DenseBackbone if kind == "backbone" else module.ViduS3DenseRefiner
    options = dict(kwargs, path=Path(checkpoint_dir).expanduser(), task=task, device=device, gemm_backend="int8")
    steps = None
    if kind == "backbone":
        if timesteps is None:
            timesteps = (0., .75, .953125, 1.) if task == "avatar" else (0., .75, 1.)
        options["timesteps"] = steps = list(map(float, timesteps))
    info = dict(cache_hit=False, cache_saved=False, cache_path=None, load_ms=0., convert_ms=0., cache_save_ms=0.)
    use_cache = cache_dir is not None and backend != "int8" and (load_cache or save_cache)
    if use_cache:
        subfolder = Path(kwargs.get("subfolder") or "")
        if subfolder.is_absolute() or ".." in subfolder.parts:
            raise ValueError("subfolder must be relative to the checkpoint directory")
        fingerprint = checkpoint_fingerprint(options["path"] / subfolder)
        extra = {k: v for k, v in kwargs.items() if k not in ("cp_group", "subfolder", "dtype")}
        dtype = kwargs.get("dtype", "bf16")
        extra["dtype"] = "bf16" if dtype == torch.bfloat16 else str(dtype).lower()
        identity = dict(kind=kind, task=task, backend=backend, source_fingerprint=fingerprint, timesteps=steps, extra=extra)
        key = quant_cache_key(**identity)
        identity["cache_key"] = key
        stem = f"{kind}_{task}_{backend}_{key}"
        weights_path = Path(cache_dir).expanduser() / f"{stem}.safetensors"
        meta_path = weights_path.with_suffix(".meta.json")
        info["cache_path"] = str(weights_path)
        if load_cache:
            with _cache_lock(weights_path, write=False):
                model = _cached_model(cls, options, weights_path, meta_path, identity, device)
            if model is not None:
                info.update(cache_hit=True, load_ms=_elapsed_ms(start, device))
                return model, info

    # Upstream's load_weights and precompute_adaln both work on the CPU.
    # Delay the final device move until conversion to avoid a full GPU INT8 copy.
    model = _construct_dense(cls, options, defer_move=backend != "int8")
    info["load_ms"] = _elapsed_ms(start, device)
    if backend != "int8":
        start = time.perf_counter()
        model = convert_quantized_model(model, backend, device)
        if kind == "refiner":
            gc.collect()
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
        info["convert_ms"] = _elapsed_ms(start, device)
    if use_cache and save_cache:
        start = time.perf_counter()
        save_quant_cache(model, weights_path, meta_path, metadata=identity)
        info.update(cache_saved=True, cache_save_ms=_elapsed_ms(start, device))
    return model, info


def load_or_convert_backbone(checkpoint_dir: Path, *, backend: str, device: str | torch.device,
                             task: str = "avatar", timesteps: Sequence[float] | None = None,
                             cache_dir: Path | None = None, load_cache: bool = True,
                             save_cache: bool = False, **kwargs) -> tuple[nn.Module, dict]:
    """Load Mini, optionally restoring or publishing its locally converted weights."""
    if backend == "nvfp4" and os.getenv("VIDU_S3_LOCRAFT_BACKBONE"):
        start = time.perf_counter()
        from .loccraft import load_loccraft_backbone
        model = load_loccraft_backbone(checkpoint_dir, device=device, task=task, timesteps=timesteps, **kwargs)
        return model, dict(cache_hit=True, cache_saved=False, cache_path=os.environ["VIDU_S3_LOCRAFT_BACKBONE"],
                           load_ms=_elapsed_ms(start, torch.device(device)), convert_ms=0.0, cache_save_ms=0.0,
                           direct_format="loccraft")
    return _load_dense("backbone", checkpoint_dir, backend, device, task, timesteps, cache_dir,
                       load_cache, save_cache, kwargs)


def load_or_convert_refiner(checkpoint_dir: Path, *, backend: str, device: str | torch.device,
                            task: str = "avatar", cache_dir: Path | None = None, load_cache: bool = True,
                            save_cache: bool = False, **kwargs) -> tuple[nn.Module, dict]:
    """Load the dense Refiner with its own folded buffers and independent cache identity."""
    if backend == "nvfp4" and os.getenv("VIDU_S3_LOCRAFT_REFINER"):
        start = time.perf_counter()
        from .loccraft import load_loccraft_refiner
        model = load_loccraft_refiner(checkpoint_dir, device=device, task=task, **kwargs)
        return model, dict(cache_hit=True, cache_saved=False, cache_path=os.environ["VIDU_S3_LOCRAFT_REFINER"],
                           load_ms=_elapsed_ms(start, torch.device(device)), convert_ms=0.0, cache_save_ms=0.0,
                           direct_format="loccraft")
    return _load_dense("refiner", checkpoint_dir, backend, device, task, None, cache_dir,
                       load_cache, save_cache, kwargs)
