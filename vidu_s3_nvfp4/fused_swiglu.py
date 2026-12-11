"""Experimental fused SwiGLU + FP8 activation quantization path."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _swiglu_fp8_rows(PACKED, Q, SCALE, M, K: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    mask = col < K
    base = row.to(tl.int64) * (2 * K)
    gate = tl.load(PACKED + base + col, mask, other=0).to(tl.float32)
    up = tl.load(PACKED + base + K + col, mask, other=0).to(tl.float32)
    hidden = (gate / (1.0 + tl.exp(-gate)) * up).to(tl.bfloat16).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(hidden), 0) / 448.0, 1.0e-12)
    tl.store(SCALE + row, scale)
    tl.store(Q + row.to(tl.int64) * K + col, tl.div_rn(hidden, scale).to(tl.float8e4nv), mask)


def swiglu_fp8_quantize(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if packed.ndim != 2 or packed.shape[-1] % 2 or not packed.is_cuda:
        raise ValueError("packed must be a CUDA [M,2K] tensor")
    m, width2 = packed.shape
    k = width2 // 2
    if not packed.is_contiguous():
        packed = packed.contiguous()
    width = max(16, triton.next_power_of_2(k))
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=packed.device)
    scale = torch.empty((m, 1), dtype=torch.float32, device=packed.device)
    _swiglu_fp8_rows[(m,)](packed, q, scale, m, k, width, num_warps=8)
    return q, scale


def fused_fp8_swiglu_linear(x: torch.Tensor, fc1, fc2) -> torch.Tensor:
    shape = (*x.shape[:-1], fc2.out_features)
    packed = fc1(x).reshape(-1, fc1.out_features)
    q, scale = swiglu_fp8_quantize(packed)
    out = F.scaled_mm(q, fc2.weight_fp8.t(), scale_a=scale, scale_recipe_a=F.ScalingType.RowWise,
                      scale_b=fc2.weight_scale, scale_recipe_b=F.ScalingType.RowWise,
                      output_dtype=torch.bfloat16).to(x.dtype)
    return (out if fc2.bias is None else out + fc2.bias).reshape(shape)


@triton.jit
def _swiglu_amax_rows(PACKED, OUTMAX, K: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    mask = col < K
    base = row.to(tl.int64) * (2 * K)
    gate = tl.load(PACKED + base + col, mask, other=0).to(tl.float32)
    up = tl.load(PACKED + base + K + col, mask, other=0).to(tl.float32)
    hidden = (gate / (1.0 + tl.exp(-gate)) * up).to(tl.bfloat16).to(tl.float32)
    tl.atomic_max(OUTMAX, tl.max(tl.abs(hidden), 0))


@triton.jit
def _swizzled_offset(row, block, padded_blocks):
    tile = (row // 128) * (padded_blocks // 4) + block // 4
    return tile * 512 + (row % 32) * 16 + (row % 128 // 32) * 4 + block % 4


@triton.jit
def _swiglu_nvfp4_blocks(PACKED, Q, SWIZZLED, GLOBAL, M: tl.constexpr, K: tl.constexpr,
                         PAD_BLOCKS: tl.constexpr, ROWS: tl.constexpr, BLOCKS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    first_block = tl.program_id(1) * BLOCKS
    block = first_block + tl.arange(0, BLOCKS)
    col = first_block * 16 + tl.arange(0, BLOCKS * 16)
    valid = (row[:, None] < M) & (col[None, :] < K)
    base = row[:, None].to(tl.int64) * (2 * K) + col[None, :]
    gate = tl.load(PACKED + base, valid, other=0).to(tl.float32)
    up = tl.load(PACKED + base + K, valid, other=0).to(tl.float32)
    values = (gate / (1.0 + tl.exp(-gate)) * up).to(tl.bfloat16).to(tl.float32)
    norm = tl.div_rn(tl.reshape(values, (ROWS * BLOCKS, 16)), tl.load(GLOBAL))
    amax = tl.max(tl.abs(norm), 1)
    scale = tl.clamp(amax / 6.0, 1.0e-6, 448.0).to(tl.float8e4nv)
    decoded = scale.to(tl.float32)
    divided = tl.div_rn(norm, tl.where(decoded > 0, decoded, 1.0)[:, None])
    scaled = tl.where(decoded[:, None] > 0, divided, 0.0)
    even, odd = tl.split(tl.reshape(scaled, (ROWS * BLOCKS, 8, 2)))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 pair; cvt.rn.satfinite.e2m1x2.f32 pair, $2, $1; cvt.u32.u8 $0, pair; }",
        constraints="=r,f,f", args=[even, odd], dtype=tl.uint32, is_pure=True, pack=1,
    ).to(tl.uint8)
    byte_col = first_block * 8 + tl.arange(0, BLOCKS * 8)
    tl.store(Q + row[:, None].to(tl.int64) * (K // 2) + byte_col[None, :],
             tl.reshape(packed, (ROWS, BLOCKS * 8)),
             (row[:, None] < M) & (byte_col[None, :] < K // 2))
    offset = _swizzled_offset(row[:, None], block[None, :], PAD_BLOCKS)
    tl.store(SWIZZLED + offset, tl.reshape(scale, (ROWS, BLOCKS)),
             block[None, :] < PAD_BLOCKS)


def _ceil_multiple(n: int, multiple: int) -> int:
    return (n + multiple - 1) // multiple * multiple


def swiglu_nvfp4_quantize(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if packed.ndim != 2 or packed.shape[-1] % 2 or not packed.is_cuda:
        raise ValueError("packed must be a CUDA [M,2K] tensor")
    m, width2 = packed.shape
    k = width2 // 2
    if k % 16:
        raise ValueError("NVFP4 SwiGLU width must be divisible by 16")
    if not packed.is_contiguous():
        packed = packed.contiguous()
    width = max(16, triton.next_power_of_2(k))
    amax = torch.zeros((), dtype=torch.float32, device=packed.device)
    if m:
        _swiglu_amax_rows[(m,)](packed, amax, k, width, num_warps=8)
    global_scale = (amax / (6.0 * 448.0)).clamp_min_(1e-12)
    rows, blocks = _ceil_multiple(m, 128), _ceil_multiple(k // 16, 4)
    q = torch.empty((m, k // 2), dtype=torch.uint8, device=packed.device)
    swizzled = torch.empty((rows, blocks), dtype=torch.float8_e4m3fn, device=packed.device)
    if m:
        _swiglu_nvfp4_blocks[(rows // 8, (blocks + 15) // 16)](
            packed, q, swizzled, global_scale, m, k, blocks, 8, 16,
        )
    return q.view(torch.float4_e2m1fn_x2), swizzled, global_scale


def fused_nvfp4_swiglu_linear(x: torch.Tensor, fc1, fc2) -> torch.Tensor:
    shape = (*x.shape[:-1], fc2.out_features)
    packed = fc1(x).reshape(-1, fc1.out_features)
    q, blocks, scale = swiglu_nvfp4_quantize(packed)
    recipe, swizzle = F.ScalingType.BlockWise1x16, F.SwizzleType.SWIZZLE_32_4_4
    out = F.scaled_mm(q, fc2.weight_fp4.t(), scale_a=blocks, scale_recipe_a=recipe,
                      scale_b=fc2.weight_scale, scale_recipe_b=recipe, swizzle_a=swizzle,
                      swizzle_b=swizzle, output_dtype=torch.bfloat16)
    gain = scale * fc2.weight_global_scale
    if x.dtype == torch.bfloat16:
        out.mul_(gain.to(torch.bfloat16))
    else:
        out = (out.float() * gain).to(x.dtype)
    return (out if fc2.bias is None else out + fc2.bias).reshape(shape)


def install_fp8_swiglu_fusion() -> None:
    from engine.transformer.modules.layers import GatedMLP
    from .quant_backends import Fp8RowwiseLinear
    if getattr(GatedMLP, "_fp8_swiglu_fusion_installed", False):
        return
    original = GatedMLP.forward

    def forward(self, x):
        if isinstance(self.linear_fc1, Fp8RowwiseLinear) and isinstance(self.linear_fc2, Fp8RowwiseLinear):
            return fused_fp8_swiglu_linear(x, self.linear_fc1, self.linear_fc2)
        return original(self, x)

    GatedMLP.forward = forward
    GatedMLP._fp8_swiglu_fusion_installed = True


def install_nvfp4_swiglu_fusion() -> None:
    from engine.transformer.modules.layers import GatedMLP
    from .quant_backends import Nvfp4Linear
    if getattr(GatedMLP, "_nvfp4_swiglu_fusion_installed", False):
        return
    original = GatedMLP.forward

    def forward(self, x):
        if isinstance(self.linear_fc1, Nvfp4Linear) and isinstance(self.linear_fc2, Nvfp4Linear):
            return fused_nvfp4_swiglu_linear(x, self.linear_fc1, self.linear_fc2)
        return original(self, x)

    GatedMLP.forward = forward
    GatedMLP._nvfp4_swiglu_fusion_installed = True
