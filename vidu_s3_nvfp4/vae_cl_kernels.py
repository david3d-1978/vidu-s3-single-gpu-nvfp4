"""Experimental channels-last kernels for LightVAE."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_silu_cl_kernel(x_ptr, gamma_ptr, out_ptr, n_pixels, channels,
                        BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    pixels = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    chans = tl.arange(0, BLOCK_C)
    pixel_mask = pixels < n_pixels
    chan_mask = chans < channels
    mask = pixel_mask[:, None] & chan_mask[None, :]
    offsets = pixels[:, None] * channels + chans[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    norm = tl.sqrt(tl.sum(x * x, axis=1))
    norm = tl.maximum(norm, 1e-12)
    gamma = tl.load(gamma_ptr + chans, mask=chan_mask, other=0.0).to(tl.float32)
    scale = tl.sqrt(channels.to(tl.float32))
    y = x / norm[:, None] * scale * gamma[None, :]
    y = y * tl.sigmoid(y)
    tl.store(out_ptr + offsets, y, mask=mask)


def rms_silu_channels_last(x, gamma, scale):
    channels = x.shape[1]
    n_pixels = x.numel() // channels
    out = torch.empty_like(x, memory_format=torch.channels_last_3d)
    block_c = triton.next_power_of_2(channels)
    block_n = 4 if channels >= 128 else 8
    grid = (triton.cdiv(n_pixels, block_n),)
    _rms_silu_cl_kernel[grid](
        x, gamma.reshape(-1), out, n_pixels, channels,
        BLOCK_N=block_n, BLOCK_C=block_c, num_warps=4,
    )
    return out
