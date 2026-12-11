"""Experimental elementwise fusion for the LightVAE streaming decoder."""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

_compiled_rms_silu = None


def _rms_silu_impl(x, gamma, scale):
    return F.silu(F.normalize(x, dim=1) * scale * gamma)


def _compiled():
    global _compiled_rms_silu
    if _compiled_rms_silu is None:
        _compiled_rms_silu = torch.compile(_rms_silu_impl, dynamic=True)
    return _compiled_rms_silu


class FusedRmsSilu(nn.Module):
    def __init__(self, rms):
        super().__init__()
        self.gamma = rms.gamma
        self.scale = rms.scale

    def forward(self, x):
        if (os.getenv("VIDU_VAE_CL_RMS") == "1" and x.dim() == 5
                and x.is_contiguous(memory_format=torch.channels_last_3d)):
            from vidu_s3_nvfp4.vae_cl_kernels import rms_silu_channels_last
            return rms_silu_channels_last(x, self.gamma, self.scale)
        if os.getenv("VIDU_VAE_RMS_KEEP_LAYOUT") != "1" and not x.is_contiguous():
            x = x.contiguous()
        return _compiled()(x, self.gamma, self.scale)


def fuse_vae_rms_silu(model) -> int:
    from engine.video_vae.wvae.wan2_2 import RMS_norm
    replaced = 0

    def visit(parent):
        nonlocal replaced
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Sequential):
                layers = []
                index = 0
                changed = False
                while index < len(child):
                    if (index + 1 < len(child) and isinstance(child[index], RMS_norm)
                            and isinstance(child[index + 1], nn.SiLU)
                            and not torch.is_tensor(child[index].bias)):
                        layers.append(FusedRmsSilu(child[index]))
                        replaced += 1
                        changed = True
                        index += 2
                    else:
                        layers.append(child[index])
                        index += 1
                if changed:
                    setattr(parent, name, nn.Sequential(*layers))
            else:
                visit(child)
        for child in parent.children():
            if isinstance(child, nn.Sequential):
                visit(child)

    visit(model)
    return replaced
