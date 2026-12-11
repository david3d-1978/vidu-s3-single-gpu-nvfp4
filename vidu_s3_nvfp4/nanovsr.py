#!/usr/bin/env python3
"""Standalone NanoVSR-644k prototype benchmark matching LocalAvatar's C++ inference graph."""

import argparse
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def fold_bn(state, bn, kernel):
    gamma = state[bn + ".weight"]
    deviation = (state[bn + ".running_var"] + 1e-5).sqrt()
    bias = state[bn + ".bias"] - state[bn + ".running_mean"] * gamma / deviation
    return kernel * (gamma / deviation).view(-1, 1, 1, 1), bias


def fuse_rbr(state, prefix):
    dense, dense_bias = fold_bn(state, prefix + ".rbr_dense.1", state[prefix + ".rbr_dense.0.weight"])
    point, point_bias = fold_bn(state, prefix + ".rbr_1x1.1", state[prefix + ".rbr_1x1.0.weight"])
    kernel = dense + F.pad(point, (1, 1, 1, 1))
    bias = dense_bias + point_bias
    identity = prefix + ".rbr_identity"
    if identity + ".weight" in state:
        basis = torch.eye(dense.shape[0], dtype=torch.float32).view(dense.shape[0], dense.shape[0], 1, 1)
        skip, skip_bias = fold_bn(state, identity, F.pad(basis, (1, 1, 1, 1)))
        kernel = kernel + skip
        bias = bias + skip_bias
    return kernel, bias


def fold_rgb_downsample(weight):
    folded = torch.zeros((weight.shape[0], weight.shape[1], 4, 3, 3), dtype=weight.dtype)
    for phase_y in range(2):
        for phase_x in range(2):
            for ky in range(3):
                for kx in range(3):
                    y = phase_y + ky + 1
                    x = phase_x + kx + 1
                    folded[:, :, y % 2 * 2 + x % 2, y // 2, x // 2] += weight[:, :, ky, kx] * 0.25
    return folded.flatten(1, 2)


class NanoVSR:
    def __init__(self, path, device=0, channels_last=True):
        state = load_file(path)
        self.device = torch.device("cuda", device)
        self.channels_last = channels_last

        def upload(kernel, bias):
            w = kernel.to(device=self.device, dtype=torch.float16)
            if channels_last:
                w = w.contiguous(memory_format=torch.channels_last)
            return w, bias.to(device=self.device, dtype=torch.float16)

        self.extract = upload(*fuse_rbr(state, "feat_extract"))
        self.forward_blocks = [upload(*fuse_rbr(state, f"forward_net.{i}")) for i in range(12)]
        self.backward_blocks = [upload(*fuse_rbr(state, f"backward_net.{i}")) for i in range(12)]
        self.fusion = upload(state["fusion.weight"], state["fusion.bias"])
        self.up1 = upload(state["upsample1.conv.weight"], state["upsample1.conv.bias"])
        self.up2 = upload(state["upsample2.conv.weight"], state["upsample2.conv.bias"])
        self.image2x = upload(fold_rgb_downsample(state["conv_last.weight"]), state["conv_last.bias"])
        self.prelu1 = state["upsample1.prelu.weight"].to(self.device, torch.float16)
        self.prelu2 = state["upsample2.prelu.weight"].to(self.device, torch.float16)

    @staticmethod
    def conv(x, wb):
        return F.conv2d(x, wb[0], wb[1], padding=1)

    def propagate(self, features, blocks, reverse):
        order = range(features.shape[0] - 1, -1, -1) if reverse else range(features.shape[0])
        outputs = [None] * features.shape[0]
        previous = None
        for index in order:
            x = features[index:index + 1]
            if previous is not None:
                x = x + previous
            for block in blocks:
                x = F.leaky_relu(self.conv(x, block), negative_slope=0.1)
            outputs[index] = x
            previous = x
        return torch.cat(outputs, dim=0)

    @torch.inference_mode()
    def upscale2x(self, frames):
        """frames: CUDA [T,3,H,W], values [-1,1]. Returns fp32 [T,3,2H,2W]."""
        inputs = ((frames.clamp(-1, 1) + 1) * 0.5).to(torch.float16)
        if self.channels_last:
            inputs = inputs.contiguous(memory_format=torch.channels_last)
        features = F.leaky_relu(self.conv(inputs, self.extract), negative_slope=0.1)
        fw = self.propagate(features, self.forward_blocks, reverse=False)
        bw = self.propagate(features, self.backward_blocks, reverse=True)
        del features

        result = torch.empty((frames.shape[0], 3, frames.shape[2] * 2, frames.shape[3] * 2),
                             device=self.device, dtype=torch.float32)
        inputs_nchw = inputs.contiguous()
        for frame in range(frames.shape[0]):
            hidden = F.conv2d(torch.cat((fw[frame:frame + 1], bw[frame:frame + 1]), dim=1),
                              self.fusion[0], self.fusion[1])
            x = F.leaky_relu(self.conv(hidden, self.up1), negative_slope=0.1)
            x = F.pixel_shuffle(x, 2)
            x = F.prelu(x, self.prelu1)
            x = F.leaky_relu(self.conv(x, self.up2), negative_slope=0.1)
            x = F.prelu(x, self.prelu2)
            image = F.conv2d(x, self.image2x[0], self.image2x[1], padding=1)
            base = F.interpolate(inputs_nchw[frame:frame + 1], scale_factor=2,
                                 mode="bilinear", align_corners=False)
            result[frame:frame + 1].copy_((image + base).float().mul_(2.0).sub_(1.0))
        return result


def benchmark(model, length, height, width, iterations, channels_last):
    torch.cuda.reset_peak_memory_stats()
    x = torch.rand((length, 3, height, width), device=model.device, dtype=torch.float32).mul_(2).sub_(1)
    for _ in range(3):
        y = model.upscale2x(x)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        y = model.upscale2x(x)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    ms_window = elapsed * 1000 / iterations
    ms_frame = ms_window / length
    fps = 1000 / ms_frame
    return {
        "shape": tuple(y.shape), "finite": bool(torch.isfinite(y).all()),
        "ms_window": ms_window, "ms_frame": ms_frame, "fps": fps,
        "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "min": float(y.min()), "max": float(y.max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--length", type=int, default=12)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--nchw", action="store_true")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    model = NanoVSR(args.checkpoint, channels_last=not args.nchw)
    print("weights_loaded")
    print(benchmark(model, args.length, args.height, args.width, args.iterations, not args.nchw))


if __name__ == "__main__":
    main()
