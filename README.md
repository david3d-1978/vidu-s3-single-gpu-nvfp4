[English](README.md) | [中文](README_ZH.md)

> **This fork adds** (on top of [microbluey/vidu-s3-single-gpu-nvfp4](https://github.com/microbluey/vidu-s3-single-gpu-nvfp4)):
> - **Native Windows support** — full-performance inference without WSL, validated at speed parity with Linux on the same RTX 5090 (~1.9× real-time at 384×640)
> - **Zero-invasion portability layer** — not a single upstream Vidu-S3 engine file needs modification
> - **Experimental multi-graph CUDA capture** for pipeline-bubble reduction (env-gated, off by default)
>
> With gratitude to [locraftapp/locavatar](https://github.com/locraftapp/locavatar) — the real-time local-avatar overlap-pipeline design in this project draws on their pioneering work.

## Windows support (native, experimental)

The same single-GPU pipeline also runs **natively on Windows 10/11** — no WSL required. Validated on an RTX 5090 with steady-state parity to Linux (~260–285 ms per 500 ms chunk at 384×640, overlap pipeline, NVFP4 both models).

1. **Install Miniconda** for Windows, then run the setup script from PowerShell:

   ```powershell
   powershell -File scripts/setup_env.ps1   # creates conda env "py314"
   ```

   The script installs CPython 3.14, PyTorch `2.11.0+cu130` (official Windows wheel), [`triton-windows`](https://github.com/triton-lang/triton-windows) `3.7.1.post27`, the [SageAttention Windows wheel](https://github.com/woct0rdho/SageAttention/releases) by woct0rdho, and this package in editable mode.

2. **Set up the Vidu-S3 checkout and weights** the same way as on Linux (clone the upstream repository and download the models with `scripts/download_avatar_mini.py`, or point `--model-root` at an existing model directory).

3. **Run** `scripts/run_avatar_mini.py` with the same flags as Linux. `flash_attn` is not required: this package registers a stub module at import time because the upstream engine imports it unconditionally while the quantized sage-attention path never calls it. No upstream engine file is modified.

### Windows vs Linux benchmark (same RTX 5090, 384×640, overlap pipeline, NVFP4)

| Configuration | Steady-state per-chunk wall time (500 ms of video) | Real-time factor |
|---|---|---|
| Upstream microbluey baseline (published, 384 + 2× SR) | ~358 ms (p50 compute) | ~1.4× |
| **This fork**, Linux (WSL2) | 261–285 ms | ~1.75–1.83× |
| **This fork**, Windows native | **259–281 ms** | **~1.8–1.9×** |

The speedup over the upstream baseline comes from this fork's locavatar-inspired overlap pipeline and VAE/runtime optimizations. Crucially, **native Windows matches Linux steady-state performance** — with the bonus that CUDA graph capture is more reliable outside the WSL2 paravirtualized GPU layer.

Notes and caveats:

- Windows support is experimental: the consolidated benchmark table is Linux-measured. Advisory file-locking of cache directories degrades to a no-op on Windows (single-process use is safe).
- `flash_attn` fallback attention paths (non-quantized) are unavailable on Windows; the NVFP4/INT8 sage-attention path is unaffected.
- CUDA graph capture is native-driver-grade on Windows; in our testing it is *more* reliable than WSL2, where multi-graph capture intermittently crashes inside the paravirtualized GPU layer.

# Run Vidu S3 Avatar & Editing Mini on a Single RTX 5090

Replace the upstream multi-GPU requirement with **one 32 GB RTX 5090**. Run **Vidu S3 Avatar Mini** or **Editing Mini** (including their official Refiners) in a single Python process with no `torchrun` or NCCL dependency — reaching **real-time Avatar streaming** (`384` + 2× SR, ~`358 ms` < 500 ms) and **`44.92 fps` Editing Mini** (`384`) on one card. All runners build the upstream WVAE on the selected GPU with `parallel=False`. [Upstream Vidu-S3](https://github.com/shengshu-ai/Vidu-S3) · [WVAE issue draft](docs/UPSTREAM_WVAE_ISSUE.md)

**Code only · MIT.** Download weights directly from their publishers. The Vidu territorial and commercial terms and Google's Gemma terms apply to the respective models. Generated MP4s and comparison grids retain the upstream watermark. [Code license](LICENSE) · [Model terms below](#license-and-model-terms)

- **Native NVFP4 on Blackwell SM120.** PyTorch `torch.nn.functional.scaled_mm` consumes packed E2M1 weights and activations. A fused Triton activation kernel packs nibbles with inline PTX `cvt.rn.satfinite.e2m1x2.f32` and writes E4M3 block scales in `SWIZZLE_32_4_4` order. Rowwise FP8 is selectable independently for either model. [PyTorch scaled_mm](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_mm.html)
- **Single-GPU coverage for both Avatar Mini & Editing Mini.** On one RTX 5090, NVFP4 cuts Avatar Mini `res=512` VRAM by **5.76 GiB** (Refiner **−4.38 GiB**) and p95 latency by **2.28×**, and brings Editing Mini to **`20.65 fps`** @ 512 / **`44.92 fps`** @ 384 (24–25% faster, **−3.57 GiB / −2.20 GiB** VRAM).
- **No additional quantized weight download.** Convert the published grouped INT8 weights once. A pickle-free safetensors cache and JSON sidecar restore converted models directly on the target GPU (`9.7 GiB` Avatar Mini, `5.2 GiB` Avatar Refiner, `7.2 GiB` Editing Mini, `2.7 GiB` Editing Refiner) with warm loads in **`0.7–2.5 s`** and `convert_ms = 0`.
- **Encoder-only T5Gemma.** The downloader reads the official weight index, keeps shards containing encoder tensors and skips five decoder-only shards, saving **20.66 GiB**. Every file is verified against its published checksum before use.
- **Optional 2-GPU upgrade for real-time Official Refiner.** Need both official Refiner quality and sustained 24 fps? Instead of the upstream 4–8 GPU setup, an optional 2-GPU pipeline (`run_avatar_2gpu_pipeline.py`) overlaps Avatar Mini (GPU 0) and Official Refiner + compiled LightVAE (GPU 1) at **`25.96 fps`** (`p95 = 477.1 ms ≤ 500 ms`).

## Quick start (Single RTX 5090)

Run these four steps from this repository on Linux x86-64 with an RTX 5090, a CUDA 13-compatible driver and either `uv` or `conda` on `PATH`. The upstream GPU wheels target CPython 3.14 and PyTorch `2.11.0+cu130`. Allow host RAM for CPU conditioning and conversion, and local disk for the upstream files, converted weights and temporary files during cache replacement. [Upstream requirements](https://github.com/shengshu-ai/Vidu-S3/blob/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/requirements.txt) · [GPU compute capabilities](https://developer.nvidia.com/cuda/gpus)

1. **Set up the workspace.** The script installs the upstream environment and this package in editable mode.

   ```bash
   export VIDU_S3_ROOT="${VIDU_S3_ROOT:-$PWD/vidu-s3-workspace}"
   bash scripts/setup_env.sh
   PY="$VIDU_S3_ROOT/venv/bin/python"
   CACHE="$VIDU_S3_ROOT/quant_cache"
   ```

2. **Download Avatar Mini (and optionally Editing Mini) + conditioners.** For the Hugging Face default, accept Google's model terms and authenticate with a read token using `hf auth login` from the workspace environment or `HF_TOKEN`. For the mainland China mirror, select `--source modelscope`. Add `--dry-run` to list files and sizes. Omit `--skip-refiner` to fetch the Refiner, and add `--include-editing` to also download Editing Mini + Editing Refiner. [Google T5Gemma access](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it)

   ```bash
   "$PY" scripts/download_avatar_mini.py --root "$VIDU_S3_ROOT" --skip-refiner
   ```

3. **Run the official example and write the cache.** An empty cache gives a cold run. The default image, audio and prompt come from the upstream checkout.

   ```bash
   "$PY" scripts/run_avatar_mini.py --resolution 384 --duration 30 --seed 0 \
     --quant-backend nvfp4 --skip-refiner --quant-cache-dir "$CACHE" \
     --out-dir "$VIDU_S3_ROOT/outputs/cold"
   ```

4. **Repeat with the same cache.** The warm run writes its own MP4 and `benchmark.json`. Inspect `stages.backbone.cache_hit` and `stages.backbone.convert_ms` (expected `true` and `0`).

   ```bash
   "$PY" scripts/run_avatar_mini.py --resolution 384 --duration 30 --seed 0 \
     --quant-backend nvfp4 --skip-refiner --quant-cache-dir "$CACHE" \
     --out-dir "$VIDU_S3_ROOT/outputs/warm"
   ```

## Acknowledgements

This project builds on top of excellent work by others:

- [locavatar](https://github.com/locraftapp/locavatar) by locraftapp — real-time local AI avatars powered by Vidu S3. Their overlap-pipeline approach to streaming avatar generation inspired key parts of this project. Thank you!
- [Vidu-S3](https://github.com/shengshu-ai/Vidu-S3) by Shengshu Technology — the upstream model, engine and examples. Powered by Vidu S3. The Vidu S3 Community Model License applies to the upstream materials and model weights; download them from their official publishers.
- [SageAttention](https://github.com/thu-ml/SageAttention) — quantized attention kernels; Windows wheels by [woct0rdho](https://github.com/woct0rdho/SageAttention).
- [triton-windows](https://github.com/triton-lang/triton-windows) — Triton JIT on native Windows.
- [FlashAttention](https://github.com/Dao-AILab/flash-attention) — optional attention fallback (Linux).
- PyTorch cu130 scaled_mm block-scaled GEMM kernels (SM120 CUTLASS).

## Single RTX 5090 Benchmarks

All runs use the upstream bundled examples on **one NVIDIA GeForce RTX 5090 (32 GB)** with PyTorch `2.11.0+cu130`, seed `0`, and upstream revision `8bbc0e7fa769`.

### 1. Avatar Mini on 1× RTX 5090 (9.0 s, 24 fps, 12-frame chunk budget = 500 ms)

![Official-example 4-way visual comparison on RTX 5090](assets/comparison_grid.jpg)

> Full 9-second 4-way side-by-side comparison video (with synchronized audio and preserved upstream watermarks): [`assets/official_comparison_4way.mp4`](assets/official_comparison_4way.mp4)

| Configuration (1× RTX 5090) | Output | Backbone p50 / p95 (Alloc VRAM) | Second Stage p50 / p95 (Alloc VRAM) | Real-Time Feasibility |
| --- | :---: | :---: | :---: | :--- |
| **INT8 Baseline** (`res=512`, INT8 Mini + INT8 Refiner) | `768×1376` | `704.2 / 1346.9 ms` (`25.39 GiB`) | Refiner `928.2 / 935.4` + VAE `261.3` + FB `47.3` = `1268.1 / 1275.0 ms` (`14.97 GiB`) | Offline only on 1× 5090 |
| **NVFP4 Full Quality** (`res=512`, NVFP4 Mini + NVFP4 Refiner) | `768×1376` | **`564.1 / 590.4 ms`** (**`19.63 GiB`**) | Refiner **`723.9 / 730.5`** + VAE `261.3` + FB `47.3` = **`1068.2 / 1074.7 ms`** (**`10.59 GiB`**) | **−5.76 GiB** Mini / **−4.38 GiB** Refiner VRAM, **2.28×** lower Mini p95 |
| **NVFP4 384 + Official Refiner** | `576×1024` | **`300.5 / 312.8 ms`** (**`15.44 GiB`**) | Refiner **`357.5 / 367.1`** + VAE `144.3` + FB `28.4` = `533.2 / 550.3 ms` (**`8.38 GiB`**) | Single-GPU staged (optional 2-GPU pipeline hits **`25.96 fps`** below) |
| **NVFP4 384 + `animevideov3` 2×** (1× 5090 real-time) | `576×1024` | Mini+VAE: **`334.6 / 346.8 ms`** (`15.44 GiB`) | `animevideov3` FP16 2×: **`23.49 / 23.52 ms`** (`507 MiB`, `89.5 fps`) | **Meets 500 ms on 1× RTX 5090** (~`358.1 ms` p50 / ~`370.3 ms` p95 compute) |

### 2. Editing Mini + Editing Refiner on 1× RTX 5090 (4.0 s, 24 fps, 4-frame chunk budget = 166.67 ms)

Measured with `scripts/run_editing_mini.py` on the upstream 4-second example (`assets/editing_example_source.mp4` + subject & background references, 96 frames @ 24 fps).

![Editing Mini 4-way visual comparison on RTX 5090](assets/editing_comparison_grid.jpg)

> Full 4-second 4-way side-by-side comparison video (preserved upstream watermarks): [`assets/editing_comparison_4way.mp4`](assets/editing_comparison_4way.mp4)

| Configuration (1× RTX 5090) | Output (`no_ref` / `full`) | Backbone p50 / p95 | Refiner / LightVAE / FB p50 | `no_refiner` Steady (`Eff. FPS`) | `full` Steady (`Eff. FPS`) | Peak VRAM (BB / Ref) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **INT8 Baseline (`res=512`)** | `416×624` / `832×1248` | `224.9 / 225.3 ms` | `384.0 / 85.8 / 23.2 ms` | `248.0 / 248.6 ms` (`16.15 fps`) | `748.7 / 752.7 ms` (`5.34 fps`) | `19.50 / 10.08 GiB` |
| **NVFP4 Warm (`res=512`)** | `416×624` / `832×1248` | **`168.6 / 177.3 ms`** | **`292.1 / 85.6 / 23.2 ms`** | **`192.8 / 201.4 ms` (`20.65 fps`)** | **`575.6 / 598.6 ms` (`6.90 fps`)** | **`15.93 / 7.88 GiB`** |
| **NVFP4 Warm (`res=384`)** | `304×464` / `608×928` | **`72.7 / 81.9 ms`** | **`135.7 / 47.0 / 12.7 ms`** | **`87.5 / 96.6 ms` (`44.92 fps`, RT)** | **`274.1 / 281.0 ms` (`14.57 fps`)** | **`12.20 / 5.68 GiB`** |

> At `res=512`, NVFP4 speeds up Editing Mini Backbone by **1.33×** (−25%) and Editing Refiner by **1.31×** (−24%), saves **3.57 GiB / 2.20 GiB** VRAM, and is visually indistinguishable from INT8. At `res=384`, `no_refiner` hits **`44.92 fps`** on a single RTX 5090 (nearly 2× real-time).

### 3. Local NVFP4 Safetensors Cache (Cold Conversion vs Warm Reload)

| Model (`nvfp4`) | Cache Size | Cold Load + Convert | One-Time Cache Write | Warm Cache Load (`cache_hit=true`, `convert_ms=0`) |
| --- | :---: | :---: | :---: | :---: |
| **Avatar Mini Backbone** | `9.7 GiB` | `0.30 s` + `55.77 s` | `53.69 s` | **`2.17 – 2.47 s`** (OS page-cached) |
| **Avatar Refiner** | `5.2 GiB` | `1.69 s` + `47.18 s` | `28.50 s` | **`0.69 – 1.43 s`** |
| **Editing Mini Backbone** | `7.2 GiB` | `0.29 s` + `37.00 s` | `21.37 s` | **`2.12 – 2.28 s`** |
| **Editing Refiner** | `2.7 GiB` | `0.18 s` + `20.81 s` | `5.74 s` | **`0.98 – 0.99 s`** |

## Deployment recipes

### 1. One RTX 5090 · 384 · lightweight 2× Avatar real-time streaming

Use the Mini + LightVAE output from step 4 (`334.6 ms` p50) and time the FP16 upscaler on the same frames (`23.49 ms` p50 → ~`358.1 ms` combined compute, well within the `500 ms` 24 fps budget on a single RTX 5090). AnimeVideo-v3 runs its native 4× trunk followed by area downsampling to 2×; `x2plus` is a native 2× model. Both fetch their original release weights on first use under `$VIDU_S3_ROOT/models/upscalers` (`--weights-dir`). Bicubic needs no weights. [Real-ESRGAN releases](https://github.com/xinntao/Real-ESRGAN/releases)

```bash
"$PY" scripts/upscale_2x_benchmark.py \
  --input "$VIDU_S3_ROOT/outputs/warm/avatar_mini_no_refiner.mp4" \
  --output "$VIDU_S3_ROOT/outputs/warm/anime_2x.mp4" \
  --model animevideov3 --fp16 --batch-size 12 \
  --report "$VIDU_S3_ROOT/outputs/warm/anime_2x.json"
```

For streaming integration, run the upscaler after LightVAE on each decoded chunk and watermark the final encode. Compare the combined backbone, decode, upscale and transfer times with `500 ms`. The file benchmark reports model time per chunk and whole-file throughput separately.

### 2. One RTX 5090 · 512 · high-quality offline Avatar rendering

Fetch the Refiner, then run both models in NVFP4 (`19.63 GiB` Mini / `10.59 GiB` Refiner). The runner releases Mini before loading the Refiner and feedback VAE. `--no-also-no-refiner` selects only the refined MP4.

```bash
"$PY" scripts/download_avatar_mini.py
"$PY" scripts/run_avatar_mini.py --resolution 512 --duration 30 --seed 0 \
  --quant-backend nvfp4 --refiner-quant-backend nvfp4 --quant-cache-dir "$CACHE" \
  --no-also-no-refiner --out-dir "$VIDU_S3_ROOT/outputs/refined"
```

### 3. One RTX 5090 · Editing Mini + Refiner (NVFP4)

```bash
"$PY" scripts/download_avatar_mini.py --include-editing
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/run_editing_mini.py \
  --resolution 384 --quant-backend nvfp4 --refiner-quant-backend nvfp4 \
  --quant-cache-dir "$CACHE" --out-dir "$VIDU_S3_ROOT/outputs/editing"
```

The default example uses the subject and background references. Supply up to two `--reference-image` options for custom inputs, or use `--no-default-references` for text-only editing (the backbone then conditions on the first source latent). The default four-second example supplies 96 frames at 24 fps; the VAE pads to 97 frames on its causal `1+4N` grid and each video-only MP4 retains 96 frames.

`benchmark.json` pairs each backbone chunk with its decode or refiner/decode/feedback chunk. Steady p50/p95 and effective FPS count complete four-frame body chunks during upstream Editing graph replay (budget `166.67 ms` per chunk).

### 4. Optional · Two RTX 5090s · Avatar + official Refiner real-time streaming (`25.96 fps`)

If you want **both official Refiner quality and sustained 24 fps** without deploying an upstream 4–8 GPU cluster, `run_avatar_2gpu_pipeline.py` overlaps Avatar Mini NVFP4 on GPU 0 with Official Refiner NVFP4, compiled LightVAE, feedback encoding, and GPU-side `uint8` frame packing on GPU 1.

```bash
"$PY" scripts/download_avatar_mini.py
CUDA_VISIBLE_DEVICES=0,1 "$PY" scripts/run_avatar_2gpu_pipeline.py \
  --quant-cache-dir "$CACHE" --compile-vae default \
  --out-dir "$VIDU_S3_ROOT/outputs/avatar-2gpu"
```

In `benchmark_2gpu.json`, `time_to_first_chunk_ms` starts after conditioning, model loading and stream initialization (includes one-time `torch.compile` warmup on window 0 when `--compile-vae default` is enabled). `output_interval_ms` measures successive completions for windows 2 through the penultimate window, and `sustained_fps` divides their 12-frame output by the elapsed time.

Single-frame Conv2d and cuDNN benchmarking default on (`--single-frame-conv2d`, `--cudnn-benchmark`). If integrating the Refiner into a long-lived server that dynamically changes image aspect ratios across sessions, disable `cudnn.benchmark` (`--no-cudnn-benchmark`) and call `clear_cuda_graphs()` before recapturing on a new geometry.

## Optional: Dual-GPU Real-Time & Multi-GPU Reference Benchmarks

Measured with `scripts/run_avatar_2gpu_pipeline.py` (`res=384`, `576×1024`, official 9 s example, 500 ms budget / 12-frame chunk). Setting `torch._dynamo.config.cache_size_limit >= 64` with `--compile-vae default` cuts LightVAE decode latency by **42%** (`145.4 ms → 83.8 ms`), pushing 2× RTX 5090 comfortably past 24 fps.

| Setup (`res=384`, `576×1024`, NVFP4) | Refiner / LightVAE / FB p50 | GPU 1 Compute p50 / p95 | Output Interval p50 / p95 | Sustained FPS | Pipeline VRAM (GPU0 / GPU1) | Real-Time (p95 ≤ 500 ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Plain (`--no-single-frame-conv2d --no-cudnn-benchmark`) | `360.2 / 145.4 / 28.8 ms` | `534.4 / 535.5 ms` | `536.0 / 537.0 ms` | `22.41 fps` | `15.44 / 8.38 GiB` | No |
| Eager (`--single-frame-conv2d --cudnn-benchmark`) | `360.2 / 137.1 / 12.1 ms` | `509.3 / 510.4 ms` | `510.8 / 511.9 ms` | `23.51 fps` | `15.44 / 13.89 GiB` | No |
| **Recommended (`+ --compile-vae default`)** | **`360.4 / 83.8 / 12.4 ms`** | **`456.6 / 460.1 ms`** | **`458.9 / 477.1 ms`** | **`25.96 fps`** | **`15.44 / 13.89 GiB`** | **Yes** |
| `+ --compile-vae default --cuda-graph` | `360.8 / 83.9 / 12.4 ms` | `457.1 / 459.0 ms` | `458.9 / 1710.8 ms` | `18.83 fps` | `19.90 / 13.89 GiB` | No (capture pauses) |

> **Compilation notes:** Avoid `--compile-vae reduce-overhead` in multi-threaded 2-GPU runs (PyTorch `cudagraph_trees` is not thread-safe across concurrent GPU streams and can segfault) and avoid `--cuda-graph` on the backbone (recapture pauses on KV-fill and prompt switches spike p95 to `1710.8 ms`).

<details>
<summary><strong>Reference: 4× RTX 5090 Dual-Stream Scaling, Official CP=4 Comparison & Avatar Pro 133B Visual Check</strong></summary>

To validate how the lightweight NVFP4 pipeline compares against official multi-GPU distributed setups on consumer PCIe RTX 5090s (no NVLink):

1. **4× RTX 5090 Dual-Stream Concurrency (`res=384`)**: Running two independent 2-GPU pipelines simultaneously on GPU 0–1 and GPU 2–3 delivers **`26.16 fps`** (`458.5 / 460.3 ms`) + **`26.10 fps`** (`452.5 / 491.3 ms`) = **`52.26 fps` total** with zero contention.
2. **`res=512` (`768×1376`) — 2× 5090 NVFP4 Pipeline vs Official 4× 5090 INT8 CP=4 vs Avatar Pro 133B W4A8**:

![Avatar Pro 133B vs Avatar Mini INT8 vs Avatar Mini NVFP4 visual comparison](assets/pro_vs_mini_comparison.jpg)

| Model & Parallelism (`res=512`, `768×1376`, 9 s) | Hardware | Backbone + Refiner/VAE/FB | Peak Alloc VRAM / GPU | Notes |
| --- | :---: | :---: | :---: | :--- |
| **Avatar Mini NVFP4 Pipeline** (`--compile-vae default`) | **2× RTX 5090** | Steady `909.6 / 994.4 ms` / chunk (~`19.1 s` steady across 9 s) | `19.63 / 19.50 GiB` | **`12.97 fps`** sustained (~**3.3×** faster compute than 4-GPU PCIe CP=4) |
| **Official Avatar Mini INT8** (`torchrun`, CP=4) | 4× RTX 5090 | `36.96 s` backbone + `26.16 s` refiner/decode = `63.12 s` (`176.5 s` total) | `18.05 GiB` (BB) / `11.73 GiB` (Ref) | Cross-NUMA PCIe NCCL overhead slows CP=4 |
| **Official Avatar Pro 133B MoE** (W4A8, TP=4) | 4× RTX 5090 | `55.17 s` backbone + `21.42 s` refiner/decode = `76.60 s` (`169.7 s` total) | `21.41 GiB` (BB) / `11.73 GiB` (Ref) | Sharper fast-wave fingers & richer eye micro-expressions; Mini NVFP4 matches Mini INT8 closely |

</details>

## Cache and inference details

- **Identity.** Separate files cover each model kind, task (`avatar` / `editing`), backend, source fingerprint, Euler schedule and constructor options (`i0_renoise_t`, `sink_frame_num`, `kv_cache_max_frames`, `sink_clean`). Each pair uses the stem `<kind>_<task>_<backend>_<key>` with a 16-hex-digit SHA-256 prefix. After manually changing source payloads under identical descriptors, force a rebuild with `--no-load-quant-cache`.
- **Restore.** A hit runs the upstream constructor on a meta skeleton with its weight read, fold and device move deferred. Safetensors loads directly onto the target device. Packed FP4 and E4M3 use lossless byte views on disk. The sidecar restores tied tensors and non-persistent AdaLN modulation/final-scale buffers. Cold writes use atomic replacement.
- **Controls.** `--quant-cache-dir` enables reads and writes for NVFP4 and FP8. `--no-save-quant-cache` makes a miss transient. INT8 uses the upstream loader. `--check-only` verifies local inputs, indexes and shard headers on CPU. `--reference-timeline` takes a JSON list with ascending `start` times in body seconds and up to three image paths per entry.
- **CUDA graphs.** `--cuda-graph` opts into capture of the Avatar backbone's full-KV-cache Euler loop. Static KV inputs and the graph pool occupy extra VRAM (~`4.5 GiB`) and reference/prompt changes trigger recaptures; prefer eager backbone for 2-GPU real-time streaming.
- **Precision.** Upstream INT8 uses grouped integer weights and activation scales; upstream W4A8 unpacks signed 4-bit weights for INT8 dot products. NVFP4 uses E2M1 values and an E4M3 scale per 16 elements in Blackwell hardware layout. [Upstream quantized layers](https://github.com/shengshu-ai/Vidu-S3/blob/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/engine/transformer/modules/quantized.py)

For verification, install the `test` extra in a Python ≥3.11 environment, set `VIDU_ROOT` to the upstream source checkout, and run `python -m unittest discover -s tests -v`. All **47/47 unit tests** (including native SM120 NVFP4/FP8 CUDA kernels, Editing graph replay, and 2-GPU cross-device handoff) pass on RTX 5090. Native CUDA tests require SM120 and the upstream attention wheels.

## License and model terms

This repository distributes integration code only under the **MIT License**. Model weights, converted caches and example media are obtained or generated locally. The example files belong to the upstream checkout. Output encoding uses upstream `watermark_filter(w)`. [MIT License](LICENSE)

Download Vidu weights directly from GensPI. The **Vidu S3 Community Model License Agreement** requires separate written authorization for use in the EU, UK, US or Republic of Korea. If annual gross revenue from covered products or services across the licensee and its affiliates exceeds **USD 1 million**, the licensee must notify the licensor and obtain separate written authorization before continuing commercial use. The agreement defines the revenue calculation and other conditions. [GensPI/Vidu-S3 weights](https://huggingface.co/GensPI/Vidu-S3) · [Vidu model license](https://huggingface.co/GensPI/Vidu-S3/blob/main/LICENSE)

Download the T5Gemma encoder from Google's model repository under the **Gemma Terms of Use**. The Wan VAE, wav2vec conditioner and optional Real-ESRGAN weights retain their respective upstream terms. [Google T5Gemma weights](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) · [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
