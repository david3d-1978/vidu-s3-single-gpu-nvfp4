#!/usr/bin/env python3
"""Run and benchmark the staged Vidu S3 Avatar Mini pipeline on logical cuda:0."""

import argparse
import concurrent.futures
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from fractions import Fraction
import gc
import importlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vidu_s3_nvfp4.models import (
    BACKBONE, DAC, EDITING_BACKBONE, EDITING_REFINER, INDEX, LIGHT, REFINER, SINGLE, TEXT, DEFAULT_WORKSPACE, WAN,
    WAV2VEC, WAV2VEC_FILES, atomic_json, check_shards, local_encoder_map,
    locked_root, tensor_header, weight_map,
)

FPS, RATE = 24, 48_000
MIB = 1024**2
DEVICE = "cuda:0"
DEFAULT_AVATAR_TIMESTEPS = (0.0, 0.75, 0.953125, 1.0)


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        if name == "triton":
            return version("triton-windows")
        raise


def parse_timesteps(value):
    try:
        steps = tuple(float(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated Euler times") from exc
    if (len(steps) < 2 or steps[0] != 0 or steps[-1] != 1
            or not all(s < t for s, t in zip(steps, steps[1:]))):
        raise argparse.ArgumentTypeError("Euler times must strictly increase from 0 to 1")
    return steps


def add_common_arguments(p):
    p.add_argument("--vidu-root", type=Path, default=DEFAULT_WORKSPACE / "Vidu-S3")
    p.add_argument("--model-root", type=Path, default=DEFAULT_WORKSPACE / "models")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_WORKSPACE / "outputs")
    captions = p.add_mutually_exclusive_group()
    captions.add_argument("--prompt", help="A single literal caption")
    captions.add_argument("--prompt-file", type=Path, help="Caption text or timeline JSON")
    p.add_argument("--resolution", type=int, choices=(384, 416, 448, 480, 512, 768), default=512)
    p.add_argument("--avatar-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"),
                   help="Final Refiner output size; backbone uses half resolution")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quant-backend", choices=("int8", "fp8", "nvfp4"), default="int8",
                   help="Backbone linear format, converted from the local INT8 checkpoint")
    p.add_argument("--refiner-quant-backend", choices=("int8", "fp8", "nvfp4"), default="int8",
                   help="Refiner linear format, converted from the local INT8 checkpoint")
    p.add_argument("--quant-cache-dir", type=Path, metavar="PATH",
                   help="Load and save local NVFP4/FP8 safetensors in this directory")
    p.add_argument("--save-quant-cache", action=argparse.BooleanOptionalAction, default=None,
                   help="Write converted weights on a miss (enabled with --quant-cache-dir)")
    p.add_argument("--load-quant-cache", action=argparse.BooleanOptionalAction, default=None,
                   help="Use a matching quantized cache (enabled with --quant-cache-dir)")
    p.add_argument("--timesteps", type=parse_timesteps, metavar="T0,T1,...",
                   help="Override the upstream backbone Euler schedule")
    p.add_argument("--check-only", action="store_true", help="Check imports, inputs and local weights on CPU")


def add_avatar_arguments(p):
    add_common_arguments(p)
    p.add_argument("--image", type=Path, help="Default: assets/avatar_example_image.png")
    p.add_argument("--audio", type=Path, help="Default: assets/avatar_example_audio.wav")
    p.add_argument("--reference-timeline", type=Path, help="Avatar reference image changes as a JSON file")
    p.add_argument("--duration", type=float, default=4., help="Body seconds, in half-second increments")
    p.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=False,
                   help="Capture the full-cache avatar denoising loop (default: disabled)")
    p.add_argument("--refiner-cuda-graph", action=argparse.BooleanOptionalAction, default=True,
                   help="Capture refiner CUDA graphs (default: enabled)")
    p.add_argument("--memory-mode", choices=("performance", "balanced", "low_vram"), default="performance",
                   help="Memory/performance tradeoff for Avatar inference")
    p.add_argument("--kv-cache-max-frames", type=int, choices=(7, 10, 13, 16, 19), default=None,
                   help="Override the Avatar backbone rolling KV cache length; lower values use less VRAM")
    p.add_argument("--overlap-pipeline", action=argparse.BooleanOptionalAction, default=False,
                   help="Experimental: overlap backbone, Refiner/LightVAE, and CPU spooling")
    p.add_argument("--nanovsr", type=Path, help="Optional NanoVSR x4 checkpoint; enables folded integer 2x output")


def add_output_arguments(p):
    p.add_argument("--also-no-refiner", action=argparse.BooleanOptionalAction, default=True,
                   help="Also write the backbone-only LightVAE output (default: enabled)")
    p.add_argument("--skip-refiner", action="store_true", help="Only write the backbone-only output")


def resolve_common_arguments(p, args, prompt_name):
    if args.quant_cache_dir is not None:
        args.quant_cache_dir = args.quant_cache_dir.expanduser().resolve()
    if args.load_quant_cache is None:
        args.load_quant_cache = args.quant_cache_dir is not None
    if args.save_quant_cache is None:
        args.save_quant_cache = args.quant_cache_dir is not None
    if (args.load_quant_cache or args.save_quant_cache) and args.quant_cache_dir is None:
        p.error("--load-quant-cache and --save-quant-cache require --quant-cache-dir")
    if not -(2**63) <= args.seed < 2**64:
        p.error("--seed is outside the torch.Generator seed range")
    args.vidu_root = args.vidu_root.expanduser().resolve()
    if getattr(args, "nanovsr", None) is not None:
        args.nanovsr = args.nanovsr.expanduser().resolve()
        if not getattr(args, "overlap_pipeline", False):
            p.error("--nanovsr currently requires --overlap-pipeline")
    if args.prompt is None:
        args.prompt_file = (args.prompt_file or args.vidu_root / "assets" / prompt_name).expanduser().resolve()
    elif not args.prompt.strip():
        p.error("--prompt must contain text")
    args.model_root = args.model_root.expanduser().resolve()
    args.out_dir = args.out_dir.expanduser().resolve()


def resolve_avatar_arguments(p, args):
    resolve_common_arguments(p, args, "avatar_example_prompt.json")
    if not math.isfinite(args.duration) or args.duration < 1 or not (2 * args.duration).is_integer():
        p.error("--duration must be finite, at least 1 second, in exact 0.5 s increments")
    assets = args.vidu_root / "assets"
    args.image = (args.image or assets / "avatar_example_image.png").expanduser().resolve()
    args.audio = (args.audio or assets / "avatar_example_audio.wav").expanduser().resolve()
    return args


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_avatar_arguments(p)
    add_output_arguments(p)
    return resolve_avatar_arguments(p, p.parse_args(argv))


def t5gemma_int4_path():
    value = os.getenv("VIDU_S3_T5GEMMA_INT4")
    return Path(value).expanduser() if value else None


def check_text_weights(directory):
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from engine.text_encoder.t5gemma import _EncoderOnlyModel

    int4_directory = t5gemma_int4_path()
    if int4_directory is not None:
        directory = int4_directory
        for name in ("config.json", "encoder-int4.json", "vidu_s3_t5gemma_9b_int4.safetensors"):
            path = directory / name
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty T5Gemma INT4 file {path}")
        meta = json.loads((directory / "encoder-int4.json").read_text())
        if meta.get("format") != "vidu-t5gemma-w4a16-v1" or meta.get("group_size") != 128:
            raise ValueError(f"Unsupported T5Gemma INT4 metadata in {directory}")
        tensor_header(directory / "vidu_s3_t5gemma_9b_int4.safetensors")
        config = AutoConfig.from_pretrained(directory, local_files_only=True)
        AutoTokenizer.from_pretrained(directory, local_files_only=True)
        return config.encoder.hidden_size

    serialized = local_encoder_map(directory)
    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    config.is_encoder_decoder = False
    # Compare real parameter names without allocating 9B weights or running inference.
    with torch.device("meta"):
        expected = set(_EncoderOnlyModel(config).state_dict())
    present = {key.removeprefix("model.") for key in serialized}
    if expected != present:
        raise ValueError(f"T5Gemma encoder mismatch: missing {sorted(expected - present)[:5]}, "
                         f"unexpected {sorted(present - expected)[:5]}")
    AutoTokenizer.from_pretrained(directory, local_files_only=True)
    return config.encoder.hidden_size


def wan_checkpoint(root):
    override = os.getenv("VIDU_S3_WAN_ENCODER")
    return Path(override).expanduser() if override else root / WAN


def check_models(root, skip_refiner, *, check_transformer_shards=True, task="avatar"):
    from engine.apps.checkpoint_manifest import read_export_manifest

    audio_files = (DAC / "config.json", DAC / SINGLE, *(WAV2VEC / n for n in WAV2VEC_FILES)) if task == "avatar" else ()
    wan_path = wan_checkpoint(root)
    paths = [wan_path, root / LIGHT]
    if t5gemma_int4_path() is None:
        paths.append(root / TEXT / "config.json")
    paths.extend(root / name for name in audio_files)
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty model file {path}")
    if wan_path.suffix == ".safetensors":
        tensor_header(wan_path)
    else:
        with wan_path.open("rb") as stream:
            if stream.read(64).startswith(b"version https://git-lfs"):
                raise ValueError(f"Expected VAE weights at {wan_path}, found a Git LFS pointer")
    tensor_header(root / LIGHT)
    for name in audio_files:
        if name.suffix == ".json":
            json.loads((root / name).read_text())
        else:
            tensor_header(root / name)
    text_dim = check_text_weights(root / TEXT)
    backbone, refiner = (BACKBONE, REFINER) if task == "avatar" else (EDITING_BACKBONE, EDITING_REFINER)
    exports = [(root / backbone, "mini")]
    if not skip_refiner:
        exports.append((root / refiner, "refiner"))
    for directory, kind in exports:
        manifest = read_export_manifest(directory, task, kind)
        # The published Mini export labels this "gemm_backend", the Refiner "precision".
        if manifest.get("gemm_backend", manifest.get("precision")) != "int8":
            raise ValueError(f"Expected an INT8 export in {directory}")
        config = json.loads((directory / "config.json").read_text())
        if config["video_channels"] != 48 or (task == "avatar" and config["dac_channels"] != 64):
            raise ValueError(f"Unexpected {task} channel configuration in {directory}")
        if kind == "mini" and (config["text_dim"] != text_dim or (task == "avatar" and config["speech_channels"] != 768)):
            raise ValueError(f"Mini checkpoint conditioning dimensions disagree with the CPU encoders in {root}")
        # Cold loads validate every tensor in the upstream loader. A normal
        # warm run only needs the export descriptors, even during preflight.
        if not check_transformer_shards:
            continue
        loccraft_name = "VIDU_S3_LOCRAFT_BACKBONE" if kind == "mini" else "VIDU_S3_LOCRAFT_REFINER"
        loccraft_path = os.getenv(loccraft_name)
        if loccraft_path:
            path = Path(loccraft_path).expanduser()
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty loccraft NVFP4 file {path}")
            tensor_header(path)
            continue
        index = directory / INDEX
        if index.is_file():
            check_shards(directory, weight_map(json.loads(index.read_text())))
        else:
            tensor_header(directory / SINGLE)


def inputs(args):
    import soundfile as sf
    from engine.apps.media import frames_for_duration, resolve_resolution
    from engine.timeline import load_avatar_reference_timeline, parse_prompt_timeline
    from imageio_ffmpeg import get_ffmpeg_exe

    get_ffmpeg_exe()
    if args.avatar_size is not None:
        width, height = args.avatar_size
        if width % 32 or height % 32:
            raise ValueError("--avatar-size dimensions must be multiples of 32")
        low_hw = (height // 2, width // 2)
    else:
        low_hw = resolve_resolution(str(args.resolution), args.image)
    info = sf.info(args.audio)
    samples = round(args.duration * RATE)
    if round(info.frames * RATE / info.samplerate) < samples:
        raise ValueError(f"{args.audio} only covers {info.frames / info.samplerate:.4f} seconds")
    if args.prompt_file is None:
        raw = [{"start": 0, "end": args.duration, "prompt": args.prompt}]
    else:
        raw = args.prompt_file.read_text(encoding="utf-8")
    timeline = parse_prompt_timeline(raw, duration=args.duration)
    reference_timeline = ()
    if args.reference_timeline is not None:
        reference_timeline = load_avatar_reference_timeline(args.reference_timeline, args.duration)
    schedule = []
    segment = 0
    for chunk in range(1 + round(args.duration * 2)):
        at = max(0, chunk - 1) * 0.5
        while segment + 1 < len(timeline) and timeline[segment + 1].start <= at:
            segment += 1
        caption = timeline[segment]
        if not caption.start <= at < caption.end or not caption.prompt.strip():
            raise ValueError(f"Missing caption at body time {at}s")
        schedule.append(segment)
    return {"low_hw": low_hw, "high_hw": tuple(v * 2 for v in low_hw),
            "expected_frames": frames_for_duration(args.duration), "samples": samples,
            "schedule": schedule, "timeline": timeline, "avatar_reference_timeline": reference_timeline}


def preflight(args, *, task="avatar", read_inputs=None):
    if not (args.vidu_root / "engine/apps/validate_transformers.py").is_file():
        raise FileNotFoundError(f"Missing Vidu-S3 source under {args.vidu_root}")
    sys.path.insert(0, str(args.vidu_root))
    sys.dont_write_bytecode = True
    errors = []
    media = (args.image, args.audio, args.reference_timeline) if task == "avatar" else (args.video, *args.reference_images)
    for path in (*media, args.prompt_file):
        if path is not None and not path.is_file():
            errors.append(f"Missing input file {path}")
    packages = ["av", "imageio_ffmpeg", "engine.text_encoder", "engine.video_vae.wvae.wvae_processor", "engine.transformer"]
    if task == "avatar":
        packages.extend(("soundfile", "engine.audio_vae", "engine.wav2vec"))
    for package in packages:
        try:
            importlib.import_module(package)
        except (ImportError, OSError, RuntimeError) as exc:
            errors.append(f"import {package}: {exc}")
    try:
        data = (read_inputs or inputs)(args)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        errors.append(f"media: {exc}")
    try:
        check_models(args.model_root, args.skip_refiner, check_transformer_shards=args.check_only, task=task)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        errors.append(f"checkpoints: {exc}")
    if errors:
        raise ValueError("Preflight failed:\n  " + "\n  ".join(errors))
    return data


def elapsed_ms(start):
    return (time.perf_counter() - start) * 1000


def peak(device=0):
    import torch
    return {"peak_allocated_mib": torch.cuda.max_memory_allocated(device) / MIB,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB}


def collect_peak(stage):
    current = peak()
    for key, val in current.items():
        stage[key] = max(stage.get(key, 0), val)
    return current


@contextmanager
def stage(report, name, gpu=False):
    import torch
    record = report["stages"][name] = {"device": DEVICE if gpu else "cpu"}
    print(f"Starting {name}", flush=True)
    if gpu:
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
    start = time.perf_counter()
    try:
        yield record
    except Exception:
        report["failed_stage"] = name
        raise
    finally:
        if gpu:
            torch.cuda.synchronize(0)
            collect_peak(record)
            gc.collect()
            torch.cuda.empty_cache()
        record["wall_ms"] = elapsed_ms(start)


@contextmanager
def chunk(stage_record, index, **fields):
    import torch
    torch.cuda.synchronize(0)
    collect_peak(stage_record)  # Includes model load and work between chunk measurements.
    torch.cuda.reset_peak_memory_stats(0)
    row = {"index": index, **fields}
    stage_record.setdefault("chunks", []).append(row)
    start = time.perf_counter()
    try:
        yield row
    finally:
        torch.cuda.synchronize(0)
        row["total_ms"] = elapsed_ms(start)
        row.update(collect_peak(stage_record))
        print(json.dumps(row), flush=True)


@contextmanager
def timed(record, key, gpu=False):
    import torch
    if gpu:
        torch.cuda.synchronize(0)
    start = time.perf_counter()
    yield
    if gpu:
        torch.cuda.synchronize(0)
    record[key] = elapsed_ms(start)


@contextmanager
def releasing(model):
    try:
        yield model
    finally:
        model.release()


def check_shape(name, tensor, expected):
    if tuple(tensor.shape) != tuple(expected):
        raise ValueError(f"{name}: got {tuple(tensor.shape)}, expected {tuple(expected)}")


def encode_captions(root, prompts, device):
    """Keep only the trimmed CPU embeddings after the text encoder is released."""
    import torch
    int4_directory = t5gemma_int4_path()
    if int4_directory is not None:
        from vidu_s3_nvfp4.t5_w4a16 import T5GemmaW4A16TextEncoder as TextEncoder
        text_path = str(int4_directory)
    else:
        from engine.text_encoder import T5GemmaTextEncoder as TextEncoder
        text_path = str(root / TEXT)

    target = torch.device(device)
    captions = {}
    with torch.cuda.device(target) if target.type == "cuda" else nullcontext():
        with releasing(TextEncoder(text_path, device=device, dtype="bf16",
                                   pipeline_parallel=False, tensor_parallel=False)) as text:
            for index, prompt in prompts.items():
                hidden, mask = text.encode(prompt, return_attention_mask=True)
                tokens = int(mask[0].sum())
                captions[index] = (hidden[:, :tokens].cpu().contiguous(), mask[:, :tokens].cpu().contiguous())
                del hidden, mask
        del text
        gc.collect()
        if target.type == "cuda":
            torch.cuda.empty_cache()
    return captions


def prepare_cpu(args, data, record, *, text_device="cuda"):
    import torch
    audio_device = "cuda"
    if os.getenv("VIDU_PREPARE_ON_CPU") == "1":
        text_device = audio_device = "cpu"
    from engine.apps.media import _build_avatar_audio, load_audio, load_avatar_reference, load_image
    from engine.audio_vae import DacAudioVAE
    from engine.wav2vec import Wav2Vec2Encoder

    root = args.model_root
    data["pixels"] = load_image(args.image, *data["low_hw"])
    if not args.skip_refiner:
        data["hr_pixels"] = load_image(args.image, *data["high_hw"])
    reference_paths = dict.fromkeys(path for change in data["avatar_reference_timeline"] for path in change.images)
    data["reference_pixels"] = {path: load_avatar_reference(path, str(args.resolution)) for path in reference_paths}
    # load_audio resamples and duplicates mono. Upstream _fit_audio takes the
    # first two channels for multichannel sources. Apply it to mux audio too.
    audio = load_audio(args.audio, RATE)[:, :2, :data["samples"]].contiguous()
    check_shape("driving audio", audio, (1, 2, data["samples"]))
    data["audio"] = audio
    with timed(record, "text_load_encode_release_ms"):
        prompts = {i: data["timeline"][i].prompt for i in dict.fromkeys(data["schedule"])}
        data["captions"] = encode_captions(root, prompts, text_device)
    with timed(record, "audio_load_encode_release_ms"):
        with releasing(DacAudioVAE(str(root / DAC), device=audio_device, dtype="fp32")) as dac, releasing(
            Wav2Vec2Encoder(str(root / WAV2VEC), device=audio_device, dtype="bf16")
        ) as speech:
            features = _build_avatar_audio(audio, args.duration, dac, speech, torch.device(audio_device))
        del dac, speech
        gc.collect()
    check_shape("audio features", features, (1, 832, 8 + 25 * round(2 * args.duration)))
    if features.dtype != torch.float32 or not torch.isfinite(features).all():
        raise ValueError("Invalid DAC/wav2vec conditioning")
    data["audio_ref"], data["speech_cond"] = features.split((64, 768), dim=1)


def make_vae(root, *, light=False, feedback=False, device=DEVICE, single_frame_conv2d=None):
    import torch
    from engine.video_vae.wvae.wvae_processor import WVAEProcessor

    if os.getenv("VIDU_VAE_CUDNN_BENCHMARK") == "1":
        torch.backends.cudnn.benchmark = True
    options = dict(encoder_only=not light, parallel=False, dtype="bf16")
    if single_frame_conv2d is not None:
        options["single_frame_conv2d"] = single_frame_conv2d
    if light:
        options.update(use_light_decoder=True, studentPath=str(root / LIGHT),
                       pruning_rate=0.75, use_ema=True, decoder_only=not feedback)
    processor = WVAEProcessor(str(wan_checkpoint(root)), **options)
    # initialize() unconditionally joins NCCL and evaluates dist.get_rank() even
    # with parallel=False. Only its final model-building step is needed here.
    target = torch.device(device)
    processor.device = str(target)
    processor.model = processor._build_model(processor.dtype, target, parallel=False)
    if light and os.getenv("VIDU_VAE_FUSE_RMS_SILU") == "1":
        from vidu_s3_nvfp4.vae_fusion import fuse_vae_rms_silu
        fuse_vae_rms_silu(processor.model.model)
    if light and os.getenv("VIDU_VAE_CHANNELS_LAST") == "1":
        decoder_modules = [processor.model.model.conv2, processor.model.model.decoder]
        for module in decoder_modules:
            for parameter in module.parameters():
                if parameter.ndim == 5:
                    parameter.data = parameter.data.contiguous(memory_format=torch.channels_last_3d)
                elif parameter.ndim == 4:
                    parameter.data = parameter.data.contiguous(memory_format=torch.channels_last)
    return processor


def encode_reference(vae, image, name):
    latent = vae.encode_single_image(image.to(vae.device)).transpose(1, 2).cpu()
    h, w = image.shape[-2:]
    check_shape(name, latent, (1, 48, 1, h // 16, w // 16))
    if not latent.isfinite().all():
        raise ValueError(f"{name} contains non-finite values")
    return latent


def encode_references(args, data, *, device=DEVICE, single_frame_conv2d=None):
    with releasing(make_vae(args.model_root, device=device, single_frame_conv2d=single_frame_conv2d)) as vae:
        for pixels, name in (("pixels", "source_latent"), ("hr_pixels", "hr_reference")):
            if pixels in data:
                data[name] = encode_reference(vae, data.pop(pixels), name)
        data["reference_latents"] = {
            path: encode_reference(vae, image, path) for path, image in data.pop("reference_pixels").items()
        }


def cache_options(args):
    return dict(cache_dir=args.quant_cache_dir, load_cache=args.load_quant_cache, save_cache=args.save_quant_cache)


def cache_file_info(info):
    if info.get("cache_path"):
        return {**info, "cache_path": Path(info["cache_path"]).name}
    return info


def avatar_requests(args, data, report, *, portable_paths=False):
    from engine.transformer import ViduS3AvatarBackboneRequest

    previous = None
    reference_changes = iter(data["avatar_reference_timeline"])
    next_reference = next(reference_changes, None)
    request = ViduS3AvatarBackboneRequest(
        audio_ref=data["audio_ref"], speech_cond=data["speech_cond"], resolution=data["low_hw"],
        duration=args.duration, seed=args.seed, cache_references=True,
    )
    for index, segment in enumerate(data["schedule"]):
        hidden, mask = data["captions"][segment] if previous != segment else (None, None)
        request = replace(request, prompt=hidden, prompt_mask=mask, mode="decode" if index else "prefill",
                          cond_video_latent=None if index else data["source_latent"])
        prompt_time = max(0, index - 1) * 0.5
        reference_change = None
        while next_reference is not None and next_reference.start <= prompt_time:
            reference_change = next_reference
            next_reference = next(reference_changes, None)
        if reference_change is not None:
            references = tuple(data["reference_latents"][path] for path in reference_change.images)
            request = replace(request, references=references)
            change = {"chunk": index, "body_seconds": prompt_time, "start": reference_change.start,
                      "images": [path.name if portable_paths else str(path) for path in reference_change.images]}
            report.setdefault("reference_changes", []).append(change)
            print(json.dumps({"reference_change": change}), flush=True)
        yield segment, request
        previous = segment



def configure_backbone_kv_cache(model, frames):
    from engine.transformer.models.dense_backbone import BODY_FRAMES

    frames = model.default_kv_cache_max_frames if frames is None else frames
    chunk_frames = BODY_FRAMES
    sink_frame_num = model.sink_frame_num
    if (not 1 <= sink_frame_num < frames or (sink_frame_num - 1) % chunk_frames
            or (frames - sink_frame_num) % chunk_frames):
        raise ValueError("KV cache must retain the head plus whole chunks, with a nonempty rolling window")
    model.kv_cache_max_frames = frames
    model.sink_chunks = 1 + (sink_frame_num - 1) // chunk_frames
    model.window_chunks = (frames - sink_frame_num) // chunk_frames


def generate_backbone(args, data, record, *, report=None):
    import torch
    from vidu_s3_nvfp4.quant_backends import load_or_convert_backbone

    if report is None:
        report = record
    low = []
    h, w = data["low_hw"]
    model, info = load_or_convert_backbone(args.model_root / BACKBONE, backend=args.quant_backend, device=DEVICE,
                                           timesteps=args.timesteps, **cache_options(args))
    configure_backbone_kv_cache(model, args.kv_cache_max_frames)
    with releasing(model):
        record.update(info)
        report["timesteps"] = list(model.timesteps)
        report["backbone_convert_ms"] = info["convert_ms"]
        peak_during_load = collect_peak(record)
        report["backbone_conversion_peak_vram"] = peak_during_load if info["convert_ms"] else None
        report["backbone_steady_peak_vram"] = None
        torch.cuda.reset_peak_memory_stats(0)
        from vidu_s3_nvfp4.cuda_graph import configure_avatar_cuda_graph
        runner = configure_avatar_cuda_graph(model, getattr(args, "cuda_graph", False))
        report["cuda_graph_stats"] = runner.stats if runner else {"captures": 0, "replays": 0}
        capacity = model.sink_chunks + model.window_chunks if hasattr(model, "window_chunks") else None
        for index, (segment, request) in enumerate(avatar_requests(args, data, report)):
            with chunk(record, index, mode=request.mode, segment=segment) as row:
                counts = report["cuda_graph_stats"].copy()
                with timed(row, "backbone_ms", gpu=True):
                    latent = model.infer(request).video_latent
                if runner:
                    if runner.stats["captures"] > counts["captures"]:
                        row["cuda_graph_event"] = "capture"
                    elif runner.stats["replays"] > counts["replays"]:
                        row["cuda_graph_event"] = "replay"
                    else:
                        row["cuda_graph_event"] = "eager"
                check_shape("backbone", latent, (1, 48, 3 if index else 1, h // 16, w // 16))
                with timed(row, "offload_ms", gpu=True):
                    low.append(latent.cpu())
            if capacity is not None and index >= capacity and row.get("cuda_graph_event") != "capture":
                previous_peak = report["backbone_steady_peak_vram"] or {}
                report["backbone_steady_peak_vram"] = {
                    key: max(row[key], previous_peak.get(key, 0)) for key in ("peak_allocated_mib", "peak_reserved_mib")
                }
            if not low[-1].isfinite().all():
                raise ValueError(f"Non-finite backbone latent at chunk {index}")
            del latent
        if args.memory_mode in ("balanced", "low_vram"):
            if runner is not None:
                runner.clear()
            for block in getattr(model, "vidu_blocks", ()) or ():
                attention = getattr(block, "self_attention", None)
                if attention is not None and hasattr(attention, "_packed_static_kv"):
                    attention._packed_static_kv = None
            if hasattr(model, "reset"):
                model.reset()
            model.to("cpu")
            if hasattr(model, "device"):
                model.device = torch.device("cpu")
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    return low


def decode_chunk(vae, latent, hw, first, row, feedback=False):
    with timed(row, "vae_decode_ms", gpu=True):
        # Wan's streaming API takes [Cz,Tz,h,w] and keeps its causal cache.
        frames = vae.streaming_decode_chunk(latent[0])
    count = 1 + 4 * (latent.shape[2] - 1) if first else 4 * latent.shape[2]
    check_shape("decoded video", frames, (count, 3, *hw))
    reference = None
    if feedback:
        with timed(row, "feedback_encode_ms", gpu=True):
            reference = vae.encode_single_image(frames[-1:]).transpose(1, 2)
        check_shape("feedback", reference, (1, 48, 1, hw[0] // 16, hw[1] // 16))
    row["frames"] = count
    with timed(row, "offload_ms", gpu=True):
        host = frames.cpu()
    return host, reference


def spool(stream, frames):
    import torch

    if frames.dtype == torch.uint8:
        frames.numpy().tofile(stream)
        return
    from engine.apps.media import frames_from_video
    if not frames.isfinite().all():
        raise ValueError("Non-finite pixels from LightVAE")
    # Convert one bounded CPU chunk at a time, after stopping the GPU timers.
    frames_from_video(frames.permute(1, 0, 2, 3)).tofile(stream)


def decode_low(args, data, low, raw, record):
    with timed(record, "load_ms", gpu=True):
        vae = make_vae(args.model_root, light=True)
    with releasing(vae), raw.open("wb") as stream:
        try:
            for i, latent in enumerate(low):
                with chunk(record, i, latent_frames=latent.shape[2]) as row:
                    frames, _ = decode_chunk(vae, latent, data["low_hw"], i == 0, row)
                spool(stream, frames)
                del frames
        finally:
            vae.streaming_decode_finish()


def decode_refined(args, data, low, raw, record):
    import torch
    from engine.transformer import ViduS3AvatarRefinerRequest
    from vidu_s3_nvfp4.quant_backends import load_or_convert_refiner

    with timed(record, "vae_load_ms", gpu=True):
        vae = make_vae(args.model_root, light=True, feedback=True,
                       single_frame_conv2d=os.getenv("VIDU_VAE_SINGLE_FRAME_CONV2D") == "1")
    with releasing(vae), raw.open("wb") as stream:
        model, info = load_or_convert_refiner(args.model_root / REFINER, backend=args.refiner_quant_backend,
                                              device=DEVICE, **cache_options(args))
        record.update(info, refiner_load_ms=info["load_ms"], refiner_convert_ms=info["convert_ms"])
        model.use_cuda_graph = bool(args.refiner_cuda_graph)
        collect_peak(record)
        torch.cuda.reset_peak_memory_stats(0)
        with releasing(model):
            reference, start = data["hr_reference"], 0
            windows = [torch.cat(low[:2], dim=2), *low[2:]]
            try:
                for i, window in enumerate(windows):
                    pos = 8 + i * 25
                    request = ViduS3AvatarRefinerRequest(
                        video_latent=window, audio_ref=data["audio_ref"][..., pos:pos + 25],
                        reference_latent=reference, latent_start=start, seed=args.seed,
                    )
                    with chunk(record, i, latent_start=start, latent_frames=window.shape[2],
                               audio_start=pos, feedback_encode_ms=None) as row:
                        with timed(row, "refiner_ms", gpu=True):
                            refined = model.infer(request).video_latent
                        h, w = data["high_hw"]
                        check_shape("refiner", refined, (1, 48, window.shape[2], h // 16, w // 16))
                        frames, reference = decode_chunk(vae, refined, (h, w), i == 0, row,
                                                         feedback=i + 1 < len(windows))
                        del refined
                    spool(stream, frames)
                    del frames, request
                    start += window.shape[2]
            finally:
                vae.streaming_decode_finish()


def write_audio(path, audio, expected_frames):
    import soundfile as sf
    import torch
    lead = RATE // FPS
    # validate_transformers.save_result uses frames[1:] for quality metrics only.
    # Both MP4s retain the causal head, accompanied by exactly one silent frame.
    padded = torch.nn.functional.pad(audio, (lead, 0))
    check_shape("mux audio", padded, (1, 2, expected_frames * lead))
    sf.write(path, padded[0].T.numpy(), RATE, subtype="PCM_16")


def probe_video(path, hw, expected, *, with_audio=True):
    import av
    with av.open(str(path)) as container:
        video, = container.streams.video
        duration = Fraction(expected, FPS)
        if (video.height, video.width) != hw or video.average_rate != FPS:
            raise ValueError(f"Wrong MP4 frame size or rate at {path}")
        if len(container.streams.audio) != int(with_audio):
            raise ValueError(f"Wrong number of audio tracks at {path}")
        if with_audio:
            audio, = container.streams.audio
            if audio.codec_context.sample_rate != RATE or audio.codec_context.channels != 2:
                raise ValueError(f"Wrong MP4 audio format at {path}")
        for track in (video, *container.streams.audio):
            if track.start_time != 0 or track.duration is None or track.duration * track.time_base != duration:
                raise ValueError(f"{track.type} track timeline does not span [0, {duration}]")
        count = 0
        for frame in container.decode(video):
            if frame.pts is None or frame.pts * frame.time_base != Fraction(count, FPS):
                raise ValueError(f"Unexpected video timestamp at frame {count}")
            count += 1
        if count != expected:
            raise ValueError(f"Decoded {count} MP4 frames, expected {expected}")
    info = {"path": str(path), "width": hw[1], "height": hw[0], "frames": count, "fps": FPS,
            "duration_seconds": float(duration)}
    if with_audio:
        info.update(sample_rate=RATE, channels=2, audio_samples_per_channel=expected * RATE // FPS,
                    audio_lead_samples=RATE // FPS)
    return info


def mux(raw, wav, target, hw, expected):
    from engine.runtime.encoder import watermark_filter
    from imageio_ffmpeg import get_ffmpeg_exe
    h, w = hw
    if raw.stat().st_size != expected * h * w * 3:
        raise ValueError(f"Decoded RGB length disagrees with {expected} frames at {w}x{h}")
    temp = raw.parent / target.name
    subprocess.run([
        get_ffmpeg_exe(), "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-video_size", f"{w}x{h}", "-framerate", str(FPS), "-i", str(raw),
        *(["-i", str(wav)] if wav is not None else []), "-map", "0:v:0",
        *(["-map", "1:a:0", "-c:a", "aac"] if wav is not None else ["-an"]),
        "-vf", watermark_filter(w), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        "-t", f"{expected / FPS:.12f}",
        "-movie_timescale", str(RATE), "-movflags", "+faststart", str(temp),
    ], check=True)
    info = probe_video(temp, hw, expected, with_audio=wav is not None)
    temp.replace(target)
    info["path"] = str(target)
    return info


def stats(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    position = 0.95 * (len(values) - 1)
    floor = math.floor(position)
    p95 = values[floor] + (position - floor) * (values[math.ceil(position)] - values[floor])
    return {"n": len(values), "mean": statistics.fmean(values), "median": statistics.median(values), "p95": p95}


def percentiles(values):
    result = stats(values)
    return {"n": result["n"], "p50": result["median"], "p95": result["p95"]}


def summarize(report):
    stages = report["stages"]
    back = stages["backbone"]["chunks"]
    graph = report.get("cuda_graph", False)
    steady = [r for r in back if r.get("cuda_graph_event") == "replay"] if graph else back[2:]
    summary = {"body_chunk_ms": 500, "prefill_ms": back[0]["backbone_ms"],
               "backbone_steady_ms": stats(r["backbone_ms"] for r in steady),
               "backbone_steady_selection": ("Full-cache graph replays after capture." if graph else
                                             "Body chunks after the first clean-sink decode."),
               "serial_timing": "Matched backbone + output chunk wall times, including tensor transfers.",
               "offline_timing": "Sum of the common stages and this output path, including CPU preprocessing, "
                                 "model loads, pixel spooling, MP4 encoding and timestamp verification. "
                                 "The preflight and optional sibling output are excluded."}
    for name in report["outputs"]:
        rows = stages[name]["chunks"]
        if name == "full":
            # First-window and regular-window CUDA graphs each capture once. Last
            # window omits the feedback encode that a continuing stream would need.
            paired = [(back[i + 1], rows[i]) for i in range(2, len(rows) - 1)]
            components = ("refiner_ms", "vae_decode_ms", "feedback_encode_ms", "total_ms")
            selection = "Body windows after both graph captures, before the terminal window without feedback."
        else:
            paired = list(zip(back[2:], rows[2:], strict=True))
            components = ("vae_decode_ms", "total_ms")
            selection = "Body chunks after the head and the first body decode."
        if graph:
            paired = [(b, r) for b, r in paired if b["cuda_graph_event"] == "replay"]
            selection += " Includes only backbone replays after capture."
        serial = stats(b["total_ms"] + r["total_ms"] for b, r in paired)
        wall = sum(stages[s]["wall_ms"] for s in ("cpu", "reference_vae", "backbone", name, f"mux_{name}"))
        budget = 1000 * report["duration_body_seconds"]
        verdict = "insufficient_steady_chunks" if not paired else (
            "meets_500ms_at_p95" if serial["p95"] <= 500 else "exceeds_500ms_at_p95")
        summary[name] = {
            "steady_selection": selection,
            "steady_ms": {key: stats(r[key] for _, r in paired) for key in components},
            "serial_steady_ms": serial, "serial_compute_verdict": verdict,
            "offline_wall_ms": wall, "offline_realtime_factor": wall / budget,
            "offline_within_body_duration": wall <= budget,
        }
    return summary


def upstream_revision(vidu_root):
    revision = subprocess.run(["git", "-C", str(vidu_root), "rev-parse", "HEAD"], capture_output=True, text=True)
    return revision.stdout.strip() if revision.returncode == 0 else None


def run_overlap_pipeline(args, data, report, work):
    """Experimental overlapped streaming pipeline. Keeps the normal staged path untouched."""
    import torch
    from engine.transformer import ViduS3AvatarRefinerRequest
    from vidu_s3_nvfp4.cuda_graph import configure_avatar_cuda_graph
    from vidu_s3_nvfp4.quant_backends import load_or_convert_backbone, load_or_convert_refiner

    torch.cuda.set_device(0)
    wav, raw = work / "driving.wav", work / "frames.rgb"
    rows, cpu_futures = [], []
    with torch.inference_mode():
        with stage(report, "cpu") as record:
            prepare_cpu(args, data, record)
            write_audio(wav, data["audio"], data["expected_frames"])
        with stage(report, "reference_vae", gpu=True):
            encode_references(args, data)
        with stage(report, "overlap", gpu=True) as record:
            if os.getenv("VIDU_OVERLAP_EMPTY_CACHE") == "1":
                torch.cuda.empty_cache()
            backbone, backbone_info = load_or_convert_backbone(
                args.model_root / BACKBONE, backend=args.quant_backend, device=DEVICE,
                timesteps=args.timesteps, **cache_options(args))
            configure_backbone_kv_cache(backbone, args.kv_cache_max_frames)
            record.update({f"backbone_{k}": v for k, v in backbone_info.items() if k.endswith("ms")})
            graph_runner = configure_avatar_cuda_graph(backbone, args.cuda_graph)
            vae = make_vae(args.model_root, light=True, feedback=not args.skip_refiner,
                           single_frame_conv2d=os.getenv("VIDU_VAE_SINGLE_FRAME_CONV2D") == "1")
            refiner = None
            if not args.skip_refiner:
                refiner, refiner_info = load_or_convert_refiner(
                    args.model_root / REFINER, backend=args.refiner_quant_backend, device=DEVICE, **cache_options(args))
                record.update({f"refiner_{k}": v for k, v in refiner_info.items() if k.endswith("ms")})
                refiner.use_cuda_graph = bool(args.refiner_cuda_graph)
            nanovsr = None
            if args.nanovsr is not None:
                from vidu_s3_nvfp4.nanovsr import NanoVSR
                with timed(record, "nanovsr_load_ms", gpu=True):
                    nanovsr = NanoVSR(str(args.nanovsr))
                # Prime cuDNN algorithm selection outside the overlapped region.
                # Otherwise first-use autotuning in the output thread can invalidate
                # the backbone CUDA graph capture running concurrently.
                height, width = data["high_hw"]
                with timed(record, "nanovsr_warmup_ms", gpu=True):
                    for length in (25, 12):
                        dummy = torch.zeros((length, 3, height, width), device=DEVICE, dtype=torch.float32)
                        warmed = nanovsr.upscale2x(dummy)
                        del dummy, warmed
                    torch.cuda.synchronize(0)
            stream_backbone = (torch.cuda.current_stream(device=0) if os.getenv("VIDU_OVERLAP_DEFAULT_BACKBONE_STREAM") == "1"
                               else torch.cuda.Stream(device=0))
            stream_output = (torch.cuda.current_stream(device=0) if os.getenv("VIDU_OVERLAP_DEFAULT_OUTPUT_STREAM") == "1"
                             else torch.cuda.Stream(device=0))
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
            cpu_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            requests = list(avatar_requests(args, data, report))
            if len(requests) < 3:
                raise ValueError("overlap pipeline requires at least prefill plus two body chunks")
            low = []
            reference = data.get("hr_reference")
            pixel_stream = raw.open("wb")

            def backbone_job(index):
                def run_job():
                    if refiner is not None and hasattr(refiner, "capture_gate"):
                        refiner.capture_gate.wait()
                    with torch.inference_mode(), torch.cuda.stream(stream_backbone):
                        return backbone.infer(requests[index][1]).video_latent
                return run_job

            def spool_frames(frames, event, index):
                event.synchronize()
                if frames.dtype == torch.uint8 and frames.is_cuda:
                    frames = frames.cpu()
                if os.getenv("VIDU_OVERLAP_DEBUG_FINITE") == "1":
                    finite = torch.isfinite(frames.float())
                    if not bool(finite.all()):
                        per_frame = finite.flatten(1).all(dim=1).cpu().tolist()
                        ratio = float(finite.float().mean().item())
                        raise ValueError(f"output window {index}: non-finite LightVAE pixels, finite_ratio={ratio:.6f}, per_frame={per_frame}")
                spool(pixel_stream, frames)

            def output_job(index, ref):
                def run_job():
                    if graph_runner is not None:
                        graph_runner.capture_gate.wait()
                    with torch.inference_mode(), torch.cuda.stream(stream_output):
                        next_ref = ref
                        if refiner is None:
                            if index == 0:
                                head = vae.streaming_decode_chunk(low[0][0])
                                body = vae.streaming_decode_chunk(low[1][0])
                                decoded = torch.cat((head, body), dim=0)
                                del head, body
                            else:
                                decoded = vae.streaming_decode_chunk(low[index + 1][0])
                        else:
                            window = torch.cat(low[:2], dim=2) if index == 0 else low[index + 1]
                            if os.getenv("VIDU_OVERLAP_DEBUG_FINITE") == "1":
                                window_finite = torch.isfinite(window)
                                if not bool(window_finite.all()):
                                    per_t = window_finite.all(dim=(0, 1, 3, 4)).cpu().tolist()
                                    raise ValueError(f"output window {index}: non-finite backbone input latent, per_t={per_t}")
                            pos = 8 + index * 25
                            request = ViduS3AvatarRefinerRequest(
                                video_latent=window, audio_ref=data["audio_ref"][..., pos:pos + 25],
                                reference_latent=ref, latent_start=0 if index == 0 else 4 + (index - 1) * 3,
                                seed=args.seed)
                            refined = refiner.infer(request).video_latent
                            if os.getenv("VIDU_OVERLAP_DEBUG_FINITE") == "1":
                                refined_finite = torch.isfinite(refined.float())
                                if not bool(refined_finite.all()):
                                    per_t = refined_finite.all(dim=(0, 1, 3, 4)).cpu().tolist()
                                    ratio = float(refined_finite.float().mean().item())
                                    raise ValueError(f"output window {index}: non-finite refined latent, finite_ratio={ratio:.6f}, per_t={per_t}")
                            decoded = vae.streaming_decode_chunk(refined[0])
                            if index + 1 < len(requests) - 1:
                                next_ref = vae.encode_single_image(decoded[-1:]).transpose(1, 2)
                            del refined, request
                        if nanovsr is not None:
                            frames = nanovsr.upscale2x(decoded)
                            frames = frames.clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8)
                            frames = frames.permute(0, 2, 3, 1).contiguous()
                            del decoded
                        else:
                            frames = decoded
                        event = torch.cuda.Event()
                        event.record(torch.cuda.current_stream())
                        cpu_futures.append(cpu_pool.submit(spool_frames, frames, event, index))
                        del frames
                        return next_ref
                return run_job

            def drain_cpu_futures():
                while cpu_futures:
                    cpu_futures.pop(0).result()

            def schedule_next_caption(index):
                if graph_runner is None:
                    return
                current = requests[index][0]
                for segment, future_request in requests[index + 1:]:
                    if segment != current:
                        graph_runner.schedule_caption(future_request.prompt)
                        break

            try:
                for index in (0, 1):
                    latent = backbone_job(index)()
                    torch.cuda.synchronize(0)
                    low.append(latent)
                steps = len(requests) - 2
                for step in range(steps):
                    backbone_index = step + 2
                    start = time.perf_counter()
                    serial_output = (args.memory_mode in ("balanced", "low_vram")
                                     or (os.getenv("VIDU_OVERLAP_SERIAL_FIRST_OUTPUT") == "1" and step == 0))
                    if serial_output:
                        reference = pool.submit(output_job(step, reference)).result()
                        torch.cuda.synchronize(0)
                        latent = backbone_job(backbone_index)()
                        torch.cuda.synchronize(0)
                        low.append(latent)
                    elif backbone_index <= 7:
                        # Initial backbone/refiner captures are fragile under overlap: a thread
                        # that is already running can keep enqueueing CUDA work after a gate is
                        # checked. Serialize the capture warm-up region and drain async copies.
                        drain_cpu_futures()
                        latent = backbone_job(backbone_index)()
                        torch.cuda.synchronize(0)
                        low.append(latent)
                        reference = output_job(step, reference)()
                        torch.cuda.synchronize(0)
                    else:
                        future_backbone = pool.submit(backbone_job(backbone_index))
                        schedule_next_caption(backbone_index)
                        future_output = pool.submit(output_job(step, reference))
                        reference = future_output.result()
                        latent = future_backbone.result()
                        torch.cuda.synchronize(0)
                        low.append(latent)
                    row = {"index": step, "backbone_index": backbone_index, "window_index": step,
                           "wall_ms": elapsed_ms(start)}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                if steps < len(requests) - 1:
                    reference = output_job(steps, reference)()
                    torch.cuda.synchronize(0)
                vae.streaming_decode_finish()
                for future in cpu_futures:
                    future.result()
                pixel_stream.close()
                record["chunks"] = rows
                record["cuda_graph_stats"] = graph_runner.stats if graph_runner else {"captures": 0, "replays": 0}
            finally:
                pool.shutdown(wait=True)
                cpu_pool.shutdown(wait=True)
                if not pixel_stream.closed:
                    pixel_stream.close()
                if refiner is not None:
                    refiner.release()
                backbone.release()
                vae.release()
        output_name = "no_refiner" if args.skip_refiner else "full"
        with stage(report, f"mux_{output_name}"):
            target = args.out_dir / f"avatar_mini_{output_name}.mp4"
            base_hw = data["low_hw"] if args.skip_refiner else data["high_hw"]
            output_hw = tuple(size * 2 for size in base_hw) if args.nanovsr is not None else base_hw
            report["outputs"][output_name] = mux(raw, wav, target, output_hw, data["expected_frames"])

    steady = [row for row in rows if row["backbone_index"] >= 8] or (rows[4:] if len(rows) > 4 else rows)
    if steady:
        timing = stats(row["wall_ms"] for row in steady)
        report["summary"] = {
            "overlap_steady_ms": timing,
            "overlap_steady_selection": "Rows after warm-up/capture in the experimental overlap pipeline",
            "overlap_fps_from_mean": 12000.0 / timing["mean"],
            "overlap_realtime_factor": 500.0 / timing["mean"],
            "overlap_rows": len(rows),
        }


def run(args, data, report, work):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Avatar inference requires a CUDA device")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    report["environment"] = {
        "python": platform.python_version(), "platform": platform.platform(), "torch": str(torch.__version__),
        "cuda_build": torch.version.cuda, "device": DEVICE, "gpu": props.name,
        "sm": list(torch.cuda.get_device_capability(0)), "total_vram_mib": props.total_memory / MIB,
        "cpu_threads": torch.get_num_threads(),
        "libraries": {lib: package_version(lib) for lib in ("triton", "sageattention", "flash-attn", "transformers", "av")},
    }
    report["vidu_revision"] = upstream_revision(args.vidu_root)
    wav, raw = work / "driving.wav", work / "frames.rgb"
    with torch.inference_mode():
        with stage(report, "cpu") as record:
            prepare_cpu(args, data, record)
            write_audio(wav, data["audio"], data["expected_frames"])
        with stage(report, "reference_vae", gpu=True):
            encode_references(args, data)
        with stage(report, "backbone", gpu=True) as record:
            low = generate_backbone(args, data, record, report=report)
        variants = []
        if args.also_no_refiner or args.skip_refiner:
            variants.append(("no_refiner", decode_low, data["low_hw"]))
        if not args.skip_refiner:
            variants.append(("full", decode_refined, data["high_hw"]))
        for name, decode, hw in variants:
            with stage(report, name, gpu=True) as record:
                decode(args, data, low, raw, record)
            with stage(report, f"mux_{name}"):
                target = args.out_dir / f"avatar_mini_{name}.mp4"
                report["outputs"][name] = mux(raw, wav, target, hw, data["expected_frames"])
            report["summary"] = summarize(report)


def configure_environment():
    cache = DEFAULT_WORKSPACE / "cache"
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    for key, name in (("HF_HOME", "huggingface"), ("TRITON_CACHE_DIR", "triton"),
                      ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("CUDA_CACHE_PATH", "cuda")):
        os.environ.setdefault(key, str(cache / name))
    os.environ["HF_HUB_OFFLINE"] = "1"


def benchmark(args, data, settings, run_pipeline, *, filename="benchmark.json", prefix=".avatar-", initial=None):
    if args.check_only:
        print(json.dumps({"status": "preflight_passed", **settings}, indent=2))
        return
    with locked_root(args.out_dir), tempfile.TemporaryDirectory(dir=args.out_dir, prefix=prefix) as work:
        report = {"schema_version": 1, "status": "running", "settings": settings, **settings, "stages": {}, "outputs": {},
                  **(initial or {})}
        start = time.perf_counter()
        try:
            run_pipeline(args, data, report, Path(work))
            report["status"] = "passed"
        except BaseException as exc:
            report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            import torch
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                report["failed_path_verdict"] = "GPU out of memory before the path completed"
            raise
        finally:
            report["wall_ms"] = elapsed_ms(start)
            atomic_json(args.out_dir / filename, report)
        print(json.dumps(report["summary"], indent=2))
        print(f"Results in {args.out_dir}")


def main():
    args = arguments()
    configure_environment()
    memory_fraction = os.getenv("VIDU_CUDA_MEMORY_FRACTION")
    if memory_fraction:
        import torch
        torch.cuda.set_per_process_memory_fraction(float(memory_fraction), 0)
    if os.getenv("VIDU_FUSE_FP8_SWIGLU") == "1":
        from vidu_s3_nvfp4.fused_swiglu import install_fp8_swiglu_fusion
        install_fp8_swiglu_fusion()
    if os.getenv("VIDU_FUSE_NVFP4_SWIGLU") == "1":
        from vidu_s3_nvfp4.fused_swiglu import install_nvfp4_swiglu_fusion
        install_nvfp4_swiglu_fusion()
    data = preflight(args)
    settings = {"vidu_root": str(args.vidu_root), "model_root": str(args.model_root),
                "image": str(args.image), "audio": str(args.audio),
                "reference_timeline": str(args.reference_timeline) if args.reference_timeline is not None else None,
                "prompt_file": str(args.prompt_file) if args.prompt_file else None, "prompt": args.prompt,
                "duration_body_seconds": args.duration, "resolution": args.resolution, "seed": args.seed,
                "low_hw": data["low_hw"], "high_hw": data["high_hw"], "expected_frames": data["expected_frames"],
                "backbone_chunks": len(data["schedule"]), "also_no_refiner": args.also_no_refiner,
                "skip_refiner": args.skip_refiner, "quant_backend": args.quant_backend, "cuda_graph": args.cuda_graph,
                "refiner_quant_backend": args.refiner_quant_backend,
                "quant_cache_dir": str(args.quant_cache_dir) if args.quant_cache_dir else None,
                "load_quant_cache": args.load_quant_cache, "save_quant_cache": args.save_quant_cache,
                "timesteps": list(args.timesteps or DEFAULT_AVATAR_TIMESTEPS),
                "kv_cache_max_frames": args.kv_cache_max_frames or "default"}
    benchmark(args, data, settings, run_overlap_pipeline if args.overlap_pipeline else run, initial={
        "backbone_convert_ms": 0.0 if args.quant_backend == "int8" else None,
        "backbone_conversion_peak_vram": None, "backbone_steady_peak_vram": None,
        "cuda_graph_stats": {"captures": 0, "replays": 0},
    })


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
