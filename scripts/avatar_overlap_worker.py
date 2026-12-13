#!/usr/bin/env python3
"""Persistent Vidu S3 Avatar overlap worker for host applications.

Protocol: one JSON object per line on stdin. Responses are JSON lines on
stdout; ``frames`` events are followed by exactly ``rgb_bytes`` raw bytes.
The worker intentionally mirrors the validated run_avatar_mini overlap path
instead of the older backbone-only streaming prototype.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import gc
import json
import math
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
import time
import wave

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vidu_s3_nvfp4.models import BACKBONE, DAC, REFINER, WAV2VEC, DEFAULT_WORKSPACE
import run_avatar_mini as bench

FPS, RATE = 24, 48_000


def send(obj):
    sys.stdout.buffer.write((json.dumps(obj, separators=(",", ":")) + "\n").encode())
    sys.stdout.buffer.flush()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vidu-root", type=Path, default=DEFAULT_WORKSPACE / "Vidu-S3")
    p.add_argument("--model-root", type=Path, default=DEFAULT_WORKSPACE / "models")
    p.add_argument("--quant-cache-dir", type=Path, default=DEFAULT_WORKSPACE / "quant_cache")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--prompt")
    p.add_argument("--prompt-file", type=Path)
    p.add_argument("--avatar-size", nargs=2, type=int, default=(384, 640), metavar=("WIDTH", "HEIGHT"))
    p.add_argument("--resolution", type=int, default=384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timesteps")
    p.add_argument("--no-cuda-graph", action="store_true")
    return p.parse_args()


def prompt_text(args):
    if args.prompt:
        return args.prompt.strip()
    path = args.prompt_file
    if path is None:
        path = args.vidu_root / "assets" / "avatar_example_prompt.json"
    text = path.read_text(encoding="utf-8").strip()
    try:
        data = json.loads(text)
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return str(data[0].get("prompt", "")).strip()
        if isinstance(data, dict):
            return str(data.get("prompt", "")).strip()
    except json.JSONDecodeError:
        pass
    return text


class OverlapWorker:
    def __init__(self, args):
        self.args = args
        bench.configure_environment()
        args.vidu_root = args.vidu_root.expanduser().resolve()
        args.model_root = args.model_root.expanduser().resolve()
        sys.path.insert(0, str(args.vidu_root))
        sys.dont_write_bytecode = True

        import torch
        self.torch = torch
        torch.cuda.set_device(0)
        self.width, self.height = args.avatar_size
        if self.width % 32 or self.height % 32:
            raise ValueError("--avatar-size dimensions must be multiples of 32")
        self.low_hw = (self.height // 2, self.width // 2)
        self.high_hw = (self.height, self.width)
        self._tmpdir = tempfile.TemporaryDirectory(prefix="avatar-overlap-worker-")

        from engine.apps.media import load_image
        from engine.audio_vae import DacAudioVAE
        from engine.wav2vec import Wav2Vec2Encoder
        from vidu_s3_nvfp4.cuda_graph import enable_avatar_cuda_graph
        from vidu_s3_nvfp4.quant_backends import load_or_convert_backbone, load_or_convert_refiner

        self.prompt = prompt_text(args)
        if not self.prompt:
            raise ValueError("worker requires a non-empty prompt")
        self.caption = bench.encode_captions(args.model_root, {0: self.prompt}, "cuda")[0]

        pixels = load_image(args.image, *self.low_hw)
        hr_pixels = load_image(args.image, *self.high_hw)
        with bench.releasing(bench.make_vae(args.model_root, device=bench.DEVICE)) as encoder:
            self.source_latent = bench.encode_reference(encoder, pixels, "source_latent")
            self.hr_reference = bench.encode_reference(encoder, hr_pixels, "hr_reference")
        del pixels, hr_pixels
        gc.collect()
        torch.cuda.empty_cache()

        self.dac = DacAudioVAE(str(args.model_root / DAC), device="cuda", dtype="fp32")
        self.speech = Wav2Vec2Encoder(str(args.model_root / WAV2VEC), device="cuda", dtype="bf16")

        timesteps = None
        if args.timesteps:
            timesteps = tuple(float(x) for x in args.timesteps.split(",") if x.strip())
        cache_options = dict(cache_dir=args.quant_cache_dir, load_cache=True, save_cache=True)
        self.backbone, self.backbone_info = load_or_convert_backbone(
            args.model_root / BACKBONE, backend="nvfp4", device=bench.DEVICE,
            timesteps=timesteps, **cache_options)
        self.graph_runner = None if args.no_cuda_graph else enable_avatar_cuda_graph(self.backbone)
        self.vae = bench.make_vae(
            args.model_root, light=True, feedback=True,
            single_frame_conv2d=os.getenv("VIDU_VAE_SINGLE_FRAME_CONV2D") == "1")
        self.refiner, self.refiner_info = load_or_convert_refiner(
            args.model_root / REFINER, backend="nvfp4", device=bench.DEVICE, **cache_options)
        torch.cuda.synchronize(0)

    def close(self):
        for obj in (self.refiner, self.backbone, self.vae, self.dac, self.speech):
            if obj is not None and hasattr(obj, "release"):
                try:
                    obj.release()
                except Exception:
                    pass
        self._tmpdir.cleanup()
        gc.collect()
        self.torch.cuda.empty_cache()

    def _silence_wav(self, duration):
        path = Path(self._tmpdir.name) / f"silence-{duration}.wav"
        frames = int(round(duration * RATE))
        with wave.open(str(path), "wb") as output:
            output.setnchannels(2)
            output.setsampwidth(2)
            output.setframerate(RATE)
            output.writeframes(bytes(frames * 4))
        return path

    def _prepare_request(self, audio_path, duration):
        if not math.isfinite(duration) or duration < 1 or not (2 * duration).is_integer():
            raise ValueError("duration must be at least 1 second in exact 0.5s increments")
        import torch
        from engine.apps.media import _build_avatar_audio, load_audio

        samples = round(duration * RATE)
        audio = load_audio(audio_path, RATE)[:, :2, :samples].contiguous()
        if audio.shape[-1] < samples:
            audio = torch.cat((audio, torch.zeros((1, 2, samples - audio.shape[-1]), dtype=audio.dtype)), dim=-1)
        bench.check_shape("driving audio", audio, (1, 2, samples))
        features = _build_avatar_audio(audio, duration, self.dac, self.speech, torch.device("cuda"))
        bench.check_shape("audio features", features, (1, 832, 8 + 25 * round(2 * duration)))
        audio_ref, speech_cond = features.split((64, 768), dim=1)
        return {
            "low_hw": self.low_hw, "high_hw": self.high_hw,
            "expected_frames": 1 + 4 * round(duration * 2) * 3,
            "samples": samples, "schedule": [0] * (1 + round(duration * 2)),
            "timeline": [], "avatar_reference_timeline": (),
            "captions": {0: self.caption}, "audio": audio,
            "audio_ref": audio_ref, "speech_cond": speech_cond,
            "source_latent": self.source_latent, "hr_reference": self.hr_reference,
            "reference_latents": {},
        }

    def render(self, request):
        import torch
        with torch.inference_mode():
            return self._render_impl(request)

    def _render_impl(self, request):
        duration = float(request.get("duration", 1.0))
        audio = request.get("audio")
        if audio:
            audio_path = Path(audio)
        else:
            audio_path = self._silence_wav(duration)
        if not audio_path.is_file():
            raise ValueError(f"missing audio file: {audio_path}")

        import torch
        from engine.transformer import ViduS3AvatarRefinerRequest
        from engine.apps.media import frames_from_video

        prep_start = time.perf_counter()
        data = self._prepare_request(audio_path, duration)
        prep_ms = (time.perf_counter() - prep_start) * 1000
        call_args = copy.copy(self.args)
        call_args.duration = duration
        report = {}
        requests = list(bench.avatar_requests(call_args, data, report))
        if len(requests) < 3:
            raise ValueError("overlap worker requires at least prefill plus two body chunks")

        started = time.perf_counter()
        first_window = None
        frame_q = queue.Queue()
        rows = []
        self.refiner.reset()
        low = []
        reference = data["hr_reference"]
        stream_backbone = torch.cuda.Stream(device=0)
        stream_output = torch.cuda.Stream(device=0)
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        cpu_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        cpu_futures = []

        def backbone_job(index):
            def run_job():
                with torch.cuda.stream(stream_backbone):
                    return self.backbone.infer(requests[index][1]).video_latent
            return run_job

        def convert_frames(frames, event):
            if self.graph_runner is not None:
                self.graph_runner.capture_gate.wait()  # Pause while a CUDA graph capture is active.
            event.synchronize()
            if frames.dtype == torch.uint8:
                arr = frames.cpu().numpy()
            else:
                arr = frames_from_video(frames.permute(1, 0, 2, 3))
            frame_q.put(arr.copy())

        def output_job(index, ref):
            def run_job():
                if self.graph_runner is not None:
                    self.graph_runner.capture_gate.wait()  # Pause while a CUDA graph capture is active.
                with torch.cuda.stream(stream_output):
                    window = torch.cat(low[:2], dim=2) if index == 0 else low[index + 1]
                    pos = 8 + index * 25
                    refine_request = ViduS3AvatarRefinerRequest(
                        video_latent=window, audio_ref=data["audio_ref"][..., pos:pos + 25],
                        reference_latent=ref, latent_start=0 if index == 0 else 4 + (index - 1) * 3,
                        seed=call_args.seed)
                    refined = self.refiner.infer(refine_request).video_latent
                    decoded = self.vae.streaming_decode_chunk(refined[0])
                    next_ref = ref
                    if index + 1 < len(requests) - 1:
                        next_ref = self.vae.encode_single_image(decoded[-1:]).transpose(1, 2)
                    event = torch.cuda.Event()
                    event.record(torch.cuda.current_stream())
                    cpu_futures.append(cpu_pool.submit(convert_frames, decoded, event))
                    del refined, decoded, refine_request
                    return next_ref
            return run_job

        writer_stop = threading.Event()
        writer_errors = []

        def writer_loop():
            nonlocal first_window
            while True:
                try:
                    arr = frame_q.get(timeout=0.1)
                except queue.Empty:
                    if writer_stop.is_set():
                        return
                    continue
                try:
                    count, height, width = arr.shape[:3]
                    payload = arr.tobytes()
                    send({"event": "frames", "count": count, "rgb_bytes": len(payload), "pcm_bytes": 0,
                          "height": height, "width": width})
                    sys.stdout.buffer.write(payload)
                    sys.stdout.buffer.flush()
                    if first_window is None:
                        first_window = time.perf_counter() - started
                except BaseException as exc:
                    writer_errors.append(exc)
                    return

        writer_thread = threading.Thread(target=writer_loop, name="avatar-frame-writer", daemon=True)
        writer_thread.start()

        try:
            prologue_start = time.perf_counter()
            for index in (0, 1):
                latent = backbone_job(index)()
                torch.cuda.synchronize(0)
                low.append(latent)
            prologue_ms = (time.perf_counter() - prologue_start) * 1000
            steps = len(requests) - 2
            quiesced = getattr(self, "_quiesce_capture", True)
            for step in range(steps):
                backbone_index = step + 2
                row_start = time.perf_counter()
                if quiesced:
                    # First render captures one CUDA graph per cache length. Capture is
                    # incompatible with ANY concurrent CUDA activity in the process, and
                    # the conversion futures enqueue their D2H copies only when they run,
                    # so a plain synchronize is not enough: drain every outstanding
                    # conversion future before the next backbone chunk starts.
                    latent = backbone_job(backbone_index)()
                    torch.cuda.synchronize(0)
                    low.append(latent)
                    with torch.inference_mode(False):
                        reference = output_job(step, reference)()
                    torch.cuda.synchronize(0)
                    for future in cpu_futures:
                        future.result()
                else:
                    future_backbone = pool.submit(backbone_job(backbone_index))
                    future_output = pool.submit(output_job(step, reference))
                    reference = future_output.result()
                    latent = future_backbone.result()
                    torch.cuda.synchronize(0)
                    low.append(latent)
                rows.append((time.perf_counter() - row_start) * 1000)
            epilogue_start = time.perf_counter()
            if steps < len(requests) - 1:
                reference = output_job(steps, reference)()
                torch.cuda.synchronize(0)
            final_output_ms = (time.perf_counter() - epilogue_start) * 1000
            finish_start = time.perf_counter()
            self.vae.streaming_decode_finish()
            vae_finish_ms = (time.perf_counter() - finish_start) * 1000
            cpu_start = time.perf_counter()
            for future in cpu_futures:
                future.result()
            cpu_wait_ms = (time.perf_counter() - cpu_start) * 1000
            writer_start = time.perf_counter()
            writer_stop.set()
            writer_thread.join()
            writer_wait_ms = (time.perf_counter() - writer_start) * 1000
            if writer_errors:
                raise RuntimeError(f"frame writer failed: {writer_errors[0]}")
            self._quiesce_capture = False  # All per-length graphs captured; overlap is safe now.
            return {"frames": data["expected_frames"], "seconds": time.perf_counter() - started,
                    "first_window_seconds": first_window or 0.0,
                    "steady_ms": sum(rows[6:]) / len(rows[6:]) if len(rows) > 6 else None,
                    "phases": {
                        "prep_ms": prep_ms, "prologue_ms": prologue_ms,
                        "rows_first6_ms": sum(rows[:6]), "rows_rest_ms": sum(rows[6:]),
                        "rows_count": len(rows), "final_output_ms": final_output_ms,
                        "vae_finish_ms": vae_finish_ms, "cpu_wait_ms": cpu_wait_ms,
                        "writer_wait_ms": writer_wait_ms,
                    },
                    "cuda_graph": self.graph_runner.stats if self.graph_runner else None}
        finally:
            writer_stop.set()
            pool.shutdown(wait=True)
            cpu_pool.shutdown(wait=True)
            if writer_thread.is_alive():
                writer_thread.join(timeout=5)
            try:
                self.vae.streaming_decode_finish()
            except Exception:
                pass
            low.clear()
            gc.collect()


def main():
    args = parse_args()
    worker = OverlapWorker(args)
    send({"event": "ready", "width": worker.width, "height": worker.height, "fps": FPS})
    try:
        for raw in sys.stdin:
            try:
                request = json.loads(raw)
            except json.JSONDecodeError as exc:
                send({"event": "error", "message": f"invalid json: {exc}"})
                continue
            if "cancel" in request:
                send({"event": "cancelled", "id": request.get("cancel")})
                continue
            request_id = request.get("id")
            try:
                result = worker.render(request)
                send({"event": "done", "id": request_id, **result})
            except BaseException as exc:
                send({"event": "error", "id": request_id, "message": str(exc),
                      "error_type": type(exc).__name__})
    finally:
        worker.close()


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        send({"event": "error", "message": str(error), "error_type": type(error).__name__})
        sys.exit(1)
