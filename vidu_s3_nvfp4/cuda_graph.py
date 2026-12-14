"""Instance-local CUDA graph for the steady-state Vidu Avatar Mini Euler loop."""

from __future__ import annotations

import concurrent.futures
import math
import os
import threading
import time
from typing import NamedTuple
from weakref import WeakMethod, proxy

import torch
from torch import Tensor
from torch.utils._pytree import tree_flatten, tree_unflatten


class _Entry(NamedTuple):
    key: tuple
    graph: torch.cuda.CUDAGraph
    inputs: list[Tensor]
    input_positions: list[int]
    video: Tensor
    video_kv: list


class AvatarCudaGraphRunner:
    """Keep one layout resident. Replays count launches, including the first after each capture."""

    def __init__(self, model):
        self.model = proxy(model)
        self.original_infer = WeakMethod(model.infer)
        self.original_release = WeakMethod(model.release)
        self.entry: _Entry | None = None
        self.entries: dict = {}
        self._graph_pool = None
        self._external_history_layouts: dict = {}
        self.last_stream: torch.cuda.Stream | None = None
        self.enabled = True
        self.stats = {"captures": 0, "replays": 0, "caption_cache_hits": 0, "caption_cache_misses": 0,
                      "reference_cache_hits": 0, "reference_cache_misses": 0, "caption_precompute_hits": 0}
        self._caption_lock = threading.Lock()
        self._caption_executor = None
        self._caption_pending = set()
        self._caption_precomputed = {}
        self._caption_stream = None
        self._external_history_layout = None
        self.capture_gate = threading.Event()
        self.capture_gate.set()  # Open: output-side CUDA work may proceed.

    def _caption_chain(self, caption):
        from engine.transformer.modules.attention import sage_attention
        text = self.model.c_embed(caption)
        entries = []
        for block in self.model.vidu_blocks:
            attention = block.self_attention
            cs, cg, cms, cmg = block.c_modulation.unbind(0)
            cqkv = attention.c_qkv(block.norm(text) * cs).unflatten(-1, (attention.heads, 3, attention.head_dim))
            cq, ck, cv = cqkv.unbind(-2)
            cq, ck, cv = attention.c_q_layernorm(cq), attention.c_k_layernorm(ck), cv.contiguous()
            if attention.c_proj is not None:
                out = sage_attention(cq[None], ck[None], cv[None])[0]
                cx = attention.c_proj(out.flatten(1))
            if block.c_mlp is not None:
                text = text + block.norm(cx) * cg
                text = text + block.norm(block.c_mlp(block.norm(text) * cms)) * cmg
            entries.append((text, (ck, cv)))
        return tuple(entries)

    def schedule_caption(self, prompt):
        """Precompute one upcoming prompt's caption chain in a background worker."""
        if prompt is None or os.getenv("VIDU_PRECOMPUTE_CAPTION") != "1":
            return
        key = id(prompt)
        with self._caption_lock:
            if key in self._caption_pending or key in self._caption_precomputed:
                return
            if self._caption_executor is None:
                self._caption_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            self._caption_pending.add(key)
            def job():
                try:
                    model = self.model
                    source = prompt[0] if prompt.ndim == 3 and prompt.shape[0] == 1 else prompt
                    if self._caption_stream is None:
                        self._caption_stream = torch.cuda.Stream(device=model.device)
                    with torch.cuda.stream(self._caption_stream):
                        caption = source.to(model.device, model.dtype, copy=True)
                        result = self._caption_chain(caption)
                    self._caption_stream.synchronize()
                    with self._caption_lock:
                        self._caption_precomputed[key] = result
                finally:
                    with self._caption_lock:
                        self._caption_pending.discard(key)
            self._caption_executor.submit(job)

    def clear(self):
        if self.last_stream is not None:
            self.last_stream.synchronize()  # Retire all reads and output clones before freeing the pool.
        self.entry = self.last_stream = None
        self.entries = {}
        self._graph_pool = None
        self._external_history_layout = None
        self._external_history_layouts = {}

    def release(self):
        if os.getenv("VIDU_GRAPH_KEEP_ON_RELEASE") != "1":
            self.clear()
        if self._caption_executor is not None:
            self._caption_executor.shutdown(wait=True)
            self._caption_executor = None
        return self.original_release()()

    @torch.inference_mode()
    @torch.autocast("cuda", enabled=False)
    def infer(self, request):
        model = self.model
        if not self.enabled:
            return self.original_infer()(request)
        if request.mode == "prefill" and os.getenv("VIDU_GRAPH_REUSE_ACROSS_PREFILL") != "1":
            self.clear()
        # Full-cache decode always uses the graph path (unchanged stable behavior).
        # Partial-cache (fill-stage) decode only enters the multi-graph path when
        # VIDU_GRAPH_FILL=1 opts in; otherwise it stays eager exactly as before.
        full = len(model.cache) == model.sink_chunks + model.window_chunks
        fill_ok = (os.getenv("VIDU_GRAPH_FILL") == "1"
                   and 2 <= len(model.cache) < model.sink_chunks + model.window_chunks)
        if (request.mode != "decode" or model.cp_group is not None or model.device.type != "cuda"
                or not (full or fill_ok)
                or (model.sink_clean and model.chunk_index < model.sink_chunks)):
            return self.original_infer()(request)
        return self._steady_decode(request)

    def _steady_decode(self, request):
        # This checkout has a monolithic infer(), with no overridable avatar
        # denoise method. Mirror only its full-cache, single-device decode branch.
        from engine.transformer.base import ViduS3BackboneOutput
        from engine.transformer.models.dense_backbone import BODY_FRAMES, ChunkKV, temporal_rotary, video_rotary

        model = self.model
        height, width = model.grid
        channels = model.patch_embed[0].in_features
        head_dim = model.patch_embed[0].out_features // model.num_heads
        device, dtype = model.device, model.dtype
        if self.last_stream is not None:
            caller = torch.cuda.current_stream(device)
            if caller != self.last_stream:
                caller.wait_stream(self.last_stream)  # Includes the previous chunk's audio/video KV.
        chunk, cache, pending = model.chunk_index, model.cache, model.pending_i0_video_kv
        if pending is not None and chunk == model.sink_chunks + model.window_chunks:
            cache = (ChunkKV(pending, cache[0].audio), *cache[1:])
            pending = None

        # Mask compaction, optional references and all audio history processing
        # stay eager. Only their resulting tensors cross the capture boundary.
        debug_timing = os.getenv("VIDU_GRAPH_DEBUG_TIMING") == "1"
        t0 = time.perf_counter() if debug_timing else 0.0
        marks = []
        def mark(name):
            if debug_timing:
                torch.cuda.synchronize(device)
                marks.append((name, time.perf_counter()))
        caption = model.prepare_caption(request, prefill=False)
        dac, audio = model.prepare_audio(request, chunk)
        mark("request_prepare")
        if len(request.references) > 3:
            raise ValueError("Mini accepts at most three references")
        refs, grids = [], []
        for ref in request.references:
            if ref.ndim != 5 or ref.shape[:3] != (1, channels, 1):
                raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
            refs.append(ref[0, :, 0].flatten(1).T.to(device, dtype))
            grids.append(tuple(ref.shape[2:]))
        ref_rope = video_rotary(grids, 0, head_dim, device, mode="exp2", pinned=True) if refs else None
        ids = torch.tensor([i for i, grid in enumerate(grids, 1) for _ in range(math.prod(grid))],
                           device=device, dtype=torch.long)
        mark("reference_inputs")
        history_frames = sum(len(part.video[0].key) for part in cache) // (height * width)
        history_audio = sum(len(part.audio[0].key) for part in cache)
        history_rope = video_rotary([(history_frames, height, width)], 0, head_dim, device, mode="exp2")
        video_rope = video_rotary([(BODY_FRAMES, height, width)], history_frames, head_dim, device, mode="exp2")
        audio_opts = dict(mode="exp2", interpolation=model.rope_interpolate_factor)
        audio_rope = temporal_rotary(history_audio, len(dac), head_dim // 4, device, **audio_opts)
        audio_history = temporal_rotary(0, history_audio, head_dim // 4, device, **audio_opts)
        mark("rope")
        text, audio = model.c_embed(caption), model.a_embed(audio)
        use_reference_cache = os.getenv("VIDU_CACHE_REFERENCE") == "1" and bool(refs)
        reference_cache = getattr(self, "_reference_condition_cache", None)
        reference_valid = (use_reference_cache and reference_cache is not None
                           and len(reference_cache[0]) == len(request.references)
                           and all(a is b for a, b in zip(reference_cache[0], request.references)))
        if reference_valid:
            reference, cached_references = reference_cache[1], reference_cache[2]
        else:
            reference = model.patch_embed(torch.cat(refs)) if refs else None
            cached_references = None
        built_references = [] if use_reference_cache and cached_references is None and reference is not None else None
        initial_reference = reference
        if use_reference_cache:
            self.stats["reference_cache_hits" if cached_references is not None else "reference_cache_misses"] += 1
        mark("embeddings")
        use_caption_cache = os.getenv("VIDU_CACHE_CAPTION") == "1"
        if use_caption_cache and request.prompt is not None:
            with self._caption_lock:
                precomputed = self._caption_precomputed.pop(id(request.prompt), None)
            if precomputed is not None:
                self._caption_condition_cache = (caption, precomputed)
                self.stats["caption_precompute_hits"] += 1
        caption_cache = getattr(self, "_caption_condition_cache", None)
        if not use_caption_cache or caption_cache is None or caption_cache[0] is not caption:
            caption_cache = (caption, None)
        cached_captions = caption_cache[1]
        if use_caption_cache:
            self.stats["caption_cache_hits" if cached_captions is not None else "caption_cache_misses"] += 1
        built_captions = [] if cached_captions is None else None
        conditions, new_audio = [], []
        for i, block in enumerate(model.vidu_blocks):
            cached = None if cached_captions is None else cached_captions[i]
            ref_cached = None if cached_references is None else cached_references[i]
            text, audio, reference, condition, raw_audio = block.prepare_conditions(
                text, audio, reference, [part.audio[i] for part in cache],
                audio_rope, audio_history, ref_rope, ids, (len(caption),), cached, ref_cached,
            )
            if built_captions is not None:
                built_captions.append((text, (condition.caption.key, condition.caption.value)))
            if built_references is not None:
                built_references.append((reference, (condition.reference.key, condition.reference.value)))
            conditions.append(condition)
            new_audio.append(raw_audio)
        if use_caption_cache:
            self._caption_condition_cache = (caption, cached_captions if built_captions is None else tuple(built_captions))
        if use_reference_cache and reference is not None:
            self._reference_condition_cache = (tuple(request.references), initial_reference,
                                               cached_references if built_references is None else tuple(built_references))

        if os.getenv("VIDU_PAD_CAPTION_GRAPH") == "1":
            valid = len(caption)
            bucket = int(os.getenv("VIDU_CAPTION_GRAPH_BUCKET", "64"))
            target = math.ceil(valid / bucket) * bucket
            fixed_target = int(os.getenv("VIDU_CAPTION_GRAPH_TARGET", "0"))
            if fixed_target:
                target = max(fixed_target, target)
            video_tokens = BODY_FRAMES * height * width
            history_tokens = sum(len(part.video[0].key) for part in cache)
            first = conditions[0]
            reference_tokens = len(first.reference.key) if first.reference is not None else 0
            audio_tokens = len(first.audio.key)
            base_tokens = reference_tokens + history_tokens + video_tokens + audio_tokens
            total_tokens = base_tokens + target
            caption_mask = torch.ones((1, 1, 1, total_tokens), device=device, dtype=torch.bool)
            if valid < target:
                caption_mask[..., base_tokens + valid:] = False
            padded_conditions = []
            for condition in conditions:
                ck, cv = condition.caption
                if valid < target:
                    pad_shape = (target - valid, *ck.shape[1:])
                    ck = torch.cat((ck, ck.new_zeros(pad_shape)))
                    cv = torch.cat((cv, cv.new_zeros(pad_shape)))
                padded_conditions.append(condition._replace(caption=type(condition.caption)(ck, cv),
                                                            caption_mask=caption_mask))
            conditions = padded_conditions

        mark("layer_prepare")
        # Advance the upstream CPU RNG exactly once and commit it with the chunk.
        generator = model.generator.clone_state()
        noise = torch.randn((BODY_FRAMES * height * width, channels), generator=generator,
                            dtype=torch.float32, device="cpu").to(device, dtype).float()
        if debug_timing:
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
        video, new_video = self._run_loop(noise, conditions, cache, video_rope, history_rope)
        if debug_timing:
            torch.cuda.synchronize(device)
            t2 = time.perf_counter()
            parts = []
            last = t0
            for name, stamp in marks:
                parts.append(f"{name}={(stamp - last) * 1000:.2f}")
                last = stamp
            parts.append(f"noise={(t1 - last) * 1000:.2f}")
            print(f"[graph-timing] chunk={chunk} eager_prepare_ms={(t1 - t0) * 1000:.3f} run_loop_ms={(t2 - t1) * 1000:.3f} " + " ".join(parts), flush=True)
        cache = (*cache, ChunkKV(new_video, new_audio))
        model.cache = cache[:model.sink_chunks] + cache[-model.window_chunks:]
        model.chunk_index, model.pending_i0_video_kv = chunk + 1, pending
        model.prompt, model.generator = caption, generator
        latent = video.reshape(BODY_FRAMES, height, width, channels).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        return ViduS3BackboneOutput(latent, dac.T.unsqueeze(0).contiguous())

    def _denoise(self, video, conditions, cache, video_rope, history_rope):
        model = self.model
        for step in range(len(model.timesteps) - 1, 0, -1):
            s, t = model.timesteps[step - 1], model.timesteps[step]
            velocity, current = model(video.to(model.dtype), step, conditions, cache, video_rope, history_rope,
                                      write=step == 1)
            video = video + velocity * (s - t)
        return video.to(model.dtype), current

    def _run_loop(self, noise, conditions, cache, video_rope, history_rope):
        leaves, spec = tree_flatten((noise, conditions, cache, video_rope, history_rope))
        tensors = [t for t in leaves if isinstance(t, Tensor)]
        # Static buffers are contiguous. A different source stride only changes
        # copy_, while different optional fields, RoPE widths or Euler constants change the graph.
        layout = tuple((t.shape, t.dtype, t.device) if isinstance(t, Tensor) else t for t in leaves)
        key = (self.model.grid, len(cache), tuple(self.model.timesteps), spec, layout)
        use_external_history = (os.getenv("VIDU_PACK_STATIC_KV") == "1"
                                and os.getenv("VIDU_PACK_EXTERNAL_HISTORY") == "1")
        cache_tensor_ids = set()
        if use_external_history:
            cache_leaves, _ = tree_flatten(cache)
            cache_tensor_ids = {id(t) for t in cache_leaves if isinstance(t, Tensor)}

        def copy_external_history():
            layouts = self._external_history_layouts.get(len(cache))
            for i, block in enumerate(self.model.vidu_blocks):
                layout = None if layouts is None else layouts[i]
                block.self_attention.copy_packed_history(
                    [part.video[i] for part in cache], history_rope, layout=layout,
                )

        cache_len = len(cache)
        with torch.cuda.device(noise.device):
            caller = torch.cuda.current_stream()
            entry = self.entries.get(cache_len)
            if entry is not None and entry.key != key:
                if os.getenv("VIDU_GRAPH_DEBUG_KEY") == "1":
                    old = entry.key
                    layout_diffs = [(i, a, b) for i, (a, b) in enumerate(zip(old[4], key[4])) if a != b]
                    print(f"[graph-key] len={cache_len} grid_same={old[0] == key[0]} len_same={old[1] == key[1]} "
                          f"ts_same={old[2] == key[2]} spec_same={old[3] == key[3]} "
                          f"layout_diffs={len(layout_diffs)} first={layout_diffs[:6]}", flush=True)
                entry = None
            if entry is None or entry.key != key:
                # Close the capture gate so output-pipeline threads stop starting CUDA
                # work, then drain whatever is already in flight. Capture is incompatible
                # with any concurrent CUDA activity in the process.
                self.capture_gate.clear()
                try:
                    torch.cuda.synchronize(noise.device)
                except Exception:
                    self.capture_gate.set()
                    raise
                static = []
                input_positions = []
                for position, tensor in enumerate(leaves):
                    if not isinstance(tensor, Tensor):
                        static.append(tensor)
                    elif use_external_history and id(tensor) in cache_tensor_ids:
                        # Cache tensors are metadata-only inside the external-history
                        # graph. Their contents are written directly into packed KV.
                        static.append(tensor)
                    else:
                        static.append(tensor.clone(memory_format=torch.contiguous_format))
                        input_positions.append(position)
                args = tree_unflatten(static, spec)
                side = torch.cuda.Stream(device=noise.device)
                side.wait_stream(caller)
                # The first layout needs a full prime for lazy kernel/library initialization.
                # Later prompt-length layouts usually reuse the same kernels and workspaces;
                # optionally skip that extra denoise pass because it dominates recapture cost.
                skip_reprime = (os.getenv("VIDU_GRAPH_SKIP_REPRIME") == "1"
                                and self.stats["captures"] > 0 and not use_external_history)
                if not skip_reprime:
                    if use_external_history:
                        from engine.transformer.modules.dense import set_external_history_copy
                        previous = set_external_history_copy(False)
                        try:
                            with torch.cuda.stream(side):
                                self._denoise(*args)  # Prime and populate packed history once.
                        finally:
                            set_external_history_copy(previous)
                    else:
                        with torch.cuda.stream(side):
                            self._denoise(*args)  # Prime Triton, native GEMM and SageAttention for this layout.
                    caller.wait_stream(side)
                elif use_external_history:
                    copy_external_history()
                graph = torch.cuda.CUDAGraph()
                graph_kwargs = {"stream": side, "capture_error_mode": "relaxed"}
                if self._graph_pool is not None and os.getenv("VIDU_GRAPH_SHARE_POOL", "0") == "1":
                    # Pool sharing is opt-in: capturing multiple graphs into one pool can
                    # crash the capture on some driver/runtime combinations.
                    graph_kwargs["pool"] = self._graph_pool
                if use_external_history:
                    from engine.transformer.modules.dense import set_external_history_copy
                    previous = set_external_history_copy(True)
                    try:
                        with torch.cuda.graph(graph, **graph_kwargs):
                            video, current = self._denoise(*args)
                    finally:
                        set_external_history_copy(previous)
                else:
                    with torch.cuda.graph(graph, **graph_kwargs):
                        video, current = self._denoise(*args)
                if self._graph_pool is None:
                    self._graph_pool = graph.pool()
                entry = _Entry(key, graph, [static[pos] for pos in input_positions],
                               input_positions, video, current)
                self.entries[cache_len] = entry
                self.entry = entry
                if use_external_history:
                    layouts = []
                    for block in self.model.vidu_blocks:
                        packed = getattr(block.self_attention, "_packed_static_kv", None)
                        layouts.append(
                            None if packed is None else (packed.get("reference_tokens", 0), packed.get("history_tokens"))
                        )
                    self._external_history_layouts[cache_len] = layouts
                    self._external_history_layout = layouts
                self.stats["captures"] += 1
                self.capture_gate.set()  # Capture done; output pipeline may resume.
            else:
                for position, dst in zip(entry.input_positions, entry.inputs, strict=True):
                    dst.copy_(leaves[position])

            if use_external_history:
                copy_external_history()
            entry.graph.replay()  # Capture records work. The first chunk also needs a launch.
            self.last_stream = caller
            self.stats["replays"] += 1
            return entry.video.clone(), [type(kv)(kv.key.clone(), kv.value.clone()) for kv in entry.video_kv]


def enable_avatar_cuda_graph(model) -> AvatarCudaGraphRunner:
    """Install on this avatar instance's normal infer/release entry points. Idempotent."""
    if model.task != "avatar":
        raise ValueError("Avatar CUDA graphs require an avatar backbone")
    runner = getattr(model, "avatar_cuda_graph_runner", None)
    if runner is None:
        runner = AvatarCudaGraphRunner(model)
        model.avatar_cuda_graph_runner = runner
        model.infer, model.release = runner.infer, runner.release
    return runner


def configure_avatar_cuda_graph(model, enabled):
    runner = getattr(model, "avatar_cuda_graph_runner", None)
    if not enabled:
        if runner is not None:
            runner.enabled = False
            runner.clear()
        return None
    runner = enable_avatar_cuda_graph(model)
    runner.enabled = True
    return runner
