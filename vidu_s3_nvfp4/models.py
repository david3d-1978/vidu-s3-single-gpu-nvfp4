"""Local checkpoint layout shared by the downloader and the offline runner."""

from contextlib import contextmanager
import json
import os

from ._flock_compat import flock
from pathlib import Path
import re
import tempfile

DEFAULT_WORKSPACE = Path(os.environ.get("VIDU_S3_ROOT", os.environ.get("TRIAL_ROOT", "vidu-s3-workspace"))).expanduser()
TRIAL_ROOT = DEFAULT_WORKSPACE
BACKBONE = Path("avatar-mini/backbone/quantized")
REFINER = Path("refiner/avatar/quantized")
EDITING_BACKBONE = Path("editing-mini/backbone/quantized")
EDITING_REFINER = Path("refiner/editing/quantized")
LIGHT = Path("lightvae/decoder.safetensors")
DAC = Path("audio_vae")
WAN = Path("local/video_vae/Wan2.2_VAE.pth")
WAV2VEC = Path("local/wav2vec")
TEXT = Path("local/text_encoder")
WAV2VEC_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
INDEX = "model.safetensors.index.json"
SINGLE = "model.safetensors"
ENCODER_KEY = re.compile(r"^(model\.)?encoder\.")


@contextmanager
def locked_root(root):
    root.mkdir(parents=True, exist_ok=True)
    # Windows cannot open a directory handle with os.open; lock a file inside instead.
    if os.name == "nt":
        fd = os.open(root / ".lock", os.O_RDONLY | os.O_CREAT)
    else:
        fd = os.open(root, os.O_RDONLY)
    try:
        flock(fd, True)
        yield
    finally:
        os.close(fd)


def atomic_json(path, value):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def weight_map(index):
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Empty or missing safetensors weight_map")
    for key, shard in mapping.items():
        if not key or not isinstance(shard, str) or not re.fullmatch(r"[\w.-]+\.safetensors", shard):
            raise ValueError(f"Invalid index entry {key!r} -> {shard!r}")
    return mapping


def encoder_map(mapping):
    # These are serialized key names. Transformers strips its base_model_prefix,
    # "model", when loading the base encoder. Relabeling only the index breaks reads.
    selected = {k: v for k, v in mapping.items() if ENCODER_KEY.match(k)}
    if not selected:
        raise ValueError("T5Gemma checkpoint has no encoder weights")
    if len({k.startswith("model.") for k in selected}) != 1:
        raise ValueError("Inconsistent T5Gemma encoder prefixes across shards")
    return selected


def tensor_header(path):
    """Read shapes/offsets without mapping tensor data. Detect truncated downloads."""
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 100_000_000 or 8 + size >= path.stat().st_size:
            raise ValueError(f"Invalid or incomplete safetensors header in {path}")
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    if not header or max(v["data_offsets"][1] for v in header.values()) != path.stat().st_size - 8 - size:
        raise ValueError(f"Safetensors payload size mismatch in {path}")
    return header


def check_shards(directory, mapping, *, encoder=False):
    """Return the actual byte size of indexed tensors, including only selected keys."""
    total = 0
    for name in sorted(set(mapping.values())):
        tensors = tensor_header(directory / name)
        wanted = {k for k, v in mapping.items() if v == name}
        actual = {k for k in tensors if ENCODER_KEY.match(k)} if encoder else set(tensors)
        if wanted != actual:
            raise ValueError(f"{directory / name}: tensor names disagree with index")
        for key in wanted:
            start, end = tensors[key]["data_offsets"]
            total += end - start
    return total


def local_encoder_map(directory):
    index = directory / INDEX
    if index.is_file():
        if (directory / SINGLE).exists():
            raise ValueError(f"{directory / SINGLE} shadows the local encoder index in Transformers")
        mapping = weight_map(json.loads(index.read_text()))
        if encoder_map(mapping) != mapping:
            raise ValueError(f"{index} contains non-encoder keys")
        check_shards(directory, mapping, encoder=True)
        return mapping
    keys = tensor_header(directory / SINGLE)
    mapping = {k: SINGLE for k in keys}
    if encoder_map(mapping) != mapping:
        raise ValueError(f"Expected an encoder-only checkpoint in {directory}")
    return mapping
