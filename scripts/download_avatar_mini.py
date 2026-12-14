#!/usr/bin/env python3
"""Fetch Avatar Mini, its conditioners and optionally the Editing INT8 exports."""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import ssl
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import BaseHandler, Request, build_opener

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vidu_s3_nvfp4.models import (
    BACKBONE, DAC, EDITING_BACKBONE, EDITING_REFINER, INDEX, LIGHT, REFINER, SINGLE, TEXT, DEFAULT_WORKSPACE, WAN,
    WAV2VEC, WAV2VEC_FILES, atomic_json, check_shards, encoder_map, locked_root, tensor_header, weight_map,
)

GIB = 1024**3
BLOCK = 4 * 1024**2
NETWORK_ERRORS = (URLError, TimeoutError, ConnectionError, HTTPException, ssl.SSLError)
TOKENIZER_FILES = ("config.json", "tokenizer_config.json", "special_tokens_map.json",
                   "tokenizer.json", "tokenizer.model", "added_tokens.json", "chat_template.jinja")


def log(message):
    print(message, flush=True)


class HubAuthorization(BaseHandler):
    """Authenticate gated Hub downloads, including same-origin redirects."""

    def https_request(self, req):
        if urlsplit(req.full_url).netloc == "huggingface.co":
            token = os.environ.get("HF_TOKEN")
            if not token:
                try:
                    from huggingface_hub import get_token
                except ImportError:
                    pass
                else:
                    token = get_token()
            if token:
                # Signed cross-origin CDN redirects must never receive the Hub token.
                req.add_unredirected_header("Authorization", f"Bearer {token}")
        return req


def request(url, offset=0):
    headers = {"User-Agent": "vidu-s3-single-gpu-nvfp4/0.2", "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return build_opener(HubAuthorization()).open(Request(url, headers=headers), timeout=90)


def read_small(url):
    for attempt in range(3):
        try:
            with request(url) as response:
                return response.read()
        except NETWORK_ERRORS as exc:
            if attempt == 2 or isinstance(exc, HTTPError) and exc.code in (401, 403, 404):
                raise
            time.sleep(2**attempt)


@dataclass(frozen=True)
class RemoteFile:
    url: str
    size: int
    checksum: str
    git_blob: bool = False

    def digest(self):
        if self.git_blob:
            return hashlib.sha1(f"blob {self.size}\0".encode())
        return hashlib.sha256()

    def matches(self, path):
        if not path.is_file() or path.stat().st_size != self.size:
            return False
        digest = self.digest()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(BLOCK), b""):
                digest.update(block)
        return digest.hexdigest() == self.checksum

    def json(self):
        payload = read_small(self.url)
        digest = self.digest()
        digest.update(payload)
        if digest.hexdigest() != self.checksum or len(payload) != self.size:
            raise ValueError("Remote index failed its published checksum")
        return json.loads(payload)


def inventory(source, repo):
    files = {}
    if source == "hf":
        base = "https://huggingface.co"
        data = json.loads(read_small(f"{base}/api/models/{repo}?blobs=true"))
        for item in data["siblings"]:
            name = item["rfilename"]
            url = f"{base}/{repo}/resolve/{data['sha']}/{quote(name)}?download=true"
            lfs = item.get("lfs")
            checksum = lfs["sha256"] if lfs else item["blobId"]
            files[name] = RemoteFile(url, item["size"], checksum, git_blob=not lfs)
    else:
        api = f"https://modelscope.cn/api/v1/models/{repo}/repo"
        data = json.loads(read_small(f"{api}/files?Revision=master&Recursive=true"))
        if data.get("Code") != 200:
            raise ValueError(f"{repo}: {data.get('Message')}")
        for item in data["Data"]["Files"]:
            if item["Type"] != "blob":
                continue
            name = item["Path"]
            query = urlencode({"Revision": item["Revision"], "FilePath": name})
            files[name] = RemoteFile(f"{api}?{query}", item["Size"], item["Sha256"])
    return files


def plan_files(repo, files, *, skip_refiner=False, include_editing=False, slim=False):
    # Map local relative names to individual pinned objects. Never request a full snapshot.
    selected = {}
    t5_weights = None
    if repo == "GensPI/Vidu-S3":
        directories = [BACKBONE] if skip_refiner else [BACKBONE, REFINER]
        if include_editing:
            directories.append(EDITING_BACKBONE)
            if not skip_refiner:
                directories.append(EDITING_REFINER)
        for directory in directories:
            names = ["config.json", "export_manifest.json"]
            if not slim:
                index = files.get((directory / INDEX).as_posix())
                if index is None:
                    names.append(SINGLE)
                else:
                    names.extend(sorted(set(weight_map(index.json()).values())))
                    names.append(INDEX)  # Publish the index after all its shards.
            for name in names:
                selected[directory / name] = files[(directory / name).as_posix()]
        for path in (LIGHT, DAC / "config.json", DAC / SINGLE):
            selected[path] = files[path.as_posix()]
    elif repo.startswith("Wan-AI/"):
        selected[WAN] = files[WAN.name]
    elif repo.startswith("facebook/"):
        selected.update((WAV2VEC / name, files[name]) for name in WAV2VEC_FILES)
    else:
        if not {"config.json", "tokenizer_config.json"} <= files.keys() or not (
            {"tokenizer.json", "tokenizer.model"} & files.keys()
        ):
            raise ValueError("T5Gemma tokenizer or configuration is missing")
        if INDEX in files:
            t5_weights = encoder_map(weight_map(files[INDEX].json()))
            for name in sorted(set(t5_weights.values())):
                selected[TEXT / name] = files[name]
        else:
            # One indivisible upstream shard. Give it a shard name so the generated
            # encoder index takes precedence over Transformers' monolithic-file lookup.
            selected[TEXT / "model-00001-of-00001.safetensors"] = files[SINGLE]
            t5_weights = {}
        selected.update((TEXT / name, files[name]) for name in TOKENIZER_FILES if name in files)
    return selected, t5_weights


def transfer(remote, partial):
    offset = partial.stat().st_size if partial.exists() else 0
    if partial.is_file() and offset == remote.size:
        return
    last_log = time.monotonic()
    while True:
        with request(remote.url, offset) as response:
            stop = remote.size
            if response.status == 206:
                span = response.headers.get("Content-Range", "")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", span)
                if not match:
                    raise ValueError(f"Invalid Content-Range {span!r}")
                start, end, total = map(int, match.groups())
                if start != offset or not start <= end < total or total != remote.size:
                    raise ValueError(f"Unexpected resumed Content-Range {span!r}")
                stop = end + 1
            elif response.status == 200:
                # Some CDNs ignore Range. Never append a full response to a prefix.
                offset = 0
            else:
                raise ValueError(f"Unexpected HTTP status {response.status}")
            with partial.open("ab" if offset else "wb") as stream:
                for block in iter(lambda: response.read(BLOCK), b""):
                    if stream.tell() + len(block) > stop:
                        raise ValueError(f"Response exceeds the advertised range for {partial.name}")
                    stream.write(block)
                    if time.monotonic() - last_log >= 5:
                        log(f"  {stream.tell() / GIB:.2f}/{remote.size / GIB:.2f} GiB "
                            f"({100 * stream.tell() / remote.size:.1f}%)")
                        last_log = time.monotonic()
        offset = partial.stat().st_size
        if offset != stop:
            raise ConnectionError(f"Incomplete response at byte {offset}")
        if offset == remote.size:
            return
        # A complete bounded 206 is normal progress. Request the next range.


def download(remote, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if remote.matches(target):
        log(f"  verified {target.name}")
        return
    partial = target.with_name(f".{target.name}.{remote.checksum}.part")
    for attempt in range(4):
        if partial.exists() and partial.stat().st_size > remote.size:
            partial.unlink()
        try:
            transfer(remote, partial)
            if not remote.matches(partial):
                partial.unlink(missing_ok=True)
                raise ValueError(f"Checksum mismatch for {target.name}")
            partial.replace(target)
            return
        except (*NETWORK_ERRORS, ValueError) as exc:
            if attempt == 3 or isinstance(exc, HTTPError) and exc.code in (401, 403, 404):
                raise
            log(f"  retrying {target.name} ({exc})")
            time.sleep(2**attempt)


def materialize(root, selected, t5_weights, dry_run):
    if t5_weights is not None and not dry_run and (root / TEXT / SINGLE).exists():
        raise FileExistsError(f"{root / TEXT / SINGLE} would shadow the encoder index. Use a clean model root.")
    for path, remote in selected.items():
        log(f"  {path}  {remote.size / GIB:.3f} GiB")
        if not dry_run:
            download(remote, root / path)
    if t5_weights is not None and not dry_run:
        directory = root / TEXT
        if not t5_weights:
            name = "model-00001-of-00001.safetensors"
            t5_weights = encoder_map({key: name for key in tensor_header(directory / name)})
        total = check_shards(directory, t5_weights, encoder=True)
        atomic_json(directory / INDEX, {"metadata": {"total_size": total}, "weight_map": t5_weights})
        log(f"  indexed {len(t5_weights)} encoder tensors ({total / GIB:.3f} GiB)")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_WORKSPACE, help="Workspace containing models/")
    parser.add_argument("--model-root", type=Path, help="Set the checkpoint directory directly")
    parser.add_argument("--source", choices=("hf", "modelscope"), default="hf",
                        help="Use Hugging Face or the ModelScope mirror for mainland China")
    parser.add_argument("--skip-refiner", action="store_true", help="Omit refiner exports")
    parser.add_argument("--include-editing", action="store_true", help="Also fetch Editing Mini and its refiner")
    parser.add_argument("--skip-t5", action="store_true", help="Reuse an existing local T5Gemma encoder")
    parser.add_argument("--slim", action="store_true",
                        help="Download only support weights and diffusion metadata for use with loccraft slim weights")
    parser.add_argument("--dry-run", action="store_true", help="List files and sizes using remote metadata only")
    args = parser.parse_args(argv)
    args.model_root = (args.model_root or args.root / "models").expanduser().resolve()
    return args


def main():
    args = arguments()
    root = args.model_root
    repos = ["GensPI/Vidu-S3", "facebook/wav2vec2-base-960h"]
    if not args.slim:
        repos.insert(1, "Wan-AI/Wan2.2-TI2V-5B")
    if not args.skip_t5 and not args.slim:
        repos.append("google/t5gemma-9b-9b-prefixlm-it")
    total = 0
    with nullcontext() if args.dry_run else locked_root(root):
        for repo in repos:
            log(f"{repo} via {args.source}")
            selected, mapping = plan_files(repo, inventory(args.source, repo), skip_refiner=args.skip_refiner,
                                           include_editing=args.include_editing, slim=args.slim)
            materialize(root, selected, mapping, args.dry_run)
            size = sum(f.size for f in selected.values())
            total += size
            log(f"  {len(selected)} files, {size / GIB:.3f} GiB")
    log(f"{'Planned' if args.dry_run else 'Verified'} checkpoint payload: {total / GIB:.3f} GiB under {root}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, HTTPException) as error:
        sys.exit(f"Download failed: {error}")
