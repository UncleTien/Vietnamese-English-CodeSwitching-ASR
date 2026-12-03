"""Resumable, verified parallel HTTP Range download of pinned FLEURS train.

Every completed chunk is length/Content-Range checked; final SHA must match
the source's 64-hex ETag before the evaluation-only artifact is accepted.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import time
from pathlib import Path
import sys

import requests

sys.path[:0] = [str(Path(__file__).resolve().parent / "extractor"),
                str(Path(__file__).resolve().parents[3] / "audio_pipeline/src")]
from exact_range import MeteredExactRangeSource
from fleurs_source_pin import source_pin_from_head

REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
REL = "parquet-data/vi_vn/train-00000-of-00001.parquet"
URL = f"https://huggingface.co/datasets/google/fleurs/resolve/{REV}/{REL}"
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "audio_pipeline/outputs/g6_fleurs_eval_only"
PARTS = OUT / "ranges"
DEST = OUT / "train.parquet"
CHUNK = 8*2**20
WORKERS = 2
OUT.mkdir(parents=True, exist_ok=True)
PARTS.mkdir(exist_ok=True)
os.chmod(OUT, 0o700)
os.chmod(PARTS, 0o700)

head = requests.head(URL, allow_redirects=False, timeout=60)
head.raise_for_status()
size, etag = source_pin_from_head(head.status_code, head.headers)
total = math.ceil(size/CHUNK)
checkpoint_path = Path(__file__).resolve().parent / "G6_fleurs_partial_checkpoint.json"
checkpoint = json.loads(checkpoint_path.read_text())
if checkpoint["dataset_revision"] != REV or checkpoint["expected_range_chunks"] != total:
    raise RuntimeError("FLEURS frozen checkpoint revision/count mismatch")
committed_hashes = checkpoint["range_chunk_hashes"]
for name, expected_hash in committed_hashes.items():
    path = PARTS / name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise RuntimeError(f"Frozen FLEURS chunk changed: {name}")


def fetch(i):
    a, b = i*CHUNK, min(size, (i+1)*CHUNK)-1
    target = PARTS / f"{i:04d}.bin"
    if target.exists():
        known = committed_hashes.get(target.name)
        sidecar = target.with_suffix(".sha256")
        if known is None and sidecar.is_file():
            known = sidecar.read_text().strip()
        if known and target.stat().st_size == b-a+1 and hashlib.sha256(target.read_bytes()).hexdigest() == known:
            return 0
        raise RuntimeError(f"Unverified or changed completed range {i}")
    source = MeteredExactRangeSource(URL, max_bytes=12*2**20, max_requests=16)
    body = source.read_range(a, b+1)
    if source.size() != size or len(body) != b-a+1:
        raise RuntimeError(f"FLEURS source size or chunk length changed: {i}")
    temp = target.with_suffix(".part")
    sidecar = target.with_suffix(".sha256")
    side_tmp = sidecar.with_suffix(".sha256.part")
    try:
        temp.write_bytes(body)
        digest = hashlib.sha256(body).hexdigest()
        os.replace(temp, target)
        side_tmp.write_text(digest + "\n")
        os.replace(side_tmp, sidecar)
    finally:
        temp.unlink(missing_ok=True)
        side_tmp.unlink(missing_ok=True)
    return b-a+1


if not DEST.exists():
    count = 0
    bytes_this_run = 0
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        next_i = 0
        pending = {}
        while next_i < min(WORKERS, total):
            pending[pool.submit(fetch, next_i)] = next_i
            next_i += 1
        try:
            while pending:
                done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    i = pending.pop(future)
                    n = future.result()  # failure stops new submissions
                    count += 1
                    bytes_this_run += n
                    if count % 16 == 0 or count == total:
                        print(json.dumps({"range_chunks_checked": count, "total": total,
                                          "bytes_this_run": bytes_this_run,
                                          "elapsed_sec": round(time.monotonic()-start, 1)}), flush=True)
                    if next_i < total:
                        pending[pool.submit(fetch, next_i)] = next_i
                        next_i += 1
        except BaseException:
            for future in pending:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    assembling = OUT / "train.parquet.assembling"
    h = hashlib.sha256()
    with assembling.open("wb") as output:
        for i in range(total):
            with (PARTS / f"{i:04d}.bin").open("rb") as f:
                for block in iter(lambda: f.read(2**20), b""):
                    output.write(block)
                    h.update(block)
    if assembling.stat().st_size != size or h.hexdigest() != etag:
        raise RuntimeError("Assembled FLEURS SHA/length mismatch")
    os.replace(assembling, DEST)
else:
    h = hashlib.sha256()
    with DEST.open("rb") as f:
        for block in iter(lambda: f.read(8*2**20), b""):
            h.update(block)
    if DEST.stat().st_size != size or h.hexdigest() != etag:
        raise RuntimeError("Existing FLEURS file SHA/length mismatch")
info = {"dataset": "google/fleurs", "revision": REV, "config": "vi_vn", "split": "train", "source_path": REL,
        "license_from_official_card": "cc-by-4.0", "bytes": size, "sha256": etag, "source_etag": etag,
        "role": "evaluation_only_no_training", "range_chunks": total}
tmp = OUT / "source_info.json.tmp"
tmp.write_text(json.dumps(info, indent=2)+"\n")
os.replace(tmp, OUT / "source_info.json")
print(json.dumps({"status": "VERIFIED_DOWNLOAD", **info}), flush=True)
