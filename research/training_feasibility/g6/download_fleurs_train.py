"""Download pinned FLEURS vi_vn train Parquet into evaluation-only storage.

Resumable .part, hash after completion, no training path or automatic retry.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import requests

REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
REL = "parquet-data/vi_vn/train-00000-of-00001.parquet"
URL = f"https://huggingface.co/datasets/google/fleurs/resolve/{REV}/{REL}"
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "audio_pipeline/outputs/g6_fleurs_eval_only"
OUT.mkdir(parents=True, exist_ok=True)
os.chmod(OUT, 0o700)
DEST = OUT / "train.parquet"
PART = OUT / "train.parquet.part"
META = OUT / "source_info.json"

head = requests.head(URL, allow_redirects=True, timeout=60)
head.raise_for_status()
size = int(head.headers["Content-Length"])
etag = head.headers.get("x-linked-etag") or head.headers.get("etag")
if size != 2073226755:
    raise RuntimeError(f"Source size changed: {size}")
if not DEST.exists():
    start = PART.stat().st_size if PART.exists() else 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    with requests.get(URL, headers=headers, stream=True, timeout=120) as response:
        response.raise_for_status()
        if start and response.status_code != 206:
            raise RuntimeError("Server ignored Range resume; refuse to overwrite partial")
        if not start and response.status_code != 200:
            raise RuntimeError("Unexpected response for full download")
        t = time.monotonic()
        with PART.open("ab") as f:
            for chunk in response.iter_content(chunk_size=2**20):
                if chunk:
                    f.write(chunk)
                    if time.monotonic() - t >= 30:
                        f.flush()
                        print(json.dumps({"downloaded_bytes": f.tell(), "expected_bytes": size}), flush=True)
                        t = time.monotonic()
    if PART.stat().st_size != size:
        raise RuntimeError("Incomplete FLEURS train download")
    os.replace(PART, DEST)
if DEST.stat().st_size != size:
    raise RuntimeError("Downloaded file size mismatch")
h = hashlib.sha256()
with DEST.open("rb") as f:
    for chunk in iter(lambda: f.read(8*2**20), b""):
        h.update(chunk)
if etag and len(etag.strip('"')) == 64 and h.hexdigest() != etag.strip('"'):
    raise RuntimeError("Source ETag / local SHA mismatch")
info = {"dataset": "google/fleurs", "revision": REV, "config": "vi_vn", "split": "train", "source_path": REL,
        "license_from_official_card": "cc-by-4.0", "bytes": size, "sha256": h.hexdigest(), "source_etag": etag,
        "role": "evaluation_only_no_training"}
tmp = META.with_suffix(".tmp")
tmp.write_text(json.dumps(info, indent=2) + "\n")
os.replace(tmp, META)
print(json.dumps(info), flush=True)
