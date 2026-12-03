#!/usr/bin/env python3
"""Validate raw crawl JSONL and write the deterministic gzip snapshot (sorted by dataset row index).
Usage: python3 -I build_snapshot.py RAW_JSONL
Writes outputs/cache/code_switch_OM_metadata_snapshot.jsonl.gz and outputs/snapshot_manifest.json"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I mode drops script dir
import sys, json, gzip, os, collections
from common import *

raw = sys.argv[1]
rows = {}
dups = 0
for l in open(raw, encoding="utf-8"):
    r = json.loads(l)
    if r["_row_idx"] in rows:
        dups += 1
    rows[r["_row_idx"]] = r
idx = sorted(rows)
assert idx == list(range(len(idx))), "gap in dataset row indices"
os.makedirs(os.path.dirname(SNAPSHOT), exist_ok=True)
with gzip.GzipFile(SNAPSHOT, "wb", mtime=0) as gz:
    for i in idx:
        r = rows[i]; r.pop("_offset", None)
        gz.write((json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
write_json("snapshot_manifest.json", {
    "dataset_id": CFG["dataset_id"],
    "hub_sha_expected": CFG["expected_hub_sha_at_first_access"],
    "rows": len(idx), "duplicate_page_rows_dropped": dups,
    "snapshot_file": os.path.relpath(SNAPSHOT, REPO),
    "snapshot_sha256": sha256_file(SNAPSHOT),
    "audio_included": False,
    "fields": sorted(rows[0].keys()),
    "source": "datasets-server /rows API (audio column dropped)",
})
print("rows", len(idx), "dups", dups)
