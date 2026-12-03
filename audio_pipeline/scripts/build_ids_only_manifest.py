#!/usr/bin/env python3
"""Write an IDS-ONLY manifest for the metadata-only HF verification: per row ONLY `original_sample_id` and `source_row_locator` (no transcripts, no labels, no split, no durations, no keywords).
It is derived locally from the frozen master manifest (read-only) and is never uploaded by this script. Deterministic (gzip mtime 0). usage: build_ids_only_manifest.py [MASTER.jsonl.gz] [OUT.jsonl.gz]"""
import gzip, hashlib, io, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); AP = os.path.dirname(HERE)
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(AP, "outputs/prep_v2_run1/stages/manifest/master_manifest.jsonl.gz")
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(AP, "dist", "g13-hfmeta-ids", "ids_only_manifest.jsonl.gz")
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); n = 0; buf = io.BytesIO()
with gzip.open(src, "rt", encoding="utf-8") as f, gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as g:
    for line in f:
        r = json.loads(line); g.write((json.dumps({"original_sample_id": r["original_sample_id"], "source_row_locator": r["source_row_locator"]}, sort_keys=True) + "\n").encode("utf-8")); n += 1
open(out, "wb").write(buf.getvalue()); h = hashlib.sha256(buf.getvalue()).hexdigest(); open(out + ".sha256", "w").write("%s  %s\n" % (h, os.path.basename(out)))
print(json.dumps({"rows": n, "bytes": len(buf.getvalue()), "sha256": h, "out": out, "fields": ["original_sample_id", "source_row_locator"]}))
