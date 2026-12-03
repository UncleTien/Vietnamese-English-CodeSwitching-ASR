"""Lhotse-FORMAT manifests (recordings / supervisions / cuts, JSONL.GZ) written and validated WITHOUT the lhotse package (not installed; installing it was not
approved). Field names follow lhotse's documented JSON layout (Recording, SupervisionSegment, MonoCut). Compatibility with the real `lhotse.CutSet.from_file` is
therefore NOT VERIFIED: the first G1 execution step on a machine with lhotse must load these files and compare. Deterministic output; no timestamps."""
import gzip, json, os
from .util import atomic_write_bytes, canonical_json, sha256_file

class CutsetFormatError(ValueError): pass

def recording(sid, path, n_samples, sr=16000):
    return {"id": sid, "sources": [{"type": "file", "channels": [0], "source": path}], "sampling_rate": sr, "num_samples": int(n_samples),
            "duration": round(n_samples / sr, 6), "channel_ids": [0]}

def supervision(sid, text, dur, language="vi-en", custom=None):
    d = {"id": sid, "recording_id": sid, "start": 0.0, "duration": round(dur, 6), "channel": 0, "text": text, "language": language}
    if custom: d["custom"] = custom
    return d

def cut(rec, sup):
    return {"id": rec["id"], "start": 0.0, "duration": rec["duration"], "channel": 0, "supervisions": [sup], "recording": rec, "type": "MonoCut"}

def write_gz(path, rows):
    import io
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as g:
        for r in rows: g.write((canonical_json(r) + "\n").encode("utf-8"))
    atomic_write_bytes(path, buf.getvalue()); return sha256_file(path)

def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f: return [json.loads(l) for l in f]

def validate_cuts(rows, expected_sr=16000):
    seen = set()
    for c in rows:
        for k in ("id", "start", "duration", "channel", "supervisions", "recording", "type"):
            if k not in c: raise CutsetFormatError(f"{c.get('id')}: missing {k}")
        if c["type"] != "MonoCut": raise CutsetFormatError("only MonoCut is produced")
        if c["id"] in seen: raise CutsetFormatError("duplicate cut id " + c["id"])
        seen.add(c["id"]); r = c["recording"]
        if r["sampling_rate"] != expected_sr: raise CutsetFormatError(f"{c['id']}: sampling_rate {r['sampling_rate']}")
        if abs(r["num_samples"] / r["sampling_rate"] - r["duration"]) > 1e-5: raise CutsetFormatError(f"{c['id']}: num_samples/duration inconsistent")
        if c["start"] < 0 or c["start"] + c["duration"] > r["duration"] + 1e-6: raise CutsetFormatError(f"{c['id']}: cut outside recording")
        for s in c["supervisions"]:
            if s["recording_id"] != r["id"] or s["start"] < 0 or s["start"] + s["duration"] > r["duration"] + 1e-6: raise CutsetFormatError(f"{c['id']}: supervision outside recording")
            if not str(s.get("text", "")).strip(): raise CutsetFormatError(f"{c['id']}: empty text")
    return True

def assert_disjoint(train_rows, val_rows):
    a, b = {c["id"] for c in train_rows}, {c["id"] for c in val_rows}
    if a & b: raise CutsetFormatError(f"train/validation cut overlap: {len(a & b)}")
    return True
