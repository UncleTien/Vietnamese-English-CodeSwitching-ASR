#!/usr/bin/env python3
"""Assess reuse of the 100 WAV in batch_00000_00099.zip (READ-ONLY on the ZIP; extracts to a temp dir argument).
Checks: ZIP integrity, per-WAV technical format, durations vs CURRENT metadata, metadata match via old_new_matching.csv, and
a SAMPLED sample-exact comparison against current-revision audio fetched through the Dataset Server cached asset URLs
(small FLAC, a handful of clips only). Requires: soundfile, numpy. Usage: audio_reuse_check.py TMPDIR [n_sample] [delay]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I mode drops script dir
import sys, collections, csv, hashlib, io, json, random, time, urllib.parse, urllib.request, zipfile
import numpy as np, soundfile as sf
from common import *

tmp = sys.argv[1] if len(sys.argv) > 1 else "/tmp/b100"
nsamp = int(sys.argv[2]) if len(sys.argv) > 2 else 10
delay = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
zp = os.path.join(REPO, "batch_00000_00099.zip")
zsha = sha256_file(zp)
os.makedirs(tmp, exist_ok=True)
with zipfile.ZipFile(zp) as z:
    bad = z.testzip(); names = z.namelist()
    z.extractall(tmp)
rep = list(csv.DictReader(open(os.path.join(tmp, "audio_report.csv"), encoding="utf-8")))
ready = list(csv.DictReader(open(os.path.join(tmp, "ready_manifest.csv"), encoding="utf-8-sig")))
snap = load_snapshot()
match = {int(r["old__row_idx"]): r for r in csv.DictReader(open(os.path.join(OUT, "old_new_matching.csv"), encoding="utf-8"))}
fmt = collections.Counter(); wav_rows = []; dur_diffs = []; meta_match = 0; text_same = 0; pos_stable = 0
for r in ready:
    idx = int(r["_row_idx"]); p = os.path.join(tmp, r["audio_path"])
    info = sf.info(p); data, sr = sf.read(p, dtype="int16", always_2d=True)
    key = (info.samplerate, info.channels, info.subtype, info.format)
    fmt[str(key)] += 1
    m = match.get(idx); ni = m["new_row_idx"] if m else ""
    d_new = ""
    if ni != "":
        n = snap[int(ni)]; meta_match += 1; d_new = round(len(data) / sr - n["duration"], 4); dur_diffs.append(abs(d_new))
        text_same += (n["text"] == r["text"]); pos_stable += (int(ni) == idx)
    wav_rows.append([idx, r["audio_path"], info.samplerate, info.channels, info.subtype, len(data), round(len(data) / sr, 4), m["new_id"] if m else "", d_new, sha256_file(p)])
write_csv("batch_00000_00099_wav_inventory.csv", ["_row_idx", "audio_path", "sr", "channels", "subtype", "n_samples", "duration_sec", "matched_new_id", "duration_minus_current_metadata", "sha256"], wav_rows)
status = collections.Counter(r["status"] for r in rep)
res = {
    "zip": "batch_00000_00099.zip", "zip_sha256": zsha, "zip_testzip_bad_member": bad, "members": len(names),
    "wav_files": sum(1 for n in names if n.endswith(".wav")), "audio_report_rows": len(rep), "audio_report_status": dict(status), "ready_manifest_rows": len(ready),
    "wav_format_counts": dict(fmt),
    "rows_matched_to_current_revision_by_metadata": meta_match,
    "rows_where_text_identical_to_current_text": text_same, "rows_position_stable": pos_stable,
    "abs_duration_diff_vs_current_metadata": {"max": max(dur_diffs) if dur_diffs else None, "mean": round(float(np.mean(dur_diffs)), 5) if dur_diffs else None},
}
# ---- sampled sample-exact comparison vs current audio ----
rng = random.Random(CFG["random_seed"])
pick = sorted(rng.sample(range(len(ready)), min(nsamp, len(ready))))
cmp_rows = []
for k in pick:
    r = ready[k]; idx = int(r["_row_idx"]); m = match.get(idx)
    if not m or m["new_row_idx"] == "": cmp_rows.append([idx, "no_metadata_match", ""]); continue
    ni = int(m["new_row_idx"])
    url = None
    for a in range(8):
        try:
            q = urllib.parse.urlencode(dict(dataset=CFG["dataset_id"], config="default", split="train", offset=ni, length=1))
            with urllib.request.urlopen(CFG["datasets_server_rows_url"] + "?" + q, timeout=60) as resp:
                d = json.load(resp)
            url = d["rows"][0]["row"]["audio"][0]["src"]; break
        except Exception: time.sleep(min(15 * (a + 1), 90))
    time.sleep(delay)
    if not url: cmp_rows.append([idx, "fetch_failed", ""]); continue
    try:
        with urllib.request.urlopen(url, timeout=90) as resp: raw = resp.read()
        cur, sr2 = sf.read(io.BytesIO(raw), dtype="int16", always_2d=True)
        old_a, sr1 = sf.read(os.path.join(tmp, r["audio_path"]), dtype="int16", always_2d=True)
        same_shape = cur.shape == old_a.shape and sr1 == sr2
        exact = bool(same_shape and np.array_equal(cur, old_a))
        mx = int(np.abs(cur.astype(np.int32) - old_a.astype(np.int32)).max()) if same_shape else None
        cmp_rows.append([idx, "exact_sample_equal" if exact else ("same_shape_max_abs_diff_%s" % mx if same_shape else "shape_or_sr_differs"), len(raw)])
    except Exception as e:
        cmp_rows.append([idx, "error_" + type(e).__name__, ""])
    time.sleep(delay)
res["sampled_audio_comparison"] = {"requested": len(pick), "results": cmp_rows, "n_exact": sum(1 for c in cmp_rows if c[1] == "exact_sample_equal"),
                                   "method": "decode current-revision FLAC (Dataset Server cached asset) to int16 and compare with old WAV samples; sample only"}
res["reuse_assessment"] = ("Metadata-level match + format check are VERIFIED. Audio identity is VERIFIED only for the sampled clips; the remaining clips are "
                           "UNVERIFIED. WAVs must be re-validated (checksum + sample compare or re-extract) before being used as part of a new manifest.")
write_json("audio_reuse_check.json", res)
print(json.dumps({k: v for k, v in res.items() if k != "reuse_assessment"}, ensure_ascii=False, indent=1)[:3000])
