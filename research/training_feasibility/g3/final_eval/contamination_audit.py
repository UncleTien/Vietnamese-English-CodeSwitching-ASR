#!/usr/bin/env python3
"""Contamination check for the fetched C0/C1 audio against OUR data (pool A: the 14,043 clips behind train/validation/excluded), by identifiers and hashes ONLY (approved: sample id, video id, file hash, canonical PCM hash).
From the benchmark manifests ONLY these fields are kept: id, dataset, upstream_id, upstream_split, source (video-id part), audio_sha256, audio (path), duration. No transcript, tag, speaker or topic is read into any variable.
Also serves as the audio loading check (readability, sample rate, channels, duration, resampling). Output holds aggregates and OUR ids only.
usage: LH_PYTHON contamination_audit.py FETCH_ROOT OUT.json"""
import collections, glob, hashlib, json, os, sys
import numpy as np, soundfile as sf, soxr
HERE = os.path.dirname(os.path.abspath(__file__)); TF = os.path.dirname(os.path.dirname(HERE)); REPO = os.path.dirname(os.path.dirname(TF))
ALLOWED = ("id", "dataset", "upstream_id", "upstream_split", "source", "audio_sha256", "audio", "duration")
E = sorted(glob.glob(os.path.join(TF, "reports/kaggle_runs/g14-materialize-run2/extracted_*")))[-1]
ledger = [json.loads(l) for l in open(os.path.join(E, "audio_provenance/ledger.jsonl"))]
split = dict(l.strip().split(",") for l in list(open(os.path.join(TF, "g14/representativeness/pool_A_ids.csv")))[1:])
excluded = {r["sample_id"] for r in ledger if r["clipping_fraction"] >= 0.01}
part = lambda s: "excluded_from_export" if s in excluded else split.get(s, "unknown")
our_ids = {r["sample_id"]: part(r["sample_id"]) for r in ledger} | {r["original_sample_id"]: part(r["sample_id"]) for r in ledger}
def video_of(oid): return oid.rsplit("_", 2)[0]
our_videos = collections.defaultdict(set)
for r in ledger: our_videos[video_of(r["original_sample_id"])].add(part(r["sample_id"]))
our_pcm = {r["pcm_sha256"]: r["sample_id"] for r in ledger if r.get("pcm_sha256")}
inv = os.path.join(TF, "g14/leak_audit/our_audio_hashes_run2.jsonl"); our_files = {}
for l in open(inv):
    r = json.loads(l)
    for v in r["hashes"].values():
        if isinstance(v, str) and len(v) == 64: our_files[v] = r.get("sample_id")
assert len(ledger) == 14043 and len(our_pcm) > 14000 and len(our_files) == 42129, (len(ledger), len(our_pcm), len(our_files))
out = {"schema": "g3.contamination_audit/1", "our_side": {"clips": len(ledger), "video_ids": len(our_videos), "canonical_pcm_hashes": len(our_pcm), "file_hash_values": len(our_files), "file_hash_inventory_sha256": hashlib.sha256(open(inv, "rb").read()).hexdigest(), "scope": "pool A of CodeSwitch_OM (train 12,597 + validation 1,436 + 10 excluded)"}, "benchmark_fields_read": list(ALLOWED), "tracks": {}, "our_ids_matched": []}
for bench in ("cs_ggroup_v1", "code_switch_v1"):
    root = os.path.join(sys.argv[1], bench + "_exact" if os.path.isdir(os.path.join(sys.argv[1], bench + "_exact")) else bench); out.setdefault("audio_folders", {})[bench] = os.path.basename(root); rows = [{k: v for k, v in json.loads(l).items() if k in ALLOWED} for l in open(os.path.join(root, "manifest.jsonl"), encoding="utf-8")]
    c = collections.Counter(); sr_c = collections.Counter(); ch_c = collections.Counter(); fmt = collections.Counter(); bad = []; matches = collections.defaultdict(set); max_dur_diff = 0.0; yt = set()
    for r in rows:
        c["records"] += 1
        for key in ("id", "upstream_id"):
            if str(r.get(key)) in our_ids: matches["sample_id"].add((str(r.get(key)), our_ids[str(r.get(key))]))
        src = str(r.get("source") or "")
        if src.startswith("youtube:"):
            v = src.split(":", 1)[1]; c["video_id_assessable"] += 1; yt.add(v)
            if v in our_videos: matches["video_id"].add((v, ",".join(sorted(our_videos[v]))))
        path = os.path.join(root, r["audio"])
        try:
            raw = open(path, "rb").read(); h = hashlib.sha256(raw).hexdigest(); info = sf.info(path)
            x16, sr = sf.read(path, dtype="int16", always_2d=True); xf, _ = sf.read(path, dtype="float32", always_2d=True)
        except Exception as e:
            bad.append((r["id"], type(e).__name__)); continue
        c["file_hash_checked"] += 1; sr_c[sr] += 1; ch_c[x16.shape[1]] += 1; fmt["%s/%s" % (info.format, info.subtype)] += 1
        c["fetched_file_equals_manifest_audio_sha256"] += h == r.get("audio_sha256")
        for cand, kind in ((h, "file_hash_actual"), (r.get("audio_sha256"), "file_hash_manifest")):
            if cand in our_files: matches[kind].add((r["id"], str(our_files[cand])))
        # canonical PCM: 16 kHz mono int16. Direct integer samples when the file already is 16 kHz mono; otherwise downmix + soxr HQ + round.
        if sr == 16000 and x16.shape[1] == 1: pcm = x16[:, 0]; c["pcm_direct"] += 1
        else:
            m = xf.mean(axis=1); m = soxr.resample(m, sr, 16000, quality="HQ") if sr != 16000 else m; pcm = np.clip(np.rint(m * 32768.0), -32768, 32767).astype(np.int16); c["pcm_after_resample_or_downmix"] += 1
        ph = hashlib.sha256(np.ascontiguousarray(pcm, dtype="<i2").tobytes()).hexdigest(); c["pcm_hash_checked"] += 1
        if ph in our_pcm: matches["canonical_pcm"].add((r["id"], our_pcm[ph]))
        if r.get("duration"): max_dur_diff = max(max_dur_diff, abs(len(xf) / sr - float(r["duration"])))
    out["tracks"][bench] = {"counts": dict(c), "distinct_benchmark_video_ids": len(yt), "audio_loading": {"unreadable": bad, "sample_rates": dict(sr_c), "channels": dict(ch_c), "formats": dict(fmt), "max_abs_duration_difference_s_vs_manifest": round(max_dur_diff, 4)},
                            "matches": {k: len(matches.get(k, ())) for k in ("sample_id", "video_id", "file_hash_actual", "file_hash_manifest", "canonical_pcm")}}
    out["our_ids_matched"] += [{"track": bench, "key": k, "benchmark_key_or_id": a, "ours": b} for k, v in matches.items() for a, b in sorted(v)]
json.dump(out, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
for b, t in out["tracks"].items(): print(b, json.dumps(t["counts"]), "| matches", t["matches"], "| audio", {k: v for k, v in t["audio_loading"].items() if k != "unreadable"}, "unreadable", len(t["audio_loading"]["unreadable"]))
