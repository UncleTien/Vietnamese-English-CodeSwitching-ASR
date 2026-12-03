"""Assess re-use of the 100 pre-existing WAV (batch_00000_00099.zip). Identity: matched to master records by (youtube_id, duration[, text]) via
the OLD manifest (never by row index). Provenance: only the clips whose samples were compared equal to the pinned source count as verified.
Policy default = DO NOT re-use in production (re-extract from the pinned revision); use them as regression fixtures."""
import csv, io, json, zipfile
import soundfile as sf
from .util import sha256_bytes, sha256_file

def inspect_zip(zip_path, old_manifest_zip, master_rows, verified_old_row_idx=()):
    z = zipfile.ZipFile(zip_path); out = []
    rep = {r["_row_idx"]: r for r in csv.DictReader(io.TextIOWrapper(z.open("audio_report.csv"), encoding="utf-8"))}
    ready = list(csv.DictReader(io.TextIOWrapper(z.open("ready_manifest.csv"), encoding="utf-8-sig")))
    by_vd = {}
    for m in master_rows:
        by_vd.setdefault((m["youtube_id"], round(float(m["duration_sec"]), 3)), []).append(m)
    verified = {int(i) for i in verified_old_row_idx}
    for r in ready:
        idx = int(r["_row_idx"]); name = r["audio_path"]; b = z.read(name)
        res = {"old_row_idx": idx, "zip_member": name, "wav_sha256": sha256_bytes(b), "reuse_status": None, "notes": []}
        try:
            with sf.SoundFile(io.BytesIO(b)) as f:
                res.update(sample_rate=f.samplerate, channels=f.channels, subtype=f.subtype, frames=f.frames)
        except Exception as e:
            res["reuse_status"] = "REJECTED_DECODE_ERROR"; out.append(res); continue
        if (res["sample_rate"], res["channels"], res["subtype"]) != (16000, 1, "PCM_16"):
            res["reuse_status"] = "REJECTED_FORMAT"; out.append(res); continue
        cands = by_vd.get((r["youtube_id"], round(float(r["duration_sec"]), 3)), [])
        cands = [c for c in cands if c["raw_text"] == r["text"]] or cands
        if len(cands) != 1:
            res["reuse_status"] = "REJECTED_IDENTITY_" + ("AMBIGUOUS" if cands else "NOT_FOUND"); out.append(res); continue
        m = cands[0]; res["sample_id"] = m["sample_id"]
        res["duration_matches_metadata"] = abs(res["frames"] / 16000 - m["duration_sec"]) <= 0.02
        if rep.get(r["_row_idx"], {}).get("status") != "ok": res["notes"].append("old_report_not_ok")
        if not res["duration_matches_metadata"]:
            res["reuse_status"] = "REJECTED_DURATION"
        elif idx in verified:
            res["reuse_status"] = "VERIFIED_EQUAL_TO_PINNED_SOURCE_SAMPLED"
        else:
            res["reuse_status"] = "IDENTITY_MATCHED_AUDIO_UNVERIFIED"
        out.append(res)
    return out

def reusable(results, policy="verified_only"):
    ok = {"VERIFIED_EQUAL_TO_PINNED_SOURCE_SAMPLED"} if policy == "verified_only" else {"VERIFIED_EQUAL_TO_PINNED_SOURCE_SAMPLED", "IDENTITY_MATCHED_AUDIO_UNVERIFIED"}
    return [r for r in results if r["reuse_status"] in ok]
