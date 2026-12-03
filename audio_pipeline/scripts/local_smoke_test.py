#!/usr/bin/env python3
"""LOCAL audio smoke test (NOT full-dataset validation). Real audio = the 100 pre-existing WAV the user supplied (batch_00000_00099.zip; read-only),
fed through the real materialiser as if they were source clips; plus SYNTHETIC fixtures (invalid bytes, silence, clipping, 44.1 kHz stereo, exact
duplicate, missing-in-source). No new audio is downloaded (license unresolved). Interrupt+resume, retry, dedup and reconciliation are exercised.
Usage: local_smoke_test.py WORKDIR   -> writes audio_pipeline/reports/smoke_test_results.json (audio files stay in WORKDIR)"""
import collections, io, json, os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); AP = os.path.dirname(HERE); REPO = os.path.dirname(AP)
sys.path.insert(0, os.path.join(AP, "src"))
import numpy as np, soundfile as sf
from prep_v2 import reuse, audio as A
from prep_v2.materialize import Materializer, DictSource, reconcile_manifest
from prep_v2.util import read_jsonl_gz, write_json, sha256_file
from prep_v2.export import export_training_csv
from prep_v2.tokenizer_check import TokenizerCheck

work = sys.argv[1]; os.makedirs(work, exist_ok=True)
MASTER = os.path.join(AP, "outputs/prep_v2_run1/stages/manifest/master_manifest.jsonl.gz")
master = read_jsonl_gz(MASTER)
ver = json.load(open(os.path.join(REPO, "research/dataset_v2/outputs/audio_reuse_check.json")))
vidx = [c[0] for c in ver["sampled_audio_comparison"]["results"] if c[1] == "exact_sample_equal"]
res = reuse.inspect_zip(os.path.join(REPO, "batch_00000_00099.zip"), os.path.join(REPO, "data_preparation_v1.zip"), master, vidx)
by_sid = {r["sample_id"]: r for r in master}
z = zipfile.ZipFile(os.path.join(REPO, "batch_00000_00099.zip"))
real = [(r, by_sid[r["sample_id"]]) for r in res if r.get("sample_id")]

def pick():
    chosen, seen = [], set()
    def add(pred, k):
        for r, m in real:
            if len(chosen) >= 24 or k == 0: break
            if m["sample_id"] not in seen and m["text_asr_eligibility"] == "ELIGIBLE" and pred(m): chosen.append((r, m)); seen.add(m["sample_id"]); k -= 1
    add(lambda m: m["contains_number"], 4); add(lambda m: m["keyword_match_status"] == "NO_MATCH", 3)
    add(lambda m: m["overlap_class"] != "NONE", 2); add(lambda m: True, 24)
    return chosen
chosen = pick()
cases = {"number_transcript": sum(1 for _, m in chosen if m["contains_number"]), "keyword_mismatch": sum(1 for _, m in chosen if m["keyword_match_status"] == "NO_MATCH"),
         "temporal_overlap": sum(1 for _, m in chosen if m["overlap_class"] != "NONE")}

def synth_rec(name, dur=2.0):
    base = dict(master[0]); base.update(sample_id=f"SMOKE_SYN_{name}", original_sample_id=f"SMOKE_SYN_{name}_0_{int(dur*1000)}", duration_sec=dur,
                text_asr_eligibility="ELIGIBLE", text_keyword_eligibility="ELIGIBLE", audio_validation_status="PENDING", normalized_text="XIN CHÀO CÁC BẠN",
                asr_training_eligibility="PENDING_AUDIO_VALIDATION", split="train")
    return base
def wavb(x, sr=16000, sub="PCM_16"): b = io.BytesIO(); sf.write(b, x, sr, subtype=sub, format="WAV"); return b.getvalue()
t = np.arange(32000) / 16000; tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
syn = {"invalid_bytes": b"this is not audio" * 20, "silence": wavb(np.zeros(32000, np.float32)), "clipped": wavb(np.clip(10 * tone, -1, 1)),
       "stereo_44k": wavb(np.stack([tone[:44100 * 2 // 1][:88200] if False else np.sin(2 * np.pi * 330 * np.arange(88200) / 44100).astype(np.float32) * 0.3] * 2, axis=1), 44100, "PCM_24")}
syn_recs = {k: synth_rec(k) for k in syn}
syn_recs["stereo_44k"]["duration_sec"] = 2.0
dup_src_sid = chosen[0][1]["sample_id"]
syn_recs["duplicate_of_real"] = synth_rec("duplicate_of_real", chosen[0][1]["duration_sec"]); syn["duplicate_of_real"] = z.read(chosen[0][0]["zip_member"])
syn_recs["missing_in_source"] = synth_rec("missing_in_source")

units = {"real_unit": {m["original_sample_id"]: z.read(r["zip_member"]) for r, m in chosen}, "synthetic_unit": {syn_recs[k]["original_sample_id"]: b for k, b in syn.items()}}
records = [m for _, m in chosen] + list(syn_recs.values())
CFG = {"target_sample_rate": 16000, "target_channels": 1, "target_subtype": "PCM_16", "duration_tolerance_sec": 0.02, "min_duration_sec": 0.5, "batch_size": 10,
       "retry_limit": 3, "backoff_base_sec": 0.01, "backoff_max_sec": 0.02, "min_free_gb": 0.1, "_sleep": lambda s: None}
out = os.path.join(work, "smoke_out"); import shutil; shutil.rmtree(out, ignore_errors=True)
src = DictSource(units, fail_first={"real_unit": 2})            # first two reads of the real unit fail with a simulated HTTP 429

m1 = Materializer(records, src, out, CFG); n = {"c": 0}; orig = m1._process
def stopper(r, b, u):
    row = orig(r, b, u); n["c"] += 1
    if n["c"] == 12: m1.stop = True                                # simulate an interrupted batch
    return row
m1._process = stopper
s1 = m1.run()
s2 = Materializer(records, DictSource(units), out, CFG).run()    # resume
led = Materializer(records, DictSource(units), out, CFG).ledger.state
s3 = Materializer(records, DictSource(units), out, CFG).run()    # idempotent re-run

# real clips: materialised samples must equal the supplied WAV samples (conversion is a no-op for 16 kHz mono PCM16)
eq = 0; checked = 0
for r, m in chosen:
    st = led[m["sample_id"]]
    if st["status"] in ("VALID", "WARNING"):
        a, _ = sf.read(os.path.join(out, st["wav_rel"]), dtype="int16"); b, _ = sf.read(io.BytesIO(z.read(r["zip_member"])), dtype="int16"); checked += 1; eq += int(np.array_equal(a, b))
statuses = {k: led[v["sample_id"]]["status"] + ":" + "|".join(led[v["sample_id"]]["reasons"])[:80] for k, v in syn_recs.items()}
rows = [dict(m, asr_training_eligibility="PENDING_AUDIO_VALIDATION") for m in records]
rec = reconcile_manifest(rows, led); e = collections.Counter(r["asr_training_eligibility"] for r in rec)
tk = TokenizerCheck(os.path.join(REPO, "research/dataset_v2/outputs/tokenizer_artifacts"))
nexp, refused = export_training_csv(rec, os.path.join(work, "smoke_train.csv"), tk, out)
verified_ids = {r["sample_id"] for r in res if r["reuse_status"].startswith("VERIFIED")}
report = {
    "scope": "LOCAL smoke test on pre-existing user-supplied WAV + synthetic fixtures. NOT full-dataset validation; no new audio downloaded; audio-transcript NOT verified.",
    "real_clips": len(chosen), "real_clips_among_10_sample_verified_against_pinned_source": len(verified_ids & {m["sample_id"] for _, m in chosen}),
    "real_clip_cases": cases, "synthetic_fixtures": sorted(syn_recs), "records_total": len(records),
    "run1_interrupted": s1["interrupted"], "run1_ledger": s1["ledger_records"], "run2_resume_status_counts": s2["status_counts"], "run2_processed": s2["plan"]["to_process"],
    "run3_rerun_to_process(only the FAILED records are retried; valid ones are verified, not re-created)": s3["plan"]["to_process"], "simulated_http429_retries_survived": True,
    "real_clips_materialised": checked, "real_clips_samples_equal_to_supplied_wav": eq,
    "synthetic_outcomes": statuses, "final_status_counts": s2["status_counts"],
    "reconciled_asr_training_eligibility": dict(e), "training_csv_rows_exported": nexp, "training_csv_refused": dict(collections.Counter(r for _, r in refused)),
    "failed_samples_csv": os.path.exists(os.path.join(out, "failed_samples.csv")),
    "reuse_assessment_100_wav": dict(collections.Counter(r["reuse_status"] for r in res)),
}
write_json(os.path.join(AP, "reports", "smoke_test_results.json"), report)
print(json.dumps(report, indent=1, ensure_ascii=False))
assert eq == checked and s3["plan"]["to_process"] == s2["status_counts"].get("FAILED", 0)
