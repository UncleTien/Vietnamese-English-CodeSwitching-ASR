"""CPU-only metadata batch-plan rehearsal for G6 seed 1; writes no trainable artifact."""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import statistics
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "audio_pipeline/g3_src"))
from g3 import plan  # noqa: E402
from g3.metrics import count_strict  # noqa: E402

SEED = 20261128 + 1000  # G3 seed-index 1 convention
STEPS = 1134
TARGET_HOURS = 90.0
MAX_FRAMES = 30000


def main(new_manifest: Path | None = None, out_file: Path | None = None) -> None:
    with zipfile.ZipFile(ROOT / "audio_pipeline/reports/g14_reports_Materialize2_run2.zip") as z:
        pool = {r["sample_id"] for r in json.loads(z.read("g14_plan.json"))["samples"] if r["split"] == "train"}
        ledger = [json.loads(x) for x in z.read("audio_provenance/ledger.jsonl").splitlines()]
        rejected = {r["sample_id"] for r in ledger if r["sample_id"] in pool and r["clipping_fraction"] >= .01}
    with gzip.open(ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/train_candidate.jsonl.gz", "rt") as f:
        rows = [json.loads(x) for x in f]
    actual_duration = {}
    if new_manifest:
        new_rows = [json.loads(x) for x in new_manifest.read_text().splitlines() if x]
        new_ids = {r["sample_id"] for r in new_rows}
        assert len(new_ids) == len(new_rows) and not new_ids & pool
        eligible = {r["sample_id"] for r in rows if r["sample_id"] not in pool}
        assert new_ids <= eligible
        actual_duration.update({r["sample_id"]: float(r["duration_sec"]) for r in new_rows})
        actual_duration.update({r["sample_id"]: float(r["duration_sec"]) for r in ledger if r["sample_id"] in pool-rejected})
    else:
        new_ids = {r["sample_id"] for r in rows if r["sample_id"] not in pool}
    arms = {"E6-Control": [r for r in rows if r["sample_id"] in pool-rejected],
            "E6-Diverse": [r for r in rows if r["sample_id"] in (pool-rejected)|new_ids]}
    control_freq = collections.Counter()
    for r in arms["E6-Control"]:
        for k, n in collections.Counter(r["normalized_target_words"]).items():
            control_freq[k] += min(n, count_strict(r["normalized_text"].split(), k))
    out = {"status": "CPU_METADATA_REHEARSAL_NOT_TRAINING", "seed_index": 1, "seed": SEED,
           "target_steps": STEPS, "target_audio_hours": TARGET_HOURS,
           "max_padded_frames": MAX_FRAMES, "arms": {}}
    for name, rr in arms.items():
        dur = {r["sample_id"]: actual_duration.get(r["sample_id"],float(r["duration_sec"])) for r in rr}
        approximated = [{"sample_id": r["sample_id"], "num_samples": round(dur[r["sample_id"]] * 16000)} for r in rr]
        kws = {r["sample_id"]: {k: min(n, count_strict(r["normalized_text"].split(), k))
                for k, n in collections.Counter(r["normalized_target_words"]).items()} for r in rr}
        # Zero-hit anchors are not strict observed keyword types. Keep them out
        # of lexical type counts; this does not alter batches or audio exposure.
        kws = {sid: {k: n for k, n in km.items() if n > 0} for sid, km in kws.items()}
        epochs = [plan.uniform_epoch(approximated, SEED + ep, MAX_FRAMES) for ep in range(3 if name == "E6-Control" else 2)]
        batches = [b for epoch in epochs for b in epoch][:STEPS]
        assert len(batches) == STEPS
        counts = collections.Counter(i for b in batches for i in b)
        hours = sum(dur[i]*n for i,n in counts.items())/3600
        per_batch = [sum(dur[i] for i in b) for b in batches]
        padded = [len(b) * max(plan.n_frames(round(dur[i]*16000)) for i in b) for b in batches]
        assert all(x <= MAX_FRAMES for x in padded)
        vocab = collections.Counter()
        for kmap in kws.values():
            vocab.update(kmap)
        exposures = collections.Counter()
        for sid,n in counts.items():
            exposures.update({k: m*n for k,m in kws[sid].items()})
        band = {}
        for label, lo, hi in (("control_unseen_0",0,0),("control_rare_1_4",1,4),
                              ("control_medium_5_19",5,19),("control_frequent_20plus",20,10**9)):
            keys = [k for k in vocab if lo <= control_freq[k] <= hi]
            band[label] = {"types": len(keys), "corpus_occurrences": sum(vocab[k] for k in keys),
                           "planned_exposures": sum(exposures[k] for k in keys)}
        out["arms"][name] = {"corpus_samples": len(rr), "corpus_hours_metadata": round(sum(dur.values())/3600,4),
                             "full_epoch_batch_lengths": [len(e) for e in epochs], "steps": len(batches),
                             "unique_samples_exposed": len(counts), "sample_repeat_histogram": dict(sorted(collections.Counter(counts.values()).items())),
                             "audio_exposure_hours_metadata": round(hours,4),
                             "batch_audio_seconds_median": round(statistics.median(per_batch),2),
                             "batch_audio_seconds_p90": round(sorted(per_batch)[int(.9*(len(per_batch)-1))],2),
                             "padded_frames_max": max(padded), "keyword_exposure_bands": band,
                             "plan_sha256": hashlib.sha256(json.dumps(batches,sort_keys=True).encode()).hexdigest()}
    a,b=out["arms"]["E6-Control"],out["arms"]["E6-Diverse"]
    out["exposure_difference_hours"] = round(b["audio_exposure_hours_metadata"]-a["audio_exposure_hours_metadata"],4)
    out["exposure_tolerance"] = {"each_within_target_pct":2.0,"between_arms_pct_of_target":1.0,
                                  "passes_metadata": abs(a["audio_exposure_hours_metadata"]-TARGET_HOURS)<=1.8 and abs(b["audio_exposure_hours_metadata"]-TARGET_HOURS)<=1.8 and abs(out["exposure_difference_hours"])<=.9}
    (out_file or HERE / "cpu_dry_run.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"control":a,"diverse":b,"tolerance":out["exposure_tolerance"]},ensure_ascii=False))
    assert out["exposure_tolerance"]["passes_metadata"], "metadata plan violates proposed exposure tolerance"


if __name__ == "__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--new-manifest",type=Path);ap.add_argument("--out",type=Path);a=ap.parse_args();main(a.new_manifest,a.out)
