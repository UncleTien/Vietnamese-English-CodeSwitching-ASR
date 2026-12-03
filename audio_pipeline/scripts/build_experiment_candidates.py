#!/usr/bin/env python3
"""Derive an experiment-specific TEXT-LEVEL candidate manifest from the untouched master manifest using a versioned policy in config/prep_v2.json
(`training_candidate_policies`). Writes ONLY new files under outputs/experiment_candidates/<policy>/; the master manifest and split membership are
never modified. Rows keep their `asr_training_eligibility` (PENDING_AUDIO_VALIDATION): this is NOT a training-ready list.
Usage: build_experiment_candidates.py RUN_DIR POLICY_ID"""
import collections, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); AP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(AP, "src"))
from prep_v2.util import read_jsonl_gz, write_jsonl_gz, write_json, read_json, write_csv, sha256_file

def select(rows, policy):
    inc = policy["include_if"]; bad = set(inc.get("normalization_confidence_category_not_in", []))
    keep, drop = [], []
    for r in rows:
        if r["text_asr_eligibility"] not in inc["text_asr_eligibility"]:
            drop.append((r["sample_id"], "TEXT_ASR_" + r["text_asr_eligibility"])); continue
        if r["normalization_confidence_category"] in bad:
            drop.append((r["sample_id"], "NUMBER_READING_CONFIDENCE_" + r["normalization_confidence_category"])); continue
        keep.append(r)
    return keep, drop

if __name__ == "__main__":
    run, pid = sys.argv[1], sys.argv[2]
    cfg = read_json(os.path.join(AP, "config/prep_v2.json")); pol = cfg["training_candidate_policies"][pid]
    mp = os.path.join(run, "stages/manifest/master_manifest.jsonl.gz"); rows = read_jsonl_gz(mp)
    keep, drop = select(rows, pol)
    out = os.path.join(AP, "outputs/experiment_candidates", pid); os.makedirs(out, exist_ok=True)
    stats = {"policy": pid, "version": pol["version"], "status": pol["status"], "master_manifest_sha256": sha256_file(mp), "master_records": len(rows), "candidate_records": len(keep),
             "hours": round(sum(r["duration_sec"] for r in keep) / 3600, 3), "by_split": {}, "dropped_by_reason": dict(collections.Counter(c for _, c in drop))}
    for s in ("train", "validation", "internal_test"):
        part = [r for r in keep if r["split"] == s]; write_jsonl_gz(os.path.join(out, f"{s}_candidate.jsonl.gz"), part)
        stats["by_split"][s] = {"records": len(part), "hours": round(sum(r["duration_sec"] for r in part) / 3600, 3)}
    exp = pol["expected_counts"]
    stats["matches_expected_counts"] = (len(keep) == exp["records"] and all(stats["by_split"][s]["records"] == exp[s] for s in ("train", "validation", "internal_test")))
    write_csv(os.path.join(out, "excluded_by_policy.csv"), ["sample_id", "reason"], sorted(drop))
    write_json(os.path.join(out, "policy.json"), pol); write_json(os.path.join(out, "statistics.json"), stats)
    print(stats)
    assert stats["matches_expected_counts"], "counts differ from the approved expectation"
