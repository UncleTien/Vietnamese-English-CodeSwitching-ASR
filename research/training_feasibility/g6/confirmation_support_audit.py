"""Aggregate reference-support gate for the frozen G6 confirmation IDs.

Outputs counts only. Never emits keyword identities or candidate references.
"""
from __future__ import annotations

import collections
import csv
import datetime
import gzip
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "audio_pipeline/g3_src"))
from g3.metrics import count_strict  # noqa: E402


def main() -> None:
    freeze = json.loads((HERE / "G6_execution_freeze.json").read_text())
    for key, info in freeze["files"].items():
        if hashlib.sha256((ROOT / info["path"]).read_bytes()).hexdigest() != info["sha256"]:
            raise RuntimeError(f"Frozen input changed: {key}")
    with (ROOT / "research/training_feasibility/g14/representativeness/pool_A_ids.csv").open(newline="") as f:
        pool = {r["sample_id"] for r in csv.DictReader(f)}
    with (HERE / "confirmation_candidate_ids.csv").open(newline="") as f:
        candidate = {r["sample_id"]: r for r in csv.DictReader(f)}
    with gzip.open(ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/train_candidate.jsonl.gz", "rt") as f:
        train = [json.loads(line) for line in f]
    with zipfile.ZipFile(ROOT / "audio_pipeline/reports/g14_reports_Materialize2_run2.zip") as z:
        ledger = [json.loads(line) for line in z.read("audio_provenance/ledger.jsonl").splitlines()]
    train_ids = {r["sample_id"] for r in train}
    rejected = {r["sample_id"] for r in ledger if r["sample_id"] in pool & train_ids and r["clipping_fraction"] >= .01}
    control = [r for r in train if r["sample_id"] in pool - rejected]
    if len(control) != 12597 or len(rejected) != 7:
        raise RuntimeError("Control corpus no longer matches frozen design")
    freq = collections.Counter()
    for r in control:
        for k, n in collections.Counter(r["normalized_target_words"]).items():
            freq[k] += min(n, count_strict(r["normalized_text"].split(), k))
    if sum(n > 0 for n in freq.values()) != 1922:
        raise RuntimeError("Control strict vocabulary changed")
    rows = []
    with gzip.open(ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/validation_candidate.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["sample_id"] in candidate:
                rows.append(r)
    if len(rows) != 1260 or len({r["sample_id"] for r in rows}) != 1260:
        raise RuntimeError("Candidate membership changed")
    occurrence = collections.Counter()
    channels = collections.defaultdict(set)
    samples = collections.defaultdict(set)
    types = collections.defaultdict(set)
    rare_by_channel = collections.Counter()
    provenance = collections.Counter()
    audio_status = collections.Counter()
    zero_hit = 0
    for r in rows:
        c = candidate[r["sample_id"]]
        if r["dataset_revision"] != freeze["dataset_revision"] or r["split"] != "validation":
            raise RuntimeError("Source revision/split mismatch")
        if any(str(r[k]) != c[k] for k in ("channel_id", "youtube_id", "group_id")):
            raise RuntimeError("Candidate metadata mismatch")
        provenance[str(r.get("label_source"))] += 1
        audio_status[str(r.get("audio_validation_status"))] += 1
        for k, n in collections.Counter(r["normalized_target_words"]).items():
            d = min(n, count_strict(r["normalized_text"].split(), k))
            if not d:
                zero_hit += n
                continue
            band = "rare_1_4" if 1 <= freq[k] <= 4 else "unseen_control" if freq[k] == 0 else "medium_5_19" if freq[k] < 20 else "frequent_20plus"
            occurrence[band] += d
            if band == "rare_1_4":
                rare_by_channel[r["channel_id"]] += d
            channels[band].add(r["channel_id"])
            samples[band].add(r["sample_id"])
            types[band].add(k)
    result = {
        "status": "REFERENCE_SUPPORT_ONLY_AUDIO_NOT_YET_VERIFIED",
        "timestamp": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).isoformat(),
        "candidate_count": len(rows),
        "candidate_channels": len({r["channel_id"] for r in rows}),
        "candidate_videos": len({r["youtube_id"] for r in rows}),
        "candidate_groups": len({r["group_id"] for r in rows}),
        "source_revision": freeze["dataset_revision"],
        "reference_provenance_label_source_counts": dict(provenance),
        "audio_validation_status_counts": dict(audio_status),
        "zero_hit_anchor_occurrences": zero_hit,
        "strict_occurrence_bands": {k: {"occurrences": occurrence[k], "samples": len(samples[k]), "channels": len(channels[k]), "keyword_types": len(types[k])} for k in ("rare_1_4", "unseen_control", "medium_5_19", "frequent_20plus")},
        "primary_support_threshold": {"minimum_occurrences": 30, "minimum_channels": 10,
                                      "support_pass_before_audio_QA": occurrence["rare_1_4"] >= 30 and len(channels["rare_1_4"]) >= 10},
        "primary_channel_concentration": {"channels_with_rare": len(rare_by_channel),
                                           "max_occurrences_single_channel": max(rare_by_channel.values(), default=0),
                                           "share_in_largest_channel": round(max(rare_by_channel.values(), default=0)/occurrence["rare_1_4"], 4) if occurrence["rare_1_4"] else None,
                                           "histogram_occurrences_per_channel": dict(sorted(collections.Counter(rare_by_channel.values()).items()))},
        "limitations": ["Reference support only; audio integrity and duplicates remain unverified.",
                        "Machine-generated references are not formal human QA.", "No predictions were read or scored."],
    }
    out = HERE / "G6_confirmation_support_counts.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(out)
    print(json.dumps({"rare": result["strict_occurrence_bands"]["rare_1_4"], "primary_support": result["primary_support_threshold"], "candidate_count": len(rows)}))


if __name__ == "__main__":
    main()
