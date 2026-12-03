"""Fail-closed aggregate QA/leakage audit for the frozen G6 confirmation audio."""
from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "audio_pipeline/outputs/g6_confirmation_only"
sys.path.insert(0, str(ROOT / "audio_pipeline/g3_src"))
from g3.metrics import count_strict  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    freeze = json.loads((HERE / "G6_execution_freeze.json").read_text())
    for key, v in freeze["files"].items():
        if sha(ROOT / v["path"]) != v["sha256"]:
            raise RuntimeError(f"Frozen input changed: {key}")
    with (HERE / "confirmation_candidate_ids.csv").open(newline="") as f:
        candidate = {r["sample_id"]: r for r in csv.DictReader(f)}
    group_records = [json.loads(p.read_text()) for p in sorted((OUT / "group_records").glob("*.json"))]
    if len(group_records) != 251:
        raise RuntimeError(f"Only {len(group_records)}/251 groups committed")
    index = json.loads((HERE / "extractor/group_index.json").read_text())
    indexed = {g["group_id"]: g for g in index["groups"]}
    if any(g["group_id"] not in indexed or g["source_ids_sha256"] != indexed[g["group_id"]]["ids_sha256"] for g in group_records):
        raise RuntimeError("Group source ID/layout checksum drift")
    records = [r for group in group_records for r in group["records"]]
    if len(records) != 1260 or {r["sample_id"] for r in records} != set(candidate):
        raise RuntimeError("Candidate audio manifest membership mismatch")
    if any(g["source_revision"] != freeze["dataset_revision"] or g["reference_columns_requested"] != 0 or g["persisted_non_candidate"] != 0 for g in group_records):
        raise RuntimeError("Source revision or isolation violation")
    if any(g["decoded_candidate_audio"] != len(g["records"]) for g in group_records):
        raise RuntimeError("Candidate decode accounting mismatch")
    if any((OUT / "flac" / r["flac_name"]).exists() is False or sha(OUT / "flac" / r["flac_name"]) != r["flac_sha256"] for r in records if r["status"] == "VALID"):
        raise RuntimeError("FLAC file/hash mismatch")
    if list((ROOT / "audio_pipeline/outputs/g6_confirmation_tmp").iterdir()) or list((OUT / "flac").glob("*.part")):
        raise RuntimeError("Temporary artifact remains")
    with zipfile.ZipFile(ROOT / "audio_pipeline/reports/g14_reports_Materialize2_run2.zip") as z:
        g14 = [json.loads(line) for line in z.read("audio_provenance/ledger.jsonl").splitlines()]
    new = [json.loads(line) for line in (HERE / "train_new_qa_manifest.jsonl").read_text().splitlines() if line]
    test = [json.loads(line) for line in (ROOT / "audio_pipeline/outputs/g5_test_data/internal_test/ledger.jsonl").read_text().splitlines() if line]
    protected_pcm = collections.defaultdict(set)
    for source, rows in (("G14_Pool_A", g14), ("G6_new_train", new), ("G5_internal_test", test)):
        for r in rows:
            if r.get("pcm_sha256"):
                protected_pcm[r["pcm_sha256"]].add(source)
    valid = [r for r in records if r["status"] == "VALID"]
    pcm_counts = collections.Counter(r["pcm_sha256"] for r in valid)
    exact = collections.Counter(source for r in valid for source in protected_pcm.get(r["pcm_sha256"], ()))
    with gzip.open(ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/train_candidate.jsonl.gz", "rt") as f:
        train = [json.loads(line) for line in f]
    with gzip.open(ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/internal_test_candidate.jsonl.gz", "rt") as f:
        internal_test = [json.loads(line) for line in f]
    with gzip.open(ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/validation_candidate.jsonl.gz", "rt") as f:
        validation_meta = {r["sample_id"]: r for line in f if (r := json.loads(line))["sample_id"] in candidate}
    if set(validation_meta) != set(candidate):
        raise RuntimeError("Candidate validation membership drift")
    split_overlap = {}
    for name, other in (("training", train), ("internal_test", internal_test)):
        split_overlap[name] = {k: len({r[k] for r in validation_meta.values()} & {r[k] for r in other})
                               for k in ("sample_id", "channel_id", "youtube_id", "group_id")}
        if any(split_overlap[name].values()):
            raise RuntimeError(f"Candidate metadata overlap with {name}: {split_overlap[name]}")
    train_text = {r["normalized_text"] for r in train}
    with gzip.open(ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/validation_candidate.jsonl.gz", "rt") as f:
        refs = {r["sample_id"]: r for line in f if (r := json.loads(line))["sample_id"] in candidate}
    text_overlap = sum(refs[r["sample_id"]]["normalized_text"] in train_text for r in valid)
    with (ROOT / "research/training_feasibility/g14/representativeness/pool_A_ids.csv").open(newline="") as f:
        pool = {r["sample_id"] for r in csv.DictReader(f)}
    train_ids = {r["sample_id"] for r in train}
    with zipfile.ZipFile(ROOT / "audio_pipeline/reports/g14_reports_Materialize2_run2.zip") as z:
        ledger = [json.loads(line) for line in z.read("audio_provenance/ledger.jsonl").splitlines()]
    rejected = {r["sample_id"] for r in ledger if r["sample_id"] in pool & train_ids and r["clipping_fraction"] >= .01}
    freq = collections.Counter()
    for r in train:
        if r["sample_id"] not in pool - rejected:
            continue
        for k, n in collections.Counter(r["normalized_target_words"]).items():
            freq[k] += min(n, count_strict(r["normalized_text"].split(), k))
    rare_occ = 0
    rare_channels = set()
    for r in valid:
        ref = refs[r["sample_id"]]
        for k, n in collections.Counter(ref["normalized_target_words"]).items():
            d = min(n, count_strict(ref["normalized_text"].split(), k))
            if 1 <= freq[k] <= 4 and d:
                rare_occ += d
                rare_channels.add(ref["channel_id"])
    result = {
        "status": "AUDIO_QA_COMPLETE_EXACT_DUPLICATE_GATE" if not exact and max(pcm_counts.values(), default=0) <= 1 else "EXACT_DUPLICATE_REVIEW_REQUIRED",
        "candidate_ids": len(candidate), "group_manifests": len(group_records), "audio_decoded": len(records),
        "audio_status_counts": dict(collections.Counter(r["status"] for r in records)),
        "valid_audio": len(valid), "valid_audio_hours": round(sum(r["duration_sec"] for r in valid)/3600, 4),
        "source_revision": freeze["dataset_revision"], "exact_pcm_overlap_by_source": dict(exact),
        "exact_pcm_duplicate_pairs_within_candidate": sum(n*(n-1)//2 for n in pcm_counts.values()),
        "normalized_transcript_overlap_with_training_metadata": text_overlap,
        "split_metadata_overlap": split_overlap,
        "primary_rare_occurrences_after_technical_QA": rare_occ,
        "primary_rare_channels_after_technical_QA": len(rare_channels),
        "primary_support_pass_after_technical_QA": rare_occ >= 30 and len(rare_channels) >= 10,
        "http_bytes_committed_lower_bound": sum(g["network_bytes"] for g in group_records),
        "persisted_non_candidate": sum(g["persisted_non_candidate"] for g in group_records),
        "reference_columns_requested": sum(g["reference_columns_requested"] for g in group_records),
        "limits": ["Near-duplicate and human-reference checks are separate.", "Exact PCM overlap uses known local ledgers only.", "Pretraining exposure is unknown."],
    }
    p = HERE / "G6_confirmation_audio_audit.json"
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    temp.replace(p)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
