"""FLEURS vi_vn train evaluation-readiness audit, with correct float PCM hashing.

Runs only on the pinned, SHA-verified local Parquet. Writes an evaluation-only
manifest before any E6 checkpoint is evaluated. Never writes a training path.
"""
from __future__ import annotations

import collections
import csv
import glob
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "audio_pipeline/outputs/g6_fleurs_eval_only"
sys.path.insert(0, str(ROOT / "audio_pipeline/src"))
from prep_v2 import textnorm  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8*2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    source = json.loads((DATA / "source_info.json").read_text())
    file = DATA / "train.parquet"
    if source["dataset"] != "google/fleurs" or source["revision"] != "70bb2e84b976b7e960aa89f1c648e09c59f894dd" or sha(file) != source["sha256"]:
        raise RuntimeError("FLEURS source pin/hash invalid")
    config = json.loads((ROOT / "audio_pipeline/config/prep_v2.json").read_text())["stages"]["normalize"]
    norm = lambda text: textnorm.normalize(text or "", config)["normalized_text"]
    with (DATA / "train.tsv").open(newline="") as f:
        tsv = {r[1].removesuffix(".wav"): {"sentence_id": r[0], "transcript": norm(r[3]), "gender": r[-1]} for r in csv.reader(f, delimiter="\t")}
    if len(tsv) != 2994:
        raise RuntimeError("FLEURS TSV count changed")
    dev_file = glob.glob(str(ROOT / "research/training_feasibility/reports/kaggle_runs/g3-stageb-abl-run1/extracted_*/fleurs_refs.jsonl"))[0]
    dev = [json.loads(x) for x in open(dev_file)]
    test = [json.loads(x) for x in (ROOT / "audio_pipeline/outputs/g5_test_data/eval/fleurs_test.jsonl").read_text().splitlines()]
    protected_ids = {r["sample_id"] for r in dev+test}
    protected_sentence_ids = {r["sentence_id"] for r in dev+test}
    protected_text = {norm(r.get("text", r.get("transcription"))) for r in dev+test}
    protected_pcm = {r["pcm_sha256"] for r in test}
    dev_hash_file = ROOT / "research/training_feasibility/g2/fleurs_dev_hashes.jsonl"
    dev_pcm = {json.loads(x)["hashes"]["pcm16_sha256"] for x in dev_hash_file.read_text().splitlines()}
    pf = pq.ParquetFile(file)
    if pf.metadata.num_rows != 2994:
        raise RuntimeError("Parquet row count changed")
    rows = []
    status = collections.Counter()
    exact = collections.Counter()
    seen = set()
    pcm_seen = set()
    allzero = 0
    reference_mismatch_ids = []
    for group in range(pf.metadata.num_row_groups):
        table = pf.read_row_group(group, columns=["id", "num_samples", "path", "audio", "transcription", "gender"])
        for index, r in enumerate(table.to_pylist()):
            sample_id = Path(r["path"]).stem
            if sample_id not in tsv or sample_id in seen:
                raise RuntimeError("FLEURS sample ID missing/duplicate")
            seen.add(sample_id)
            audio = r["audio"]["bytes"]
            if not isinstance(audio, bytes):
                raise RuntimeError("Embedded audio bytes absent")
            x, sr = sf.read(io.BytesIO(audio), dtype="float32")
            valid = sr == 16000 and x.ndim == 1 and len(x) == r["num_samples"] and np.isfinite(x).all() and len(x) > 0
            if not valid:
                status["EXCLUDE_AUDIO_INTEGRITY"] += 1
                continue
            if np.max(np.abs(x)) == 0:
                allzero += 1
                status["EXCLUDE_ALL_ZERO"] += 1
                continue
            pcm = np.clip(np.rint(x.astype(np.float64)*32768.0), -32768, 32767).astype("<i2")
            pcm_hash = hashlib.sha256(pcm.tobytes()).hexdigest()
            sentence_id = str(r["id"])
            text = norm(r["transcription"])
            if sentence_id != tsv[sample_id]["sentence_id"]:
                raise RuntimeError("TSV/Parquet sentence ID provenance mismatch")
            if text != tsv[sample_id]["transcript"]:
                status["EXCLUDE_REFERENCE_PROVENANCE_MISMATCH"] += 1
                reference_mismatch_ids.append(sample_id)
                continue
            if sample_id in protected_ids: exact["sample_id"] += 1
            if sentence_id in protected_sentence_ids: exact["sentence_id"] += 1
            if text in protected_text: exact["normalized_transcript"] += 1
            if pcm_hash in protected_pcm: exact["pcm_test"] += 1
            if pcm_hash in dev_pcm: exact["pcm_dev_historical_hash"] += 1
            if pcm_hash in pcm_seen: exact["pcm_within_train"] += 1
            pcm_seen.add(pcm_hash)
            rows.append({"sample_id": sample_id, "sentence_id": sentence_id, "text": text, "num_samples": len(x),
                         "gender": tsv[sample_id]["gender"], "pcm_sha256": pcm_hash,
                         "source_row_group": group, "source_row_index": index,
                         "source_revision": source["revision"], "source_parquet_sha256": source["sha256"],
                         "role": "vietnamese_evaluation_only"})
            status["VALID"] += 1
        print(json.dumps({"row_group_checked": group, "valid_so_far": len(rows)}), flush=True)
    if seen != set(tsv):
        raise RuntimeError("Parquet/TSV membership mismatch")
    if any(exact.values()):
        raise RuntimeError(f"FLEURS overlap detected: {dict(exact)}")
    if not rows:
        raise RuntimeError("No FLEURS train audio valid")
    manifest = DATA / "evaluation_manifest.jsonl"
    temp = manifest.with_suffix(".tmp")
    with temp.open("w") as f:
        for r in sorted(rows, key=lambda item: item["sample_id"]):
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True)+"\n")
    os.replace(temp, manifest)
    report = {"status": "FROZEN_EVALUATION_MANIFEST_AUDIO_QA_PASS", "dataset_revision": source["revision"],
              "license": source["license_from_official_card"], "source_parquet_sha256": source["sha256"],
              "manifest_sha256": sha(manifest), "total_source_rows": pf.metadata.num_rows,
              "status_counts": dict(status), "valid_rows": len(rows), "unique_sentences": len({r["sentence_id"] for r in rows}),
              "reference_mismatch_excluded_ids": sorted(reference_mismatch_ids),
              "reference_mismatch_policy": "Exclude from evaluation when normalized official TSV and pinned Parquet transcript disagree; do not choose a reference by model score.",
              "gender_counts": dict(collections.Counter(r["gender"] for r in rows)), "all_zero_waveforms": allzero,
              "overlap_counts": dict(exact), "pcm_hash_method": "soundfile float32 decode → round(32768*x) clip int16 little endian",
              "limitations": ["No speaker ID, only gender; cannot verify speaker disjointness.",
                              "Historical dev PCM hashes may have old float decode issue; test hashes were correctly decoded in G5.",
                              "Gipformer pretraining exposure unknown."]}
    p = HERE / "G6_fleurs_audio_audit.json"
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    os.replace(temp, p)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
