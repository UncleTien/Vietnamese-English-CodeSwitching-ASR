"""Read-only G6 confirmation near-duplicate screen on existing local audio.

No reference text, keyword identity or model prediction is read. The frozen
G14 detector is a screen with known false negatives, not proof of independence.
"""
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "audio_pipeline/g14_src"))
from g14 import fingerprint as F


def one(task):
    label, path, expected = task
    import soundfile as sf
    x, sr = sf.read(path, dtype="int16")
    if sr != 16000 or x.ndim != 1 or hashlib.sha256(x.astype("<i2", copy=False).tobytes()).hexdigest() != expected:
        raise RuntimeError("PCM identity/format mismatch: " + label)
    return label, F.fingerprint(x)


def main():
    audit = json.loads((HERE / "G6_confirmation_audio_audit.json").read_text())
    if audit["group_manifests"] != 251 or audit["candidate_ids"] != 1260 or not audit["primary_support_pass_after_technical_QA"]:
        raise RuntimeError("Confirmation final audit not ready")
    record_dir = ROOT / "audio_pipeline/outputs/g6_confirmation_only/group_records"
    records = [r for p in sorted(record_dir.glob("*.json")) for r in json.loads(p.read_text())["records"]]
    valid = [r for r in records if r["status"] == "VALID"]
    if len(valid) != audit["valid_audio"]:
        raise RuntimeError("Confirmation membership changed")
    root = ROOT / "audio_pipeline/outputs/g6_confirmation_only/flac"
    candidate_tasks = [("C|" + r["sample_id"], root / r["flac_name"], r["pcm_sha256"]) for r in sorted(valid, key=lambda x: x["sample_id"])]
    new_manifest = HERE / "train_new_qa_manifest_amendment1.jsonl"
    new_rows = [json.loads(line) for line in new_manifest.read_text().splitlines() if line]
    train_tasks = [("N|" + r["sample_id"], ROOT / r["audio_path"], r["pcm_sha256"]) for r in sorted(new_rows, key=lambda x: x["sample_id"])]
    test_root = ROOT / "audio_pipeline/outputs/g5_test_data/internal_test"
    test_rows = [json.loads(line) for line in (test_root / "ledger.jsonl").read_text().splitlines() if line]
    test_tasks = [("T|" + r["sample_id"], test_root / "wav" / r["wav_rel"], r["pcm_sha256"])
                  for r in sorted(test_rows, key=lambda x: x["sample_id"])
                  if r.get("wav_rel") and r.get("pcm_sha256") and r.get("status") in ("VALID", "WARNING")]
    if not candidate_tasks or not train_tasks or not test_tasks:
        raise RuntimeError("Near-duplicate screen input empty")
    matches, batch_stats = [], []
    with ProcessPoolExecutor(max_workers=3) as pool:
        protected = dict(pool.map(one, candidate_tasks, chunksize=4))
        positive = []
        for fingerprint in protected.values():
            positive, _ = F.find_matches({"copy": fingerprint, "original": fingerprint})
            if positive:
                break
        if not positive:
            raise RuntimeError("Detector positive control failed")
        for source, tasks in (("G6_new_train", train_tasks), ("G5_internal_test", test_tasks)):
            for start in range(0, len(tasks), 3000):
                batch = dict(pool.map(one, tasks[start:start + 3000], chunksize=4))
                found, stats = F.find_matches({**protected, **batch})
                cross = [m for m in found if "C|" in (m["a"][:2], m["b"][:2]) and m["a"][:2] != m["b"][:2]]
                matches.extend({"source": source, **m} for m in cross)
                batch_stats.append({"source": source, "start": start, "count": len(batch), "detector": stats, "cross_matches": len(cross)})
                print(json.dumps({"source": source, "screened": min(start + 3000, len(tasks)), "of": len(tasks), "cross_matches_so_far": len(matches)}), flush=True)
    result = {"status": "SCREEN_COMPLETE_WITH_KNOWN_DETECTOR_LIMITATIONS", "confirmation_valid": len(candidate_tasks),
              "new_train": len(train_tasks), "existing_g5_test": len(test_tasks),
              "new_train_manifest_sha256": hashlib.sha256(new_manifest.read_bytes()).hexdigest(),
              "detector_positive_control": "PASS", "matches": matches,
              "matched_confirmation_ids": sorted({m["a"][2:] if m["a"].startswith("C|") else m["b"][2:] for m in matches}),
              "batch_stats": batch_stats,
              "limits": ["Pool A complete audio unavailable locally: near-duplicate screen against Pool A is not established; exact PCM ledger check is separate.",
                         "Frozen detector can miss pitch/speed changes, rerecording and shared speech shorter than about 3 seconds.",
                         "No evidence about Gipformer pretraining overlap or speaker-disjointness."]}
    p = HERE / "G6_confirmation_near_duplicate_screen_amendment1.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    tmp.replace(p)
    print(json.dumps({"status": result["status"], "confirmation_valid": len(candidate_tasks),
                      "cross_matches": len(matches), "matched_confirmation_ids": len(result["matched_confirmation_ids"])}), flush=True)


if __name__ == "__main__":
    main()
