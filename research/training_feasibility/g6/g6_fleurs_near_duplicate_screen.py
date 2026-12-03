"""Read-only near-duplicate screen: frozen FLEURS train evaluation vs G5 test.

Uses original test tar WAVs. The extracted G5 test WAV cache can contain
all-zero waveforms from the historical float decoding bug.
"""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "audio_pipeline/outputs/g6_fleurs_eval_only"
sys.path.insert(0, str(ROOT / "audio_pipeline/g14_src"))
from g14 import fingerprint as F


def pcm(audio_bytes):
    x, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if sr != 16000 or x.ndim != 1 or not np.isfinite(x).all():
        raise RuntimeError("Invalid source waveform")
    return np.clip(np.rint(x.astype(np.float64) * 32768.0), -32768, 32767).astype("<i2")


def main():
    manifest_path = DATA / "evaluation_manifest.jsonl"
    audit = json.loads((HERE / "G6_fleurs_audio_audit.json").read_text())
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != audit["manifest_sha256"]:
        raise RuntimeError("Frozen FLEURS manifest changed")
    rows = {r["sample_id"]: r for r in map(json.loads, manifest_path.read_text().splitlines())}
    test_rows = {r["sample_id"]: r for r in map(json.loads, (ROOT / "audio_pipeline/outputs/g5_test_data/eval/fleurs_test.jsonl").read_text().splitlines())}
    test = {}
    with tarfile.open(ROOT / "audio_pipeline/outputs/g5_test_data/fleurs_test/test.tar.gz", "r:gz") as archive:
        for sample_id, r in sorted(test_rows.items()):
            member = archive.extractfile("test/" + sample_id + ".wav")
            if member is None:
                raise RuntimeError("Protected test tar member absent")
            y = pcm(member.read())
            if hashlib.sha256(y.tobytes()).hexdigest() != r["pcm_sha256"] or not np.any(y):
                raise RuntimeError("Protected test audio hash/decoding invalid")
            test["T|" + sample_id] = F.fingerprint(y)
    # Positive control from actual correctly decoded speech, with no model score.
    first = next(iter(test.values()))
    positive, _ = F.find_matches({"copy": first, "original": first})
    if not positive:
        raise RuntimeError("Near-duplicate detector positive control failed")
    parquet = pq.ParquetFile(DATA / "train.parquet")
    batch = {}
    scanned = set()
    matches = []
    stats = []

    def screen():
        if not batch:
            return
        found, summary = F.find_matches({**test, **batch})
        cross = [m for m in found if {m["a"][:2], m["b"][:2]} == {"T|", "F|"}]
        matches.extend(cross)
        stats.append({"fleurs_train_count": len(batch), "detector": summary, "cross_matches": len(cross)})
        print(json.dumps({"scanned": len(scanned), "cross_matches": len(matches)}), flush=True)
        batch.clear()

    for group in range(parquet.metadata.num_row_groups):
        for r in parquet.read_row_group(group, columns=["path", "audio"]).to_pylist():
            sample_id = Path(r["path"]).stem
            if sample_id not in rows:
                continue
            if sample_id in scanned:
                raise RuntimeError("Duplicate evaluation ID")
            y = pcm(r["audio"]["bytes"])
            if hashlib.sha256(y.tobytes()).hexdigest() != rows[sample_id]["pcm_sha256"]:
                raise RuntimeError("FLEURS train PCM hash changed")
            scanned.add(sample_id)
            batch["F|" + sample_id] = F.fingerprint(y)
            if len(batch) >= 300:
                screen()
    screen()
    if scanned != set(rows):
        raise RuntimeError("Evaluation membership changed")
    result = {"status": "SCREEN_COMPLETE_WITH_KNOWN_DETECTOR_LIMITATIONS", "fleurs_train_valid": len(rows),
              "protected_fleurs_test": len(test), "manifest_sha256": audit["manifest_sha256"],
              "source_parquet_sha256": audit["source_parquet_sha256"],
              "test_audio_source": "original test.tar.gz, float32 decoded then PCM16 rounded",
              "detector_positive_control": "PASS", "matches": matches,
              "matched_train_ids": sorted({m["a"][2:] if m["a"].startswith("F|") else m["b"][2:] for m in matches}),
              "batch_stats": stats,
              "limitations": ["FLEURS dev source audio unavailable locally for near-duplicate screen.",
                              "Frozen G14 detector can miss changed speed/pitch, rerecordings and shared spans shorter than about 3 seconds.",
                              "A non-match is not proof of independence; Gipformer pretraining provenance remains unknown."]}
    p = HERE / "G6_fleurs_near_duplicate_screen.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    tmp.replace(p)
    print(json.dumps({"status": result["status"], "fleurs_train_valid": len(rows),
                      "protected_fleurs_test": len(test), "cross_matches": len(matches),
                      "matched_train_ids": len(result["matched_train_ids"])}), flush=True)


if __name__ == "__main__":
    main()
