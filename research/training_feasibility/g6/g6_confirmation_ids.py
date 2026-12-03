"""Freeze a label-blind 1260-ID confirmation candidate; never reads audio or uses keywords."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
VAL = ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/validation_candidate.jsonl.gz"
TRAIN = ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/train_candidate.jsonl.gz"
TEST = ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/internal_test_candidate.jsonl.gz"
A_IDS = ROOT / "research/training_feasibility/g14/representativeness/pool_A_ids.csv"
OUT = HERE / "confirmation_candidate_ids.csv"
INFO = HERE / "confirmation_candidate_provenance.json"
SALT = "G6-confirmation-id-only-v1-2026-12-01"


def fields(path: Path):
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            # Selection never uses transcript, keywords, label_source, or scores.
            yield {k: r[k] for k in ("sample_id", "channel_id", "youtube_id", "group_id", "duration_sec")}


def rank(sample_id: str) -> str:
    return hashlib.sha256((SALT + "|" + sample_id).encode()).hexdigest()


def main() -> None:
    with A_IDS.open(newline="") as f:
        a_ids = {r["sample_id"] for r in csv.DictReader(f)}
    val = list(fields(VAL))
    train, test = list(fields(TRAIN)), list(fields(TEST))
    unseen_val = [r for r in val if r["sample_id"] not in a_ids]
    assert len(val) == 4592 and len(unseen_val) == 3153
    chosen = sorted(unseen_val, key=lambda r: (rank(r["sample_id"]), r["sample_id"]))[:1260]
    selected = {r["sample_id"] for r in chosen}
    assert len(selected) == 1260 and not selected & a_ids
    checks = {}
    for name, other in (("train", train), ("internal_test", test)):
        checks[name] = {k: len({r[k] for r in chosen} & {r[k] for r in other})
                        for k in ("sample_id", "channel_id", "youtube_id", "group_id")}
        assert not any(checks[name].values()), (name, checks[name])
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "channel_id", "youtube_id", "group_id", "duration_sec"])
        for r in sorted(chosen, key=lambda r: r["sample_id"]):
            w.writerow([r[k] for k in ("sample_id", "channel_id", "youtube_id", "group_id", "duration_sec")])
    info = {"status": "FROZEN_METADATA_ONLY_CANDIDATE_NOT_OPENED", "selection": "lowest SHA256(salt|sample_id), from validation candidates not in G14 pool A", "salt": SALT,
            "candidate_pool": len(unseen_val), "selected": len(chosen),
            "hours_metadata": round(sum(float(r["duration_sec"]) for r in chosen)/3600, 4),
            "channels": len({r["channel_id"] for r in chosen}),
            "videos": len({r["youtube_id"] for r in chosen}),
            "groups": len({r["group_id"] for r in chosen}),
            "overlap_checks": checks,
            "manifest_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
            "source_sha256": {"validation_candidate_gz": hashlib.sha256(VAL.read_bytes()).hexdigest(),
                              "pool_A_ids_csv": hashlib.sha256(A_IDS.read_bytes()).hexdigest()},
            "limitations": ["Historical G5 assertion of 1260/259 channels has no frozen ID list found; this is a newly reconstructed label-blind 1260-ID candidate.",
                            "No audio-level or pretraining overlap check; no reference/keyword/support inspection.",
                            "Same-source validation metadata was included in historical aggregate EDA."]}
    INFO.write_text(json.dumps(info, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({k: info[k] for k in ("candidate_pool", "selected", "hours_metadata", "channels", "videos", "groups", "overlap_checks", "manifest_sha256")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
