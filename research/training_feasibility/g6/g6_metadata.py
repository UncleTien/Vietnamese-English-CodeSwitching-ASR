"""Read-only G6 train-metadata analysis. Never reads validation/test transcripts."""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRAIN = ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/train_candidate.jsonl.gz"
G14 = ROOT / "audio_pipeline/reports/g14_reports_Materialize2_run2.zip"
OUT = Path(__file__).with_name("metadata_summary.json")


def count_strict(tokens: list[str], keyword: str) -> int:
    parts = keyword.split()
    i = hits = 0
    while parts and i + len(parts) <= len(tokens):
        if tokens[i:i + len(parts)] == parts:
            hits += 1
            i += len(parts)
        else:
            i += 1
    return hits


def describe(rows: list[dict]) -> dict:
    freq = collections.Counter()
    labels = collections.Counter()
    durations = []
    flags = collections.Counter()
    dup = collections.Counter()
    for r in rows:
        tokens = r["normalized_text"].split()
        for k, n in collections.Counter(r["normalized_target_words"]).items():
            labels[k] += n
            freq[k] += min(n, count_strict(tokens, k))
        durations.append(float(r["duration_sec"]))
        flags.update(r.get("quality_flags") or [])
        if r.get("transcript_dup_group_id"):
            dup[r["transcript_dup_group_id"]] += 1
    valid = {k: n for k, n in freq.items() if n}
    bands = {"1-4": sum(1 for n in valid.values() if n <= 4),
             "5-19": sum(1 for n in valid.values() if 5 <= n <= 19),
             "20+": sum(1 for n in valid.values() if n >= 20)}
    return {"samples": len(rows), "hours": round(sum(durations) / 3600, 4),
            "channels": len({r["channel_id"] for r in rows}),
            "videos": len({r["youtube_id"] for r in rows}),
            "groups": len({r["group_id"] for r in rows}),
            "strict_keyword_types": len(valid), "strict_keyword_occurrences": sum(valid.values()),
            "anchor_types": len(labels), "anchor_occurrences": sum(labels.values()),
            "frequency_type_bands": bands,
            "duration_sec": {"median": round(statistics.median(durations), 3),
                             "p90": round(sorted(durations)[int(.9 * (len(durations)-1))], 3),
                             "min": round(min(durations), 3), "max": round(max(durations), 3)},
            "normalized_transcript_unique": len({r["normalized_text"] for r in rows}),
            "label_source": dict(collections.Counter(r["label_source"] for r in rows)),
            "quality_flags": dict(flags),
            "transcript_duplicate_groups": sum(n > 1 for n in dup.values()),
            "source_revision": sorted({r["dataset_revision"] for r in rows}),
            "keyword_frequency": valid}


def main() -> None:
    assert count_strict("A B A B".split(), "A B") == 2
    assert count_strict("A A A".split(), "A A") == 1
    with zipfile.ZipFile(G14) as z:
        plan = json.loads(z.read("g14_plan.json"))
        pool = {r["sample_id"] for r in plan["samples"] if r["split"] == "train"}
        ledger = [json.loads(x) for x in z.read("audio_provenance/ledger.jsonl").splitlines()]
    rejected = {r["sample_id"] for r in ledger if r["sample_id"] in pool and r["clipping_fraction"] >= .01}
    with gzip.open(TRAIN, "rt") as f:
        train = [json.loads(x) for x in f]
    ids = [r["sample_id"] for r in train]
    assert len(train) == len(set(ids)) == 36590
    assert len(pool) == 12604 and pool <= set(ids)
    assert len(rejected) == 7
    control = [r for r in train if r["sample_id"] in pool - rejected]
    unused = [r for r in train if r["sample_id"] not in pool]
    diverse = control + unused
    assert len(control) == 12597 and len(unused) == 23986 and len(diverse) == 36583
    stats = {k: describe(v) for k, v in (("control", control), ("unused", unused), ("diverse", diverse))}
    vocab_a = set(stats["control"]["keyword_frequency"])
    vocab_d = set(stats["diverse"]["keyword_frequency"])
    stats["comparison"] = {"new_channels": len({r["channel_id"] for r in unused} - {r["channel_id"] for r in control}),
                           "new_videos": len({r["youtube_id"] for r in unused} - {r["youtube_id"] for r in control}),
                           "new_strict_keyword_types": len(vocab_d-vocab_a),
                           "control_only_keyword_types": len(vocab_a-vocab_d),
                           "overlap_keyword_types": len(vocab_a & vocab_d),
                           "planned_excluded_clipping": len(rejected),
                           "metadata_only": True,
                           "quality_equivalence": "NOT_VERIFIED"}
    for v in stats.values():
        if isinstance(v, dict): v.pop("keyword_frequency", None)
    stats["source_sha256"] = {"train_candidate_gz": hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
                              "g14_report_zip": hashlib.sha256(G14.read_bytes()).hexdigest()}
    OUT.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("samples", "hours", "channels", "videos", "strict_keyword_types", "strict_keyword_occurrences")} for k,v in stats.items() if k != "comparison" and k != "source_sha256"}, ensure_ascii=False))
    print("comparison", stats["comparison"])


if __name__ == "__main__":
    main()
