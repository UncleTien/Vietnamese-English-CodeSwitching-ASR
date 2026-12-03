"""Controlled evaluation-only audio extraction for frozen G6 confirmation IDs.

Mixed Parquet audio bytes may be transferred/parsed in memory; only frozen
confirmation IDs are decoded or persisted. This never writes training paths.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
EXT = HERE / "extractor"
sys.path[:0] = [str(EXT), str(ROOT / "audio_pipeline/src")]
from prep_v2 import hf_meta as H, audio as A, flac_shards as F  # noqa: E402
from parquet_adapter import ParquetMixedAdapter  # noqa: E402
from exact_range import MeteredExactRangeSource  # noqa: E402
from train_only import IsolationError  # noqa: E402
import numpy as np  # noqa: E402

OUT = ROOT / "audio_pipeline/outputs/g6_confirmation_only"
TMP = ROOT / "audio_pipeline/outputs/g6_confirmation_tmp"
INDEX = EXT / "group_index.json"
FREEZE = HERE / "G6_execution_freeze.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ConfirmationPolicy:
    """Adapter-compatible, fail-closed allowlist. Noncandidate bytes stay in memory."""

    def __init__(self, pins, allowed, splits):
        self.pins, self.allowed, self.splits = pins, allowed, splits

    def check_ids(self, ids):
        if len(ids) != len(set(ids)):
            raise IsolationError("duplicate source ID")
        if any(i not in self.splits for i in ids):
            raise IsolationError("unknown source ID")
        if any(self.splits[i] != "validation" for i in ids if i in self.allowed):
            raise IsolationError("candidate outside validation")
        return [i for i in ids if i in self.allowed]


def frozen_inputs():
    freeze = json.loads(FREEZE.read_text())
    if freeze["status"] != "FROZEN_BEFORE_CONFIRMATION_REFERENCE_ACCESS":
        raise IsolationError("experiment not frozen")
    for key, value in freeze["files"].items():
        if sha(ROOT / value["path"]) != value["sha256"]:
            raise IsolationError(f"changed frozen input: {key}")
    pins = json.loads((EXT / "pins.json").read_text())
    if pins["dataset_revision"] != freeze["dataset_revision"]:
        raise IsolationError("source revision changed")
    with (HERE / "confirmation_candidate_ids.csv").open(newline="") as f:
        candidate = {r["sample_id"]: r for r in csv.DictReader(f)}
    with (EXT / "source_id_split.csv").open(newline="") as f:
        splits = {r["sample_id"]: r["split"] for r in csv.DictReader(f)}
    if len(candidate) != 1260 or any(splits.get(i) != "validation" for i in candidate):
        raise IsolationError("candidate allowlist invalid")
    return freeze, pins, candidate, splits


def groups_for(candidate):
    index = json.loads(INDEX.read_text())
    groups = index["groups"]
    starts = []
    total = 0
    for g in groups:
        starts.append(total)
        total += g["rows"]
    if total != 49729:
        raise IsolationError("source row total changed")
    positions = {}
    with gzip.open(ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/validation_candidate.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            sid = r["sample_id"]
            if sid in candidate:
                if r["dataset_revision"] != index["source_revision"] or r["split"] != "validation":
                    raise IsolationError("candidate provenance changed")
                pos = int(r["source_row_locator"].split("#")[1])
                g = groups[bisect.bisect_right(starts, pos) - 1]
                positions[sid] = g["group_id"]
    if set(positions) != set(candidate):
        raise IsolationError("missing candidate locator")
    selected = {v for v in positions.values()}
    return [g for g in groups if g["group_id"] in selected], positions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--worker-index", type=int, default=0)
    args = ap.parse_args()
    if args.pilot == args.full:
        raise SystemExit("Specify exactly one of --pilot or --full")
    if args.workers < 1 or not 0 <= args.worker_index < args.workers:
        raise SystemExit("Invalid worker partition")
    freeze, pins, candidate, splits = frozen_inputs()
    groups, positions = groups_for(candidate)
    expected = json.loads((ROOT / "audio_pipeline/dist/g13v5-pilot-bundle/hf_metadata_evidence/hf_metadata_report.json").read_text())["parquet_schema"]["columns_first_shard"]
    policy = ConfirmationPolicy(pins, candidate, splits)
    for d in (OUT, TMP):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    if any(TMP.iterdir()):
        raise IsolationError("evaluation temporary directory not empty")
    os.environ["TMPDIR"] = str(TMP)
    records_dir = OUT / "group_records"
    audio_dir = OUT / "flac"
    for d in (records_dir, audio_dir):
        d.mkdir(exist_ok=True)
    if args.pilot:
        pending = [g for g in groups if not (OUT / "group_records" / (g["group_id"] + ".json")).exists()]
        if not pending:
            raise IsolationError("no uncommitted pilot group")
        groups = [min(pending, key=lambda g: (sum(v == g["group_id"] for v in positions.values()), g["audio_chunk_bytes"]))]
    else:
        groups = [g for g in groups if int(g["unit"].split("train-")[-1].split(".")[0]) % args.workers == args.worker_index]
    sources = {}

    def source(unit):
        if unit not in sources:
            sources[unit] = MeteredExactRangeSource(H.hf_url("nhatminh/code_switch_OM", pins["dataset_revision"], unit), max_bytes=450*2**20, max_requests=512)
        return sources[unit]

    adapter = ParquetMixedAdapter(policy, INDEX, source, real_source=True, expected_schema=expected, per_group_cap=40*2**20)
    stats = {"groups_total": len(groups), "groups_committed": 0, "candidates_decoded": 0, "network_bytes_this_run": 0}
    for g in groups:
        gid = g["group_id"]
        manifest = records_dir / (gid + ".json")
        wanted = {sid for sid, group in positions.items() if group == gid}
        if manifest.exists():
            old = json.loads(manifest.read_text())
            if (old["source_revision"] != pins["dataset_revision"] or old["source_ids_sha256"] != g["ids_sha256"]
                    or {r["sample_id"] for r in old["records"]} != wanted
                    or old["persisted_non_candidate"] != 0 or old["reference_columns_requested"] != 0):
                raise IsolationError("resume manifest mismatch")
            for r in old["records"]:
                if r["status"] == "VALID" and sha(audio_dir / r["flac_name"]) != r["flac_sha256"]:
                    raise IsolationError("resume audio hash mismatch")
            stats["groups_committed"] += 1
            continue
        if shutil.disk_usage(OUT).free < 5*2**30:
            raise IsolationError("free disk < 5 GiB")
        src = source(g["unit"])
        before = src.stats["http_bytes_received"]
        ids = adapter.read_group_ids(gid)
        if set(policy.check_ids(ids)) != wanted:
            raise IsolationError("live candidate group membership mismatch")
        payloads = adapter.read_group_audio(gid)
        recs = []
        for sid in sorted(wanted):
            payload = payloads[sid]
            wave, sr, info = A.decode_bytes(payload)
            mono, converted = A.to_target(wave, sr)
            pcm = np.clip(np.round(mono*32768), -32768, 32767).astype(np.int16)
            duration = len(pcm)/16000
            clipping = float((np.abs(pcm.astype(np.int32)) >= 32700).mean()) if len(pcm) else 1.0
            rms = float(np.sqrt(np.mean(mono.astype(np.float64)**2))) if len(mono) else 0.0
            status = "VALID" if len(pcm) and rms > 0 and clipping < .01 and abs(duration-float(candidate[sid]["duration_sec"])) <= .15 else "EXCLUDE_TECHNICAL_QA"
            rec = {"sample_id": sid, "status": status, "duration_sec": round(duration, 5), "source_audio_sha256": hashlib.sha256(payload).hexdigest(), "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest(), "source_sample_rate": sr, "source_channels": info["channels"], "converted": converted, "clipping_fraction": round(clipping, 6), "rms": round(rms, 6)}
            if status == "VALID":
                data, ph = F.encode_flac(pcm, 16000)
                if not F.verify_lossless(data, ph):
                    raise IsolationError("FLAC roundtrip failed")
                name = hashlib.sha256(sid.encode()).hexdigest() + ".flac"
                dest = audio_dir / name
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(data)
                os.replace(tmp, dest)
                rec.update({"flac_name": name, "flac_sha256": hashlib.sha256(data).hexdigest(), "flac_bytes": len(data)})
            recs.append(rec)
            stats["candidates_decoded"] += 1
        del payloads
        item = {"group_id": gid, "source_revision": pins["dataset_revision"], "source_ids_sha256": g["ids_sha256"], "records": recs, "network_bytes": src.stats["http_bytes_received"]-before, "parsed_rows": len(ids), "decoded_candidate_audio": len(wanted), "persisted_non_candidate": 0, "reference_columns_requested": 0}
        tmp = manifest.with_suffix(".part")
        tmp.write_text(json.dumps(item, ensure_ascii=False, sort_keys=True)+"\n")
        os.replace(tmp, manifest)
        stats["groups_committed"] += 1
        stats["network_bytes_this_run"] += item["network_bytes"]
        if any(TMP.iterdir()):
            raise IsolationError("unexpected mixed temporary artifact")
        if stats["groups_committed"] % 10 == 0 or args.pilot:
            print(json.dumps(stats), flush=True)
    print(json.dumps({"status": "PILOT_COMPLETE" if args.pilot else "FULL_GROUP_PASS_COMPLETE", **stats}), flush=True)


if __name__ == "__main__":
    main()
