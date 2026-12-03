"""Materialize the already-registered G6 CPU batch plans; no resampling/tuning."""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "audio_pipeline/g3_src"))
from g3 import plan  # noqa: E402

freeze = json.loads((HERE / "G6_execution_freeze.json").read_text())
for name, spec in freeze["files"].items():
    if hashlib.sha256((ROOT / spec["path"]).read_bytes()).hexdigest() != spec["sha256"]:
        raise RuntimeError(f"Frozen source changed: {name}")
with zipfile.ZipFile(ROOT / "audio_pipeline/reports/g14_reports_Materialize2_run2.zip") as z:
    pool = {r["sample_id"] for r in json.loads(z.read("g14_plan.json"))["samples"] if r["split"] == "train"}
    ledger = [json.loads(x) for x in z.read("audio_provenance/ledger.jsonl").splitlines()]
    rejected = {r["sample_id"] for r in ledger if r["sample_id"] in pool and r["clipping_fraction"] >= .01}
with gzip.open(ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/train_candidate.jsonl.gz", "rt") as f:
    rows = [json.loads(line) for line in f]
new = [json.loads(line) for line in (HERE / "train_new_qa_manifest.jsonl").read_text().splitlines() if line]
new_ids = {r["sample_id"] for r in new}
dur = {r["sample_id"]: float(r["duration_sec"]) for r in new}
dur.update({r["sample_id"]: float(r["duration_sec"]) for r in ledger if r["sample_id"] in pool-rejected})
if len(pool-rejected) != 12597 or len(new_ids) != 23958 or new_ids & pool:
    raise RuntimeError("Corpus membership changed")
arms = {"control": [r for r in rows if r["sample_id"] in pool-rejected],
        "diverse": [r for r in rows if r["sample_id"] in (pool-rejected)|new_ids]}
expected = {"control": freeze["experiment"]["control_plan_sha256"],
            "diverse": freeze["experiment"]["diverse_plan_sha256"]}
for name, rr in arms.items():
    if len(rr) != (12597 if name == "control" else 36555):
        raise RuntimeError(f"{name} count changed")
    approximated = [{"sample_id": r["sample_id"], "num_samples": round(dur[r["sample_id"]]*16000)} for r in rr]
    epochs = [plan.uniform_epoch(approximated, 20262128+ep, 30000) for ep in range(3 if name == "control" else 2)]
    batches = [batch for epoch in epochs for batch in epoch][:1134]
    digest = hashlib.sha256(json.dumps(batches, sort_keys=True).encode()).hexdigest()
    if len(batches) != 1134 or digest != expected[name]:
        raise RuntimeError(f"Frozen {name} plan hash mismatch")
    out = HERE / f"G6_{name}_batches.json"
    if out.exists():
        if json.loads(out.read_text()) != batches:
            raise RuntimeError(f"Existing {name} plan differs")
    else:
        temp = out.with_suffix(".tmp")
        temp.write_text(json.dumps(batches, ensure_ascii=False, separators=(",", ":"))+"\n")
        temp.replace(out)
    print(json.dumps({"arm": name, "steps": len(batches), "plan_content_sha256": digest,
                      "file_sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "bytes": out.stat().st_size}))
