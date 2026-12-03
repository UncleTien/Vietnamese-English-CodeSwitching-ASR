"""G6 amendment 1 (user-approved option A, 2026-12-03): drop the two E6-Diverse train clips that matched confirmation audio.
Writes new files only; refuses to overwrite. Control, confirmation, FLEURS, seed, steps, LR and alpha are unchanged."""
import collections, csv, gzip, hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "audio_pipeline/g3_src"), str(HERE)]
from g3 import plan
import g6_plan_dry_run as planner

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def new_file(name, text):
    p = HERE / name
    if p.exists():
        raise SystemExit("refusing to overwrite " + name)
    p.write_text(text); return p

def jl(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]

freeze = json.loads((HERE / "G6_execution_freeze.json").read_text())
for k, v in freeze["files"].items():
    assert sha(ROOT / v["path"]) == v["sha256"], ("frozen input changed", k)
screen_path = HERE / "G6_confirmation_near_duplicate_screen.json"
assert sha(screen_path) == "624e52b02731c8f8b193efff199e8a75ab2ce4c5a5b0f52cab5e64cc9dca9647", "frozen confirmation screening output changed"
screen = json.loads(screen_path.read_text())
# The frozen, access-controlled screening output supplies the two removals.
matches = screen["matches"]
assert len(matches) == 2 and all(match["b"].startswith("N|") for match in matches)
DROP = {match["b"][2:] for match in matches}
assert len(DROP) == 2

old_lines = (HERE / "train_new_qa_manifest.jsonl").read_text().splitlines()
kept = [l for l in old_lines if l and json.loads(l)["sample_id"] not in DROP]
dropped = [json.loads(l) for l in old_lines if l and json.loads(l)["sample_id"] in DROP]
assert len(kept) == 23956 and len(dropped) == 2
manifest = new_file("train_new_qa_manifest_amendment1.jsonl", "\n".join(kept) + "\n")
new_file("g6_quarantine_amendment1.json", json.dumps({"date": "2026-12-03", "approved_by": "user, option A",
    "reason": "audio matched a frozen confirmation clip (frozen G14 detector, BER < 0.35); train-side removal so that E6-Diverse does not train on evaluation audio",
    "note": "files kept on disk, not deleted; excluded from every G6 training manifest, upload and batch plan",
    "evidence": {"file": "G6_confirmation_near_duplicate_screen.json", "sha256": sha(HERE / "G6_confirmation_near_duplicate_screen.json"), "matches": screen["matches"]},
    "clips": [{k: r[k] for k in ("sample_id", "channel_id", "youtube_id", "duration_sec", "flac_sha256", "pcm_sha256", "audio_path")} for r in dropped]}, ensure_ascii=False, indent=2) + "\n")

planner.main(manifest, HERE / "post_qa_plan_amendment1.json")
post = json.loads((HERE / "post_qa_plan_amendment1.json").read_text())
c, d = post["arms"]["E6-Control"], post["arms"]["E6-Diverse"]
assert c["plan_sha256"] == freeze["experiment"]["control_plan_sha256"] and d["corpus_samples"] == 36553

rows = jl(ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/train_candidate.jsonl.gz")
by = {r["sample_id"]: r for r in rows}
new = [json.loads(l) for l in kept]; new_ids = {r["sample_id"] for r in new}
old_batches = json.loads((HERE / "G6_control_batches.json").read_text())
pool = {i for b in old_batches for i in b}; assert len(pool) == 12597 and not pool & new_ids
dur = {r["sample_id"]: float(r["duration_sec"]) for r in new}
items = [{"sample_id": r["sample_id"], "num_samples": round(dur.get(r["sample_id"], float(r["duration_sec"])) * 16000)} for r in rows if r["sample_id"] in pool | new_ids]
# durations for pool rows come from the G14 audio ledger, as in the registered planner
import zipfile
with zipfile.ZipFile(ROOT / "audio_pipeline/reports/g14_reports_Materialize2_run2.zip") as z:
    ledger = {r["sample_id"]: r for r in map(json.loads, z.read("audio_provenance/ledger.jsonl").splitlines())}
for it in items:
    if it["sample_id"] in pool:
        it["num_samples"] = round(float(ledger[it["sample_id"]]["duration_sec"]) * 16000)
batches = [b for ep in range(2) for b in plan.uniform_epoch(items, 20262128 + ep, 30000)][:1134]
assert hashlib.sha256(json.dumps(batches, sort_keys=True).encode()).hexdigest() == d["plan_sha256"] and not set(DROP) & {i for b in batches for i in b}
bfile = new_file("G6_diverse_batches_amendment1.json", json.dumps(batches, ensure_ascii=False, separators=(",", ":")) + "\n")

records = [r for p in sorted((ROOT / "audio_pipeline/outputs/g6_confirmation_only/group_records").glob("*.json")) for r in json.loads(p.read_text())["records"]]
valid = sorted(r["sample_id"] for r in records if r["status"] == "VALID"); assert len(valid) == 1258
vmeta = {r["sample_id"]: r for r in jl(ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/validation_candidate.jsonl.gz") if r["sample_id"] in set(valid)}
train = [by[i] for i in pool | new_ids]
overlap = {k: len({r[k] for r in train} & {r[k] for r in vmeta.values()}) for k in ("sample_id", "channel_id", "youtube_id", "group_id")}
overlap["normalized_text"] = len({r["normalized_text"] for r in train} & {r["normalized_text"] for r in vmeta.values()})
cpcm = {r["pcm_sha256"] for r in records if r["status"] == "VALID"}
overlap["pcm_new_train"] = len(cpcm & {r["pcm_sha256"] for r in new})
overlap["pcm_pool_A"] = len(cpcm & {ledger[i]["pcm_sha256"] for i in pool})
assert not any(overlap.values()), overlap
efile = new_file("confirmation_eval_ids_frozen.csv", "sample_id\n" + "\n".join(valid) + "\n")
new_file("G6_amendment1_audit.json", json.dumps({"train_new": len(new), "diverse_samples": d["corpus_samples"], "diverse_hours": d["corpus_hours_metadata"],
    "control_plan_unchanged": True, "overlap_train_vs_confirmation_valid": overlap, "confirmation_valid": len(valid),
    "confirmation_eval_ids_sha256": sha(efile), "diverse_manifest_sha256": sha(manifest), "diverse_batches_file_sha256": sha(bfile),
    "diverse_plan_sha256": d["plan_sha256"], "control_plan_sha256": c["plan_sha256"]}, indent=2) + "\n")
print((HERE / "G6_amendment1_audit.json").read_text())
