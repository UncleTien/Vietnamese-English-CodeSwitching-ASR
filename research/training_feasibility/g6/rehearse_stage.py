"""LOCAL_TEST_ONLY: run g6_stage_train.main() end to end on CPU with a tiny real-audio subset (authorized train clips), tiny plans and the pinned model.
Not training evidence and not a GPU result. usage: PYTHONPATH=<torch env> python rehearse_stage.py WORKDIR MODEL_PT ICEFALL_DIR [--break-arm]"""
import gzip, hashlib, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
W, model, icefall = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
brk = "--break-arm" in sys.argv
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if W.exists():
    raise SystemExit("workdir exists")
for d in ("pool", "new", "assets/tokenizer", "work", "rep", "ckpt"):
    (W / d).mkdir(parents=True)
rows = [json.loads(l) for l in open(ROOT / "research/training_feasibility/g6/train_new_qa_manifest_amendment1.jsonl")]
rows = sorted(rows, key=lambda r: (r["duration_sec"], r["sample_id"]))[:20]
assert len(rows) == 20

def dataset(d, splits):
    with zipfile.ZipFile(d / "train_00.flacshard", "w") as z:
        lines = {}
        for split, rr in splits.items():
            for r in rr:
                p = ROOT / r["audio_path"]; name = r["sample_id"] + ".flac"; z.write(p, name)
                lines.setdefault(split, []).append(json.dumps({"sample_id": r["sample_id"], "num_samples": sf.info(p).frames, "text": r["normalized_text"], "normalized_target_words": r["normalized_target_words"],
                                                              "shard": "train_00", "member": name, "flac_sha256": r["flac_sha256"]}, ensure_ascii=False))
    for split, ll in lines.items():
        (d / (split + "_manifest.jsonl")).write_text("\n".join(ll) + "\n")
    (d / "SHA256SUMS").write_text("".join("%s  %s\n" % (sha(p), p.name) for p in sorted(d.iterdir()) if p.name != "SHA256SUMS"))

dataset(W / "pool", {"train": rows[:8], "validation": rows[16:20]})
dataset(W / "new", {"train": rows[8:16]})
ids = [r["sample_id"] for r in rows[:16]]
plans = {"control": [ids[i % 8:i % 8 + 2] for i in (0, 2, 4, 6, 0, 2, 4, 6)], "diverse": [ids[i:i + 2] for i in range(0, 16, 2)]}
arms = {}
for a, b in plans.items():
    with gzip.open(W / "assets" / ("G6_%s_batches.json.gz" % a), "wt") as f:
        json.dump(b, f)
    arms[a] = {"plan_sha256": hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest(), "samples": len({i for x in b for i in x})}
bpe = ROOT / "research/dataset_v2/outputs/tokenizer_artifacts/bpe.model"
shutil.copy(bpe, W / "assets/tokenizer/bpe.model")
(W / "assets/normalize_cfg.json").write_text(json.dumps(json.load(open(ROOT / "audio_pipeline/config/prep_v2.json"))["stages"]["normalize"]))
cfg = {"device": "cpu", "rehearsal": True, "checkpoint_file": str(Path(model).resolve()), "new_data_dir": str(W / "new"), "stage_deadline_s": 1500, "smoke_timeout_s": 900, "smoke_steps": 2, "min_seconds_for_pair": 0, "min_ckpt_free_gib": 1.0, "max_smoke_vram_mib": 0,
       "tail_seconds": 5, "project_at": [2], "steps": 8, "virtual_epoch": 4, "seed": 20262128, "encoder_lr": 0.0045, "output_lr": 0.00045, "arms": arms, "ckpt_dir": str(W / "ckpt"), "poll_seconds": 1,
       "g2_a0_wer": 0.0, "tol": {"a0_wer_points": 0.1, "step0_loss_rel": 1e-5, "reload_loss_rel": 1e-5, "reload_hyps_allowed_diff": 1}}
if brk:
    cfg["ckpt_dir"] = str(W / "ckpt"); (W / "ckpt" / "g6-e6-diverse-s1").mkdir(); (W / "ckpt" / "g6-e6-diverse-s1" / "step4.pt").write_text("occupied")
pins = {"EXPORT_SUMS_SHA256": sha(W / "pool/SHA256SUMS"), "NEW_SUMS_SHA256": sha(W / "new/SHA256SUMS"), "MODEL_SHA256": "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2",
        "BPE_SHA256": sha(bpe), "ICEFALL_COMMIT": "f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1", "MODEL_REPO": "-", "MODEL_REVISION": "-"}
rights = {"dataset": {"license_status": "LICENSE_RESOLVED_INTERNAL_DATASET", "real_audio_execution_approved_by_user": True, "approved_dataset_revision": "21beffb18c4974550a4bec66adb59c516cad1947"}}
extra = [str(ROOT / p) for p in ("audio_pipeline/g3_src", "audio_pipeline/scripts/g12", "audio_pipeline/scripts/g3", "audio_pipeline/scripts/g4", "research/runtime_verification/scripts", "research/training_feasibility/scripts")]
env = dict(os.environ, PYTHONPATH=":".join(extra + [str(ROOT / "audio_pipeline/src"), os.environ.get("PYTHONPATH", "")]), PYTHONDONTWRITEBYTECODE="1")
subprocess.run([sys.executable, str(ROOT / "audio_pipeline/scripts/g6/g6_stage_train.py"), str(W / "rep/stage_g6_train.json"), "reh", str(W / "work"), str(ROOT / "audio_pipeline/src"), str(W / "pool"),
                json.dumps(rights), json.dumps(cfg), json.dumps({"rehearsal": True}), json.dumps(pins), str(W / "assets"), icefall, str(ROOT / "research/training_feasibility/scripts")], env=env, check=False)
r = json.load(open(W / "rep/stage_g6_train.json"))
print("STAGE", r["status"], r["hard_failures"])
