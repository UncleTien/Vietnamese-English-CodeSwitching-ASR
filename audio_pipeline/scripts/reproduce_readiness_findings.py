#!/usr/bin/env python3
"""Behavioural probes for CP1 findings FIX-01..FIX-08 (mock network, fixtures only; no real audio, no model.pt).
Run against any `src` tree:  reproduce_readiness_findings.py SRC_DIR OUT_JSON      (SRC before the fixes => BEFORE evidence)"""
import io, json, os, shutil, sys, tempfile, types, zipfile, collections, hashlib
src, outp = sys.argv[1], sys.argv[2]
sys.path.insert(0, src)
import numpy as np, soundfile as sf
R = {"src": src}
def wavb(x, sr=16000, sub="PCM_16"):
    b = io.BytesIO(); sf.write(b, x, sr, subtype=sub, format="WAV"); return b.getvalue()
t = np.arange(32000) / 16000
def tone(f): return (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32)
CFG = {"target_sample_rate": 16000, "target_channels": 1, "target_subtype": "PCM_16", "duration_tolerance_sec": 0.02, "min_duration_sec": 0.5, "batch_size": 3,
       "retry_limit": 2, "backoff_base_sec": 0.01, "backoff_max_sec": 0.02, "min_free_gb": 0.0, "_sleep": lambda s: None}
def rec(i, split="train", dur=2.0):
    return {"sample_id": f"v{i}_0_{int(dur*1000)}", "original_sample_id": f"v{i}_0_{int(dur*1000)}", "duration_sec": dur, "text_asr_eligibility": "ELIGIBLE", "text_keyword_eligibility": "ELIGIBLE",
            "split": split, "audio_validation_status": "PENDING", "asr_training_eligibility": "PENDING_AUDIO_VALIDATION", "exclusion_reason": [], "keyword_exclusion_reasons": [], "quality_flags": [],
            "normalized_text": "XIN CHÀO", "audio_path": None, "audio_checksum": None, "sample_rate": None, "channels": None, "keyword_sampling_eligibility": "PENDING_AUDIO_VALIDATION", "materialization_status": "PENDING"}
from prep_v2 import materialize as M

# ---- FIX-01a: metadata-only read_ids falls back to a FULL shard download when the range request fails
calls = {"download": 0}
fake_hub = types.ModuleType("huggingface_hub")
class _Fs:
    def __init__(self, **k): pass
    def open(self, *a, **k): raise OSError("range request failed (mock)")
fake_hub.HfFileSystem = _Fs
def _dl(*a, **k): calls["download"] += 1; raise RuntimeError("mock: would have downloaded the full shard")
fake_hub.hf_hub_download = _dl
fake_pq = types.ModuleType("pyarrow.parquet"); fake_pa = types.ModuleType("pyarrow"); fake_pa.parquet = fake_pq
sys.modules.update({"huggingface_hub": fake_hub, "pyarrow": fake_pa, "pyarrow.parquet": fake_pq})
from prep_v2 import shards
try:
    s = shards.HFParquetSource("nhatminh/code_switch_OM", "21beffb18c4974550a4bec66adb59c516cad1947", sleeper=lambda x: None, retry=1)
    try: s.read_ids("data/train-00000.parquet")
    except Exception as e: R["fix01a_exc"] = type(e).__name__ + ": " + str(e)[:80]
    R["fix01a_full_download_attempted_in_metadata_only_read_ids"] = calls["download"] > 0
except Exception as e:
    R["fix01a_error"] = repr(e)
# ---- FIX-01b: notebook order: shard mapping (reads dataset files) before the audio-permission call
nbp = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "notebooks", "CodeSwitch_OM_Preparation_v2_Kaggle.ipynb")
cells = ["".join(c["source"]) for c in json.load(open(nbp))["cells"] if c["cell_type"] == "code"]
def first(sub): return next((i for i, c in enumerate(cells) if sub in c), None)
def pos(sub):
    for i, c in enumerate(cells):
        if sub in c: return (i, c.index(sub))
R["fix01b_mapping_call_position(cell,offset)"] = pos("validate_shard_mapping(UNITS")
R["fix01b_first_gate_call_position(cell,offset)"] = pos("require_audio_permission(\"")
a, b = R["fix01b_mapping_call_position(cell,offset)"], R["fix01b_first_gate_call_position(cell,offset)"]
R["fix01b_shard_mapping_runs_BEFORE_license_gate"] = bool(a and (b is None or a < b))
# ---- FIX-01c: dry-run creates a materialisation ledger
d = tempfile.mkdtemp(); recs = [rec(0)]
try:
    m = M.Materializer(recs, M.DictSource({"u": {}}), os.path.join(d, "out"), CFG); m.run(dry_run=True)
    R["fix01c_dry_run_created_ledger_file"] = os.path.exists(os.path.join(d, "out", "ledger.jsonl")); R["fix01c_dry_run_created_anything"] = os.path.exists(os.path.join(d, "out"))
except Exception as e: R["fix01c_error"] = repr(e)
# ---- FIX-02/08: same audio in train/validation/internal_test, two materialisation orders
def dup_case(order):
    d = tempfile.mkdtemp(); recs = [rec(1, "train"), rec(2, "validation"), rec(3, "internal_test")]
    b = wavb(tone(440)); units = {"u": {r["original_sample_id"]: b for r in recs}}
    cfg = dict(CFG)
    m = M.Materializer(recs, M.DictSource(units), os.path.join(d, "o"), cfg)
    # force a materialisation order by processing records in the given sequence
    ids = [recs[i]["original_sample_id"] for i in order]
    class Src(M.DictSource):
        def iter_unit(self, unit, wanted):
            for oid in ids:
                if oid in wanted: yield oid, units["u"][oid]
    m.source = Src(units); m.run()
    st = M.Materializer(recs, M.DictSource(units), os.path.join(d, "o"), cfg).ledger.state
    rows = [dict(r) for r in recs]
    try: new = M.reconcile_manifest(rows, st)
    except Exception as e: return {"error": repr(e)}
    return {r["split"]: r["asr_training_eligibility"] for r in new}
R["fix02_eligibility_by_split_order_train_val_test"] = dup_case([0, 1, 2]); R["fix02_eligibility_by_split_order_test_val_train"] = dup_case([2, 1, 0])
R["fix02_order_dependent"] = R["fix02_eligibility_by_split_order_train_val_test"] != R["fix02_eligibility_by_split_order_test_val_train"]
# ---- FIX-08: audio-warning reasons never reach the manifest
d = tempfile.mkdtemp(); recs = [rec(4)]; x = np.clip(10 * tone(300), -1, 1)
m = M.Materializer(recs, M.DictSource({"u": {recs[0]["original_sample_id"]: wavb(x)}}), os.path.join(d, "o"), CFG); m.run()
st = M.Materializer(recs, M.DictSource({"u": {}}), os.path.join(d, "o"), CFG).ledger.state
new = M.reconcile_manifest([dict(recs[0])], st)[0]
R["fix08_clipped_audio_row"] = {"ledger_status": st[recs[0]["sample_id"]]["status"], "ledger_reasons": st[recs[0]["sample_id"]]["reasons"], "manifest_eligibility": new["asr_training_eligibility"],
                                "manifest_exclusion_reason": new["exclusion_reason"], "manifest_quality_flags": new["quality_flags"]}
R["fix08_reason_code_missing_in_manifest"] = new["asr_training_eligibility"] != "ELIGIBLE" and not new["exclusion_reason"]
# ---- FIX-03: restore from archived artifacts
R["fix03_restore_from_archive_api_exists"] = os.path.exists(os.path.join(src, "prep_v2", "batches.py"))
# ---- FIX-04: storage preflight (fail-fast before work)
import shutil as _sh
real = _sh.disk_usage; _sh.disk_usage = lambda p: types.SimpleNamespace(total=int(2e9), used=int(1e9), free=int(1.0e9))
d = tempfile.mkdtemp(); big = [rec(i, dur=20000.0) for i in range(5, 9)]          # 4 x 20000 s of declared audio = 2.56 GB of WAV (metadata durations; actual fixture bytes are tiny)
for r in big: r["duration_sec"] = 20000.0
units = {"u": {r["original_sample_id"]: wavb(tone(500)) for r in big}}
big_est = sum(r["duration_sec"] for r in big) * 32000 / 1e9
try:
    s = M.Materializer(big, M.DictSource(units), os.path.join(d, "o"), dict(CFG, min_free_gb=0.0)).run()
    R["fix04_run_started_despite_insufficient_estimated_storage"] = s["ledger_records"] > 0
except Exception as e: R["fix04_exception"] = type(e).__name__
_sh.disk_usage = real
R["fix04_estimated_wav_gb_vs_free_gb"] = [round(big_est, 3), 1.0]
# ---- FIX-05: archive reuse
cell = next((c for c in cells if 'bdir.glob("*.wav")' in c), None)
R["fix05_notebook_legacy_packaging_cell_present"] = cell is not None
d = tempfile.mkdtemp(); run = os.path.join(d, "run"); pk = os.path.join(d, "packages")
if cell is not None:
    os.makedirs(os.path.join(run, "audio", "b00000")); os.makedirs(pk)
    for i in range(3): open(os.path.join(run, "audio", "b00000", f"w{i}.wav"), "wb").write(b"RIFF" + bytes([i]) * 100)
    with zipfile.ZipFile(os.path.join(pk, "b00000.zip"), "w") as z: z.writestr("audio/b00000/w0.wav", b"stale")        # incomplete archive
    ns = {"LEDGER": {"x": 1}, "CFG": {"MODE": "smoke"}, "OUT": __import__("pathlib").Path(d), "RUN_DIR": __import__("pathlib").Path(run), "zipfile": zipfile, "sha256_file": lambda p: "h", "json": json, "Path": __import__("pathlib").Path}
    exec(cell, ns); R["fix05_incomplete_archive_members_after_notebook_cell"] = sorted(zipfile.ZipFile(os.path.join(pk, "b00000.zip")).namelist()); R["fix05_stale_archive_kept"] = len(R["fix05_incomplete_archive_members_after_notebook_cell"]) == 1
else:
    from prep_v2 import batches as BT
    recs = [rec(i) for i in range(3)]; units = {"u": {r["original_sample_id"]: wavb(tone(300 + i)) for i, r in enumerate(recs)}}
    out = os.path.join(d, "o"); M.Materializer(recs, M.DictSource(units), out, CFG, fingerprint_extra={"x": 1}).run(); BT.package_all(out, pk)
    zp = os.path.join(pk, "b00000.zip"); raw = open(zp, "rb").read(); open(zp, "wb").write(raw[:150])
    R["fix05_action_on_truncated_archive"] = BT.package_batch(out, 0, pk)["action"]; R["fix05_stale_archive_kept"] = R["fix05_action_on_truncated_archive"] == "VERIFIED_REUSED"
# ---- FIX-06: checkpoint_compat false PASS
from prep_v2 import checkpoint_compat as cc
class FT:
    def __init__(self, *s): self.shape = s
sd = {"model": {"decoder.embedding.weight": FT(2000, 512), "joiner.output_linear.weight": FT(2000, 512)}}
d = tempfile.mkdtemp(); open(os.path.join(d, "m.pt"), "wb").write(b"x")
TOK = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "research/dataset_v2/outputs/tokenizer_artifacts")
r1 = cc.run_check(os.path.join(d, "m.pt"), TOK, None, {"bpe": "0" * 64, "tokens": "0" * 64}, load=lambda p: sd)
R["fix06_wrong_tokenizer_sha_and_no_config_still_compatible"] = r1.get("compatible"); R["fix06_overall_status_r1"] = r1.get("overall_status")
r2 = cc.run_check(os.path.join(d, "m.pt"), TOK, None, None, load=lambda p: sd)
R["fix06_no_expected_sha_no_config_compatible"] = r2.get("compatible")
cfgp = os.path.join(d, "config.json"); json.dump({"vocab_size": 500}, open(cfgp, "w"))
r3 = cc.run_check(os.path.join(d, "m.pt"), TOK, cfgp, None, load=lambda p: sd)
R["fix06_config_vocab_mismatch_still_compatible"] = r3.get("compatible")
# ---- FIX-07: RESUME
R["fix07_materializer_accepts_resume_parameter"] = "resume" in M.Materializer.__init__.__code__.co_varnames
R["fix07_notebook_passes_RESUME_to_pipeline"] = any("RESUME" in c and "Materializer(" in c and "resume=" in c for c in cells)
d = tempfile.mkdtemp(); recs = [rec(10), rec(11)]; units = {"u": {r["original_sample_id"]: wavb(tone(350 + i)) for i, r in enumerate(recs)}}
M.Materializer(recs, M.DictSource(units), os.path.join(d, "o"), CFG).run()
try:
    kw = {"resume": False} if R["fix07_materializer_accepts_resume_parameter"] else {}
    s2 = M.Materializer(recs, M.DictSource(units), os.path.join(d, "o"), CFG, **kw).run()
    R["fix07_RESUME_False_into_nonempty_dir_silently_reuses_ledger"] = s2["plan"]["to_process"] == 0
except Exception as e:
    R["fix07_RESUME_False_into_nonempty_dir_silently_reuses_ledger"] = False; R["fix07_RESUME_False_outcome"] = type(e).__name__
json.dump(R, open(outp, "w"), indent=1, ensure_ascii=False, default=str); print(json.dumps(R, indent=1, ensure_ascii=False, default=str))
