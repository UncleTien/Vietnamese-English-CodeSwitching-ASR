#!/usr/bin/env python3
"""Generate CodeSwitch_OM_Preparation_v2_Kaggle.ipynb (so the notebook source is reviewable/diffable). Run: python3 build_notebook.py"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md("""
# CodeSwitch_OM — Dataset Preparation v2 (Kaggle)

**Safe by default: `MODE = "dry_run"`.** *Run All* downloads **no audio**. Nothing is published. No tokens are stored in this notebook.

| MODE | What it does | Needs |
|---|---|---|
| `dry_run` (default) | sections 1–8: config, checks, revision/manifest verification, storage estimate, shard discovery (+ optional `id`-column mapping check). No audio. | internet only for sections 3/7/8 (optional) |
| `smoke` | additionally section 9: materialise ≤ `MAX_RECORDS` (≤30) records from the first shard(s). **Downloads ≥1 parquet shard (~290 MB).** | `RIGHTS` cleared by the user (resolved licence status + approval + revision) |
| `full` | sections 10+: materialise every selected record. **Not authorised yet.** | `RIGHTS` cleared + `FULL_MATERIALIZATION_APPROVED = True` (set only after the user approves a full run) |

Cells you should **not** run yet: 9 (smoke, until the license gate is answered), 10 (full), 13 (resume of a full run), 16 (packaging of a full run).
Audio is technically validated only (decode/format/duration/silence/clipping/hash); **audio–transcript correctness is NOT verified** by this notebook.
""")

md("## 1. Configuration")
code('''
import os, sys, json, time, hashlib, shutil, zipfile, collections
from pathlib import Path

CFG = dict(
    MODE = "dry_run",                       # dry_run | smoke | full   (default is safe)
    DATASET_REPO = "nhatminh/code_switch_OM",
    DATASET_REVISION = "21beffb18c4974550a4bec66adb59c516cad1947",   # FULL pinned hash (audited prefix 21beffb1)
    BUNDLE_DIR = "/kaggle/input/codeswitch-om-prep-v2-bundle",        # Kaggle Dataset you upload: code zip + manifests + tokenizer (see KAGGLE_GUIDE)
    OUTPUT_DIR = "/kaggle/working/prep_v2_out",
    SHARD_CACHE_DIR = "/kaggle/working/_hf_shards",
    MANIFEST_NAME = "master_manifest.jsonl.gz",
    SPLITS = ["train", "validation"],        # internal_test is NEVER materialised here (final-evaluation split; prep_v2.membership refuses it)
    BATCH_SIZE = 100,
    WORKERS = 1,                            # reserved; the materialiser is sequential per shard
    RETRY_LIMIT = 5,
    MAX_RECORDS = 30,                       # smoke-test cap (also used as a cap in dry-run estimates when SMOKE_ONLY_ESTIMATE)
    RESUME = True,                          # True: resume THIS run (same fingerprint). False: never reuse an old ledger; a non-empty run dir then needs ALLOW_OVERWRITE or a new RUN_NAME
    ALLOW_OVERWRITE = False,                # explicit overwrite: old ledger is renamed (not deleted), old WAVs are not trusted
    RUN_NAME = "run1",                      # output sub-directory: <OUTPUT_DIR>/<smoke|full>_<RUN_NAME>
    STORAGE_STRATEGY = "keep_all",          # keep_all | release  (release: batch WAVs deleted after the archive is verified)
    ARCHIVES_RETAINED_ON_DISK = True,       # False: archives are moved to durable storage after each batch
    ASSUMED_MAX_SHARD_BYTES = 350_000_000,  # used only if the real shard size is unknown
    ARCHIVE_DIR = "",                       # durable location for batch archives (default OUTPUT_DIR/packages); a local/mounted directory only - nothing is uploaded
    RESTORE_FROM = "",                      # directory with verified batch archives from an earlier session (cross-session resume)
    DRY_RUN_VERIFY_SHARD_IDS = False,       # True: read ONLY the id column of every shard (range requests) to verify shard mapping
    MIN_FREE_GB = 5.0,                      # storage threshold; materialisation aborts (checkpointed) below this
    LICENSE_NOTE = "",                      # free-text note only; it does NOT open the gate (G1.2). The gate opens only through RIGHTS below
    RIGHTS = {"dataset": {"license_status": "LICENSE_UNRESOLVED", "real_audio_execution_approved_by_user": False, "approved_dataset_revision": ""}},   # the USER edits this after real written permission exists
    FULL_MATERIALIZATION_APPROVED = False,  # must stay False until the user approves a full run
    HF_TOKEN_ENV = "HF_TOKEN",              # name of an environment variable / Kaggle secret; never paste a token here
    GIPBENCH_MANIFESTS_DIR = "",            # optional: path with Gipbench *.jsonl for exact-audio-hash contamination detection ONLY
    MODEL_PT = "",                          # optional (section 17): path to model.pt on Kaggle for the compatibility check
)
CFG.update(json.loads(os.environ.get("PREP_V2_CFG_OVERRIDE", "{}")))      # used by local tests only
assert CFG["MODE"] in ("dry_run", "smoke", "full")
CFG["_expected_tok_sha"] = {"bpe": "289dbb44527c13c419ae3a4d8ce6a349f01a97f8777e69934a77e3692d2f10db", "tokens": "f536d03c2e95ebd2930cf0abec88e823bd17d3c1933da7ae6a82db3b80605e15"}
if CFG["MODE"] == "smoke": assert CFG["MAX_RECORDS"] <= 30, "smoke test is limited to 30 records"
print("MODE:", CFG["MODE"], "| revision:", CFG["DATASET_REVISION"][:8] + "…", "| output:", CFG["OUTPUT_DIR"])
''')

md("## 2. Environment and dependency checks")
code('''
import importlib, platform
need = {"numpy": True, "scipy": True, "soundfile": True, "sentencepiece": True, "huggingface_hub": True, "pyarrow": False, "torch": False}
ENV = {"python": platform.python_version(), "platform": platform.platform()}
for m, required in need.items():
    try:
        mod = importlib.import_module(m); ENV[m] = getattr(mod, "__version__", "ok")
    except Exception as e:
        ENV[m] = f"MISSING ({type(e).__name__})"
        if required: raise RuntimeError(f"required package {m} missing: fix the environment; do NOT upgrade numpy/pandas blindly")
print(json.dumps(ENV, indent=1))
print("pyarrow is needed for sections 8-10 (shard reading) and the optional Parquet export; torch only for section 17.")
BUNDLE = Path(CFG["BUNDLE_DIR"]); OUT = Path(CFG["OUTPUT_DIR"]); OUT.mkdir(parents=True, exist_ok=True)
# make the pipeline code importable from the uploaded bundle (zip of src/prep_v2) or from a local checkout
for cand in [BUNDLE / "prep_v2_code.zip", BUNDLE / "src", Path("audio_pipeline/src")]:
    if cand.exists(): sys.path.insert(0, str(cand)); print("code from:", cand); break
else:
    print("WARNING: prep_v2 code not found; sections 3+ will fail until BUNDLE_DIR is attached")
''')

md("## 3. Dataset revision verification\nChecks that the configured revision is a **full** 40-hex hash equal to the audited one; optionally confirms against the Hub (needs internet).")
code('''
from prep_v2.util import read_json, sha256_file
AUDITED = "21beffb18c4974550a4bec66adb59c516cad1947"
REV = CFG["DATASET_REVISION"]
assert len(REV) == 40 and all(c in "0123456789abcdef" for c in REV), "pass the FULL 40-hex revision, not a prefix"
assert REV == AUDITED, "revision differs from the audited one; re-audit before using"
VERIF = {"revision_full_hash": True, "equals_audited": True}
try:
    from huggingface_hub import HfApi
    info = HfApi(token=os.environ.get(CFG["HF_TOKEN_ENV"])).dataset_info(CFG["DATASET_REPO"], revision=REV)
    VERIF["hub_sha"] = info.sha; VERIF["hub_sha_matches"] = (info.sha == REV)
    VERIF["card_license"] = (info.card_data.to_dict().get("license") if info.card_data else None)
except Exception as e:
    VERIF["hub_check"] = f"skipped/failed: {type(e).__name__}"
print(json.dumps(VERIF, indent=1))
assert VERIF.get("hub_sha_matches", True), "Hub revision does not match the pin"
''')

md("""## 4. License / permission confirmation gate
`LICENSE_UNRESOLVED`: the dataset card has no `license`; the audio is cut from YouTube. Any **audio** download (smoke or full) is blocked until `CFG["RIGHTS"]["dataset"]` carries a RESOLVED `license_status`, `real_audio_execution_approved_by_user = True` (set by the user) and `approved_dataset_revision` = the pinned revision. A free-text note does not open the gate.
""")
code('''
from prep_v2 import rights_gate as RG
RIGHTS = RG.from_project_config(CFG["RIGHTS"])               # explicit contract: PROJECT config with a `dataset` section (NOT the audio config)
GATE_OPEN = RIGHTS.reason is None
LICENSE_STATUS = RIGHTS.license_status if GATE_OPEN else "LICENSE_UNRESOLVED"
if not GATE_OPEN: print("rights gate CLOSED:", RIGHTS.reason)
def require_audio_permission(what):
    try: RG.require_cleared(RIGHTS, what)
    except RG.RightsGateClosed as e: raise PermissionError(f"{what} blocked: LICENSE_UNRESOLVED (rights gate closed: {RIGHTS.reason})") from e
print("license status:", LICENSE_STATUS)
''')

md("## 5. Load master manifest")
code('''
from prep_v2.util import read_jsonl_gz
MAN_PATH = BUNDLE / CFG["MANIFEST_NAME"]
if not MAN_PATH.exists() and Path("audio_pipeline/outputs/prep_v2_run1/stages/manifest", CFG["MANIFEST_NAME"]).exists():
    MAN_PATH = Path("audio_pipeline/outputs/prep_v2_run1/stages/manifest", CFG["MANIFEST_NAME"])      # local checkout fallback
MASTER = read_jsonl_gz(MAN_PATH)
assert len(MASTER) == len({r["sample_id"] for r in MASTER}), "duplicate sample_id"
assert all(r["dataset_revision"] == REV for r in MASTER), "manifest was built for another revision"
print("manifest:", MAN_PATH, "| records:", len(MASTER), "| sha256:", sha256_file(str(MAN_PATH))[:16])
print("text eligibility:", dict(collections.Counter(r["text_asr_eligibility"] for r in MASTER)))
print("splits:", dict(collections.Counter(r["split"] for r in MASTER)))
# records that will be materialised: text-ELIGIBLE only (NEEDS_REVIEW / INELIGIBLE rows stay in the manifests but get no audio here)
from prep_v2 import membership as MB
POLICY_PATH = BUNDLE / "exp1_p2_v1_policy.json"
if not POLICY_PATH.exists() and Path("audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/policy.json").exists():
    POLICY_PATH = Path("audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/policy.json")          # local checkout fallback
POLICY = json.load(open(POLICY_PATH, encoding="utf-8"))
EXP1 = MB.apply_policy(MASTER, POLICY)                                   # exp1-p2-v1: ELIGIBLE and confidence != MEDIUM
print("exp1-p2-v1 membership:", MB.check_counts(EXP1))                   # raises unless 36,590 / 4,592 / 4,617 = 45,799
assert set(CFG["SPLITS"]) <= set(MB.MATERIALISABLE), "only train/validation may be materialised"
SELECT = MB.select_for_materialization(EXP1, splits=tuple(CFG["SPLITS"]))   # refuses internal_test
if CFG["MODE"] == "smoke": SELECT = SELECT[:CFG["MAX_RECORDS"]]
print("selected for materialisation in MODE", CFG["MODE"], ":", len(SELECT))
''')

md("## 6. Storage preflight\nPeak disk = WAV + batch archives + the largest source shard held at once + temporary files + checkpoint/dependencies + safety margin (`prep_v2.storage`). **Not a warning:** a full run fails fast before starting if the measured free space is insufficient. Kaggle limits are not assumed.")
code('''
from prep_v2 import storage as ST
AUDIO_CFG = dict(target_sample_rate=16000, target_channels=1, target_subtype="PCM_16", duration_tolerance_sec=0.02, min_duration_sec=0.5,
                 batch_size=CFG["BATCH_SIZE"], retry_limit=CFG["RETRY_LIMIT"], backoff_base_sec=2.0, backoff_max_sec=120.0, min_free_gb=CFG["MIN_FREE_GB"],
                 storage_strategy=CFG["STORAGE_STRATEGY"], archives_retained_on_disk=CFG["ARCHIVES_RETAINED_ON_DISK"], assumed_max_shard_bytes=CFG["ASSUMED_MAX_SHARD_BYTES"])
est = ST.preflight(str(OUT), SELECT, AUDIO_CFG, enforce=False, model_bytes=(os.path.getsize(CFG["MODEL_PT"]) if CFG["MODEL_PT"] and os.path.exists(CFG["MODEL_PT"]) else 0))
print(json.dumps(est, indent=1))
if CFG["MODE"] == "full" and not est["ok"]:
    raise SystemExit("STORAGE PREFLIGHT FAILED - full materialisation not started. Use storage_strategy='release' with archives moved out, process in chunks, or free space.")
elif not est["ok"]:
    print("WARNING (dry-run/smoke): a full single pass would NOT fit; the full run is blocked until this is resolved.")
''')

md("## 7. Source shard discovery")
code('''
from prep_v2.shards import HFParquetSource, validate_shard_mapping
TOKEN = os.environ.get(CFG["HF_TOKEN_ENV"]) or None
SRC = HFParquetSource(CFG["DATASET_REPO"], REV, token=TOKEN, cache_dir=CFG["SHARD_CACHE_DIR"], retry=CFG["RETRY_LIMIT"], audio_permission=GATE_OPEN, rights=RIGHTS)   # audio blocked unless the rights gate is cleared (BOTH flags)
try:
    UNITS = SRC.list_units()
    print("shards:", len(UNITS), "| first/last:", UNITS[0], UNITS[-1], "(expected 51 for revision 21beffb1)")
except Exception as e:
    UNITS = []; print("shard discovery skipped:", type(e).__name__, e)
''')

md("## 8. Shard-to-record mapping validation (metadata only)\nA mapping is accepted **only** if every `id` read from the shards matches the pinned snapshot (membership, uniqueness, and global row index = shard offset + position). Reads the `id` column only by range request with a byte budget; **if that fails it raises - it never falls back to downloading the shard** (audio download needs the license gate).")
code('''
MAPPING, MAP_REPORT = None, {"verified": False, "note": "not run (DRY_RUN_VERIFY_SHARD_IDS=False or no shards)"}
if CFG["MODE"] != "dry_run":
    require_audio_permission("shard mapping for a download run")   # smoke/full are audio modes: the gate is answered BEFORE any shard access
if UNITS and (CFG["DRY_RUN_VERIFY_SHARD_IDS"] or CFG["MODE"] != "dry_run"):
    snap_rows = [{"id": r["original_sample_id"], "_row_idx": int(r["source_row_locator"].split("#")[1])} for r in MASTER]
    snap_rows.sort(key=lambda r: r["_row_idx"])
    from prep_v2.shards import MetadataOnlyReadError
    try:
        MAP_REPORT = validate_shard_mapping(UNITS, SRC.read_ids, snap_rows)
        MAPPING = MAP_REPORT.pop("mapping")
    except MetadataOnlyReadError as e:
        MAP_REPORT = {"verified": False, "status": "BLOCKED", "note": str(e)}
    print({k: v for k, v in MAP_REPORT.items() if k != "rows_per_unit"})
    json.dump({**{k: v for k, v in MAP_REPORT.items()}, "revision": REV}, open(OUT / "shard_mapping_report.json", "w"), indent=1)
else:
    print(MAP_REPORT["note"])
if MAPPING:
    MAPPING = {oid: u for oid, (u, i) in MAPPING.items()}     # id -> shard (VERIFIED)
''')

md("## 9. Smoke test (≤30 records) — **do not run until the license gate (section 4) is answered**")
code('''
from prep_v2.materialize import Materializer
from prep_v2.reconcile import reconcile_with_report
from prep_v2 import batches as BT
FP_EXTRA = {"dataset_revision": REV, "master_manifest_sha256": sha256_file(str(MAN_PATH)), "mode": None}
def make_materializer(run_dir):
    return Materializer(SELECT, SRC, str(run_dir), AUDIO_CFG, mapping=MAPPING, resume=CFG["RESUME"], allow_overwrite=CFG["ALLOW_OVERWRITE"],
                        fingerprint_extra={k: v for k, v in FP_EXTRA.items() if k != "mode"}, permission_check=lambda: require_audio_permission("audio materialisation"), rights=RIGHTS)
SUMMARY = None
if CFG["MODE"] == "smoke":
    require_audio_permission("smoke test")                         # gate FIRST: before restore, mapping or any shard access
    SMOKE_DIR = OUT / ("smoke_" + CFG["RUN_NAME"])
    mz = make_materializer(SMOKE_DIR)
    if CFG["RESTORE_FROM"]: print("restore:", mz.restore_from(CFG["RESTORE_FROM"]))
    SUMMARY = mz.run(max_records=CFG["MAX_RECORDS"], install_signals=True)
    print(json.dumps({k: SUMMARY[k] for k in ("selected", "status_counts", "pending_not_attempted", "unit_errors", "interrupted")}, indent=1, default=str))
else:
    print("skipped (MODE != smoke)")
''')

md("## 10. Batch audio materialisation (**FULL — not authorised yet**)")
code('''
if CFG["MODE"] == "full":
    require_audio_permission("full materialisation")
    assert CFG["FULL_MATERIALIZATION_APPROVED"] is True, "full materialisation needs explicit user approval (FULL_MATERIALIZATION_APPROVED)"
    assert MAPPING, "run section 8 first: shard mapping must be VERIFIED before a full run"
    FULL_DIR = OUT / ("full_" + CFG["RUN_NAME"])
    mz = make_materializer(FULL_DIR)                                 # RESUME/ALLOW_OVERWRITE/fingerprint enforced inside
    if CFG["RESTORE_FROM"]: print("restore:", mz.restore_from(CFG["RESTORE_FROM"]))     # cross-session resume from verified archives
    mz.preflight(enforce=True, model_bytes=0)                        # fail-fast storage check (again, with the real todo list)
    SUMMARY = mz.run(install_signals=True)
    print(json.dumps({k: SUMMARY[k] for k in ("selected", "status_counts", "pending_not_attempted", "unit_errors", "interrupted")}, indent=1, default=str))
else:
    print("skipped (MODE != full)")
''')

md("## 11. Audio technical validation summary (decode / format / duration / silence / clipping / SHA-256)")
code('''
RUN_DIR = (OUT / ("full_" + CFG["RUN_NAME"])) if CFG["MODE"] == "full" else (OUT / ("smoke_" + CFG["RUN_NAME"]))
LEDGER = {}
if (RUN_DIR / "ledger.jsonl").exists():
    for l in open(RUN_DIR / "ledger.jsonl", encoding="utf-8"):
        try: r = json.loads(l); LEDGER[r["sample_id"]] = r
        except Exception: pass
    c = collections.Counter(v["status"] for v in LEDGER.values()); rs = collections.Counter(x.split(":")[0] for v in LEDGER.values() for x in v["reasons"])
    print("ledger:", len(LEDGER), dict(c)); print("reasons:", dict(rs))
else:
    print("no ledger yet (dry-run) — nothing to validate")
''')

md("## 12. Exact-duplicate audio and benchmark contamination checks\nExact duplicates via PCM hash. Optional: compare against Gipbench `audio_sha256` for **detection only** (derivations must match; near-duplicate audio needs fingerprinting, not done here).")
code('''
dups = collections.defaultdict(list)
for v in LEDGER.values():
    if v.get("pcm_sha256"): dups[v["pcm_sha256"]].append(v["sample_id"])
dup_groups = {h: ids for h, ids in dups.items() if len(ids) > 1}
print("exact duplicate audio groups:", len(dup_groups))
HITS = []
gdir = Path(CFG["GIPBENCH_MANIFESTS_DIR"]) if CFG["GIPBENCH_MANIFESTS_DIR"] else None
if gdir and gdir.exists() and LEDGER:
    mine = {v["sha256"]: k for k, v in LEDGER.items() if v.get("sha256")}
    for f in ["code_switch_v1.jsonl", "cs_ggroup_v1.jsonl", "general_v1.jsonl"]:
        for l in open(gdir / f, encoding="utf-8"):
            r = json.loads(l)
            if r.get("audio_sha256") in mine: HITS.append((f, r["id"], mine[r["audio_sha256"]]))
    print("Gipbench exact-hash hits:", len(HITS), "(derivation-dependent; 0 hits is NOT proof of no overlap)")
else:
    print("Gipbench hash check skipped")
''')

md("## 13. Resume failed or interrupted batches\nRe-running section 9/10 resumes automatically (ledger + SHA-256 verification of existing WAVs; failed/missing records are retried).")
code('''
failed = [k for k, v in LEDGER.items() if v["status"] == "FAILED"]
print("failed in ledger:", len(failed), failed[:5])
print("Same session: RESUME=True and re-run the materialisation cell (WAVs are re-verified by SHA-256, not re-created).")
print("After the session ended: copy the verified batch archives (+ .archive.json/.batch.json) to durable storage, start a new session, set RESTORE_FROM to that folder.")
print("RESUME=False never reuses an old ledger: use a new RUN_NAME, or ALLOW_OVERWRITE=True (the old ledger is renamed, not deleted).")
''')

md("## 14. Final eligibility reconciliation\nWrites **new** reconciled manifests; the input master manifest is never overwritten and `split` is never changed.")
code('''
RECON = None
if LEDGER:
    RECON, RECON_REPORT = reconcile_with_report(MASTER, LEDGER, AUDIO_CFG)
    from prep_v2.util import write_jsonl_gz
    write_jsonl_gz(str(OUT / "master_manifest_reconciled.jsonl.gz"), RECON); json.dump(RECON_REPORT, open(OUT / "reconciliation_report.json", "w"), indent=1, ensure_ascii=False)
    print("asr_training_eligibility:", dict(collections.Counter(r["asr_training_eligibility"] for r in RECON)))
    print("exact-duplicate audio groups:", RECON_REPORT["exact_duplicate_groups"], "| cross-split:", RECON_REPORT["cross_split_groups"], "| near-duplicates: NOT ASSESSED")
    print("Final training-ready count is only meaningful for a FULL run; this run covers", len(LEDGER), "records.")
else:
    print("skipped (no audio ledger)")
''')

md("## 15. Export model-compatible manifests\nCSV exactly as the audited notebook loader expects (`id,audio_path,text,duration,token_count`; no `<unk>` rows). Parquet export when pyarrow is present.")
code('''
from prep_v2.tokenizer_check import TokenizerCheck
from prep_v2.export import export_training_csv
EXPORT = {}
if RECON:
    TOKDIR = BUNDLE / "tokenizer_artifacts"
    tk = TokenizerCheck(str(TOKDIR))
    for s in CFG["SPLITS"]:
        rows = [r for r in RECON if r["split"] == s]
        n, refused = export_training_csv(rows, str(OUT / f"train_{s}.csv"), tk, str(RUN_DIR), verify_checksum=True)
        EXPORT[s] = {"written": n, "refused": len(refused)}
    try:
        import pyarrow as pa, pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pylist(RECON), str(OUT / "master_manifest_reconciled.parquet")); EXPORT["parquet"] = "written"
    except ImportError:
        EXPORT["parquet"] = "pyarrow missing"
print(EXPORT or "skipped (no reconciled manifest)")
''')

md("## 16. Package dataset artifacts (no publishing)\nOne zip per batch directory (WAVs are stored once), plus manifests/ledger/checksums. Nothing is uploaded or published automatically.")
code('''
PACK = []
if LEDGER and CFG["MODE"] in ("smoke", "full"):
    pdir = Path(CFG["ARCHIVE_DIR"]) if CFG["ARCHIVE_DIR"] else OUT / "packages"
    mzp = make_materializer(RUN_DIR); mzp.checkpoint()                 # batch manifests (COMPLETE / COMPLETE_WITH_FAILURES / INCOMPLETE)
    PACK = BT.package_all(str(RUN_DIR), str(pdir))                      # verifies existing archives (membership+SHA-256), rebuilds corrupt ones, refuses incomplete batches
    print(collections.Counter(p["action"] for p in PACK))
    for p in PACK:
        if p["action"] == "REFUSED_INCOMPLETE": print("not packaged (batch not complete):", p)
    print("archives in", pdir, "- NOT published; copy to durable storage yourself (see README_V2: durable storage)")
else:
    print("skipped")
''')

md("## 17. Checkpoint ⇄ tokenizer compatibility (optional; Kaggle only)\nSet `CFG['MODEL_PT']` to the checkpoint path **on Kaggle**. Inspects shapes only; never saves or modifies the checkpoint; no inference.")
code('''
CKPT = None
if CFG["MODEL_PT"]:
    from prep_v2 import checkpoint_compat as cc
    import torch
    CKPT = cc.run_check(CFG["MODEL_PT"], str(BUNDLE / "tokenizer_artifacts"), str(Path(CFG["MODEL_PT"]).with_name("config.json")), CFG["_expected_tok_sha"],
                        load=lambda p: torch.load(p, map_location="cpu", weights_only=False))
    json.dump(CKPT, open(OUT / "checkpoint_compat_report.json", "w"), indent=1, default=str)
    print("overall:", CKPT["overall_status"], "| artifact:", CKPT["levels"]["artifact"]["status"], "| shape:", CKPT["levels"]["shape"]["status"], "| runtime:", CKPT["runtime_status"])
    print("mandatory failures:", CKPT["mandatory_failures"], "| not verified:", CKPT["not_verified"])
    print("NOTE: compatible=True means artifact+shape only; runtime (icefall/k2 load + forward) is NOT verified here.")
else:
    print("skipped (MODEL_PT not set)")
''')

md("## 18. Final consistency report")
code('''
REPORT = {"mode": CFG["MODE"], "revision": REV, "license_status": LICENSE_STATUS, "env": ENV, "records_in_master": len(MASTER), "selected": len(SELECT),
          "storage_estimate": est, "shard_mapping_verified": bool(MAP_REPORT.get("verified")), "ledger_records": len(LEDGER),
          "audio_status_counts": dict(collections.Counter(v["status"] for v in LEDGER.values())), "exact_duplicate_audio_groups": len(dup_groups),
          "gipbench_exact_hash_hits": len(HITS), "export": EXPORT, "checkpoint_overall_status": (CKPT or {}).get("overall_status"), "checkpoint_runtime_status": (CKPT or {}).get("runtime_status"),
          "claims": "technical audio validation only; no audio-transcript verification; no full-dataset claim unless MODE=full completed"}
if LEDGER:
    assert len(LEDGER) <= len(SELECT) or CFG["MODE"] == "full"
    covered = [r for r in SELECT if r["sample_id"] in LEDGER]
    REPORT["selected_without_ledger_entry"] = len(SELECT) - len(covered)
json.dump(REPORT, open(OUT / "final_consistency_report.json", "w"), indent=1, default=str)
print(json.dumps(REPORT, indent=1, default=str))
''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "CodeSwitch_OM_Preparation_v2_Kaggle.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("written", out, len(cells), "cells")
