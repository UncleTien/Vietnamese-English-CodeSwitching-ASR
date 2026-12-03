#!/usr/bin/env python3
"""CRITERIA v2 builder (run 2 and cross-session verification). Generate notebooks/Gipformer_G1_4_<name>_Kaggle.ipynb (do not hand-edit). Reuses the evidence framework of the accepted G1.3 v6 notebook (helpers, pinned environment, closure, icefall, gates style, packaging) by taking those
cell sources from the FROZEN v6 notebook; only CONFIG, the embedded sources (zlib+base64, SHA-256 verified on the decompressed bytes), the gates and the stage cells are new. Default-closed. Refuses to overwrite.
usage: python3 notebooks/build_g14v2_notebook.py --kind materialize|verify --name <N> [--export-sums-sha256 H --dataset-slug S]"""
import argparse, base64, gzip, hashlib, json, os, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); AP = os.path.join(ROOT, "audio_pipeline"); G14R = os.path.join(ROOT, "research", "training_feasibility", "g14")
V6 = os.path.join(HERE, "Gipformer_G1_3_RealAudioPilot_v6_Kaggle.ipynb"); V6_SHA = "b073f9a679493505366707811dd8ab28f6215394bc207b5499b2721a77ae4239"
ap = argparse.ArgumentParser(); ap.add_argument("--kind", required=True, choices=["materialize", "verify"]); ap.add_argument("--name", required=True); ap.add_argument("--export-sums-sha256"); ap.add_argument("--dataset-slug"); args = ap.parse_args()
KIND, NAME = args.kind, args.name; OUT = os.path.join(HERE, "Gipformer_G1_4_%s_Kaggle.ipynb" % NAME)
if os.path.exists(OUT): raise SystemExit("refusing to overwrite existing notebook: %s" % OUT)
if KIND == "verify" and not (args.export_sums_sha256 and args.dataset_slug): raise SystemExit("verify needs --export-sums-sha256 and --dataset-slug")
sha_ = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
assert sha_(V6) == V6_SHA, "the frozen v6 notebook changed"
sys.path.insert(0, os.path.join(AP, "src")); sys.path.insert(0, os.path.join(AP, "g14_src"))

EMBED = {}
def emb(src, dest): EMBED[dest] = open(src, "rb").read()
for base, pkg in (("src", "prep_v2"), ("g14_src", "g14")):                  # g14 lives outside audio_pipeline/src so that the frozen bundle builders (which list all of src/) are unaffected
    for f in sorted(os.listdir(os.path.join(AP, base, pkg))):
        if f.endswith(".py"): emb(os.path.join(AP, base, pkg, f), "src/%s/%s" % (pkg, f))
STAGE = "g14_%s" % KIND
for f in ("g14v2_stage_materialize.py", "g14_stage_verify.py"): emb(os.path.join(AP, "scripts", "g14", f), "scripts/" + f)
emb(os.path.join(AP, "scripts", "g14v2_acceptance_check.py"), "scripts/g14v2_acceptance_check.py")
emb(os.path.join(AP, "scripts", "g13v6", "g13v6_audio_retention.py"), "scripts/g13v6_audio_retention.py"); emb(os.path.join(AP, "scripts", "g13v4", "g13v4_stage_closure.py"), "scripts/g13v4_stage_closure.py"); emb(os.path.join(AP, "scripts", "g12", "g12_common.py"), "scripts/g12_common.py")
for f in ("cp3_lib.py", "cp3_build.py", "cp3_env_probe.py"): emb(os.path.join(ROOT, "research", "runtime_verification", "scripts", f), "scripts/" + f)
emb(os.path.join(AP, "config", "g14_acceptance_criteria_v2_APPROVED.json"), "criteria.json")
emb(os.path.join(ROOT, "research", "dataset_v2", "outputs", "tokenizer_artifacts", "bpe.model"), "assets/tokenizer/bpe.model")
prep_cfg = json.load(open(os.path.join(AP, "config", "prep_v2.json")))
EMBED["assets/normalize_cfg.json"] = json.dumps(prep_cfg["stages"]["normalize"], sort_keys=True).encode()
emb(os.path.join(G14R, "leak_audit", "leak_audit_ids.json"), "assets/leak_audit_ids.json")
pilot_dir = sorted(p for p in os.listdir(os.path.join(ROOT, "research/training_feasibility/reports/kaggle_runs/g13v6-pilot-run1")) if p.startswith("extracted_"))[-1]
pled = os.path.join(ROOT, "research/training_feasibility/reports/kaggle_runs/g13v6-pilot-run1", pilot_dir, "audio_provenance", "ledger.jsonl")
pilot = {r["sample_id"]: r["pcm_sha256"] for r in (json.loads(l) for l in open(pled)) if r.get("pcm_sha256")}; assert len(pilot) == 371
EMBED["assets/pilot_pcm_sha256.json"] = json.dumps(pilot, sort_keys=True).encode()

BD = os.path.join(AP, "dist", "g13v5-pilot-bundle"); att = json.load(open(os.path.join(AP, "config", "preflight3_acceptance_attestation.json"))); bm = json.load(open(os.path.join(BD, "SOURCE_MANIFEST.json")))
crit = json.load(open(os.path.join(AP, "config", "g14_acceptance_criteria_v2_APPROVED.json"))); B = crit["execution_budget"]
tr = json.load(open(os.path.join(G14R, "transcript", "transcript_audit_report.json")))
from g14.core import pool_digest
pairs = [tuple(l.strip().split(",")) for l in list(open(os.path.join(G14R, "representativeness", "pool_A_ids.csv")))[1:]]
PINS = {"MIN_MANIFEST_SHA256": sha_(os.path.join(BD, "pilot_manifest_min.jsonl")), "EXPECTED_MANIFEST_ROWS": bm["rows"], "POLICY_SHA256": sha_(os.path.join(BD, "exp1_p2_v1_policy.json")), "ATTEST_SHA256": sha_(os.path.join(AP, "config", "preflight3_acceptance_attestation.json")),
        "RG_TABLE_SHA256": sha_(os.path.join(BD, "hf_metadata_evidence", "row_group_table.csv")), "EVIDENCE_REPORT_SHA256": sha_(os.path.join(BD, "hf_metadata_evidence", "hf_metadata_report.json")), "PREFLIGHT3_EXEC_ID": att["run_exec_id"],
        "PREFLIGHT3_ZIP_SHA256": att["zip_sha256"], "PREFLIGHT3_CHECKER_OUTPUT_SHA256": att["checker_output_sha256"], "G12_CRITERIA_SHA256": sha_(os.path.join(AP, "config", "g12_acceptance_criteria.json")),
        "EXPECTED_COUNTS": bm["membership"], "EXPECTED_ROW_GROUPS": 499, "EXPECTED_CLEAN_ROW_GROUPS": 151, "POOL_DIGEST": pool_digest(pairs), "POOL_BY_SPLIT": {"train": B["pool"]["train_samples"], "validation": B["pool"]["validation_samples"]},
        "PLANNED_AUDIO_BYTES": B["pool"]["planned_audio_chunk_bytes"], "TEXT_PIN": tr["pins"]["text_pin_sha256"], "BPE_SHA256": tr["tokenizer"]["bpe_sha256"],
        "MODEL_REPO": "g-group-ai-lab/gipformer1.5-68M-rnnt", "MODEL_REVISION": "dd9227dcd8705c13f33bdbe59728d546ab94480f", "MODEL_SHA256": "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2",
        "EXPORT_SUMS_SHA256": args.export_sums_sha256 or ""}
G14 = {"max_audio_bytes": B["download_caps_bytes"]["audio"], "max_metadata_bytes": B["download_caps_bytes"]["metadata_including_id_footer_and_transcript_columns"], "max_rowgroup_audio_bytes": B["download_caps_bytes"]["per_row_group_audio"], "min_free_bytes": B["storage_estimate_bytes"]["min_free_headroom"],
       "shard_max_bytes": 64 * 1024 * 1024, "shard_max_members": 512, "cache_bytes": 256 * 1024 * 1024, "loader_max_duration": 200.0, "seed": 0, "fingerprint_workers": 4, "validation_clips": 200, "negative_pairs": 5000}
VERIFY = {"shards_per_split": 1, "cache_bytes": 256 * 1024 * 1024, "loader_max_duration": 200.0, "seed": 0, "smoke_batches": 2, "smoke_batch_size": 4}
TIMEOUT = {"closure": 600, "g14_materialize": B["timeouts_seconds"]["materialize_stage"], "g14_verify": B["timeouts_seconds"]["verify_stage"]}

EMB_SHA = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(EMBED.items())}
BUILDER_SHA = sha_(os.path.abspath(__file__))
BUILD_ID = hashlib.sha256(json.dumps({"embedded": EMB_SHA, "builder_sha256": BUILDER_SHA, "name": NAME}, sort_keys=True).encode()).hexdigest()
BUILD_IDENTITY = {"notebook_name": NAME, "builder": "notebooks/build_g14v2_notebook.py", "builder_sha256": BUILDER_SHA, "build_id": BUILD_ID, "notebook_file_sha256": "NOT_AVAILABLE_AT_RUNTIME (a file cannot contain its own hash; record it outside the notebook)"}
EMB_Z = {k: base64.b64encode(zlib.compress(v, 9)).decode() for k, v in sorted(EMBED.items())}

v6 = json.load(open(V6, encoding="utf-8")); VC = ["".join(c["source"]) for c in v6["cells"]]
def v6cell(i, marker):
    assert marker in VC[i], (i, marker, VC[i][:80]); return VC[i]
def sub(s, old, new, n=1):
    assert s.count(old) == n, (old[:80], s.count(old)); return s.replace(old, new)
cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md("""
# Gipformer G1.4 — %s (**fail-closed**, CPU only)

%s

Strict isolation: only row groups with **zero** `internal_test` rows. No training, no optimizer update, no GPU, no benchmark data (only OUR exclusion ids from the identifier audit are embedded). All gates are closed as shipped; the ONLY way to open them is the two CONFIG strings derived from the user's approval record.
A PASS is **not** `TRAINING_DATA_READY` (human QA required) and says nothing about ASR quality. Criteria: `g14_acceptance_criteria_v2_APPROVED.json` (v2 = post-hoc correction of v1 rule P3, approved and frozen before this run; run 1 remains FAIL under v1).
""" % (NAME, "Materialise pool A -> PCM16 verification -> transcript / tokenizer / duplicate checks -> FLAC shards + manifests in `/kaggle/working/g14_dataset` (flat directory) -> native loader -> remove WAV and caches." if KIND == "materialize"
       else "New session: mount the private dataset, verify it byte for byte, reuse it with the native loader on a bounded subset, CPU k2 / RNN-T forward-loss smoke test (no optimizer, no backward, no decoding)."))

cfg = '''
# ===== CONFIG (every gate defaults to CLOSED; bounds come from the frozen g14 criteria) =====
CONFIG = dict(
    MODE="REAL_AUDIO_PILOT", RUN_ID="g14-@@NAME@@", KIND="@@KIND@@", DRY_RUN=False, LOCAL_MOCK=False,
    WORKDIR="/tmp/g14_work/@@NAME@@", REPORT_DIR="/kaggle/working/g14_reports_@@NAME@@", ZIP_PATH="/kaggle/working/g14_reports_@@NAME@@.zip", EXPORT_DIR="/kaggle/working/g14_dataset",
    ENV_DIR="/tmp/gipformer-train-env", ICEFALL_DIR="/tmp/icefall", ICEFALL_URL="https://github.com/k2-fsa/icefall.git", ICEFALL_COMMIT="f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1", SYSTEM_PYTHON312="/usr/bin/python3.12",
@@PIPS@@
    INSTALL_ENV=True, STAGE_TIMEOUT_SECONDS=@@TIMEOUT@@, MAX_ZIP_MEMBER_MB=30, REQUIRED_STAGES=["closure", "@@STAGE@@"],
    RIGHTS={"dataset": {"license_status": "LICENSE_UNRESOLVED", "real_audio_execution_approved_by_user": False, "approved_dataset_revision": ""}},
    REAL_PILOT_APPROVED_BY_USER=False, HF_METADATA_ONLY_VERIFICATION_APPROVED=False,
    DATASET_REVISION="21beffb18c4974550a4bec66adb59c516cad1947", BUNDLE_DIR="/kaggle/input/g13v5-pilot-bundle", BUNDLE_SLUG="g13v5-pilot-bundle", INPUT_ROOT="/kaggle/input", ATTESTATION_NAME="preflight3_acceptance_attestation.json",
    DATASET_SLUG="@@SLUG@@",
    G14=@@G14@@,
    VERIFY=@@VERIFY@@,
    PINS=@@PINS@@,
)
print("CONFIG loaded | KIND =", CONFIG["KIND"], "| all gates closed by default; nothing has been run yet.")
'''
v6cfg = v6cell(1, "# ===== CONFIG"); i0 = v6cfg.index("    TORCH_PINS="); i1 = v6cfg.index("    INSTALL_ENV=")
pyl = lambda o: repr(o)
for k, v in {"@@NAME@@": NAME, "@@KIND@@": KIND, "@@STAGE@@": STAGE, "@@PIPS@@": v6cfg[i0:i1].rstrip("\n"), "@@TIMEOUT@@": pyl(TIMEOUT), "@@SLUG@@": args.dataset_slug or "", "@@G14@@": pyl(G14), "@@VERIFY@@": pyl(VERIFY), "@@PINS@@": pyl(PINS)}.items(): cfg = cfg.replace(k, v)
code(cfg)
code(v6cell(2, "# ===== helpers (re-used"))
h2 = v6cell(3, "# ===== helpers 2")
h2 = sub(h2, '".whl", ".zip")', '".whl", ".zip", ".flacshard")'); h2 = sub(h2, "# G1.2 blockers / failures (auto-generated)", "# G1.4 blockers / failures (auto-generated)")
code(h2)
code("# ===== embedded project sources (zlib+base64; SHA-256 verified on the decompressed bytes) =====\nBUILD_IDENTITY = %s\nEMBEDDED_SHA256 = %s\nEMBEDDED_Z = %s\n" % (json.dumps(BUILD_IDENTITY, indent=1), json.dumps(EMB_SHA, indent=1), json.dumps(EMB_Z)) + r"""
import zlib
mism = []
for rel, b64 in EMBEDDED_Z.items():
    dest = Path(CONFIG["WORKDIR"]) / rel; dest.parent.mkdir(parents=True, exist_ok=True); data = zlib.decompress(base64.b64decode(b64)); dest.write_bytes(data)
    if hashlib.sha256(data).hexdigest() != EMBEDDED_SHA256[rel]: mism.append(rel)
SCRIPTS = Path(CONFIG["WORKDIR"]) / "scripts"; SRC_DIR = str(Path(CONFIG["WORKDIR"]) / "src"); ASSETS = str(Path(CONFIG["WORKDIR"]) / "assets"); CRITERIA = str(Path(CONFIG["WORKDIR"]) / "criteria.json")
actual = {rel: sha256(str(Path(CONFIG["WORKDIR"]) / rel)) for rel in EMBEDDED_Z}
(REP / "source_manifest.json").write_text(json.dumps({"embedded_expected": EMBEDDED_SHA256, "actual": actual, "mismatches": mism, "all_verified": not mism and actual == EMBEDDED_SHA256}, indent=1))
shutil.copy(CRITERIA, REP / "acceptance_criteria_snapshot.json"); (REP / "config_snapshot.json").write_text(json.dumps(CONFIG, indent=2))
assert not mism, "embedded source corrupted: %s" % mism
record("sources", "PASS", "%d embedded files verified" % len(actual))
""")
for i, mk in ((5, "CP3.1-a"), (6, "CP3.1-b"), (7, "# ===== stage: closure"), (8, "CP3.1-c"), (9, "CP3.1-d")):
    s = v6cell(i, mk); s = s.replace('shutil.disk_usage("/kaggle/working")', 'shutil.disk_usage("/tmp")'); code(s)

common_gates = r'''
# ===== gates (FAIL CLOSED). Free text is never a gate. =====
sys.path.insert(0, SRC_DIR)
from prep_v2 import rights_gate as RG
RIGHTS = RG.from_project_config(CONFIG["RIGHTS"]); GATES = {}; WHY = []; ATTEST_OK = False; PIN = CONFIG["PINS"]
def gate_check(name, ok, why):
    GATES[name] = bool(ok)
    if not ok: WHY.append("%s: %s" % (name, why))
gate_check("rights", RIGHTS.reason is None, RIGHTS.reason)
gate_check("user_approval", CONFIG["REAL_PILOT_APPROVED_BY_USER"] is True, "REAL_PILOT_APPROVED_BY_USER is not the literal True")
gate_check("revision", CONFIG["DATASET_REVISION"] == RG.PINNED_REVISION, "DATASET_REVISION != pinned revision")
gate_check("environment", prereq_status("closure") == "PASS" and prereq_status("venv_probe") == "PASS", "closure=%s venv_probe=%s" % (prereq_status("closure"), prereq_status("venv_probe")))
gate_check("no_gpu", shutil.which("nvidia-smi") is None, "a GPU is visible: this run is CPU only")
'''
if KIND == "materialize":
    code(common_gates + r'''
from prep_v2 import bundle_resolver_v5 as BR
emb_src = {k[len("src/"):]: v for k, v in EMBEDDED_SHA256.items() if k.startswith("src/prep_v2/")}
RES = BR.resolve(CONFIG["BUNDLE_DIR"], CONFIG["BUNDLE_SLUG"], CONFIG["INPUT_ROOT"], PIN, emb_src, CONFIG["ATTESTATION_NAME"])
(REP / "bundle_resolution.json").write_text(json.dumps(RES, indent=1, default=str)); print("bundle resolution:", RES["status"], "; ".join(RES["reasons"]) or "verified")
BUNDLE_ROOT = RES["root"] if RES["ok"] else None
gate_check("bundle", RES["ok"], "bundle %s: %s" % (RES["status"], "; ".join(RES["reasons"])))
ATTEST_OK = bool(RES["ok"] and (RES["attestation"] or {}).get("ok")); gate_check("attestation", ATTEST_OK, "attestation not accepted")
G = CONFIG["G14"]; crit = json.load(open(CRITERIA))["execution_budget"]; caps = crit["download_caps_bytes"]
gate_check("bounds", G["max_audio_bytes"] <= caps["audio"] and G["max_metadata_bytes"] <= caps["metadata_including_id_footer_and_transcript_columns"] and G["max_rowgroup_audio_bytes"] <= caps["per_row_group_audio"] and G["min_free_bytes"] >= 5 * 1024 ** 3, "bounds above the frozen budget")
est = crit["storage_estimate_bytes"]; work_need = sum(v for k, v in est["work_dir_on_/tmp"].items()) + G["min_free_bytes"]; out_need = est["kernel_output_on_/kaggle/working"]["limit"] + G["min_free_bytes"]
fw, fo = shutil.disk_usage("/tmp").free, shutil.disk_usage("/kaggle/working").free
STORAGE_PREFLIGHT = {"free_work_bytes": fw, "needed_work_bytes": work_need, "free_output_bytes": fo, "needed_output_bytes": out_need}
gate_check("storage_preflight", fw >= work_need and fo >= out_need, json.dumps(STORAGE_PREFLIGHT))
(REP / "gates.json").write_text(json.dumps({"gates": GATES, "why_closed": WHY, "storage_preflight": STORAGE_PREFLIGHT}, indent=1))
REAL_OK = all(GATES.values())
if REAL_OK: RIGHTS_CLEARED = True; record("data_gate", "PASS", "all gates satisfied: %s" % sorted(GATES))
else: RIGHTS_CLEARED = False; record("data_gate", "BLOCKED", "; ".join(WHY)); block("G1.4 blocked: " + "; ".join(WHY))
''')
    code(r'''
# ===== stage: g14_materialize (runs ONLY when every gate is satisfied). Afterwards (also on failure) raw WAV, shard zips and caches of THIS execution are removed (E-R1 logic of v6). =====
sys.path.insert(0, str(SCRIPTS))
import g13v6_audio_retention as RET
RUN_ROOT = Path(CONFIG["WORKDIR"]) / "stage_work" / "prep"
if not REAL_OK:
    stage_record("g14_materialize", "BLOCKED", detail="gates not satisfied: " + "; ".join(WHY)); RETENTION = RET.run(RUN_ROOT, [], REP, EXEC_ID, executed=False)
elif DRY:
    stage_record("g14_materialize", "NOT_EXECUTED", detail="DRY_RUN"); RETENTION = RET.run(RUN_ROOT, [], REP, EXEC_ID, executed=False)
else:
    REAL_AUDIO_TOUCHED = True; PRE_EXISTING = RET.snapshot(RUN_ROOT); (Path(CONFIG["WORKDIR"]) / "stage_work").mkdir(parents=True, exist_ok=True)
    try:
        run_stage("g14_materialize", [VENV_PY, str(SCRIPTS / "g14v2_stage_materialize.py"), str(REP / "stage_g14_materialize.json"), EXEC_ID, str(Path(CONFIG["WORKDIR"]) / "stage_work"), SRC_DIR, str(BUNDLE_ROOT),
                                      json.dumps(CONFIG["RIGHTS"]), json.dumps(CONFIG["G14"]), json.dumps(GATES), json.dumps(CONFIG["PINS"]), CONFIG["EXPORT_DIR"], ASSETS])
    finally:
        RETENTION = RET.run(RUN_ROOT, PRE_EXISTING, REP, EXEC_ID, workdir=str(Path(CONFIG["WORKDIR"]) / "stage_work"), executed=True)
        if RETENTION["status"] != "COMPLETE": block("audio retention %s: %s" % (RETENTION["status"], "; ".join(RETENTION["issues"])[:600]))
        package(False)
    for n in ("g14_materialize",):
        if STAGES.get(n, {}).get("status") != "PASS": block("the stage did not PASS: whatever is in %s is NOT a verified dataset and must not be published" % CONFIG["EXPORT_DIR"])
''')
else:
    code(common_gates + r'''
cands = [str(p) for pat in ("datasets/*/%s", "%s") for p in Path(CONFIG["INPUT_ROOT"]).glob(pat % CONFIG["DATASET_SLUG"]) if (p / "SHA256SUMS").is_file()]
DATASET_DIR = cands[0] if len(cands) == 1 else None
(REP / "dataset_resolution.json").write_text(json.dumps({"candidates": cands, "chosen": DATASET_DIR, "slug": CONFIG["DATASET_SLUG"]}, indent=1))
gate_check("dataset_mounted", DATASET_DIR is not None, "expected exactly one mounted directory with SHA256SUMS; found %s" % cands)
(REP / "gates.json").write_text(json.dumps({"gates": GATES, "why_closed": WHY}, indent=1))
REAL_OK = all(GATES.values())
if REAL_OK: RIGHTS_CLEARED = True; record("data_gate", "PASS", "all gates satisfied: %s" % sorted(GATES))
else: RIGHTS_CLEARED = False; record("data_gate", "BLOCKED", "; ".join(WHY)); block("G1.4 verify blocked: " + "; ".join(WHY))
''')
    code(r'''
# ===== stage: g14_verify =====
if not REAL_OK:
    stage_record("g14_verify", "BLOCKED", detail="gates not satisfied: " + "; ".join(WHY))
elif DRY:
    stage_record("g14_verify", "NOT_EXECUTED", detail="DRY_RUN")
else:
    REAL_AUDIO_TOUCHED = True
    run_stage("g14_verify", [VENV_PY, str(SCRIPTS / "g14_stage_verify.py"), str(REP / "stage_g14_verify.json"), EXEC_ID, str(Path(CONFIG["WORKDIR"]) / "verify_work"), SRC_DIR, DATASET_DIR,
                             json.dumps(CONFIG["RIGHTS"]), json.dumps(CONFIG["VERIFY"]), json.dumps(GATES), json.dumps(CONFIG["PINS"]), ASSETS, CONFIG["ICEFALL_DIR"], str(SCRIPTS)])
''')
code(r'''
# ===== independent acceptance check + final packaging =====
for k in CONFIG["REQUIRED_STAGES"]:
    STAGES.setdefault(k, {"status": "NOT_EXECUTED", "exec_id": EXEC_ID, "detail": "stage cell not run"})
package(True)
rc, so, se = run([sys.executable, str(SCRIPTS / "g14v2_acceptance_check.py"), CONFIG["ZIP_PATH"], "--criteria", CRITERIA, "--out", str(REP / "acceptance_check_in_notebook.json")], "acceptance_check", timeout=600)
print(so[-3000:]); package(True)
print("\nDONE. Evidence:", CONFIG["ZIP_PATH"], "| the authoritative verdict is the checker run again locally on the returned ZIP.")
''')
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in cells:
    if c["cell_type"] == "code": compile("".join(c["source"]), "<cell>", "exec")
open(OUT, "w", encoding="utf-8").write(json.dumps(nb, indent=1))
print("written", OUT, os.path.getsize(OUT), "bytes;", len(cells), "cells; embedded", len(EMBED), "| build_id", BUILD_ID, "| sha256", sha_(OUT))
