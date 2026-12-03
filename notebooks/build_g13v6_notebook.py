#!/usr/bin/env python3
"""Generate notebooks/Gipformer_G1_3_<name>_Kaggle.ipynb (do not hand-edit). Self-contained: every project source it runs is embedded and SHA-256 verified at run time.
Refuses to overwrite an existing notebook. Usage:  python3 notebooks/build_g13v6_notebook.py --name RealAudioPilot_v6
G1.3 Real Audio Pilot v6 (v5 + E-R1 audio retention ONLY; UNCOMPRESSED pinned minimal manifest + mode-aware closure + strict bundle resolver; same pilot plan as v3; STRICT internal_test isolation + SPLIT-AWARE selection: train 3000 s / validation 600 s are TARGETS, not gates): default is BLOCKED (fail-closed gates); nothing real runs unless the USER satisfies every gate. MODE is a constant that no code assigns."""
import argparse, base64, hashlib, json, os, textwrap

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
AP = os.path.join(ROOT, "audio_pipeline"); RV = os.path.join(ROOT, "research", "runtime_verification", "scripts")
CP3_NB = os.path.join(HERE, "Gipformer_CP3_Runtime_Verification_Kaggle.ipynb")
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); args = ap.parse_args()
OUT = os.path.join(HERE, "Gipformer_G1_3_%s_Kaggle.ipynb" % args.name)
if os.path.exists(OUT): raise SystemExit("refusing to overwrite existing notebook: %s" % OUT)
NAME = args.name

EMBED = {}   # dest -> (bytes)
def emb(src, dest): EMBED[dest] = open(src, "rb").read()
srcdir = os.path.join(AP, "src", "prep_v2")
for f in sorted(os.listdir(srcdir)):
    if f.endswith(".py"): emb(os.path.join(srcdir, f), "src/prep_v2/" + f)
emb(os.path.join(AP, "scripts", "g13v5", "g13v5_stage_pilot.py"), "scripts/g13v5_stage_pilot.py"); emb(os.path.join(AP, "scripts", "g13v6", "g13v6_audio_retention.py"), "scripts/g13v6_audio_retention.py"); emb(os.path.join(AP, "scripts", "g13v4", "g13v4_stage_closure.py"), "scripts/g13v4_stage_closure.py")
emb(os.path.join(AP, "scripts", "g12", "g12_common.py"), "scripts/g12_common.py")
for f in ("g12_acceptance_check.py", "g13_acceptance_check.py", "g13v2_acceptance_check.py", "g13v3_acceptance_check.py"): emb(os.path.join(AP, "scripts", f), "scripts/" + f)
emb(os.path.join(AP, "config", "g13_acceptance_criteria.json"), "criteria.json")                       # the FROZEN G1.3 criteria, unchanged
for f in ("cp3_lib.py", "cp3_build.py", "cp3_env_probe.py"): emb(os.path.join(RV, f), "scripts/" + f)
# pinned facts the notebook verifies at run time (computed NOW from the files that exist now)
sha_ = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); BD = os.path.join(AP, "dist", "g13v5-pilot-bundle"); _att = json.load(open(os.path.join(AP, "config", "preflight3_acceptance_attestation.json")))
_plan = json.load(open(os.path.join(ROOT, "research", "training_feasibility", "reports", "g13_v2_plan", "strict_plan_summary.json"))); _plan3 = json.load(open(os.path.join(ROOT, "research", "training_feasibility", "reports", "g13_v3_split_aware", "split_aware_plan_summary.json"))); _bm = json.load(open(os.path.join(BD, "SOURCE_MANIFEST.json")))
PINS = {"MIN_MANIFEST_SHA256": sha_(os.path.join(BD, "pilot_manifest_min.jsonl")), "EXPECTED_MANIFEST_ROWS": json.load(open(os.path.join(BD, "SOURCE_MANIFEST.json")))["rows"], "POLICY_SHA256": sha_(os.path.join(BD, "exp1_p2_v1_policy.json")), "ATTEST_SHA256": sha_(os.path.join(AP, "config", "preflight3_acceptance_attestation.json")),
        "RG_TABLE_SHA256": sha_(os.path.join(BD, "hf_metadata_evidence", "row_group_table.csv")), "EVIDENCE_REPORT_SHA256": sha_(os.path.join(BD, "hf_metadata_evidence", "hf_metadata_report.json")), "PREFLIGHT3_EXEC_ID": _att["run_exec_id"],
        "PREFLIGHT3_ZIP_SHA256": _att["zip_sha256"], "PREFLIGHT3_CHECKER_OUTPUT_SHA256": _att["checker_output_sha256"], "G12_CRITERIA_SHA256": sha_(os.path.join(AP, "config", "g12_acceptance_criteria.json")),
        "EXPECTED_COUNTS": _bm["membership"], "EXPECTED_ROW_GROUPS": 499, "EXPECTED_CLEAN_ROW_GROUPS": _plan["clean_row_groups"], "PLAN_FINGERPRINT": _plan3["plan_fingerprint"], "PLANNED_AUDIO_CHUNK_BYTES": _plan3["planned_audio_chunk_bytes"], "PLANNED_SELECTED_SAMPLES": _plan3["selected_samples"], "SPLIT_TARGETS": _plan3["split_targets"]}
EMB_SHA = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(EMBED.items())}
BUILDER_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
BUILD_ID = hashlib.sha256(json.dumps({"embedded": EMB_SHA, "builder_sha256": BUILDER_SHA, "name": NAME}, sort_keys=True).encode()).hexdigest()
BUILD_IDENTITY = {"notebook_name": NAME, "builder": "notebooks/build_g13v6_notebook.py", "builder_sha256": BUILDER_SHA, "build_id": BUILD_ID, "notebook_file_sha256": "NOT_AVAILABLE_AT_RUNTIME (a file cannot contain its own hash; record it outside the notebook)"}
EMB_B64 = {k: base64.b64encode(v).decode() for k, v in sorted(EMBED.items())}

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.replace("@@NAME@@", NAME).strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})
cp3 = json.load(open(CP3_NB, encoding="utf-8"))
def cp3_cell(i, marker):
    s = "".join(cp3["cells"][i]["source"]); assert marker in s.split("\n")[0], (i, s.split("\n")[0]); return s
def dry_wrap(text, names):
    return "if DRY:\n" + "".join('    record(%r, "NOT_EXECUTED", "DRY_RUN: skipped")\n' % n for n in names) + "else:\n" + textwrap.indent(text, "    ")



md(r"""
# Gipformer G1.3 — Real Audio Pilot v6 (= v5 plan, gates, bundle, stages and checker; ONLY addition: audio cleanup after the pilot stage) — **fail-closed**

**NOTEBOOK_PREPARED ≠ REAL_AUDIO_PILOT_READY.** As shipped this notebook does **nothing with real audio**: every gate is closed. It authorises nothing, does not change `LICENSE_UNRESOLVED`, and a PASS says nothing about dataset readiness or ASR quality.

**Strict isolation (pilot restriction only):** splits are not row-group aligned, so a row group is fetched ONLY if it contains no `internal_test` row at all (ALL internal_test rows counted, eligible or not) and no unknown row; the composition is derived from the live ids, re-checked at the reader before any audio request, and the plan is pinned (fingerprint) and written before the first audio request. The 3,600 s target is NOT a minimum: no bound is raised to reach it.

**Gates (ALL by the USER):** RESOLVED `RIGHTS` (+ approval + approved revision) · `REAL_PILOT_APPROVED_BY_USER=True` · revision = pin · minimal bundle verified (pinned SHA-256s: manifest, policy, evidence, source manifest) · Preflight3 attestation verified · bounds present and NOT above the approved ones (512 MiB / 64 MiB / overshoot 3.0 / channel share 0.05) · storage preflight (≥ 5 GiB headroom) · closure PASS (incl. `pyarrow==25.0.1`).
**Manual setup (nothing is uploaded by this notebook):** (1) `python3 -I audio_pipeline/scripts/build_pilot_bundle_v5.py` → `audio_pipeline/dist/g13v5-pilot-bundle/` (23.9 MB, EXACTLY 8 allowlisted files; the minimal manifest is the UNCOMPRESSED `pilot_manifest_min.jsonl` because Kaggle decompresses `.gz` uploads; metadata only: no transcripts/labels/spans; no report ZIP/logs) and verify it with `python3 -I audio_pipeline/scripts/verify_pilot_bundle_v5.py audio_pipeline/dist/g13v5-pilot-bundle`; (2) YOU upload THAT directory (and nothing else in it) as a private Kaggle Dataset named `g13v5-pilot-bundle` (upload the 8 files themselves, or ONE ZIP built OUTSIDE the bundle directory with the documented command; whether Kaggle extracts a ZIP unchanged is NOT verified, so `bundle_resolution.json` in the result ZIP records the names, sizes and SHA-256 of what is actually mounted) (a rights question for G0) and attach it; the notebook finds it at `/kaggle/input/datasets/<owner>/g13v5-pilot-bundle` (the layout observed on Kaggle; also `/kaggle/input/g13v5-pilot-bundle`, or a single directory carrying SOURCE_MANIFEST.json under /kaggle/input), re-verifies the exact inventory + pinned hashes + attestation and writes `bundle_resolution.json` (missing / ambiguous / invalid bundle ⇒ gate closed, no fallback); (3) set the gates in CONFIG; Internet **On**; no accelerator needed; (4) Run All; download `/kaggle/working/g1_3_reports_@@NAME@@.zip` → `audio_pipeline/reports/g1_3_reports_@@NAME@@.zip`.
""")

code(r"""
# ===== CONFIG (every gate defaults to CLOSED; bounds are the user-approved PROVISIONAL pilot values) =====
CONFIG = dict(
    MODE="REAL_AUDIO_PILOT", RUN_ID="g13-@@NAME@@", DRY_RUN=False, LOCAL_MOCK=False,
    WORKDIR="/kaggle/working/g13_@@NAME@@", REPORT_DIR="/kaggle/working/g13_reports_@@NAME@@", ZIP_PATH="/kaggle/working/g1_3_reports_@@NAME@@.zip",
    ENV_DIR="/kaggle/working/gipformer-train-env", ICEFALL_DIR="/kaggle/working/icefall", ICEFALL_URL="https://github.com/k2-fsa/icefall.git", ICEFALL_COMMIT="f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1", SYSTEM_PYTHON312="/usr/bin/python3.12",
    TORCH_PINS=["torch==2.8.0", "torchaudio==2.8.0"], K2_PIN="k2==1.24.4.dev20250807+cuda12.8.torch2.8.0", KALDIFEAT_PIN="kaldifeat==1.25.5.dev20250807+cuda12.8.torch2.8.0",
    TORCH_INDEX="https://download.pytorch.org/whl/cu128", K2_FIND_LINKS="https://k2-fsa.github.io/k2/cuda.html", KALDIFEAT_FIND_LINKS="https://csukuangfj.github.io/kaldifeat/cuda.html",
    EXTRA_PIPS=["lhotse==1.33.0", "sentencepiece==0.2.1", "kaldialign", "numpy<2", "soundfile", "huggingface_hub", "urllib3==2.8.0", "requests==2.34.2", "pypinyin==0.50.0", "tensorboard==2.21.0", "pyarrow==25.0.1"],
    INSTALL_ENV=True, STAGE_TIMEOUT_SECONDS=dict(closure=600, real_audio_pilot=10800), MAX_ZIP_MEMBER_MB=20, REQUIRED_STAGES=["closure", "real_audio_pilot"],
    RIGHTS={"dataset": {"license_status": "LICENSE_UNRESOLVED", "real_audio_execution_approved_by_user": False, "approved_dataset_revision": ""}},
    REAL_PILOT_APPROVED_BY_USER=False, HF_METADATA_ONLY_VERIFICATION_APPROVED=False,
    DATASET_REVISION="21beffb18c4974550a4bec66adb59c516cad1947", BUNDLE_DIR="/kaggle/input/g13v5-pilot-bundle", BUNDLE_SLUG="g13v5-pilot-bundle", INPUT_ROOT="/kaggle/input", ATTESTATION_NAME="preflight3_acceptance_attestation.json",
    PILOT=dict(target_seconds=3600, split_targets=dict(train=3000, validation=600), seed=0, overshoot=3.0, max_channel_share=0.05, max_download_bytes=512 * 1024 * 1024, max_rowgroup_audio_bytes=64 * 1024 * 1024,
               shard_max_bytes=16 * 1024 * 1024, shard_max_members=128, cache_bytes=48 * 1024 * 1024, wav_policy="keep", min_free_bytes=5 * 1024 ** 3, loader_max_duration=30.0),
    APPROVED_MAX=dict(max_download_bytes=512 * 1024 * 1024, max_rowgroup_audio_bytes=64 * 1024 * 1024, overshoot=3.0, max_channel_share=0.05),    # the notebook refuses bounds ABOVE these
    PINS=@@PINS@@,
)
print("CONFIG loaded | MODE =", CONFIG["MODE"], "| all gates closed by default; nothing has been run yet.")
""".replace("@@NAME@@", NAME).replace("@@PINS@@", json.dumps(PINS, indent=4)))

code(cp3_cell(2, "helpers: ledger").replace("# ===== helpers: ledger, stop mechanism, command runner =====", "# ===== helpers (re-used verbatim from the accepted CP3 notebook) =====", 1))

code(r"""
# ===== helpers 2: execution id, stale-report quarantine, stage ledger, safe incremental packaging =====
import zipfile, uuid, base64
T_START = time.time()
EXEC_ID = "%s-%s-%s" % (CONFIG["RUN_ID"], datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"), uuid.uuid4().hex[:8])
print("EXEC_ID =", EXEC_ID)
_ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")
if any(REP.iterdir()): REP.rename(REP.parent / (REP.name + "_STALE_" + _ts)); REP.mkdir(); print("moved a non-empty report dir from an earlier session aside (not packaged)")
if os.path.exists(CONFIG["ZIP_PATH"]): os.rename(CONFIG["ZIP_PATH"], CONFIG["ZIP_PATH"] + ".STALE_" + _ts)
ON_KAGGLE = os.path.isdir("/kaggle/input"); DRY = bool(CONFIG["DRY_RUN"]) or not ON_KAGGLE
MODE = CONFIG["MODE"]; assert MODE in ("SYNTHETIC_PREFLIGHT", "REAL_AUDIO_PILOT"), MODE
STAGES = {}; FORBIDDEN_SUFFIX = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".parquet", ".pt", ".pth", ".safetensors", ".ckpt", ".npz", ".whl", ".zip")
def save_ledger():
    (REP / "execution_ledger.json").write_text(json.dumps({"exec_id": EXEC_ID, "stages": STAGES, "prerequisites": LEDGER, "blockers": BLOCKERS, "saved_utc": now()}, indent=2))
def stage_record(name, status, **kw): STAGES[name] = dict(status=status, at_utc=now(), exec_id=EXEC_ID, **kw); save_ledger()
RIGHTS_CLEARED = False; REAL_AUDIO_TOUCHED = False
def write_meta(final=False):
    real_kaggle = bool(ON_KAGGLE and not DRY and not CONFIG.get("LOCAL_MOCK"))
    meta = {"exec_id": EXEC_ID, "mode": MODE, "provenance_kind": "KAGGLE_EXECUTION" if real_kaggle else "LOCAL_TEST_ONLY", "executed_on_kaggle": real_kaggle,
            "required_stages": CONFIG["REQUIRED_STAGES"], "build_identity": globals().get("BUILD_IDENTITY"), "local_mock": bool(CONFIG.get("LOCAL_MOCK")), "attestation_verified": bool(globals().get("ATTEST_OK")),
            "rights_gate_cleared": bool(RIGHTS_CLEARED), "real_audio_touched": bool(REAL_AUDIO_TOUCHED), "final": bool(final), "written_utc": now(), "elapsed_seconds": round(time.time() - T_START, 1),
            "python": sys.version, "config_sha256": hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(), "workdir": CONFIG["WORKDIR"],
            "gpu_quota": "NOT_OBSERVABLE_FROM_RUNTIME", "saved_versions_and_account_storage": "NOT_OBSERVABLE_FROM_RUNTIME"}
    (REP / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    lines = ["# G1.2 blockers / failures (auto-generated)", ""] + (["- " + b for b in BLOCKERS] if BLOCKERS else ["(none recorded)"]) + ["", "## Stage ledger"] + ["- %s: %s" % (k, v["status"]) for k, v in STAGES.items()]
    (REP / "blockers.md").write_text("\n".join(lines))
def package(final=False):
    write_meta(final); save_ledger(); files = {}
    for p in sorted(REP.rglob("*")):
        if p.is_file() and p.name != "artifact_manifest.json": files[str(p.relative_to(REP))] = p
    for p in sorted((Path(CONFIG["WORKDIR"]) / "logs").glob("*.log")): files["logs/" + p.name] = p
    keep, skipped = {}, []
    for n, p in files.items():
        if p.name.lower().endswith(FORBIDDEN_SUFFIX) or p.stat().st_size > CONFIG["MAX_ZIP_MEMBER_MB"] * 2 ** 20: skipped.append(n)
        else: keep[n] = p
    man = {}; tmp = CONFIG["ZIP_PATH"] + ".part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n, p in keep.items():
            data = p.read_bytes()
            if n.startswith("logs/") and len(data) > 200000: data = b"[truncated]\n" + data[-200000:]
            man[n] = hashlib.sha256(data).hexdigest(); z.writestr(n, data)
        mj = json.dumps({"files": man, "skipped_forbidden_or_large": skipped, "final": final, "at_utc": now()}, indent=1).encode(); z.writestr("artifact_manifest.json", mj)
    os.replace(tmp, CONFIG["ZIP_PATH"]); (REP / "artifact_manifest.json").write_bytes(mj)
    print("packaged %d files -> %s (final=%s) skipped=%s" % (len(keep), CONFIG["ZIP_PATH"], final, skipped))
def prereq_status(n): return (LEDGER.get(n) or STAGES.get(n) or {}).get("status")
def gate(*needs):
    # None when every named prerequisite is PASS; otherwise the reason (-> the dependent stage is BLOCKED, never silently skipped or faked)
    bad = ["%s=%s" % (n, prereq_status(n) or "NOT_RUN") for n in needs if prereq_status(n) != "PASS"]
    return "; ".join(bad) or None
def run_stage(name, argv, timeout=None):
    out = REP / ("stage_%s.json" % name)
    if out.exists(): out.unlink()
    rc, so, se = run(argv, "stage_" + name, timeout=timeout or CONFIG["STAGE_TIMEOUT_SECONDS"].get(name, 900))
    if out.exists():
        doc = json.load(open(out)); ok = doc.get("meta", {}).get("exec_id") == EXEC_ID
        stage_record(name, doc["status"] if ok else "FAIL", detail=("hard_failures=%s" % doc.get("hard_failures")) if ok else "STALE/FOREIGN report (exec_id mismatch)")
    else:
        stage_record(name, "FAIL", detail="no report written; rc=%s; stderr tail=%s" % (rc, se[-400:])); block("stage %s produced no report (rc=%s)" % (name, rc))
    package(False)
print("helpers 2 ready | MODE =", MODE, "| DRY =", DRY)
""")

code("# ===== embedded project sources (SHA-256 verified) =====\nBUILD_IDENTITY = %s\nEMBEDDED_SHA256 = %s\nEMBEDDED_B64 = %s\n" % (json.dumps(BUILD_IDENTITY, indent=1), json.dumps(EMB_SHA, indent=1), json.dumps(EMB_B64)) + r"""
mism = []
for rel, b64 in EMBEDDED_B64.items():
    dest = Path(CONFIG["WORKDIR"]) / rel; dest.parent.mkdir(parents=True, exist_ok=True); data = base64.b64decode(b64); dest.write_bytes(data)
    if hashlib.sha256(data).hexdigest() != EMBEDDED_SHA256[rel]: mism.append(rel)
SCRIPTS = Path(CONFIG["WORKDIR"]) / "scripts"; PREP_SRC = str(Path(CONFIG["WORKDIR"]) / "src"); CRITERIA = str(Path(CONFIG["WORKDIR"]) / "criteria.json"); BPE = str(Path(CONFIG["WORKDIR"]) / "bpe.model")
actual = {rel: sha256(str(Path(CONFIG["WORKDIR"]) / rel)) for rel in EMBEDDED_B64}
(REP / "source_manifest.json").write_text(json.dumps({"embedded_expected": EMBEDDED_SHA256, "actual": actual, "mismatches": mism, "all_verified": not mism and actual == EMBEDDED_SHA256}, indent=1))
shutil.copy(CRITERIA, REP / "acceptance_criteria_snapshot.json"); (REP / "config_snapshot.json").write_text(json.dumps(CONFIG, indent=2))
assert not mism, "embedded source corrupted: %s" % mism
record("sources", "PASS", "%d embedded files verified" % len(actual))
""")

code(cp3_cell(9, "CP3.1-a").replace('"env_system", timeout=300)', '"env_system", timeout=300)', 1).replace(', "--gpu-matmul"]', ']', 1)
     .replace('ok = len(gpus) >= 1 and all(g.get("fp16_matmul_finite") is True for g in gpus)', 'ok = True   # G1.2: GPU is not used by this notebook', 1))
code(dry_wrap(cp3_cell(10, "CP3.1-b"), ["venv_install"]))
code(r"""
# ===== stage: closure (dependency closure probe incl. pyarrow; runs whenever the venv was installed) =====
if DRY: stage_record("closure", "NOT_EXECUTED", detail="DRY_RUN")
elif prereq_status("venv_install") != "PASS": stage_record("closure", "BLOCKED", detail="venv_install=%s" % prereq_status("venv_install"))
else:
    uv = shutil.which("uv")
    rc1, o1, e1 = run([uv, "pip", "check", "--python", VENV_PY], "uv_pip_check", 300)
    rc2, o2, e2 = run([uv, "pip", "freeze", "--python", VENV_PY], "uv_pip_freeze", 300)
    (REP / "pip_freeze.txt").write_text(o2); (REP / "pip_check.json").write_text(json.dumps({"rc": rc1, "out": (o1 + e1)[-1500:]}))
    run_stage("closure", [VENV_PY, str(SCRIPTS / "g13v4_stage_closure.py"), str(REP / "stage_closure.json"), EXEC_ID, CRITERIA, str(REP / "pip_check.json"), MODE])
""")
code(dry_wrap(cp3_cell(11, "CP3.1-c").replace(', "--gpu-matmul"]', ']', 1).replace('gpu_ok = td.get("cuda_available") and all(g.get("fp16_matmul_finite") is True for g in td.get("gpus", []))', 'gpu_ok = True   # G1.2: CPU-only checks', 1), ["venv_probe"]))
ICE = cp3_cell(12, "CP3.1-d"); assert 'require("venv_probe")' in ICE
code(dry_wrap(ICE.replace('require("venv_probe")', 'require("env_system")', 1).replace("# ===== CP3.1-d  icefall", "# ===== CP3.1-d  icefall (G1.2: needs only git + env_system; independent of the Lhotse import probe)", 1), ["icefall"]))

code(r"""
# ===== gates (FAIL CLOSED). MODE is read once; no code assigns it. Free text is never a gate. =====
sys.path.insert(0, PREP_SRC)
from prep_v2 import rights_gate as RG
RIGHTS = RG.from_project_config(CONFIG["RIGHTS"]); GATES = {}; WHY = []; ATTEST_OK = False
def gate_check(name, ok, why):
    GATES[name] = bool(ok)
    if not ok: WHY.append("%s: %s" % (name, why))
PIN = CONFIG["PINS"]
from prep_v2 import bundle_resolver_v5 as BR
def _sha(p): return sha256(str(p))
emb_src = {k[len("src/"):]: v for k, v in EMBEDDED_SHA256.items() if k.startswith("src/prep_v2/")}
RES = BR.resolve(CONFIG["BUNDLE_DIR"], CONFIG["BUNDLE_SLUG"], CONFIG["INPUT_ROOT"], PIN, emb_src, CONFIG["ATTESTATION_NAME"])
(REP / "bundle_resolution.json").write_text(json.dumps({k: v for k, v in RES.items()}, indent=1, default=str))
print("bundle resolution:", RES["status"], "| root:", RES["root"], "| candidates:", RES["candidates"], "|", "; ".join(RES["reasons"]) or "verified")
BUNDLE_ROOT = RES["root"] if RES["ok"] else None
gate_check("bundle", RES["ok"] or (RES["verification"] or {}).get("ok") is True, "bundle %s: %s" % (RES["status"], "; ".join(RES["reasons"])))
ATTEST_OK = bool(RES["ok"] and (RES["attestation"] or {}).get("ok")); gate_check("attestation", ATTEST_OK, "; ".join((RES["attestation"] or {}).get("reasons", [])) or "no verified bundle: attestation not accepted (never skipped)")
gate_check("rights", RIGHTS.reason is None, RIGHTS.reason)
gate_check("user_approval", CONFIG["REAL_PILOT_APPROVED_BY_USER"] is True, "REAL_PILOT_APPROVED_BY_USER is not the literal True")
gate_check("revision", CONFIG["DATASET_REVISION"] == RG.PINNED_REVISION, "DATASET_REVISION != pinned revision")
P = CONFIG["PILOT"]; AM = CONFIG["APPROVED_MAX"]; miss = [k for k in ("shard_max_bytes", "shard_max_members", "cache_bytes", "max_download_bytes", "max_rowgroup_audio_bytes", "min_free_bytes", "target_seconds", "overshoot", "max_channel_share", "seed") if P.get(k) is None]
above = [k for k, v in AM.items() if P.get(k) is not None and P[k] > v]
ST = P.get("split_targets"); splits_ok = isinstance(ST, dict) and set(ST) == {"train", "validation"} and all(isinstance(v, (int, float)) and v > 0 for v in ST.values()) and sum(ST.values()) == P.get("target_seconds")
gate_check("bounds", not miss and not above and splits_ok and P.get("min_free_bytes", 0) >= 5 * 1024 ** 3 and P.get("wav_policy") in ("keep", "delete"), "missing %s / ABOVE the approved bounds %s / split_targets must be {train, validation} summing to target_seconds (targets, not gates) / headroom must be >= 5 GiB" % (miss, above))
try:
    free = shutil.disk_usage(os.path.dirname(CONFIG["WORKDIR"]) if os.path.isdir(os.path.dirname(CONFIG["WORKDIR"])) else "/").free; wav = int(P["target_seconds"] * 32000 * 1.5)
    est = 3 * wav + int(P["cache_bytes"] or 0) + 64 * 2 ** 20; sp_ok = free - est >= (P.get("min_free_bytes") or 0)
    gate_check("storage_preflight", sp_ok, "free %d B - estimated peak %d B < required headroom %s B" % (free, est, P.get("min_free_bytes"))); STORAGE_PREFLIGHT = {"free_bytes": free, "estimated_peak_bytes": est, "required_headroom": P.get("min_free_bytes")}
except Exception as e: gate_check("storage_preflight", False, repr(e)); STORAGE_PREFLIGHT = {}
gate_check("environment", prereq_status("closure") == "PASS" and prereq_status("venv_probe") == "PASS", "closure=%s venv_probe=%s" % (prereq_status("closure"), prereq_status("venv_probe")))
(REP / "gates.json").write_text(json.dumps({"gates": GATES, "why_closed": WHY, "storage_preflight": STORAGE_PREFLIGHT}, indent=1))
CONFIG["REQUIRED_STAGES"] = ["closure", "real_audio_pilot"]; REAL_OK = all(GATES.values())
if REAL_OK: RIGHTS_CLEARED = True; record("real_pilot_gate", "PASS", "all gates satisfied by the user: %s" % sorted(GATES))
else: RIGHTS_CLEARED = False; record("real_pilot_gate", "BLOCKED", "; ".join(WHY)); block("REAL_AUDIO_PILOT blocked: " + "; ".join(WHY))
""")
code(r"""
# ===== stage: real_audio_pilot (STRICT; runs ONLY when every gate is satisfied; otherwise recorded BLOCKED and nothing real happens) =====
# E-R1 audio retention (v6): AFTER the stage has finished all QA/hash/FLAC/loader/feature work, remove only the audio and caches THIS execution created under pilot_work/pilot (allowlist; no symlink following); keep ledger + provenance.
sys.path.insert(0, str(SCRIPTS))
import g13v6_audio_retention as RET
PILOT_AUDIO_ROOT = Path(CONFIG["WORKDIR"]) / "pilot_work" / "pilot"; PILOT_STARTED = False
if not REAL_OK:
    stage_record("real_audio_pilot", "BLOCKED", detail="gates not satisfied: " + "; ".join(WHY)); RETENTION = RET.run(PILOT_AUDIO_ROOT, [], REP, EXEC_ID, executed=False)
elif DRY:
    stage_record("real_audio_pilot", "NOT_EXECUTED", detail="DRY_RUN"); RETENTION = RET.run(PILOT_AUDIO_ROOT, [], REP, EXEC_ID, executed=False)
else:
    REAL_AUDIO_TOUCHED = True; PILOT_STARTED = True; PRE_EXISTING = RET.snapshot(PILOT_AUDIO_ROOT)
    try:
        run_stage("real_audio_pilot", [VENV_PY, str(SCRIPTS / "g13v5_stage_pilot.py"), str(REP / "stage_real_audio_pilot.json"), EXEC_ID, str(Path(CONFIG["WORKDIR"]) / "pilot_work"), PREP_SRC, str(BUNDLE_ROOT),
                                       json.dumps(CONFIG["RIGHTS"]), json.dumps(CONFIG["PILOT"]), json.dumps(GATES), json.dumps(CONFIG["PINS"])])
    finally:                                                     # also on stage failure, timeout or exception (NOT if the whole kernel is killed)
        RETENTION = RET.run(PILOT_AUDIO_ROOT, PRE_EXISTING, REP, EXEC_ID, workdir=CONFIG["WORKDIR"], executed=True)
        if RETENTION["status"] != "COMPLETE": block("audio retention %s: %s" % (RETENTION["status"], "; ".join(RETENTION["issues"])[:600]))
        package(False)
""")
code(r"""
# ===== independent acceptance check + final packaging =====
for k in CONFIG["REQUIRED_STAGES"]:
    STAGES.setdefault(k, {"status": "NOT_EXECUTED", "exec_id": EXEC_ID, "detail": "stage cell not run"})
package(True)
rc, so, se = run([sys.executable, str(SCRIPTS / "g13v3_acceptance_check.py"), CONFIG["ZIP_PATH"], "--criteria", CRITERIA, "--out", str(REP / "acceptance_check_in_notebook.json")], "acceptance_check", timeout=300)
print(so[-2500:]); package(True)
print("\nDONE. Download:", CONFIG["ZIP_PATH"], "| the authoritative verdict is the checker run again locally on the returned ZIP (in-notebook output is informational).")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
open(OUT, "w", encoding="utf-8").write(json.dumps(nb, indent=1))
print("written", OUT, len(cells), "cells; embedded files:", len(EMBED))
