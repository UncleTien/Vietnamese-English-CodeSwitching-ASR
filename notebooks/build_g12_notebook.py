#!/usr/bin/env python3
"""Generate notebooks/Gipformer_G1_2_<name>_Kaggle.ipynb (do not hand-edit). Self-contained: every project source it runs is embedded and SHA-256 verified at run time.
Refuses to overwrite an existing notebook. Usage:  python3 notebooks/build_g12_notebook.py --name Preflight1
Modes (CONFIG["MODE"], never changed by code): SYNTHETIC_PREFLIGHT (default; no real audio, rights gate irrelevant) | REAL_AUDIO_PILOT (blocked unless rights + approval + prerequisites)."""
import argparse, base64, hashlib, json, os, textwrap

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
AP = os.path.join(ROOT, "audio_pipeline"); RV = os.path.join(ROOT, "research", "runtime_verification", "scripts")
CP3_NB = os.path.join(HERE, "Gipformer_CP3_Runtime_Verification_Kaggle.ipynb")
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); args = ap.parse_args()
OUT = os.path.join(HERE, "Gipformer_G1_2_%s_Kaggle.ipynb" % args.name)
if os.path.exists(OUT): raise SystemExit("refusing to overwrite existing notebook: %s" % OUT)
NAME = args.name

EMBED = {}   # dest -> (bytes)
def emb(src, dest): EMBED[dest] = open(src, "rb").read()
srcdir = os.path.join(AP, "src", "prep_v2")
for f in sorted(os.listdir(srcdir)):
    if f.endswith(".py"): emb(os.path.join(srcdir, f), "src/prep_v2/" + f)
sd = os.path.join(AP, "scripts", "g12")
for f in sorted(os.listdir(sd)):
    if f.endswith(".py"): emb(os.path.join(sd, f), "scripts/" + f)
emb(os.path.join(AP, "scripts", "g12_acceptance_check.py"), "scripts/g12_acceptance_check.py")
emb(os.path.join(AP, "config", "g12_acceptance_criteria.json"), "criteria.json")
for f in ("cp3_lib.py", "cp3_build.py", "cp3_env_probe.py"): emb(os.path.join(RV, f), "scripts/" + f)
emb(os.path.join(ROOT, "research", "dataset_v2", "outputs", "tokenizer_artifacts", "bpe.model"), "bpe.model")
EMB_SHA = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(EMBED.items())}
BUILDER_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
BUILD_ID = hashlib.sha256(json.dumps({"embedded": EMB_SHA, "builder_sha256": BUILDER_SHA, "name": NAME}, sort_keys=True).encode()).hexdigest()
BUILD_IDENTITY = {"notebook_name": NAME, "builder": "notebooks/build_g12_notebook.py", "builder_sha256": BUILDER_SHA, "build_id": BUILD_ID, "notebook_file_sha256": "NOT_AVAILABLE_AT_RUNTIME (a file cannot contain its own hash; record it outside the notebook)"}
EMB_B64 = {k: base64.b64encode(v).decode() for k, v in sorted(EMBED.items())}

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})
cp3 = json.load(open(CP3_NB, encoding="utf-8"))
def cp3_cell(i, marker):
    s = "".join(cp3["cells"][i]["source"]); assert marker in s.split("\n")[0], (i, s.split("\n")[0]); return s
def dry_wrap(text, names):
    return "if DRY:\n" + "".join('    record(%r, "NOT_EXECUTED", "DRY_RUN: skipped")\n' % n for n in names) + "else:\n" + textwrap.indent(text, "    ")

md(r"""
# Gipformer G1.2 — recipe integration & data-pipeline preflight (Kaggle)

**Default = `SYNTHETIC_PREFLIGHT`.** No dataset audio is downloaded or read, no model weights are used, no training, no inference, no benchmark. It verifies, on the real pinned stack
(torch 2.8.0+cu128, **Lhotse 1.33.0**, kaldifeat 1.25.5, icefall `f8c8578c…`): (1) pinned-recipe facts (feature config, frame/length rules, source hashes); (2) native Lhotse integration over FLAC
shards (RecordingSet/SupervisionSet/CutSet, DynamicBucketingSampler + state_dict resume, K2SpeechRecognitionDataset + OnTheFlyFeatures, tokenisation); (3) storage/recovery drills and an honest storage budget.
Everything uses **synthetic** audio: it says nothing about real-data readiness, FLAC ratio on speech, or throughput.

**`REAL_AUDIO_PILOT` is a different mode that this notebook never enters on its own.** It is blocked unless `CONFIG["RIGHTS"]` is cleared by the user (resolved licence status + approval + revision), `REAL_PILOT_APPROVED_BY_USER` is `True`,
a passing SYNTHETIC_PREFLIGHT acceptance file is supplied, and every pilot bound is set explicitly. Until the data rights are resolved, leave `MODE` as is.

**Steps:** Accelerator any (GPU not used), Internet On, **Run All**, download `/kaggle/working/g1_2_reports_@@NAME@@.zip`, save it under `audio_pipeline/reports/` with exactly that name (never reuse another run's name).
""")

code(r"""
# ===== CONFIG =====
CONFIG = dict(
    MODE="SYNTHETIC_PREFLIGHT",        # SYNTHETIC_PREFLIGHT | REAL_AUDIO_PILOT   (code never reassigns this)
    RUN_ID="g12-@@NAME@@",
    DRY_RUN=False,                     # True only in local orchestration tests
    WORKDIR="/kaggle/working/g12_@@NAME@@",
    REPORT_DIR="/kaggle/working/g12_reports_@@NAME@@",
    ZIP_PATH="/kaggle/working/g1_2_reports_@@NAME@@.zip",
    ENV_DIR="/kaggle/working/gipformer-train-env",
    ICEFALL_DIR="/kaggle/working/icefall",
    ICEFALL_URL="https://github.com/k2-fsa/icefall.git",
    ICEFALL_COMMIT="f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1",
    SYSTEM_PYTHON312="/usr/bin/python3.12",
    TORCH_PINS=["torch==2.8.0", "torchaudio==2.8.0"],
    K2_PIN="k2==1.24.4.dev20250807+cuda12.8.torch2.8.0",
    KALDIFEAT_PIN="kaldifeat==1.25.5.dev20250807+cuda12.8.torch2.8.0",
    TORCH_INDEX="https://download.pytorch.org/whl/cu128",
    K2_FIND_LINKS="https://k2-fsa.github.io/k2/cuda.html",
    KALDIFEAT_FIND_LINKS="https://csukuangfj.github.io/kaldifeat/cuda.html",
    # Preflight2: + urllib3/requests (lhotse 1.33.0 imports urllib3 undeclared) + pypinyin/tensorboard (icefall.utils imports them). Versions = those that worked with this exact stack in the accepted CP3 run.
    EXTRA_PIPS=["lhotse==1.33.0", "sentencepiece==0.2.1", "kaldialign", "numpy<2", "soundfile", "huggingface_hub",
                "urllib3==2.8.0", "requests==2.34.2", "pypinyin==0.50.0", "tensorboard==2.21.0"],
    REQUIRED_STAGES=["closure", "recipe", "lhotse", "storage"],
    LOCAL_MOCK=False,                  # set ONLY by local mocked-orchestration tests; forces provenance LOCAL_TEST_ONLY
    # PROVISIONAL pilot bounds proposed after Preflight1 (documentation only: NOT read by any code, NOT applied, NOT production):
    PILOT_PROVISIONAL_PROPOSED=dict(shard_max_bytes=16 * 2**20, shard_max_members=128, cache_bytes=48 * 2**20, wav_policy="keep", min_free_gib_headroom=5),
    INSTALL_ENV=True,
    STAGE_TIMEOUT_SECONDS=dict(closure=600, recipe=900, lhotse=1200, storage=600, real_audio_pilot=7200),
    MAX_ZIP_MEMBER_MB=20,
    # ---------- rights / real-pilot gates (all must be satisfied by the USER; none has a default that opens) ----------
    RIGHTS={"dataset": {"license_status": "LICENSE_UNRESOLVED", "real_audio_execution_approved_by_user": False, "approved_dataset_revision": ""}},
    REAL_PILOT_APPROVED_BY_USER=False,
    SYNTHETIC_ACCEPTANCE_REPORT="",    # path to a checker output with overall == "PASS" for a SYNTHETIC_PREFLIGHT run (required for the real pilot)
    BUNDLE_DIR="/kaggle/input/codeswitch-om-prep-v2-bundle",
    PILOT=dict(target_seconds=3600, seed=0, shard_max_bytes=None, shard_max_members=None, cache_bytes=None),   # None = must be chosen explicitly; no default from synthetic data
)
print("CONFIG loaded | MODE =", CONFIG["MODE"], "| nothing has been run yet.")
""".replace("@@NAME@@", NAME))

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
            "required_stages": CONFIG["REQUIRED_STAGES"], "build_identity": globals().get("BUILD_IDENTITY"), "local_mock": bool(CONFIG.get("LOCAL_MOCK")),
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

code(r"""
# ===== mode / rights isolation (MODE is read once; nothing below assigns it) =====
sys.path.insert(0, PREP_SRC)
from prep_v2 import rights_gate as RG
RIGHTS = RG.from_project_config(CONFIG["RIGHTS"])
if MODE == "SYNTHETIC_PREFLIGHT":
    RIGHTS_CLEARED = False                              # rights are not consulted and never opened by this mode, whatever CONFIG["RIGHTS"] says
    print("SYNTHETIC_PREFLIGHT: no real audio will be touched; rights gate treated as CLOSED. (configured rights status: %s)" % (RIGHTS.reason or "cleared by user"))
else:
    prereq = []
    if RIGHTS.reason is not None: prereq.append("rights gate closed: " + RIGHTS.reason)
    if CONFIG["REAL_PILOT_APPROVED_BY_USER"] is not True: prereq.append("REAL_PILOT_APPROVED_BY_USER is not True")
    try:
        sa = json.load(open(CONFIG["SYNTHETIC_ACCEPTANCE_REPORT"]));
        if sa.get("overall") != "PASS" or sa.get("mode") != "SYNTHETIC_PREFLIGHT": prereq.append("SYNTHETIC_ACCEPTANCE_REPORT is not a PASS of SYNTHETIC_PREFLIGHT")
    except Exception as e: prereq.append("SYNTHETIC_ACCEPTANCE_REPORT unreadable: %r" % e)
    P = CONFIG["PILOT"]
    for k in ("shard_max_bytes", "shard_max_members", "cache_bytes"):
        if P.get(k) is None: prereq.append("PILOT.%s not set explicitly" % k)
    if prereq:
        RIGHTS_CLEARED = False; record("real_pilot_gate", "BLOCKED", "; ".join(prereq)); block("REAL_AUDIO_PILOT blocked: " + "; ".join(prereq))
    else: RIGHTS_CLEARED = True; record("real_pilot_gate", "PASS", "all gates satisfied by the user")
""")

code(cp3_cell(9, "CP3.1-a").replace('"env_system", timeout=300)', '"env_system", timeout=300)', 1).replace(', "--gpu-matmul"]', ']', 1)
     .replace('ok = len(gpus) >= 1 and all(g.get("fp16_matmul_finite") is True for g in gpus)', 'ok = True   # G1.2: GPU is not used by this notebook', 1))
code(dry_wrap(cp3_cell(10, "CP3.1-b"), ["venv_install"]))
code(r"""
# ===== stage: closure (dependency closure probe; runs whenever the venv was installed, independent of the Lhotse probe) =====
if DRY: stage_record("closure", "NOT_EXECUTED", detail="DRY_RUN")
elif prereq_status("venv_install") != "PASS": stage_record("closure", "BLOCKED", detail="venv_install=%s" % prereq_status("venv_install"))
else:
    uv = shutil.which("uv")
    rc1, o1, e1 = run([uv, "pip", "check", "--python", VENV_PY], "uv_pip_check", 300)
    rc2, o2, e2 = run([uv, "pip", "freeze", "--python", VENV_PY], "uv_pip_freeze", 300)
    (REP / "pip_freeze.txt").write_text(o2); (REP / "pip_check.json").write_text(json.dumps({"rc": rc1, "out": (o1 + e1)[-1500:]}))
    run_stage("closure", [VENV_PY, str(SCRIPTS / "g12_stage_closure.py"), str(REP / "stage_closure.json"), EXEC_ID, CRITERIA, str(REP / "pip_check.json")])
""")
code(dry_wrap(cp3_cell(11, "CP3.1-c").replace(', "--gpu-matmul"]', ']', 1).replace('gpu_ok = td.get("cuda_available") and all(g.get("fp16_matmul_finite") is True for g in td.get("gpus", []))', 'gpu_ok = True   # G1.2: CPU-only checks', 1), ["venv_probe"]))
ICE = cp3_cell(12, "CP3.1-d"); assert 'require("venv_probe")' in ICE
code(dry_wrap(ICE.replace('require("venv_probe")', 'require("env_system")', 1).replace("# ===== CP3.1-d  icefall", "# ===== CP3.1-d  icefall (G1.2: needs only git + env_system; independent of the Lhotse import probe)", 1), ["icefall"]))

code(r"""
# ===== stage: recipe (venv python; CPU) =====
_why = gate("venv_probe", "icefall", "closure")
if DRY: stage_record("recipe", "NOT_EXECUTED", detail="DRY_RUN")
elif _why: stage_record("recipe", "BLOCKED", detail="prerequisites not PASS: " + _why)
else:
    run_stage("recipe", [VENV_PY, str(SCRIPTS / "g12_stage_recipe.py"), str(REP / "stage_recipe.json"), EXEC_ID, CRITERIA, CONFIG["ICEFALL_DIR"], PREP_SRC])
""")
code(r"""
# ===== stage: lhotse (venv python; CPU; SYNTHETIC audio only) =====
_why = gate("venv_probe", "closure")                      # icefall is NOT a prerequisite of the Lhotse stage
if DRY: stage_record("lhotse", "NOT_EXECUTED", detail="DRY_RUN")
elif _why: stage_record("lhotse", "BLOCKED", detail="prerequisites not PASS: " + _why)
else:
    run_stage("lhotse", [VENV_PY, str(SCRIPTS / "g12_stage_lhotse.py"), str(REP / "stage_lhotse.json"), EXEC_ID, str(Path(CONFIG["WORKDIR"]) / "lhotse_work"), PREP_SRC, BPE])
""")
code(r"""
# ===== stage: storage (recovery drills + measured disk numbers; SYNTHETIC audio) =====
py = VENV_PY if (not DRY and Path(VENV_PY).exists()) else sys.executable
run_stage("storage", [py, str(SCRIPTS / "g12_stage_storage.py"), str(REP / "stage_storage.json"), EXEC_ID, str(Path(CONFIG["WORKDIR"]) / "storage_work"), PREP_SRC,
                      CONFIG["ENV_DIR"], CONFIG["ICEFALL_DIR"], "/kaggle/working"] )
""")
code(r"""
# ===== stage: real_audio_pilot (ONLY in MODE == REAL_AUDIO_PILOT and only if the gate cell passed; otherwise nothing runs) =====
if MODE != "REAL_AUDIO_PILOT":
    print("skipped: MODE is SYNTHETIC_PREFLIGHT (this notebook never switches modes by itself)")
elif STAGES.get("real_pilot_gate", LEDGER.get("real_pilot_gate", {})).get("status") != "PASS":
    stage_record("real_audio_pilot", "BLOCKED", detail="gate not satisfied")
else:
    REAL_AUDIO_TOUCHED = True
    run_stage("real_audio_pilot", [VENV_PY, str(SCRIPTS / "g12_stage_pilot.py"), str(REP / "stage_real_audio_pilot.json"), EXEC_ID, str(Path(CONFIG["WORKDIR"]) / "pilot_work"), PREP_SRC,
                                   CONFIG["BUNDLE_DIR"], json.dumps(CONFIG["RIGHTS"]), json.dumps(CONFIG["PILOT"])])
""")
code(r"""
# ===== independent acceptance check + final packaging =====
for k in CONFIG["REQUIRED_STAGES"]:
    STAGES.setdefault(k, {"status": "NOT_EXECUTED", "exec_id": EXEC_ID, "detail": "stage cell not run"})
package(True)
rc, so, se = run([sys.executable, str(SCRIPTS / "g12_acceptance_check.py"), CONFIG["ZIP_PATH"], "--criteria", CRITERIA, "--out", str(REP / "acceptance_check_in_notebook.json")], "acceptance_check", timeout=300)
print(so[-2500:]); package(True)
print("\nDONE. Download:", CONFIG["ZIP_PATH"], "| the authoritative verdict is the checker run again locally on the returned ZIP (in-notebook output is informational).")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
open(OUT, "w", encoding="utf-8").write(json.dumps(nb, indent=1))
print("written", OUT, len(cells), "cells; embedded files:", len(EMBED))
