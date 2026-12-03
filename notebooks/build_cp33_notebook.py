#!/usr/bin/env python3
"""Generate notebooks/Gipformer_CP3_3_Training_Feasibility_Kaggle.ipynb (do not hand-edit the .ipynb).
Self-contained: all project-owned sources are embedded verbatim (sha256-verified at run time). Env/checkpoint cells are
re-used verbatim from the already-accepted CP3 notebook (not modified, not overwritten).
Run:  python3 notebooks/build_cp33_notebook.py
"""
import hashlib
import sys
import json
import os
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TF = os.path.join(ROOT, "research", "training_feasibility")
RV = os.path.join(ROOT, "research", "runtime_verification", "scripts")
CP3_NB = os.path.join(HERE, "Gipformer_CP3_Runtime_Verification_Kaggle.ipynb")
# Executed notebooks are FROZEN and never regenerated: run_1 `Gipformer_CP3_3_Training_Feasibility_Kaggle.ipynb` (81c6f7f9...) and run_2
# `Gipformer_CP3_3_Rerun1_Kaggle.ipynb` (ea12ac29...); their sources are preserved in research/training_feasibility/reports/run_N/source_snapshot/.
# Usage: python3 notebooks/build_cp33_notebook.py --name Rerun2 --stages weighted --why "..."   (refuses to overwrite an existing file)
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--name", required=True)
_ap.add_argument("--stages", required=True)
_ap.add_argument("--why", default="")
_args = _ap.parse_args()
OUT = os.path.join(HERE, "Gipformer_CP3_3_%s_Kaggle.ipynb" % _args.name)
if os.path.exists(OUT):
    raise SystemExit("refusing to overwrite existing notebook: %s" % OUT)
RERUN_STAGES = [x for x in _args.stages.split(",") if x]
RERUN_NAME = _args.name
RERUN_WHY = _args.why

EMBED = [  # (source path, destination relative to WORKDIR)
    (os.path.join(RV, "cp3_lib.py"), "scripts/cp3_lib.py"), (os.path.join(RV, "cp3_build.py"), "scripts/cp3_build.py"),
    (os.path.join(RV, "cp3_env_probe.py"), "scripts/cp3_env_probe.py"), (os.path.join(RV, "cp3_verify_checkpoint.py"), "scripts/cp3_verify_checkpoint.py"),
    (os.path.join(TF, "scripts", "cp33_core.py"), "scripts/cp33_core.py"), (os.path.join(TF, "scripts", "cp33_icefall.py"), "scripts/cp33_icefall.py"),
    (os.path.join(TF, "scripts", "cp33_peft_stages.py"), "scripts/cp33_peft_stages.py"),
    (os.path.join(TF, "scripts", "cp33_opt_resource.py"), "scripts/cp33_opt_resource.py"),
    (os.path.join(TF, "scripts", "cp33_stage.py"), "scripts/cp33_stage.py"), (os.path.join(TF, "scripts", "cp33_ddp_worker.py"), "scripts/cp33_ddp_worker.py"),
    (os.path.join(TF, "scripts", "cp33_storage.py"), "scripts/cp33_storage.py"),
    (os.path.join(TF, "scripts", "cp33_acceptance_check.py"), "scripts/cp33_acceptance_check.py"),
    (os.path.join(TF, "scripts", "evidence_reuse_check.py"), "scripts/evidence_reuse_check.py"),
    (os.path.join(TF, "overlay", "weighted_transducer.py"), "overlay/weighted_transducer.py"),
    (os.path.join(TF, "acceptance_criteria.json"), "acceptance_criteria.json"),
]

cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})


def code(t):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})


cp3 = json.load(open(CP3_NB, encoding="utf-8"))


def cp3_cell(i, marker):
    s = "".join(cp3["cells"][i]["source"])
    assert marker in s.split("\n")[0], (i, s.split("\n")[0])
    return s


def dry_wrap(text, names):
    # In DRY mode (local orchestration test / not on Kaggle) installs, git clones and downloads must never run.
    body = textwrap.indent(text, "    ")
    return "if DRY:\n" + "".join('    record(%r, "NOT_EXECUTED", "DRY_RUN: skipped")\n' % n for n in names) + "else:\n" + body


md(r"""
# Gipformer CP3.3 — training-runtime feasibility on Kaggle (SYNTHETIC data only)

**Quick start (3 steps):** (1) Settings → Accelerator **GPU T4 x2**, Internet **On**. (2) **Run All**. (3) Download **`/kaggle/working/cp3_3_reports.zip`** (Output panel) and put it at `research/training_feasibility/cp3_3_reports.zip` in the repository, then tell Claude Code to continue. No cell needs editing.

What runs (each stage in its own subprocess, bounded, gated): A environment + storage audit/cleanup → B stock training step (backward, ScaledAdam+Eden, fp32 + fp16/GradScaler, scopes A1/A3a/A3b, checkpoint round-trip) → C per-utterance weighted RNN-T overlay (N1a) → D LoRA control → E singular-value spectra → F CSSVD prototype (+ full-vs-factorised efficiency) → G optimizer compatibility → H 2-GPU DDP training → I resource profile → report ZIP.

Not done here: no real audio, no dataset, no benchmark/Gipbench, no fine-tuning on real data, no upload/publish, no credentials. All losses/updates are on **random synthetic tensors** and say nothing about ASR quality. Packaging is incremental (`cp3_3_reports.zip` is rewritten after every stage); if the kernel dies, only stages not yet packaged are lost.

**Before Run All:** check your remaining GPU quota in the Kaggle UI (not observable from inside the notebook). If a stage FAILS/BLOCKS, still download the ZIP - it contains the evidence; do not debug.

**Re-running only some stages:** edit `CONFIG["EXEC_MODE"]` to `"SELECTED_STAGES"` and `CONFIG["STAGES_SELECTED"]` (e.g. `["cssvd"]`) in the CONFIG cell, then Run All (prerequisites are re-verified; the venv is reused when it still exists). `"RESUME"` reuses PASS stage reports from the same runtime when sources/checkpoint hashes are unchanged.
""")

code(r"""
# ===== CONFIG (defaults = bounded CP3.3 verification; nothing to edit for a normal run) =====
CONFIG = dict(
    EXEC_MODE="FULL_SMOKE",            # FULL_SMOKE | SELECTED_STAGES | RESUME
    STAGES_SELECTED=[],                # used when EXEC_MODE == "SELECTED_STAGES", e.g. ["cssvd", "ddp"]
    STAGE_TOGGLES=dict(stock=True, weighted=True, lora=True, spectral=True, cssvd=True, optimizer=True, ddp=True, resource=True),
    PREVIOUS_REPORTS_ZIP=None,         # optional: path of an earlier cp3_3_reports.zip attached as a dataset (RESUME after restart)
    DRY_RUN=False,                     # True = orchestration test only (no installs/downloads/GPU); set by local tests, never on Kaggle
    WORKDIR="/kaggle/working/cp33",
    REPORT_DIR="/kaggle/working/cp33_reports",
    ZIP_PATH="/kaggle/working/cp3_3_reports.zip",
    ENV_DIR="/kaggle/working/gipformer-train-env",
    ICEFALL_DIR="/kaggle/working/icefall",
    ICEFALL_URL="https://github.com/k2-fsa/icefall.git",
    ICEFALL_COMMIT="f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1",
    SYSTEM_PYTHON312="/usr/bin/python3.12",
    HF_REPO="g-group-ai-lab/gipformer1.5-68M-rnnt",
    PINNED_REVISION="dd9227dcd8705c13f33bdbe59728d546ab94480f",
    STOP_ON_REVISION_DRIFT=True,
    ARTIFACTS={
        "model.pt":    {"size": 279040913, "sha256": "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2"},
        "bpe.model":   {"size": 270695,    "sha256": "289dbb44527c13c419ae3a4d8ce6a349f01a97f8777e69934a77e3692d2f10db"},
        "tokens.txt":  {"size": 25847,     "git_blob_sha1": "8adf5f75e3baf10c437c4abda82863b97f2a1a4f"},
        "config.json": {"size": 577,       "git_blob_sha1": "0d4aaea0da613a97051765e835a71be9659e5fe6"},
    },
    PROJECT_TOKENIZER_SHA256={
        "bpe.model":   "289dbb44527c13c419ae3a4d8ce6a349f01a97f8777e69934a77e3692d2f10db",
        "tokens.txt":  "f536d03c2e95ebd2930cf0abec88e823bd17d3c1933da7ae6a82db3b80605e15",
        "config.json": "c14c8b1b7f54c329eb7a96f0729f4c4ae3687b91b65a4816b7386e34fc6192c2",
    },
    TORCH_PINS=["torch==2.8.0", "torchaudio==2.8.0"],
    K2_PIN="k2==1.24.4.dev20250807+cuda12.8.torch2.8.0",
    KALDIFEAT_PIN="kaldifeat==1.25.5.dev20250807+cuda12.8.torch2.8.0",
    TORCH_INDEX="https://download.pytorch.org/whl/cu128",
    K2_FIND_LINKS="https://k2-fsa.github.io/k2/cuda.html",
    KALDIFEAT_FIND_LINKS="https://csukuangfj.github.io/kaldifeat/cuda.html",
    EXTRA_PIPS=["lhotse", "sentencepiece==0.2.1", "kaldialign", "pypinyin==0.50.0", "tensorboard", "numpy<2", "soundfile", "librosa"],
    INSTALL_ENV="auto",                # auto = reuse the venv if it already has the pinned stack, else install
    # ---- budgets (defined BEFORE running; rationale in research/training_feasibility/cp3_3_test_plan.md) ----
    MAX_UPDATES_PER_ARM=3,             # synthetic optimizer updates per stock arm (minimum that shows grads/updates/scaler/ckpt)
    RESOURCE_LADDER_SECONDS=[50, 100, 200, 300],
    RESOURCE_CAP_SECONDS=300,          # hard cap on synthetic audio-seconds per step per GPU
    DDP_TIMEOUT_SECONDS=900,
    STAGE_TIMEOUT_SECONDS=dict(stock=1500, weighted=900, lora=1800, spectral=900, cssvd=2700, optimizer=2700, ddp=1200, resource=2700),
    MAX_RETRIES_PER_STAGE=0,           # failed stages are NOT retried in-notebook; remediation is done by the author between handoffs
    MIN_FREE_GB_BEFORE_INSTALL=10.0,   # GB (1000^3); venv install needs ~7 GB
    MIN_FREE_GB_AFTER_INSTALL=3.0,
    OVERALL_RUNTIME_BUDGET_SECONDS=14400,   # 4 h soft cap; later (non-CORE) stages are skipped as BLOCKED when exceeded
    MAX_ZIP_MEMBER_MB=60,
)
print("CONFIG loaded. EXEC_MODE =", CONFIG["EXEC_MODE"], "| nothing has been run yet.")
""")

code(cp3_cell(2, "helpers: ledger").replace("# ===== helpers: ledger, stop mechanism, command runner =====", "# ===== helpers (re-used verbatim from the accepted CP3 notebook) =====", 1))

code(r"""
# ===== helpers 2: ledger persistence, stage runner, incremental packaging =====
import zipfile, glob
T_START = time.time()
import uuid
# unique execution id: stamped into run_metadata, the ledger and the meta of every stage report; the checker rejects any report that carries another id
EXEC_ID = "%s-%s-%s" % (CONFIG.get("RUN_ID", "legacy"), datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"), uuid.uuid4().hex[:8])
print("EXEC_ID =", EXEC_ID)
# stale-evidence guard: a report dir / ZIP left by an earlier session with the SAME run id is moved aside (never packaged)
_ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")
if any(REP.iterdir()):
    REP.rename(REP.parent / (REP.name + "_STALE_" + _ts))
    REP.mkdir()
    print("moved a non-empty report dir from an earlier session aside (not packaged)")
if os.path.exists(CONFIG["ZIP_PATH"]):
    os.rename(CONFIG["ZIP_PATH"], CONFIG["ZIP_PATH"] + ".STALE_" + _ts)
ON_KAGGLE = os.path.isdir("/kaggle/input")
DRY = bool(CONFIG["DRY_RUN"]) or not ON_KAGGLE
STAGE_ORDER = ["stock", "weighted", "lora", "spectral", "cssvd", "optimizer", "ddp", "resource"]
STAGE_LEDGER = {}
PREREQ_ALL = ["env_system", "venv_probe", "icefall", "download", "checkpoint_verify", "overlay_base_check"]
GATES = {"stock": PREREQ_ALL, "weighted": PREREQ_ALL + ["stage:stock"], "lora": PREREQ_ALL + ["stage:stock"],
         "spectral": ["venv_probe", "download"], "cssvd": PREREQ_ALL + ["stage:stock"], "optimizer": PREREQ_ALL + ["stage:stock"],
         "ddp": PREREQ_ALL + ["stage:stock", "stage:weighted"], "resource": PREREQ_ALL + ["stage:stock"]}
ok_gate = ("PASS", "PARTIAL")
FORBIDDEN_SUFFIX = (".pt", ".pth", ".safetensors", ".ckpt", ".npz", ".whl")

def save_ledger():
    doc = {"exec_id": EXEC_ID, "stages": STAGE_LEDGER, "prerequisites": LEDGER, "blockers": BLOCKERS, "saved_utc": now(),
           "elapsed_seconds": round(time.time() - T_START, 1)}
    (REP / "execution_ledger.json").write_text(json.dumps(doc, indent=2))

def stage_record(name, status, **kw):
    STAGE_LEDGER[name] = dict(status=status, at_utc=now(), exec_id=EXEC_ID, **kw)
    save_ledger()

def source_hashes():
    return {p.name: sha256(str(p)) for p in sorted(SCRIPTS.glob("*.py"))}

def write_meta(final=False):
    # run_metadata.json / icefall_info.json are refreshed on EVERY package() so a partial ZIP is still a valid, checkable archive
    try:
        d = Path(CONFIG["ICEFALL_DIR"])
        head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() if (d / ".git").exists() else None
        dirty = subprocess.run(["git", "-C", str(d), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip() if head else "n/a"
        ici = dict(globals().get("ICEFALL_INFO", {}))
        ici.update(head=head, expected=CONFIG["ICEFALL_COMMIT"], tracked_files_modified_at_end_of_run=dirty)
        (REP / "icefall_info.json").write_text(json.dumps(ici, indent=2))
    except Exception as ex:
        print("icefall_info failed:", repr(ex))
    gpus = []
    try:
        ev = json.load(open(REP / "env_venv.json")) if (REP / "env_venv.json").exists() else json.load(open(REP / "env_system.json"))
        gpus = [g["name"] for g in ev["torch_detail"].get("gpus", [])]
    except Exception:
        pass
    meta = {"label": "CP3.3 run metadata", "exec_id": EXEC_ID, "config_sha256": hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
            "embedded_sources_sha256": globals().get("EMBEDDED_SHA256"), "provenance_kind": "KAGGLE_EXECUTION" if (ON_KAGGLE and not DRY) else "LOCAL_TEST_ONLY",
            "executed_on_kaggle": bool(ON_KAGGLE and not DRY), "workdir": CONFIG["WORKDIR"], "gpus": gpus, "exec_mode": CONFIG["EXEC_MODE"],
            "stages_selected": CONFIG["STAGES_SELECTED"], "final": bool(final),
            "started_utc_approx": datetime.datetime.fromtimestamp(T_START, datetime.timezone.utc).isoformat(timespec="seconds"),
            "written_utc": now(), "elapsed_seconds": round(time.time() - T_START, 1), "python": sys.version,
            "overall_runtime_budget_seconds": CONFIG["OVERALL_RUNTIME_BUDGET_SECONDS"],
            "gpu_quota": "NOT_OBSERVABLE_FROM_RUNTIME (user must check in the Kaggle UI)", "saved_versions_and_account_storage": "NOT_OBSERVABLE_FROM_RUNTIME",
            "kernel_termination_note": "reports not yet packaged when a kernel dies are lost; the ZIP is rewritten after every stage",
            "previous_reports_zip": CONFIG["PREVIOUS_REPORTS_ZIP"]}
    (REP / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    lines = ["# CP3.3 blockers / failures (auto-generated)", ""] + (["- " + b for b in BLOCKERS] if BLOCKERS else ["(none recorded)"])
    lines += ["", "## Stage ledger"] + ["- %s: %s %s" % (k, v["status"], v.get("detail", "")) for k, v in STAGE_LEDGER.items()]
    (REP / "blockers.md").write_text("\n".join(lines))


def package(final=False):
    for k in STAGE_ORDER:
        if k not in STAGE_LEDGER and final:
            stage_record(k, "NOT_EXECUTED", detail="stage cell not run")
    write_meta(final)
    save_ledger()
    # Rewrites the ZIP every time (incremental snapshot). model weights / venv / caches / big files are never included.
    files = {}
    for p in sorted(REP.rglob("*")):
        if p.is_file() and p.name != "artifact_manifest.json":
            files[str(p.relative_to(REP))] = p
    for p in sorted((Path(CONFIG["WORKDIR"]) / "logs").glob("*.log")):
        files["logs/" + p.name] = p
    skipped = []
    keep = {}
    for n, p in files.items():
        big = p.stat().st_size > CONFIG["MAX_ZIP_MEMBER_MB"] * 2 ** 20
        if p.name.endswith(FORBIDDEN_SUFFIX) or p.name == "model.pt" or big:
            skipped.append(n)
        else:
            keep[n] = p
    man = {}
    with zipfile.ZipFile(CONFIG["ZIP_PATH"], "w", zipfile.ZIP_DEFLATED) as z:
        for n, p in keep.items():
            data = p.read_bytes()
            if n.startswith("logs/") and len(data) > 200000:
                data = b"[truncated to last 200000 bytes]\n" + data[-200000:]
            man[n] = hashlib.sha256(data).hexdigest()
            z.writestr(n, data)
        mj = json.dumps({"files": man, "skipped_forbidden_or_large": skipped, "final": final, "at_utc": now()}, indent=1).encode()
        z.writestr("artifact_manifest.json", mj)
    (REP / "artifact_manifest.json").write_bytes(mj)
    print("packaged %d files (%s, final=%s) -> %s; skipped: %s" % (len(keep), "%.2f MB" % (os.path.getsize(CONFIG["ZIP_PATH"]) / 1e6), final, CONFIG["ZIP_PATH"], skipped))

def reuse_eligible(name):
    # cross-execution reuse is NOT allowed any more (it produced stale evidence in run_3): a report is reusable only if it was written by THIS execution
    f = REP / ("stage_%s.json" % name)
    if CONFIG["EXEC_MODE"] != "RESUME" or not f.exists():
        return False
    try:
        return json.load(open(f)).get("meta", {}).get("exec_id") == EXEC_ID
    except Exception:
        return False


def _reuse_eligible_legacy(name):
    # same-runtime RESUME: reuse a PASS stage report only if sources, checkpoint hash and criteria version are unchanged
    f = REP / ("stage_%s.json" % name)
    if CONFIG["EXEC_MODE"] != "RESUME" or not f.exists():
        return False
    try:
        d = json.load(open(f))
        same_src = all(d.get("meta", {}).get("source_sha256", {}).get(k) == v for k, v in source_hashes().items() if k in d.get("meta", {}).get("source_sha256", {}))
        return d.get("status") == "PASS" and same_src and bool(d.get("meta", {}).get("source_sha256"))
    except Exception:
        return False

def run_preflight_once():
    if "stock_preflight" in LEDGER:
        return LEDGER["stock_preflight"]["status"]
    mdir = Path(CONFIG["WORKDIR"]) / "model"
    out = REP / "stage_preflight.json"
    rc, o, e = run([VENV_PY, str(SCRIPTS / "cp33_stage.py"), "preflight", "--icefall", CONFIG["ICEFALL_DIR"], "--ckpt", str(mdir / "model.pt"), "--out", str(out),
                    "--device", "cuda:0", "--exec-id", EXEC_ID], "stage_preflight", 600)
    st = json.load(open(out)).get("status", "FAIL") if out.exists() else "FAIL"
    record("stock_preflight", st, "current-session sanity before relying on earlier stock evidence")
    save_ledger()
    return st


def resolve_external(dep):
    # Verify earlier evidence for a stage that is NOT re-run here. Verdicts: VALID_EXTERNAL | INVALIDATED (code/constants/tolerances changed) |
    # INCOMPATIBLE (checkpoint/environment/hardware/criteria differ) | UNVERIFIED (no embedded evidence or checks could not be run).
    r = {"dependency": dep, "verdict": "UNVERIFIED", "checks": {}, "reasons": []}
    ev = globals().get("EXTERNAL_EVIDENCE", {}).get(dep)
    if not ev:
        r["reasons"].append("no embedded evidence descriptor for %s" % dep)
        return r
    r["evidence"] = {k: ev[k] for k in ("evidence_run", "stage_report_sha256", "zip_sha256") if k in ev}
    try:
        sys.path.insert(0, str(SCRIPTS))
        import evidence_reuse_check as _E
        cur = _E.fingerprint([str(SCRIPTS), str(Path(CONFIG["WORKDIR"]) / "overlay")], dep)
        cf, cc, ct = _E.compare(ev["fingerprint"], cur)
        r["checks"]["source_fingerprint_equal"] = not (cf or cc or ct)
        if cf or cc or ct:
            r["reasons"].append("reachable code changed: functions=%s constants=%s tol=%s" % (cf[:5], cc[:5], ct[:5]))
        venv = json.load(open(REP / "env_venv.json"))
        pk = venv["packages"]
        exp = ev["expect"]
        r["checks"]["torch"] = venv["torch_detail"]["version"] == exp["torch"]
        r["checks"]["kaldifeat"] = pk["kaldifeat"]["version"] == exp["kaldifeat"]
        r["checks"]["lhotse"] = pk["lhotse"]["version"] == exp["lhotse"]
        r["checks"]["sentencepiece"] = pk["sentencepiece"]["version"] == exp["sentencepiece"]
        r["checks"]["gpu"] = all(exp["gpu_name_contains"] in g["name"] for g in venv["torch_detail"]["gpus"]) and venv["torch_detail"]["device_count"] >= exp["min_gpus"]
        r["checks"]["checkpoint_sha256"] = INV["model.pt"]["sha256_computed"] == exp["model_sha256"]
        head = subprocess.run(["git", "-C", CONFIG["ICEFALL_DIR"], "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        r["checks"]["icefall_head"] = head == exp["icefall_head"]
        r["checks"]["criteria_v1_sha256"] = sha256(str(Path(CONFIG["WORKDIR"]) / "acceptance_criteria.json")) == exp["criteria_v1_sha256"]
        env_ok = all(v for k, v in r["checks"].items() if k != "source_fingerprint_equal")
        if not r["checks"]["source_fingerprint_equal"]:
            r["verdict"] = "INVALIDATED"
        elif not env_ok:
            r["verdict"] = "INCOMPATIBLE"
            r["reasons"].append("environment/checkpoint/criteria differ: %s" % [k for k, v in r["checks"].items() if not v])
        else:
            r["verdict"] = "VALID_EXTERNAL"
    except Exception as ex:  # noqa
        r["verdict"] = "UNVERIFIED"
        r["reasons"].append("verification could not run: %r" % ex)
    return r


def run_stage(name):
    if CONFIG["EXEC_MODE"] == "SELECTED_STAGES" and name not in CONFIG["STAGES_SELECTED"]:
        return stage_record(name, "NOT_EXECUTED", detail="not selected")
    if not CONFIG["STAGE_TOGGLES"].get(name, True):
        return stage_record(name, "NOT_EXECUTED", detail="toggled off in CONFIG")
    if DRY:
        return stage_record(name, "NOT_EXECUTED", detail="DRY_RUN / not on Kaggle (no GPU execution)")
    if reuse_eligible(name):
        d = json.load(open(REP / ("stage_%s.json" % name)))
        return stage_record(name, d["status"], detail="REUSED same-runtime report (sources/ckpt unchanged)", reused=True)
    if time.time() - T_START > CONFIG["OVERALL_RUNTIME_BUDGET_SECONDS"] and name not in ("stock", "weighted"):
        return stage_record(name, "BLOCKED", detail="overall runtime budget exceeded", reason="overall runtime budget exceeded")
    ext_deps = {}
    for g in GATES[name]:
        if g.startswith("stage:"):
            st = STAGE_LEDGER.get(g[6:], {}).get("status")
            if CONFIG["EXEC_MODE"] == "SELECTED_STAGES" and g[6:] not in CONFIG["STAGES_SELECTED"]:
                r = resolve_external(g[6:])          # NOT a blanket bypass: earlier evidence is accepted only if it is verified against THIS session
                ext_deps[g[6:]] = r
                if r["verdict"] != "VALID_EXTERNAL":
                    return stage_record(name, "BLOCKED", detail="external dependency %s: %s %s" % (g[6:], r["verdict"], r["reasons"]), reason="external dependency %s %s" % (g[6:], r["verdict"]), external_dependencies=ext_deps)
                continue
            if st not in ok_gate:
                return stage_record(name, "BLOCKED", detail="dependency gate %s=%s" % (g, st), reason="dependency gate %s=%s" % (g, st))
        elif LEDGER.get(g, {}).get("status") not in ("PASS", "DONE"):
            return stage_record(name, "BLOCKED", detail="prerequisite %s=%s" % (g, LEDGER.get(g, {}).get("status")), reason="prerequisite %s not PASS" % g)
    mdir = Path(CONFIG["WORKDIR"]) / "model"
    tmp = Path(CONFIG["WORKDIR"]) / "tmp"
    tmp.mkdir(exist_ok=True)
    if ext_deps and run_preflight_once() != "PASS":
        return stage_record(name, "BLOCKED", detail="current-session preflight for external dependencies failed", reason="preflight failed", external_dependencies=ext_deps)
    cfg = dict(max_updates_per_arm=CONFIG["MAX_UPDATES_PER_ARM"], resource_ladder_seconds=CONFIG["RESOURCE_LADDER_SECONDS"],
               resource_cap_seconds=CONFIG["RESOURCE_CAP_SECONDS"], ddp_timeout_seconds=CONFIG["DDP_TIMEOUT_SECONDS"], tmpdir=str(tmp))
    cfgf = Path(CONFIG["WORKDIR"]) / ("cfg_%s.json" % name)
    cfgf.write_text(json.dumps(cfg))
    out = REP / ("stage_%s.json" % name)
    if out.exists():
        out.unlink()
    t0 = time.time()
    invoked = now()
    cmd = [VENV_PY, str(SCRIPTS / "cp33_stage.py"), name, "--icefall", CONFIG["ICEFALL_DIR"], "--ckpt", str(mdir / "model.pt"),
           "--out", str(out), "--device", "cuda:0", "--cfg", str(cfgf), "--exec-id", EXEC_ID]
    rc, o, e = run(cmd, "stage_" + name, CONFIG["STAGE_TIMEOUT_SECONDS"][name] + 60)
    if not out.exists():
        out.write_text(json.dumps({"status": "FAIL", "error": "stage process produced no report (rc=%s)" % rc, "tail": (o + e)[-1500:],
                                   "tolerances_version": "cp33-tol-v1", "meta": {"exec_id": EXEC_ID, "started_utc": invoked, "stage": name}}))
    d = json.load(open(out))
    if rc != 0 and d.get("status") == "PASS":
        d["status"] = "FAIL"
    stage_record(name, d.get("status", "FAIL"), wall_seconds=round(time.time() - t0, 1), returncode=rc, external_dependencies=ext_deps,
                 invoked_utc=invoked, cmd=[c if c != CONFIG["ICEFALL_DIR"] else "<icefall>" for c in cmd][1:], report_sha256=sha256(str(out)), log="logs/stage_%s.log" % name)
    print("=== stage %s -> %s (%.0fs)" % (name, d.get("status"), time.time() - t0))
    for k, v in d.items():
        if isinstance(v, dict) and "status" in v:
            print("   %-52s %s" % (k, v["status"]))
    if d.get("status") not in ("PASS",):
        for k in ("error", "reason"):
            if d.get(k):
                print("   %s: %s" % (k, str(d[k])[:400]))
        block("stage %s: %s" % (name, d.get("status")))
    package()
print("stage runner ready; DRY =", DRY)
""")

for fn_cell in (3, 4, 5, 6):
    pass

# embed CP3 helper scripts (cells 3-6 are verbatim embeddings of cp3_lib/cp3_build/cp3_env_probe/cp3_verify_checkpoint)
code(r"""
# ===== embedded project sources (sha256-verified) =====
EMBEDDED_SHA256 = %s
""" % json.dumps({dest: hashlib.sha256(open(src, "rb").read()).hexdigest() for src, dest in EMBED}, indent=1))

for src, dest in EMBED:
    text = open(src, encoding="utf-8").read()
    assert "'''" not in text, src
    code("# ===== embedded: %s  (verbatim copy of %s) =====\n_p = Path(CONFIG['WORKDIR']) / %r\n_p.parent.mkdir(parents=True, exist_ok=True)\n"
         "_p.write_text(r'''%s''', encoding='utf-8')\nassert sha256(str(_p)) == EMBEDDED_SHA256[%r], 'embedded source hash mismatch: ' + %r\nprint('wrote', _p.name)"
         % (dest, os.path.relpath(src, ROOT), dest, text, dest, dest))

def external_evidence_cell():
    sys.path.insert(0, os.path.join(TF, "scripts"))
    import evidence_reuse_check as ERC
    snap = os.path.join(TF, "reports", "run_2", "source_snapshot")
    fp = ERC.fingerprint(snap, "stock")
    z2 = os.path.join(TF, "cp3_3_reports_rerun1.zip")
    ex = os.path.join(TF, "reports", "run_2", "extracted")
    env = json.load(open(os.path.join(ex, "env_venv.json")))
    inv = json.load(open(os.path.join(ex, "checkpoint_inventory.json")))
    ice = json.load(open(os.path.join(ex, "icefall_info.json")))
    ev = {"stock": {"evidence_run": "run_2 (Rerun1)", "zip_sha256": hashlib.sha256(open(z2, "rb").read()).hexdigest(),
                    "stage_report_sha256": hashlib.sha256(open(os.path.join(ex, "stage_stock.json"), "rb").read()).hexdigest(), "ledger_status_in_run": "PASS",
                    "fingerprint": fp,
                    "expect": {"torch": env["torch_detail"]["version"], "kaldifeat": env["packages"]["kaldifeat"]["version"], "lhotse": env["packages"]["lhotse"]["version"],
                               "sentencepiece": env["packages"]["sentencepiece"]["version"], "gpu_name_contains": "Tesla T4", "min_gpus": 2,
                               "model_sha256": inv["artifacts"]["model.pt"]["sha256_computed"], "icefall_head": ice["head"],
                               "criteria_v1_sha256": hashlib.sha256(open(os.path.join(TF, "acceptance_criteria.json"), "rb").read()).hexdigest()}}}
    return "# ===== external evidence descriptors (valid earlier evidence that this run may RELY ON only after verifying it against the current session) =====\nEXTERNAL_EVIDENCE = %s\n" % json.dumps(ev, indent=1)


code(external_evidence_cell())

code(r"""
# ===== source manifest (hashes of everything the stages run) =====
SRC_MAN = {"scripts": source_hashes(), "overlay": {"weighted_transducer.py": sha256(str(Path(CONFIG["WORKDIR"]) / "overlay" / "weighted_transducer.py"))},
           "embedded_expected": EMBEDDED_SHA256}
(REP / "source_manifest.json").write_text(json.dumps(SRC_MAN, indent=2))
shutil.copy(Path(CONFIG["WORKDIR"]) / "acceptance_criteria.json", REP / "acceptance_criteria_snapshot.json")
(REP / "config_snapshot.json").write_text(json.dumps(CONFIG, indent=2))
record("sources", "PASS", "%d scripts" % len(SRC_MAN["scripts"]))
""")

code(cp3_cell(9, "CP3.1-a"))

code(r"""
# ===== A-1  storage audit BEFORE installation + free-space gate =====
sys.path.insert(0, str(SCRIPTS))
import cp33_storage as ST
STCFG = {"workdir_root": os.path.dirname(CONFIG["WORKDIR"]), "env_dir": CONFIG["ENV_DIR"], "icefall_dir": CONFIG["ICEFALL_DIR"]}
try:
    ST_BEFORE = ST.audit("before_install", STCFG)
    (REP / "storage_audit_before_install.json").write_text(json.dumps(ST_BEFORE, indent=2))
    wd = ST_BEFORE["filesystems"][os.path.dirname(CONFIG["WORKDIR"])]
    print("working filesystem:", wd, "| entries:", [(e["path"], e["size_gib"]) for e in ST_BEFORE["entries"]])
    print("other top-level items in working dir:", [(e["path"], e["size_gib"]) for e in ST_BEFORE["working_top_level_other"]])
    print("/tmp and / capacity (NOT a usable quota):", ST_BEFORE["filesystems"].get("/tmp"))
    need_install = CONFIG["INSTALL_ENV"] is True or (CONFIG["INSTALL_ENV"] == "auto" and not Path(VENV_PY).exists())
    free = wd.get("free_gb", 0)
    if need_install and free < CONFIG["MIN_FREE_GB_BEFORE_INSTALL"]:
        record("storage_gate", "FAIL", "free %.2f GB < %.1f GB needed for the venv" % (free, CONFIG["MIN_FREE_GB_BEFORE_INSTALL"]))
        block("storage_gate: only %.2f GB free on /kaggle/working before installing the venv (need >= %.1f GB). Nothing was installed. "
              "Free space by restarting the session / clearing the Output panel (persistent artifacts are never deleted by this notebook)." % (free, CONFIG["MIN_FREE_GB_BEFORE_INSTALL"]))
    else:
        record("storage_gate", "PASS", "free %.2f GB (need_install=%s)" % (free, need_install))
except Exception as ex:
    record("storage_gate", "FAIL", repr(ex)); block("storage audit crashed: " + traceback.format_exc()[-800:])
""")

code(r"""
# ===== A-2  reuse the pinned venv when it already has the pinned stack (no reinstall per stage) =====
try:
    if CONFIG["INSTALL_ENV"] == "auto":
        reuse = False
        if Path(VENV_PY).exists() and not DRY:
            rc, out, err = run([VENV_PY, "-c", "import torch,k2,kaldifeat,lhotse,sentencepiece;print(torch.__version__);print(kaldifeat.__version__);print(lhotse.__version__);print(sentencepiece.__version__)"], "venv_reuse_probe", 180)
            reuse = rc == 0 and "2.8.0+cu128" in out and "1.25.5.dev20250807+cuda12.8.torch2.8.0" in out and "1.33.0" in out and "0.2.1" in out
        CONFIG["INSTALL_ENV"] = not reuse
        print("venv reuse:", reuse, "-> INSTALL_ENV =", CONFIG["INSTALL_ENV"])
except Exception as ex:
    CONFIG["INSTALL_ENV"] = True
    print("reuse probe failed; will install:", repr(ex))
""")

code(dry_wrap(cp3_cell(10, "CP3.1-b").replace('require("env_system")', 'require("env_system", "storage_gate")', 1)
              .replace("# ===== CP3.1-b  isolated venv", "# ===== A-3  isolated venv", 1), ["venv_install"]))
code(dry_wrap(cp3_cell(11, "CP3.1-c"), ["venv_probe"]))

code(r"""
# ===== A-4  storage audit AFTER installation, usage attribution, guarded cleanup =====
try:
    ST_AFTER = ST.audit("after_install", STCFG)
    (REP / "storage_audit_after_install.json").write_text(json.dumps(ST_AFTER, indent=2))
    attr = ST.attribute_usage(ST_BEFORE, ST_AFTER)
    print("usage attribution:", json.dumps(attr, indent=1)[:1500])
    deps_ok = LEDGER.get("venv_probe", {}).get("status") == "PASS"
    CLEAN = ST.cleanup(STCFG, deps_verified=deps_ok)
    CLEAN["usage_attribution_install"] = attr
    CLEAN["hypothesis_old_notebooks"] = ("UNVERIFIED: the user suspected earlier notebook tests consume space. Observable here: which paths exist in the "
                                         "runtime filesystem (listed in the audits). Saved versions / previous outputs on the platform are NOT_OBSERVABLE_FROM_RUNTIME.")
    (REP / "storage_cleanup_report.json").write_text(json.dumps(CLEAN, indent=2))
    ST_FINAL = ST.audit("after_cleanup", STCFG)
    (REP / "storage_audit_after_cleanup.json").write_text(json.dumps(ST_FINAL, indent=2))
    fr = ST_FINAL["filesystems"][os.path.dirname(CONFIG["WORKDIR"])]
    print("cleanup freed %.3f GB; free now %.2f GB" % (CLEAN["freed_gb"], fr.get("free_gb", 0)))
    for a in CLEAN["actions"]:
        print("  ", a.get("result"), a.get("path"), a.get("size_bytes", ""))
    if fr.get("free_gb", 0) < CONFIG["MIN_FREE_GB_AFTER_INSTALL"] and not DRY:
        record("storage_after", "FAIL", "free %.2f GB < %.1f GB" % (fr.get("free_gb", 0), CONFIG["MIN_FREE_GB_AFTER_INSTALL"]))
        block("storage headroom after install is below %.1f GB; large artifacts will not be created" % CONFIG["MIN_FREE_GB_AFTER_INSTALL"])
    else:
        record("storage_after", "PASS", "free %.2f GB" % fr.get("free_gb", 0))
except Exception as ex:
    record("storage_after", "FAIL", repr(ex)); block("storage audit-after crashed: " + traceback.format_exc()[-800:])
""")

code(dry_wrap(cp3_cell(12, "CP3.1-d"), ["icefall"]))

code(r"""
# ===== A-5  overlay base check: upstream icefall must be the pinned commit and clean BEFORE the overlay is used =====
try:
    require("icefall")
    d = Path(CONFIG["ICEFALL_DIR"])
    head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(d), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    mt = (d / "egs/librispeech/ASR/zipformer/model.py").read_text()
    has_fn = "def forward_transducer" in mt and 'reduction="sum"' in mt
    good = head == CONFIG["ICEFALL_COMMIT"] and not dirty and has_fn
    OVERLAY_INFO = {"base_commit_expected": CONFIG["ICEFALL_COMMIT"], "head": head, "dirty": dirty, "upstream_forward_transducer_present": has_fn,
                    "overlay_file": "overlay/weighted_transducer.py", "overlay_sha256": SRC_MAN["overlay"]["weighted_transducer.py"],
                    "applied_by": "separate module on sys.path; NO upstream file is modified or patched in place",
                    "upstream_model_py_sha256": sha256(str(d / "egs/librispeech/ASR/zipformer/model.py"))}
    (REP / "overlay_base_check.json").write_text(json.dumps(OVERLAY_INFO, indent=2))
    record("overlay_base_check", "PASS" if good else "FAIL", head)
    if not good:
        block("overlay base check failed (head=%s dirty=%r has_forward_transducer=%s): overlay NOT used" % (head, dirty, has_fn))
except CP3Stop as ex:
    record("overlay_base_check", "FAIL", str(ex))
except Exception as ex:
    record("overlay_base_check", "FAIL", repr(ex)); block("overlay base check crashed: " + traceback.format_exc()[-800:])
""")

code(dry_wrap(cp3_cell(13, "CP3.2-a"), ["hf_revision"]))
code(dry_wrap(cp3_cell(14, "CP3.2-b"), ["download"]))
code(dry_wrap(cp3_cell(15, "CP3.2-c"), ["checkpoint_verify", "ctc_head_strict_load"]))

code(r"""
# ===== A-6  checkpoint inventory (identity of the weights every stage uses) + reuse of an existing verified copy =====
try:
    inv = {"label": "CP3.3 checkpoint identity (EXECUTED ON KAGGLE; same revision/hashes as accepted CP3.2)", "model_repo": CONFIG["HF_REPO"],
           "pinned_revision": CONFIG["PINNED_REVISION"], "live_hub_metadata": HF_LIVE if "HF_LIVE" in globals() else {"revision_drift": None},
           "artifacts": INV if "INV" in globals() else {}, "single_copy_policy": "one verified download reused by every stage/arm; no duplicate checkpoint is downloaded"}
    (REP / "checkpoint_inventory.json").write_text(json.dumps(inv, indent=2))
    print("checkpoint inventory written:", list(inv["artifacts"]))
except Exception as ex:
    print("inventory crashed:", repr(ex))
""")

code(r"""
# ===== STAGE B  stock training runtime (synthetic): backward, ScaledAdam+Eden, fp32 & fp16/GradScaler, A1/A3a/A3b, ckpt round-trip =====
run_stage("stock")
""")
code(r"""
# ===== STAGE C  N1a per-utterance weighted RNN-T overlay (reduction="none") =====
run_stage("weighted")
""")
code(r"""
# ===== STAGE D  LoRA control (nn.Linear + ActivationDropoutAndLinear; same target sets as CSSVD) =====
run_stage("lora")
""")
code(r"""
# ===== STAGE E  singular-value spectra of the 288 encoder linears (CPU; diagnostic only) =====
run_stage("spectral")
""")
code(r"""
# ===== STAGE F  CSSVD single-task tail rotation (module-level first, full model only if those pass) =====
run_stage("cssvd")
""")
code(r"""
# ===== STAGE G  optimizer compatibility with near-zero-initialised adapters =====
run_stage("optimizer")
""")
code(r"""
# ===== STAGE H  2-GPU DDP training verification (standalone worker processes) =====
run_stage("ddp")
""")
code(r"""
# ===== STAGE I  resource profiling (bounded synthetic ladder; no throughput commitment) =====
run_stage("resource")
""")

code(r"""
# ===== spectral charts (system python; optional) =====
try:
    import csv as _csv
    f = REP / "spectral_per_matrix.csv"
    if f.exists():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows = list(_csv.DictReader(open(f)))
        (REP / "charts").mkdir(exist_ok=True)
        fams = sorted({r["family"] for r in rows})
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for p_i, p in enumerate(("0.2", "0.4")):
            data = [[float(r["tail_energy_frac@p=%s" % p]) for r in rows if r["family"] == fm] for fm in fams]
            ax[p_i].boxplot(data, labels=fams)
            ax[p_i].set_title("tail energy fraction (bottom-k, p=%s) by module family" % p)
            ax[p_i].tick_params(axis="x", rotation=30)
        fig.tight_layout(); fig.savefig(REP / "charts" / "tail_energy_by_family.png", dpi=110); plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 4))
        for s in sorted({int(r["stack"]) for r in rows}):
            v = [float(r["stable_rank"]) for r in rows if int(r["stack"]) == s]
            ax.scatter([s] * len(v), v, s=8, alpha=.5)
        ax.set_xlabel("encoder stack"); ax.set_ylabel("stable rank"); ax.set_title("stable rank per matrix by stack (diagnostic only)")
        fig.tight_layout(); fig.savefig(REP / "charts" / "stable_rank_by_stack.png", dpi=110); plt.close(fig)
        print("charts written")
    else:
        print("no spectral csv; charts skipped")
except Exception as ex:
    print("charts skipped:", repr(ex))
""")

code(r"""
# ===== FINAL: metadata, blockers, report ZIP, informational self-assessment (always runs) =====
package(final=True)
try:
    rc, out, err = run([sys.executable, str(SCRIPTS / "cp33_acceptance_check.py"), CONFIG["ZIP_PATH"], str(Path(CONFIG["WORKDIR"]) / "acceptance_criteria.json"),
                        "/kaggle/working/self_assessment_" + CONFIG["RUN_ID"] + ".json" if ON_KAGGLE else str(REP.parent / "self_assessment_informational.json")], "self_assessment", 300)
    print(out[-800:], err[-400:])
except Exception as ex:
    print("self-assessment skipped:", repr(ex))
print("\nSTAGE SUMMARY:", {k: v["status"] for k, v in STAGE_LEDGER.items()})
print("DOWNLOAD:", CONFIG["ZIP_PATH"], "-> save it in the repository as research/training_feasibility/cp3_3_reports_" + CONFIG["RUN_ID"] + ".zip (NEVER as cp3_3_reports.zip)")
print("NOTE: the status above is a self-report; acceptance is decided only by the independent checker locally.")
""")

# ---- targeted-rerun preset (stages whose run_1 result was FAIL/PARTIAL; lora/spectral/optimizer evidence from run_1 is kept) ----
for c in cells:
    t = "".join(c["source"])
    if c["cell_type"] == "code" and t.startswith("# ===== CONFIG"):
        rid = RERUN_NAME.lower()
        for a_, b_ in (('WORKDIR="/kaggle/working/cp33",', 'WORKDIR="/kaggle/working/cp33_%s",' % rid),
                       ('REPORT_DIR="/kaggle/working/cp33_reports",', 'REPORT_DIR="/kaggle/working/cp33_reports_%s",' % rid),
                       ('ZIP_PATH="/kaggle/working/cp3_3_reports.zip",', 'ZIP_PATH="/kaggle/working/cp3_3_reports_%s.zip",' % rid),
                       ('    EXEC_MODE="FULL_SMOKE",', '    RUN_ID="%s",                        # unique per run: report dir, work dir and ZIP never collide with earlier runs\n    EXEC_MODE="FULL_SMOKE",' % rid)):
            assert a_ in t, a_
            t = t.replace(a_, b_, 1)
        t = t.replace('EXEC_MODE="FULL_SMOKE",', 'EXEC_MODE="SELECTED_STAGES",', 1).replace("STAGES_SELECTED=[],", "STAGES_SELECTED=%r," % RERUN_STAGES, 1)
        t = t.replace("# ===== CONFIG (defaults = bounded CP3.3 verification; nothing to edit for a normal run) =====", "# ===== CONFIG (TARGETED %s: stages %s; nothing to edit) =====" % (RERUN_NAME.upper(), ", ".join(RERUN_STAGES)), 1)
        c["source"] = t.splitlines(True)
    if c["cell_type"] == "markdown" and t.lstrip().startswith("# Gipformer CP3.3"):
        c["source"] = ("""
# Gipformer CP3.3 - TARGETED %s (SYNTHETIC data only)

Re-runs only: **%s**. Evidence of the other stages from earlier runs is kept (not re-run).
%s

**3 steps:** (1) Settings: Accelerator **GPU T4 x2**, Internet **On**. (2) **Run All** (no cell needs editing). (3) Download **`/kaggle/working/cp3_3_reports_%s.zip`** and save it with the SAME name in `research/training_feasibility/` (never as `cp3_3_reports.zip`).
No real audio, no dataset, no upload, no credentials. A stage FAIL is fine - just download the ZIP.
""" % (RERUN_NAME, ", ".join(RERUN_STAGES), RERUN_WHY, RERUN_NAME.lower())).strip("\n").splitlines(True)

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                  "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", OUT, "cells:", len(cells), "sha256:", hashlib.sha256(open(OUT, "rb").read()).hexdigest())
