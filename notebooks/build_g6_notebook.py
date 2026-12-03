#!/usr/bin/env python3
"""Generate notebooks/Gipformer_G6_<name>_Kaggle.ipynb (do not hand-edit): paired E6 fine-tuning on two T4s. Default-closed. Refuses to overwrite.
usage: python3 notebooks/build_g6_notebook.py --name <N>"""
import argparse, base64, gzip, hashlib, json, os, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); AP = os.path.join(ROOT, "audio_pipeline"); G14R = os.path.join(ROOT, "research", "training_feasibility", "g14")
V6 = os.path.join(HERE, "Gipformer_G1_3_RealAudioPilot_v6_Kaggle.ipynb"); V6_SHA = "b073f9a679493505366707811dd8ab28f6215394bc207b5499b2721a77ae4239"
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); args = ap.parse_args()
KIND, NAME = "g6", args.name; OUT = os.path.join(HERE, "Gipformer_G6_%s_Kaggle.ipynb" % NAME)
if os.path.exists(OUT): raise SystemExit("refusing to overwrite existing notebook: %s" % OUT)
sha_ = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
assert sha_(V6) == V6_SHA, "the frozen v6 notebook changed"
sys.path.insert(0, os.path.join(AP, "src")); sys.path.insert(0, os.path.join(AP, "g14_src"))

EMBED = {}
def emb(src, dest): EMBED[dest] = open(src, "rb").read()
for base, pkg in (("src", "prep_v2"), ("g3_src", "g3")):                  # g14 lives outside audio_pipeline/src so that the frozen bundle builders (which list all of src/) are unaffected
    for f in sorted(os.listdir(os.path.join(AP, base, pkg))):
        if f.endswith(".py"): emb(os.path.join(AP, base, pkg, f), "src/%s/%s" % (pkg, f))
STAGE = "g6_train"
emb(os.path.join(AP, "scripts", "g3", "g3_stage_train.py"), "scripts/g3_stage_train.py"); emb(os.path.join(AP, "scripts", "g4", "g4_stage_train.py"), "scripts/g4_stage_train.py")
emb(os.path.join(AP, "scripts", "g6", "g6_stage_train.py"), "scripts/g6_stage_train.py"); emb(os.path.join(AP, "scripts", "g6_acceptance_check.py"), "scripts/g6_acceptance_check.py")
G6D = os.path.join(ROOT, "research", "training_feasibility", "g6")
for arm, fn in (("control", "G6_control_batches.json"), ("diverse", "G6_diverse_batches_amendment1.json")):
    EMBED["assets/G6_%s_batches.json.gz" % arm] = gzip.compress(open(os.path.join(G6D, fn), "rb").read(), 9, mtime=0)
emb(os.path.join(ROOT, "research", "training_feasibility", "scripts", "cp33_core.py"), "scripts/cp33_core.py")
G2H = sorted(__import__("glob").glob(os.path.join(ROOT, "research/training_feasibility/reports/kaggle_runs/g2-baseline-run1/extracted_*/hyps_val_greedy.jsonl")))[-1]
emb(G2H, "assets/g2_hyps_val_greedy.jsonl")
emb(os.path.join(AP, "scripts", "g13v4", "g13v4_stage_closure.py"), "scripts/g13v4_stage_closure.py"); emb(os.path.join(AP, "scripts", "g12", "g12_common.py"), "scripts/g12_common.py")
for f in ("cp3_lib.py", "cp3_build.py", "cp3_env_probe.py"): emb(os.path.join(ROOT, "research", "runtime_verification", "scripts", f), "scripts/" + f)
emb(os.path.join(AP, "config", "g6_run_criteria_v2.json"), "criteria.json")
emb(os.path.join(ROOT, "research", "dataset_v2", "outputs", "tokenizer_artifacts", "bpe.model"), "assets/tokenizer/bpe.model")
prep_cfg = json.load(open(os.path.join(AP, "config", "prep_v2.json")))
EMBED["assets/normalize_cfg.json"] = json.dumps(prep_cfg["stages"]["normalize"], sort_keys=True).encode()
crit = json.load(open(os.path.join(AP, "config", "g3_protocol_v1.json"))); C6 = json.load(open(os.path.join(AP, "config", "g6_run_criteria_v2.json")))
PKG = json.load(open(os.path.join(G6D, "G6_upload_package.json"))); NEW_SLUG = "g6-newtrain-flac-a1"
E = sorted(p for p in __import__("glob").glob(os.path.join(ROOT, "research/training_feasibility/reports/kaggle_runs/g14-materialize-run2/extracted_*")))[-1]
sums_file = os.path.join(E, "export_SHA256SUMS.txt")
ids = sorted(l.split(",")[0] for l in list(open(os.path.join(G14R, "representativeness", "pool_A_ids.csv")))[1:] if l.strip().endswith(",validation"))
excl = {r["sample_id"] for r in (json.loads(l) for l in open(os.path.join(E, "audio_provenance", "ledger.jsonl"))) if r["clipping_fraction"] >= 0.01}
ids = [i for i in ids if i not in excl]; assert len(ids) == 1436
PINS = {"EXPORT_SUMS_SHA256": sha_(sums_file), "VALIDATION_COUNT": 1436, "VALIDATION_IDS_SHA256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "BPE_SHA256": sha_(os.path.join(ROOT, "research", "dataset_v2", "outputs", "tokenizer_artifacts", "bpe.model")), "ICEFALL_COMMIT": "f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1",
        "MODEL_REPO": "g-group-ai-lab/gipformer1.5-68M-rnnt", "MODEL_REVISION": "dd9227dcd8705c13f33bdbe59728d546ab94480f", "MODEL_SHA256": "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2",
        "FLEURS_REVISION": "70bb2e84b976b7e960aa89f1c648e09c59f894dd", "FLEURS_TSV_GIT_SHA1": "f2f5a9207bb010193e298b302495ed76e3ce5782", "FLEURS_TAR_SHA256": "8821a394c99069409b3ce7bb5cd14b10b709f2ee2fea16f42b4701e1cc9ef673"}
assert PINS["EXPORT_SUMS_SHA256"] == "5fbb12aa6cacb704736b199d6189376d76115160aa4e8d0f504e166e6a8cb7de"
PINS["NEW_SUMS_SHA256"] = PKG["sha256sums_sha256"]
assert PINS["MODEL_SHA256"] == C6["model_checkpoint_sha256"]
RS, RC = C6["resources"], C6["recipe"]
G3 = {"device": "cuda", "fleurs": False, "stage_deadline_s": RS["stage_deadline_s"], "smoke_timeout_s": RS["smoke_timeout_s"], "smoke_steps": 12, "min_seconds_for_pair": RS["min_seconds_for_pair"], "project_at": RS["project_at"], "tail_seconds": RS["tail_seconds"], "min_ckpt_free_gib": RS["min_ckpt_free_gib"], "max_smoke_vram_mib": RS["max_smoke_vram_mib"],
      "steps": RC["steps"], "virtual_epoch": RC["virtual_epoch_steps"], "seed": RC["seed"], "encoder_lr": RC["encoder_lr"], "output_lr": RC["output_lr"], "arms": C6["arms"], "g2_a0_wer": 13.870815228403538,
      "tol": {"a0_wer_points": crit["smoke_gate_G3_0"]["tolerances"]["A0_validation_wer_vs_G2_points"], "step0_loss_rel": crit["smoke_gate_G3_0"]["tolerances"]["step0_loss_rel"], "reload_loss_rel": crit["smoke_gate_G3_0"]["tolerances"]["reload_loss_rel"], "reload_hyps_allowed_diff": 1},
      "ckpt_dir": "/kaggle/working/g6_ckpt_%s" % NAME}
TIMEOUT = {"closure": 600, "g6_train": RS["stage_deadline_s"] + 60}

EMB_SHA = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(EMBED.items())}
BUILDER_SHA = sha_(os.path.abspath(__file__))
BUILD_ID = hashlib.sha256(json.dumps({"embedded": EMB_SHA, "builder_sha256": BUILDER_SHA, "name": NAME}, sort_keys=True).encode()).hexdigest()
BUILD_IDENTITY = {"notebook_name": NAME, "builder": "notebooks/build_g6_notebook.py", "builder_sha256": BUILDER_SHA, "build_id": BUILD_ID, "notebook_file_sha256": "NOT_AVAILABLE_AT_RUNTIME (a file cannot contain its own hash; record it outside the notebook)"}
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
# Gipformer G6 — paired E6 (Control vs Diverse) — **fail-closed**, T4 x2

One arm per GPU, frozen batch plans, matched seed, 1,134 optimizer steps each. No evaluation on GPU. Checkpoints stay in this private kernel output. All gates are closed as shipped.
""")

cfg = '''
# ===== CONFIG (every gate defaults to CLOSED) =====
CONFIG = dict(
    MODE="REAL_AUDIO_PILOT", RUN_ID="g6-@@NAME@@", KIND="@@KIND@@", DRY_RUN=False, LOCAL_MOCK=False,
    WORKDIR="/tmp/g6_work/@@NAME@@", REPORT_DIR="/kaggle/working/g6_reports_@@NAME@@", ZIP_PATH="/kaggle/working/g6_reports_@@NAME@@.zip",
    ENV_DIR="/tmp/gipformer-train-env", ICEFALL_DIR="/tmp/icefall", ICEFALL_URL="https://github.com/k2-fsa/icefall.git", ICEFALL_COMMIT="f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1", SYSTEM_PYTHON312="/usr/bin/python3.12",
@@PIPS@@
    INSTALL_ENV=True, STAGE_TIMEOUT_SECONDS=@@TIMEOUT@@, MAX_ZIP_MEMBER_MB=30, REQUIRED_STAGES=["closure", "@@STAGE@@"],
    RIGHTS={"dataset": {"license_status": "LICENSE_UNRESOLVED", "real_audio_execution_approved_by_user": False, "approved_dataset_revision": ""}},
    REAL_PILOT_APPROVED_BY_USER=False, HF_METADATA_ONLY_VERIFICATION_APPROVED=False,
    DATASET_REVISION="21beffb18c4974550a4bec66adb59c516cad1947", BUNDLE_DIR="/kaggle/input/g13v5-pilot-bundle", BUNDLE_SLUG="g13v5-pilot-bundle", INPUT_ROOT="/kaggle/input", ATTESTATION_NAME="preflight3_acceptance_attestation.json",
    DATASET_SLUG="g14-poola-pcm16-flac", NEW_DATASET_SLUG="@@NEWSLUG@@", KERNEL_BUDGET_S=@@KB@@, END_MARGIN_S=@@EM@@,
    G3=@@G3@@,
    PINS=@@PINS@@,
)
print("CONFIG loaded | KIND =", CONFIG["KIND"], "| all gates closed by default; nothing has been run yet.")
'''
v6cfg = v6cell(1, "# ===== CONFIG"); i0 = v6cfg.index("    TORCH_PINS="); i1 = v6cfg.index("    INSTALL_ENV=")
pyl = lambda o: repr(o)
for k, v in {"@@NAME@@": NAME, "@@KIND@@": KIND, "@@STAGE@@": STAGE, "@@PIPS@@": v6cfg[i0:i1].rstrip("\n"), "@@TIMEOUT@@": pyl(TIMEOUT), "@@G3@@": pyl(G3), "@@PINS@@": pyl(PINS), "@@NEWSLUG@@": NEW_SLUG, "@@KB@@": pyl(RS["kernel_timeout_s"]), "@@EM@@": pyl(RS["stage_end_margin_s"])}.items(): cfg = cfg.replace(k, v)
code(cfg + """
import time, threading, subprocess
T_NOTEBOOK_START = time.time()
def _watchdog():
    # hard internal stop before the kernel timeout, so that the remaining cells can still package the evidence
    subprocess.run(["pkill", "-9", "-f", "g6_stage_train.py"], check=False)
_wd = threading.Timer(CONFIG["KERNEL_BUDGET_S"] - CONFIG["END_MARGIN_S"], _watchdog); _wd.daemon = True; _wd.start()
""")
code(v6cell(2, "# ===== helpers (re-used"))
h2 = v6cell(3, "# ===== helpers 2")
h2 = sub(h2, '".whl", ".zip")', '".whl", ".zip", ".flacshard")'); h2 = sub(h2, "# G1.2 blockers / failures (auto-generated)", "# G6 blockers / failures (auto-generated)")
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

code(r'''
# ===== gates (FAIL CLOSED). Free text is never a gate. =====
sys.path.insert(0, SRC_DIR)
from prep_v2 import rights_gate as RG
RIGHTS = RG.from_project_config(CONFIG["RIGHTS"]); GATES = {}; WHY = []; ATTEST_OK = False
def gate_check(name, ok, why):
    GATES[name] = bool(ok)
    if not ok: WHY.append("%s: %s" % (name, why))
gate_check("rights", RIGHTS.reason is None, RIGHTS.reason)
gate_check("user_approval", CONFIG["REAL_PILOT_APPROVED_BY_USER"] is True, "approval is not the literal True")
gate_check("revision", CONFIG["DATASET_REVISION"] == RG.PINNED_REVISION, "DATASET_REVISION != pinned revision")
gate_check("environment", prereq_status("closure") == "PASS" and prereq_status("venv_probe") == "PASS", "closure=%s venv_probe=%s" % (prereq_status("closure"), prereq_status("venv_probe")))
_smi = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout if shutil.which("nvidia-smi") else ""
gate_check("gpu_t4", "Tesla T4" in _smi, "GPU is not a T4: %r" % _smi.strip())
gate_check("icefall", prereq_status("icefall") == "PASS", "icefall=%s" % prereq_status("icefall"))
cands = [str(p) for pat in ("datasets/*/%s", "%s") for p in Path(CONFIG["INPUT_ROOT"]).glob(pat % CONFIG["DATASET_SLUG"]) if (p / "SHA256SUMS").is_file()]
DATASET_DIR = cands[0] if len(cands) == 1 else None
(REP / "dataset_resolution.json").write_text(json.dumps({"candidates": cands, "chosen": DATASET_DIR}, indent=1))
gate_check("dataset_mounted", DATASET_DIR is not None, "expected exactly one mounted dataset; found %s" % cands)
news = [str(p) for pat in ("datasets/*/%s", "%s") for p in Path(CONFIG["INPUT_ROOT"]).glob(pat % CONFIG["NEW_DATASET_SLUG"]) if (p / "SHA256SUMS").is_file()]
NEW_DIR = news[0] if len(news) == 1 else None
gate_check("new_dataset_mounted", NEW_DIR is not None, "expected exactly one mounted new-train dataset; found %s" % news)
(REP / "gates.json").write_text(json.dumps({"gates": GATES, "why_closed": WHY, "nvidia_smi": _smi.strip()}, indent=1))
REAL_OK = all(GATES.values())
if REAL_OK: RIGHTS_CLEARED = True; record("data_gate", "PASS", "all gates satisfied: %s" % sorted(GATES))
else: RIGHTS_CLEARED = False; record("data_gate", "BLOCKED", "; ".join(WHY)); block("G6 blocked: " + "; ".join(WHY))
''')
code(r'''
# ===== stage: g6_train =====
if not REAL_OK:
    stage_record("g6_train", "BLOCKED", detail="gates not satisfied: " + "; ".join(WHY))
elif DRY:
    stage_record("g6_train", "NOT_EXECUTED", detail="DRY_RUN")
else:
    REAL_AUDIO_TOUCHED = True
    left = CONFIG["KERNEL_BUDGET_S"] - CONFIG["END_MARGIN_S"] - (time.time() - T_NOTEBOOK_START)
    cfg6 = dict(CONFIG["G3"], new_data_dir=NEW_DIR, stage_deadline_s=min(CONFIG["G3"]["stage_deadline_s"], int(left)))
    (REP / "g6_stage_config.json").write_text(json.dumps(cfg6, indent=1))
    run_stage("g6_train", [VENV_PY, str(SCRIPTS / "g6_stage_train.py"), str(REP / "stage_g6_train.json"), EXEC_ID, str(Path(CONFIG["WORKDIR"]) / "work"), SRC_DIR, DATASET_DIR,
                           json.dumps(CONFIG["RIGHTS"]), json.dumps(cfg6), json.dumps(GATES), json.dumps(CONFIG["PINS"]), ASSETS, CONFIG["ICEFALL_DIR"], str(SCRIPTS)])
    shutil.rmtree(Path(CONFIG["WORKDIR"]) / "work", ignore_errors=True)
''')
code(r'''
# ===== independent acceptance check + final packaging =====
for k in CONFIG["REQUIRED_STAGES"]:
    STAGES.setdefault(k, {"status": "NOT_EXECUTED", "exec_id": EXEC_ID, "detail": "stage cell not run"})
package(True)
rc, so, se = run([sys.executable, str(SCRIPTS / "g6_acceptance_check.py"), CONFIG["ZIP_PATH"], "--criteria", CRITERIA, "--out", str(REP / "acceptance_check_in_notebook.json")], "acceptance_check", timeout=600)
print(so[-3000:]); package(True)
print("\nDONE. Evidence:", CONFIG["ZIP_PATH"], "| the authoritative verdict is the checker run again locally on the returned ZIP.")
''')
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in cells:
    if c["cell_type"] == "code": compile("".join(c["source"]), "<cell>", "exec")
open(OUT, "w", encoding="utf-8").write(json.dumps(nb, indent=1))
print("written", OUT, os.path.getsize(OUT), "bytes;", len(cells), "cells; embedded", len(EMBED), "| build_id", BUILD_ID, "| sha256", sha_(OUT))
