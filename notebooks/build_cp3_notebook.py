#!/usr/bin/env python3
"""Generate notebooks/Gipformer_CP3_Runtime_Verification_Kaggle.ipynb (do not hand-edit the .ipynb).

Cell sources live here; helper scripts are embedded verbatim from
research/runtime_verification/scripts/*.py so the notebook is a single uploadable file.
Run:  python3 notebooks/build_cp3_notebook.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPTS = os.path.join(ROOT, "research", "runtime_verification", "scripts")
OUT = os.path.join(HERE, "Gipformer_CP3_Runtime_Verification_Kaggle.ipynb")
SCRIPT_FILES = ["cp3_lib.py", "cp3_build.py", "cp3_env_probe.py", "cp3_verify_checkpoint.py", "cp3_scope.py",
                "cp3_smoke.py"]

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md(r"""
# Gipformer CP3.1 / CP3.2 — Kaggle runtime + checkpoint verification

**Status of this file: `READY_FOR_USER_EXECUTION`** (generated locally; nothing in it has been executed on Kaggle by the author).

What it does, in order: (1) records the real Kaggle environment, (2) builds one isolated venv with the *pinned* stack that already worked in `testftgipformer.ipynb`, (3) checks out icefall at the pinned commit (read-only), (4) verifies the Hugging Face revision, downloads **only** `model.pt`, `bpe.model`, `tokens.txt`, `config.json` and checks SHA-256, (5) inspects the checkpoint and compares it with the expected architecture, (6) runs **synthetic-tensor** smoke tests (1 GPU forward, CTC, k2 RNN-T loss, 2-GPU DDP/NCCL), (7) simulates `requires_grad` scopes A1/A3a/A3b/A3c and counts parameters, (8) writes downloadable reports.

What it does **not** do: no CodeSwitch_OM audio, no dataset, no evaluation data, no optimizer step, no training, no upload/publish, no secrets (the model repo is public; no token is needed or accepted here).

**Before running:** Accelerator = *GPU T4 x2*, Internet = *On*. Run cells top to bottom (Run All). Every stage records a status; a failing stage stops the run with the reason written to `blockers.md`. Download `/kaggle/working/cp3_reports.zip` at the end and send it back.
""")

code(r"""
# ===== CONFIG (edit only if you know why) =====
CONFIG = dict(
    WORKDIR="/kaggle/working/cp3",
    REPORT_DIR="/kaggle/working/cp3_reports",
    ENV_DIR="/kaggle/working/gipformer-train-env",
    ICEFALL_DIR="/kaggle/working/icefall",
    ICEFALL_URL="https://github.com/k2-fsa/icefall.git",
    ICEFALL_COMMIT="f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1",
    SYSTEM_PYTHON312="/usr/bin/python3.12",
    HF_REPO="g-group-ai-lab/gipformer1.5-68M-rnnt",
    # Revision observed through the Hugging Face API on 2026-11-25 (author's local query, not on Kaggle).
    PINNED_REVISION="dd9227dcd8705c13f33bdbe59728d546ab94480f",
    STOP_ON_REVISION_DRIFT=True,
    # Expected checksums = values PUBLISHED by the Hub API for that revision (LFS oid = SHA-256) at the same
    # query. They are "expected from the source", not independent of Hugging Face. Self-computed values are
    # reported separately and compared.
    ARTIFACTS={
        "model.pt":    {"size": 279040913, "sha256": "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2"},
        "bpe.model":   {"size": 270695,    "sha256": "289dbb44527c13c419ae3a4d8ce6a349f01a97f8777e69934a77e3692d2f10db"},
        "tokens.txt":  {"size": 25847,     "git_blob_sha1": "8adf5f75e3baf10c437c4abda82863b97f2a1a4f"},
        "config.json": {"size": 577,       "git_blob_sha1": "0d4aaea0da613a97051765e835a71be9659e5fe6"},
    },
    # SHA-256 of the tokenizer artifacts audited earlier in this project (research/dataset_v2/outputs/tokenizer_artifacts)
    PROJECT_TOKENIZER_SHA256={
        "bpe.model":   "289dbb44527c13c419ae3a4d8ce6a349f01a97f8777e69934a77e3692d2f10db",
        "tokens.txt":  "f536d03c2e95ebd2930cf0abec88e823bd17d3c1933da7ae6a82db3b80605e15",
        "config.json": "c14c8b1b7f54c329eb7a96f0729f4c4ae3687b91b65a4816b7386e34fc6192c2",
    },
    # Stack that already ran in testftgipformer.ipynb (C60/C64/C65): torch 2.8.0+cu128 in a py3.12 venv.
    TORCH_PINS=["torch==2.8.0", "torchaudio==2.8.0"],
    K2_PIN="k2==1.24.4.dev20250807+cuda12.8.torch2.8.0",
    KALDIFEAT_PIN="kaldifeat==1.25.5.dev20250807+cuda12.8.torch2.8.0",
    TORCH_INDEX="https://download.pytorch.org/whl/cu128",
    K2_FIND_LINKS="https://k2-fsa.github.io/k2/cuda.html",
    KALDIFEAT_FIND_LINKS="https://csukuangfj.github.io/kaldifeat/cuda.html",
    EXTRA_PIPS=["lhotse", "sentencepiece==0.2.1", "kaldialign", "pypinyin==0.50.0", "tensorboard", "numpy<2",
                "soundfile", "librosa"],
    INSTALL_ENV=True,      # False = reuse an existing venv (still re-probed)
    RUN_DDP=True,
    RUN_RNNT_LOSS=True,
)
print("CONFIG loaded. Nothing has been run yet.")
""")

code(r"""
# ===== helpers: ledger, stop mechanism, command runner =====
import json, os, shutil, subprocess, sys, time, traceback, hashlib, datetime
from pathlib import Path

for k in ("WORKDIR", "REPORT_DIR"):
    Path(CONFIG[k]).mkdir(parents=True, exist_ok=True)
(Path(CONFIG["WORKDIR"]) / "logs").mkdir(exist_ok=True)
SCRIPTS = Path(CONFIG["WORKDIR"]) / "scripts"
SCRIPTS.mkdir(exist_ok=True)
REP = Path(CONFIG["REPORT_DIR"])
VENV_PY = str(Path(CONFIG["ENV_DIR"]) / "bin" / "python")
LEDGER = {}      # stage -> {"status": ..., "detail": ...}
BLOCKERS = []    # human-readable blocker lines

class CP3Stop(Exception):
    pass

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

def record(stage, status, detail=""):
    LEDGER[stage] = {"status": status, "detail": detail, "at_utc": now()}
    print("[%s] %s %s" % (stage, status, detail[:300]))

def block(msg):
    BLOCKERS.append(msg)
    print("BLOCKER:", msg[:500])

def require(*stages):
    bad = [s for s in stages if LEDGER.get(s, {}).get("status") not in ("PASS", "DONE")]
    if bad:
        raise CP3Stop("prerequisite stage(s) not passed: %s" % bad)

def run(cmd, name, timeout=900, env=None):
    log = Path(CONFIG["WORKDIR"]) / "logs" / (name + ".log")
    e = dict(os.environ)
    e.update(env or {})
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=e)
        rc, out, err = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as ex:
        rc, out, err = -9, (ex.stdout or ""), "TIMEOUT after %ss\n%s" % (timeout, ex.stderr or "")
    log.write_text("CMD: %s\nRC: %s\n--- STDOUT ---\n%s\n--- STDERR ---\n%s\n" % (cmd, rc, out, err))
    print("[%s] rc=%s (%.0fs) log=%s" % (name, rc, time.time() - t0, log))
    return rc, out, err

def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

def git_blob_sha1(path):
    data = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()

def lfs_sha(s):
    l = getattr(s, "lfs", None)
    if not l:
        return None
    return getattr(l, "sha256", None) or (l.get("sha256") if hasattr(l, "get") else None)

print("helpers ready")
""")

for fn in SCRIPT_FILES:
    text = open(os.path.join(SCRIPTS, fn), encoding="utf-8").read()
    assert "'''" not in text, fn
    code("# ===== embedded helper script: %s (verbatim copy of research/runtime_verification/scripts/%s) =====\n"
         "Path(str(SCRIPTS / %r)).write_text(r'''%s''', encoding='utf-8')\nprint('wrote', %r)"
         % (fn, fn, fn, text, fn))

code(r"""
# ===== CP3.1-a  system environment probe (system interpreter, no installs) =====
try:
    rc, out, err = run([sys.executable, str(SCRIPTS / "cp3_env_probe.py"), str(REP / "env_system.json"), "--gpu-matmul"],
                       "env_system", timeout=300)
    env_sys = json.load(open(REP / "env_system.json"))
    td = env_sys["torch_detail"]
    print("python:", env_sys["python"].split()[0], "| torch:", td.get("version"), "| cuda:", td.get("cuda_runtime"),
          "| GPUs:", [(g["name"], g["capability"], g["total_memory_gb"], g.get("fp16_matmul_finite")) for g in td.get("gpus", [])])
    print("free disk /kaggle/working GB:", env_sys["disk"].get("/kaggle/working"))
    print("nvidia-smi:", env_sys["nvidia_smi_query"].get("out"))
    gpus = td.get("gpus", [])
    ok = len(gpus) >= 1 and all(g.get("fp16_matmul_finite") is True for g in gpus)
    record("env_system", "PASS" if ok else "FAIL", "gpus=%d" % len(gpus))
    if not ok:
        block("No usable GPU / fp16 matmul failed in the system interpreter (Accelerator must be GPU T4 x2).")
except Exception as ex:
    record("env_system", "FAIL", repr(ex)); block("env_system probe crashed: " + traceback.format_exc()[-800:])
""")

code(r"""
# ===== CP3.1-b  isolated venv + pinned stack (same combination that worked in testftgipformer.ipynb) =====
try:
    require("env_system")
    uv = shutil.which("uv")
    if uv is None:
        rc, out, err = run([sys.executable, "-m", "pip", "install", "-q", "uv"], "pip_uv", timeout=300)
        uv = shutil.which("uv")
    if uv is None:
        raise CP3Stop("`uv` not found and could not be installed")
    env_dir = Path(CONFIG["ENV_DIR"])
    if CONFIG["INSTALL_ENV"]:
        if not Path(CONFIG["SYSTEM_PYTHON312"]).exists():
            raise CP3Stop("%s not found: the pinned k2/kaldifeat wheels are cp312. Do NOT improvise another "
                          "combination; report this to the author (see blockers)." % CONFIG["SYSTEM_PYTHON312"])
        if not env_dir.exists():
            rc, out, err = run([uv, "venv", str(env_dir), "--python", CONFIG["SYSTEM_PYTHON312"]], "uv_venv", 300)
            if rc != 0:
                raise CP3Stop("uv venv failed: " + err[-600:])
        free0 = shutil.disk_usage("/kaggle/working").free / 2**30
        cmd1 = [uv, "pip", "install", "--python", VENV_PY, "--no-cache", "--index-url", "https://pypi.org/simple",
                "--extra-index-url", CONFIG["TORCH_INDEX"], "--find-links", CONFIG["K2_FIND_LINKS"],
                "--find-links", CONFIG["KALDIFEAT_FIND_LINKS"]] + CONFIG["TORCH_PINS"] + [CONFIG["K2_PIN"], CONFIG["KALDIFEAT_PIN"]]
        rc, out, err = run(cmd1, "uv_install_torch_k2", 1500, env={"UV_LINK_MODE": "copy"})
        if rc != 0:
            raise CP3Stop("pinned torch/k2/kaldifeat install failed (tail): " + err[-1500:])
        cmd2 = [uv, "pip", "install", "--python", VENV_PY, "--no-cache"] + CONFIG["EXTRA_PIPS"] + ["huggingface_hub"]
        rc, out, err = run(cmd2, "uv_install_extras", 900, env={"UV_LINK_MODE": "copy"})
        if rc != 0:
            raise CP3Stop("extra dependency install failed (tail): " + err[-1500:])
        print("free disk GB before/after install: %.2f / %.2f" % (free0, shutil.disk_usage("/kaggle/working").free / 2**30))
    elif not Path(VENV_PY).exists():
        raise CP3Stop("INSTALL_ENV=False but venv does not exist")
    record("venv_install", "PASS")
except CP3Stop as ex:
    record("venv_install", "FAIL", str(ex)); block("venv_install: " + str(ex))
except Exception as ex:
    record("venv_install", "FAIL", repr(ex)); block("venv_install crashed: " + traceback.format_exc()[-1200:])
""")

code(r"""
# ===== CP3.1-c  venv probe: torch/CUDA/NCCL, k2, kaldifeat, lhotse, sentencepiece, pyarrow =====
try:
    require("venv_install")
    rc, out, err = run([VENV_PY, str(SCRIPTS / "cp3_env_probe.py"), str(REP / "env_venv.json"), "--gpu-matmul"],
                       "env_venv", timeout=600)
    env_venv = json.load(open(REP / "env_venv.json"))
    pk = env_venv["packages"]
    for n in ("torch", "k2", "kaldifeat", "lhotse", "sentencepiece", "pyarrow", "huggingface_hub"):
        print("%-16s" % n, pk[n].get("ok"), pk[n].get("version"), pk[n].get("error", "")[:200])
    td = env_venv["torch_detail"]
    print("venv torch:", td.get("version"), "cuda", td.get("cuda_runtime"), "| NCCL:", td.get("nccl_available"),
          td.get("nccl_version"), "| devices:", td.get("device_count"), "| P2P 0<->1:", td.get("p2p_access_0_1"))
    required = ("torch", "k2", "kaldifeat", "lhotse", "sentencepiece")
    missing = [n for n in required if not pk[n].get("ok")]
    gpu_ok = td.get("cuda_available") and all(g.get("fp16_matmul_finite") is True for g in td.get("gpus", []))
    if missing or not gpu_ok:
        record("venv_probe", "FAIL", "missing=%s gpu_ok=%s" % (missing, gpu_ok))
        block("venv_probe: missing/unimportable %s; gpu_ok=%s. Tracebacks: %s" % (
            missing, gpu_ok, {n: pk[n].get("traceback_tail", "")[-500:] for n in missing}))
    else:
        record("venv_probe", "PASS", "pyarrow=%s nccl=%s" % (pk["pyarrow"].get("ok"), td.get("nccl_available")))
except CP3Stop as ex:
    record("venv_probe", "FAIL", str(ex))
except Exception as ex:
    record("venv_probe", "FAIL", repr(ex)); block("venv_probe crashed: " + traceback.format_exc()[-1200:])
""")

code(r"""
# ===== CP3.1-d  icefall at the pinned commit (read-only; upstream source is never modified) =====
try:
    require("venv_probe")
    d = Path(CONFIG["ICEFALL_DIR"])
    if not (d / ".git").exists():
        rc, out, err = run(["git", "clone", "--filter=blob:none", "--no-checkout", CONFIG["ICEFALL_URL"], str(d)], "git_clone", 900)
        if rc != 0:
            raise CP3Stop("git clone failed: " + err[-600:])
    rc, out, err = run(["git", "-C", str(d), "fetch", "origin", CONFIG["ICEFALL_COMMIT"], "--depth", "1"], "git_fetch", 600)
    if rc != 0:  # fall back to a full fetch (the pinned commit is still the only thing checked out)
        rc, out, err = run(["git", "-C", str(d), "fetch", "origin"], "git_fetch_full", 1500)
    rc, out, err = run(["git", "-C", str(d), "checkout", "--detach", CONFIG["ICEFALL_COMMIT"]], "git_checkout", 600)
    if rc != 0:
        raise CP3Stop("git checkout of pinned commit failed: " + err[-600:])
    head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(d), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    ICEFALL_INFO = {"head": head, "expected": CONFIG["ICEFALL_COMMIT"], "head_matches": head == CONFIG["ICEFALL_COMMIT"],
                    "tracked_files_modified_at_checkout": dirty}
    print(ICEFALL_INFO)
    ok = head == CONFIG["ICEFALL_COMMIT"] and not dirty
    record("icefall", "PASS" if ok else "FAIL", head)
    if not ok:
        block("icefall HEAD %s != pinned or tree dirty: %r" % (head, dirty))
except CP3Stop as ex:
    record("icefall", "FAIL", str(ex)); block("icefall: " + str(ex))
except Exception as ex:
    record("icefall", "FAIL", repr(ex)); block("icefall crashed: " + traceback.format_exc()[-1200:])
""")

code(r"""
# ===== CP3.2-a  verify the Hugging Face revision BEFORE downloading anything =====
try:
    from huggingface_hub import HfApi
    api = HfApi()
    info = api.model_info(CONFIG["HF_REPO"], files_metadata=True)
    live = {"repo": info.id, "sha": info.sha, "last_modified": str(info.last_modified), "private": info.private,
            "gated": info.gated, "tags": info.tags, "license_from_card": (info.card_data.get("license") if info.card_data else None),
            "siblings": [{"name": s.rfilename, "size": s.size, "lfs_sha256": lfs_sha(s)} for s in info.siblings]}
    HF_LIVE = live
    print("live revision:", live["sha"], "| pinned:", CONFIG["PINNED_REVISION"])
    print("license:", live["license_from_card"], "| gated:", live["gated"], "| private:", live["private"])
    for s in live["siblings"]:
        print("  %-22s %12s  %s" % (s["name"], s["size"], s["lfs_sha256"]))
    drift = live["sha"] != CONFIG["PINNED_REVISION"]
    sib = {s["name"]: s for s in live["siblings"]}
    meta_mismatch = []
    for name, exp in CONFIG["ARTIFACTS"].items():
        s = sib.get(name)
        if s is None or s["size"] != exp["size"] or ("sha256" in exp and s["lfs_sha256"] != exp["sha256"]):
            meta_mismatch.append(name)
    HF_LIVE["revision_drift"] = drift
    HF_LIVE["metadata_mismatch_vs_config"] = meta_mismatch
    if drift and CONFIG["STOP_ON_REVISION_DRIFT"]:
        record("hf_revision", "FAIL", "revision drift")
        block("HF revision drift: live %s != pinned %s. Nothing downloaded. Re-verify with the author." % (live["sha"], CONFIG["PINNED_REVISION"]))
    elif meta_mismatch:
        record("hf_revision", "FAIL", "metadata mismatch %s" % meta_mismatch)
        block("HF file metadata differs from CONFIG for %s" % meta_mismatch)
    else:
        record("hf_revision", "PASS", live["sha"])
except Exception as ex:
    record("hf_revision", "FAIL", repr(ex)); block("hf_revision crashed: " + traceback.format_exc()[-1200:])
""")

code(r"""
# ===== CP3.2-b  download ONLY the 4 needed artifacts at the pinned revision; compute SHA-256 =====
try:
    require("hf_revision")
    from huggingface_hub import hf_hub_download
    mdir = Path(CONFIG["WORKDIR"]) / "model"
    mdir.mkdir(exist_ok=True)
    INV = {}
    for name, exp in CONFIG["ARTIFACTS"].items():
        p = hf_hub_download(CONFIG["HF_REPO"], name, revision=CONFIG["PINNED_REVISION"], local_dir=str(mdir))
        rec = {"path": p, "size_bytes": os.path.getsize(p), "expected_size": exp["size"]}
        if "sha256" in exp:
            rec["sha256_computed"] = sha256(p)
            rec["sha256_expected_from_hub_api"] = exp["sha256"]
            rec["match_expected"] = rec["sha256_computed"] == exp["sha256"]
        else:
            rec["sha256_computed"] = sha256(p)
            rec["git_blob_sha1_computed"] = git_blob_sha1(p)
            rec["git_blob_sha1_expected_from_hub_api"] = exp["git_blob_sha1"]
            rec["match_expected"] = rec["git_blob_sha1_computed"] == exp["git_blob_sha1"]
        rec["size_match"] = rec["size_bytes"] == exp["size"]
        proj = CONFIG["PROJECT_TOKENIZER_SHA256"].get(name)
        if proj:
            rec["sha256_project_audited_tokenizer_artifact"] = proj
            rec["match_project_artifact"] = rec["sha256_computed"] == proj
        INV[name] = rec
        print(name, {k: v for k, v in rec.items() if k.startswith(("match", "size_match"))})
    ok = all(r["match_expected"] and r["size_match"] for r in INV.values())
    record("download", "PASS" if ok else "FAIL")
    if not ok:
        block("checksum/size mismatch for: %s" % [n for n, r in INV.items() if not (r["match_expected"] and r["size_match"])])
except CP3Stop as ex:
    record("download", "FAIL", str(ex))
except Exception as ex:
    record("download", "FAIL", repr(ex)); block("download crashed: " + traceback.format_exc()[-1200:])
""")

code(r"""
# ===== CP3.2-c  checkpoint structure + architecture + CTC-key handling (CPU, read-only) =====
try:
    require("download", "icefall")
    mdir = Path(CONFIG["WORKDIR"]) / "model"
    rc, out, err = run([VENV_PY, str(SCRIPTS / "cp3_verify_checkpoint.py"), "--icefall", CONFIG["ICEFALL_DIR"],
                        "--ckpt", str(mdir / "model.pt"), "--tokens", str(mdir / "tokens.txt"),
                        "--bpe", str(mdir / "bpe.model"), "--out", str(REP)], "verify_checkpoint", 1200)
    print(out[-1500:]); print(err[-1500:])
    raw = json.load(open(REP / "checkpoint_verification_raw.json"))
    for r in raw["comparison_vs_expected"]:
        print("%-34s %-12s expected=%s observed=%s" % (r["item"], r["status"], r["expected"], r["observed"]))
    print("ctc keys filtered for RNN-T-only:", raw.get("ctc_keys_filtered_for_rnnt_only"))
    for l in raw["load_attempts"]:
        print(l["label"], "ok=", l.get("ok"), "missing=", l.get("missing_keys"), "unexpected=", l.get("unexpected_keys"), l.get("error", ""))
    ok = raw.get("strict_load_rnnt_only_filtered_ok") and not raw.get("any_comparison_mismatch")
    record("checkpoint_verify", "PASS" if ok else "FAIL",
           "rnnt_only=%s ctc_kept=%s mismatch=%s" % (raw.get("strict_load_rnnt_only_filtered_ok"),
                                                     raw.get("strict_load_ctc_kept_ok"), raw.get("any_comparison_mismatch")))
    record("ctc_head_strict_load", "PASS" if raw.get("strict_load_ctc_kept_ok") else "FAIL")
    if not ok:
        block("checkpoint verification failed or mismatched; see checkpoint_verification_raw.json: %s" % raw.get("build_or_load_error"))
except CP3Stop as ex:
    record("checkpoint_verify", "FAIL", str(ex))
except Exception as ex:
    record("checkpoint_verify", "FAIL", repr(ex)); block("checkpoint_verify crashed: " + traceback.format_exc()[-1200:])
""")

code(r"""
# ===== CP3.2-d  runtime smoke on 1 GPU: forward, CTC, k2 RNN-T loss (synthetic tensors, NO optimizer) =====
try:
    require("checkpoint_verify")
    mdir = Path(CONFIG["WORKDIR"]) / "model"
    args = [VENV_PY, str(SCRIPTS / "cp3_smoke.py"), "single", "--icefall", CONFIG["ICEFALL_DIR"], "--ckpt",
            str(mdir / "model.pt"), "--out", str(REP / "smoke_single.json"), "--device", "cuda:0"]
    if not CONFIG["RUN_RNNT_LOSS"]:
        args.append("--skip-rnnt")
    rc, out, err = run(args, "smoke_single", 1200)
    print(out[-800:]); print(err[-800:])
    sm = json.load(open(REP / "smoke_single.json"))
    for k, v in sm.items():
        if isinstance(v, dict) and "status" in v:
            print("%-34s %s %s" % (k, v["status"], v.get("error", "")[:200]))
    print("peak VRAM (this synthetic smoke only):", sm.get("peak_vram_mb_of_this_smoke"), "MB")
    record("smoke_single_gpu", sm.get("status", "FAIL"))
    record("ctc_forward", sm.get("ctc_forward", {}).get("status", "NOT_RUN"))
    record("rnnt_loss_k2", sm.get("rnnt_loss", {}).get("status", "NOT_RUN"))
    if sm.get("status") != "PASS":
        block("single-GPU smoke not PASS: %s" % {k: v.get("error") for k, v in sm.items() if isinstance(v, dict) and v.get("status") == "FAIL"})
except CP3Stop as ex:
    record("smoke_single_gpu", "NOT_RUN", str(ex))
except Exception as ex:
    record("smoke_single_gpu", "FAIL", repr(ex)); block("smoke_single crashed: " + traceback.format_exc()[-1200:])
""")

code(r"""
# ===== CP3.2-e  2-GPU DDP/NCCL smoke (no gradients, no optimizer; gradient all-reduce is NOT tested) =====
try:
    require("checkpoint_verify")
    if not CONFIG["RUN_DDP"]:
        record("ddp_nccl_smoke", "NOT_RUN", "RUN_DDP=False")
    else:
        mdir = Path(CONFIG["WORKDIR"]) / "model"
        rc, out, err = run([VENV_PY, str(SCRIPTS / "cp3_smoke.py"), "ddp", "--icefall", CONFIG["ICEFALL_DIR"], "--ckpt",
                            str(mdir / "model.pt"), "--out", str(REP / "smoke_ddp.json")], "smoke_ddp", 1500)
        print(out[-800:]); print(err[-800:])
        dd = json.load(open(REP / "smoke_ddp.json"))
        print(json.dumps({k: v for k, v in dd.items() if k != "ranks"}, indent=1))
        for r in dd.get("ranks", []):
            print(r.get("rank"), r.get("status"), "peak_vram_mb=", r.get("peak_vram_mb"), r.get("error", "")[:200])
        record("ddp_nccl_smoke", dd.get("status", "FAIL"), dd.get("reason", ""))
        if dd.get("status") == "FAIL":
            block("DDP/NCCL smoke FAILED: %s" % [r.get("error") for r in dd.get("ranks", [])])
except CP3Stop as ex:
    record("ddp_nccl_smoke", "NOT_RUN", str(ex))
except Exception as ex:
    record("ddp_nccl_smoke", "FAIL", repr(ex)); block("ddp smoke crashed: " + traceback.format_exc()[-1200:])
""")

code(r"""
# ===== CP3.2-f  parameter-scope simulation on the real checkpoint (requires_grad flags only; no update) =====
try:
    require("checkpoint_verify")
    mdir = Path(CONFIG["WORKDIR"]) / "model"
    rc, out, err = run([VENV_PY, str(SCRIPTS / "cp3_scope.py"), "--icefall", CONFIG["ICEFALL_DIR"], "--ckpt",
                        str(mdir / "model.pt"), "--out", str(REP)], "scope", 900)
    print(out[-600:]); print(err[-600:])
    import csv
    rows = list(csv.DictReader(open(REP / "parameter_scope_report.csv")))
    tot = [r for r in rows if r["component"] == "__TOTAL__" and not r["ctc_policy"].endswith("_trainable")]
    print("%-10s %-4s %-14s %-34s %12s %8s" % ("scope", "N", "proj", "ctc", "trainable", "pct"))
    for r in tot:
        print("%-10s %-4s %-14s %-34s %12s %8s" % (r["scope"], r["frozen_low_stacks"], r["proj_policy"], r["ctc_policy"], r["trainable_params"], r["trainable_pct"]))
    extra = json.load(open(REP / "parameter_scope_extra.json"))
    print("weights unchanged:", extra["weights_unchanged_after_flag_simulation"], "| A3c share of encoder %:", extra["a3c_share_of_encoder_pct"])
    record("parameter_scope", "PASS" if extra["weights_unchanged_after_flag_simulation"] else "FAIL")
except CP3Stop as ex:
    record("parameter_scope", "NOT_RUN", str(ex))
except Exception as ex:
    record("parameter_scope", "FAIL", repr(ex)); block("parameter_scope crashed: " + traceback.format_exc()[-1200:])
""")

code(r"""
# ===== FINAL: statuses, reports, zip (always runs; reports what actually happened) =====
def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None

env_sys = load(REP / "env_system.json"); env_venv = load(REP / "env_venv.json")
raw = load(REP / "checkpoint_verification_raw.json"); sm = load(REP / "smoke_single.json"); dd = load(REP / "smoke_ddp.json")
try:
    ICE = ICEFALL_INFO
    dirty_end = subprocess.run(["git", "-C", CONFIG["ICEFALL_DIR"], "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    ICE["tracked_files_modified_at_end_of_run"] = dirty_end
except NameError:
    ICE, dirty_end = None, None

def st(k):
    return LEDGER.get(k, {}).get("status", "NOT_RUN")

cp31 = "PASS" if (st("env_system") == "PASS" and st("venv_install") == "PASS" and st("venv_probe") == "PASS"
                  and st("icefall") == "PASS" and not dirty_end) else "FAIL_OR_INCOMPLETE"
cp32 = "PASS" if (st("hf_revision") == "PASS" and st("download") == "PASS" and st("checkpoint_verify") == "PASS"
                  and sm and sm.get("forward_encoder_fp32", {}).get("status") == "PASS") else "FAIL_OR_INCOMPLETE"
STATUS = {"CP3.1_environment": cp31, "CP3.2_checkpoint_and_forward": cp32,
          "CTC_head_strict_load": st("ctc_head_strict_load"), "CTC_forward": st("ctc_forward"),
          "RNNT_loss_k2": st("rnnt_loss_k2"), "DDP_NCCL_smoke": st("ddp_nccl_smoke"), "parameter_scope": st("parameter_scope")}
print(json.dumps(STATUS, indent=2))

(REP / "environment_report.json").write_text(json.dumps({
    "label": "EXECUTED ON KAGGLE BY THE USER (generated by notebook)", "generated_utc": now(), "statuses": STATUS,
    "ledger": LEDGER, "system_interpreter": env_sys, "pinned_venv": env_venv, "icefall": ICE, "config": CONFIG}, indent=2))
(REP / "checkpoint_inventory.json").write_text(json.dumps({
    "label": "EXECUTED ON KAGGLE BY THE USER (generated by notebook)", "generated_utc": now(),
    "model_repo": CONFIG["HF_REPO"], "pinned_revision": CONFIG["PINNED_REVISION"],
    "live_hub_metadata": globals().get("HF_LIVE"), "license_note": "from Hub card metadata at run time; see live_hub_metadata.license_from_card",
    "artifacts": globals().get("INV"), "checksum_semantics": {
        "sha256_computed": "computed on Kaggle from the downloaded bytes",
        "sha256_expected_from_hub_api": "LFS oid published by the Hugging Face Hub API (not independent of Hugging Face)",
        "sha256_project_audited_tokenizer_artifact": "from this project's earlier audited tokenizer artifacts"},
    "checkpoint": ({k: raw[k] for k in ("checkpoint_top_level", "state_dict_summary", "non_float32_tensors", "tokenizer",
                                        "component_param_comparison") if k in raw} if raw else None)}, indent=2))

def mdtable(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")).replace("|", "/") for c in cols) + " |")
    return "\n".join(out)

lines = ["# Architecture verification (generated on Kaggle)", "", "Generated: %s" % now(), "",
         "Status key: VERIFIED = observed equals expected; MISMATCH = observed differs; NOT_VERIFIED = could not be observed.", ""]
if raw:
    lines += ["## Expected vs observed (from checkpoint shapes)", mdtable(raw["comparison_vs_expected"], ["item", "expected", "observed", "status"]), "",
              "## Component parameter counts", mdtable(raw["component_param_comparison"], ["component", "expected", "observed", "status"]), "",
              "## State-dict loading attempts (exact key lists, nothing silenced)"]
    for l in raw["load_attempts"]:
        lines += ["- `%s`: ok=%s, missing=%s, unexpected=%s %s" % (l["label"], l.get("ok"), l.get("missing_keys"), l.get("unexpected_keys"), l.get("error", ""))]
    lines += ["", "## CTC head", "- keys filtered for the RNN-T-only configuration: `%s`" % raw.get("ctc_keys_filtered_for_rnnt_only"),
              "- reason: %s" % raw.get("ctc_filter_reason"), "- strict load with CTC head kept: %s" % raw.get("strict_load_ctc_kept_ok"),
              "- tensors differing after load: %s" % raw.get("value_equality_after_ctc_kept_load"),
              "", "## Tokenizer ids", "```", json.dumps(raw["tokenizer"], indent=1), "```",
              "", "## Config differences vs icefall defaults", "```", json.dumps((raw.get("model_rnnt_only") or {}).get("config_diffs_vs_icefall_defaults"), indent=1), "```"]
else:
    lines += ["NOT_EXECUTED: checkpoint verification did not run (see blockers.md)."]
(REP / "architecture_verification.md").write_text("\n".join(lines) + "\n")

(REP / "runtime_smoke_report.json").write_text(json.dumps({
    "label": "EXECUTED ON KAGGLE BY THE USER. Synthetic tensors only; no optimizer; no training; no throughput claims.",
    "generated_utc": now(), "single_gpu": sm, "ddp_nccl": dd, "statuses": STATUS}, indent=2))

bl = ["# Blockers (generated)", "", "Generated: %s" % now(), ""]
bl += ["- " + b.replace("\n", " ")[:900] for b in BLOCKERS] or ["- none recorded by the notebook"]
bl += ["", "## Not verified by this notebook (by design)",
       "- gradient all-reduce / backward under DDP, optimizer behaviour, fp16 GradScaler on real training steps",
       "- throughput, training memory, any WER/CER or baseline inference (no audio was used)",
       "- k2 behaviour on real (non-synthetic) alignments", "- CodeSwitch_OM licence (LICENSE_UNRESOLVED)"]
(REP / "blockers.md").write_text("\n".join(bl) + "\n")

import zipfile
zp = str(Path(CONFIG["REPORT_DIR"]).parent / "cp3_reports.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(REP.glob("*")):
        z.write(p, p.name)
    for p in sorted((Path(CONFIG["WORKDIR"]) / "logs").glob("*.log")):
        z.write(p, "logs/" + p.name)
print("\nDownload:", zp, "(%d bytes)" % os.path.getsize(zp))
print("Blockers:", len(BLOCKERS))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
    f.write("\n")
print("wrote", OUT, "cells:", len(cells))
