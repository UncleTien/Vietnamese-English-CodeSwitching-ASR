"""CP3.3 stage runner (one stage per process; run in the pinned venv).
  python cp33_stage.py STAGE --icefall DIR --ckpt model.pt --out OUT.json [--device cuda:0] [--cfg cfg.json]
STAGE in: stock weighted lora spectral cssvd optimizer resource ddp
Each run writes OUT.json containing status + metadata + source hashes; a crash still writes a FAIL record.
"""
import argparse
import datetime
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DISPATCH = {
    "stock": ("cp33_icefall", "run_stock"), "weighted": ("cp33_icefall", "run_weighted"),
    "lora": ("cp33_peft_stages", "run_lora"), "spectral": ("cp33_peft_stages", "run_spectral"),
    "cssvd": ("cp33_peft_stages", "run_cssvd"), "optimizer": ("cp33_opt_resource", "run_optimizer"),
    "resource": ("cp33_opt_resource", "run_resource"), "preflight": ("cp33_icefall", "run_preflight"),
}
SOURCE_FILES = ["cp33_core.py", "cp33_icefall.py", "cp33_peft_stages.py", "cp33_opt_resource.py", "cp33_ddp_worker.py",
                "cp33_stage.py", "cp3_lib.py", "cp3_build.py"]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def source_hashes():
    h = OrderedDict((f, sha(os.path.join(HERE, f))) for f in SOURCE_FILES if os.path.exists(os.path.join(HERE, f)))
    ov = os.path.join(os.path.dirname(HERE), "overlay", "weighted_transducer.py")
    if os.path.exists(ov):
        h["overlay/weighted_transducer.py"] = sha(ov)
    return h


def meta(stage, t0, exec_id=None):
    m = OrderedDict(exec_id=exec_id, stage=stage, started_utc=datetime.datetime.fromtimestamp(t0, datetime.timezone.utc).isoformat(timespec="seconds"),
                    ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                    wall_seconds=round(time.time() - t0, 1), source_sha256=source_hashes())
    try:
        import torch
        m["torch"] = torch.__version__
        if torch.cuda.is_available():
            m["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    try:
        import shutil
        m["free_gb_working"] = round(shutil.disk_usage("/kaggle/working" if os.path.isdir("/kaggle/working") else "/").free / 2 ** 30, 2)
    except Exception:
        pass
    return m


def write(path, rec):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    patch = rec.pop("overlay_diff_patch", None)
    if patch is not None:
        open(os.path.join(os.path.dirname(os.path.abspath(path)), "overlay_diff.patch"), "w").write(patch)
        rec["overlay_diff_patch_file"] = "overlay_diff.patch"
    json.dump(rec, open(path, "w"), indent=2, default=str)


def run_ddp(a, cfg):
    out_dir = os.path.dirname(os.path.abspath(a.out))
    rec = OrderedDict(label="DDP TRAINING VERIFICATION launcher (2 standalone worker processes)")
    try:
        import torch
        n = torch.cuda.device_count()
    except Exception:
        n = 0
    rec["device_count"] = n
    if n < 2:
        rec["status"] = "BLOCKED"
        rec["reason"] = "fewer than 2 CUDA devices; no substitution of hardware"
        return rec
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    timeout = cfg.get("ddp_timeout_seconds", 900)
    procs, logs = [], []
    for r in range(2):
        lp = os.path.join(out_dir, "ddp_rank%d.log" % r)
        f = open(lp, "w")
        logs.append(f)
        procs.append(subprocess.Popen(
            [sys.executable, os.path.join(HERE, "cp33_ddp_worker.py"), "--rank", str(r), "--world", "2", "--port", str(port),
             "--icefall", a.icefall, "--ckpt", a.ckpt, "--out-dir", out_dir, "--tmpdir", cfg.get("tmpdir", out_dir)],
            stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, NCCL_DEBUG="WARN")))
    t0 = time.time()
    killed = False
    while True:
        rcs = [p.poll() for p in procs]
        if all(rc is not None for rc in rcs):
            break
        if any(rc not in (None, 0) for rc in rcs) or time.time() - t0 > timeout:
            killed = True       # a failed/stuck rank must not leave the other hanging
            for p in procs:
                if p.poll() is None:
                    p.terminate()
            time.sleep(5)
            for p in procs:
                if p.poll() is None:
                    p.kill()
            break
        time.sleep(2)
    for f in logs:
        f.close()
    rec["return_codes"] = [p.returncode for p in procs]
    rec["timeout_seconds"] = timeout
    rec["wall_seconds"] = round(time.time() - t0, 1)
    rec["killed_by_launcher"] = killed
    rec["ranks"] = []
    for r in range(2):
        pth = os.path.join(out_dir, "ddp_rank%d.json" % r)
        rec["ranks"].append(json.load(open(pth)) if os.path.exists(pth) else {"rank": r, "status": "FAIL", "error": "no rank report written"})
    rec["status"] = "PASS" if all(x.get("status") == "PASS" for x in rec["ranks"]) and rec["return_codes"] == [0, 0] else "FAIL"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(DISPATCH) + ["ddp"])
    ap.add_argument("--icefall", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--exec-id", default=None)
    a = ap.parse_args()
    cfg = json.load(open(a.cfg)) if a.cfg else {}
    t0 = time.time()
    try:
        if a.stage == "ddp":
            rec = run_ddp(a, cfg)
        else:
            import importlib
            mod, fn = DISPATCH[a.stage]
            rec = getattr(importlib.import_module(mod), fn)(a, cfg)
    except Exception as e:  # noqa
        rec = OrderedDict(status="FAIL", error="%s: %s" % (type(e).__name__, str(e)[:1500]),
                          traceback_tail=traceback.format_exc()[-3000:])
    rec["meta"] = meta(a.stage, t0, a.exec_id)
    write(a.out, rec)
    print(a.stage, "->", rec.get("status"))
    sys.exit(0)


if __name__ == "__main__":
    main()
