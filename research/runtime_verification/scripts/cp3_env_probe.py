"""Environment probe. Run once with the system interpreter and once with the venv interpreter.
Usage: python cp3_env_probe.py OUT.json [--gpu-matmul]
Each probe is independent and records its own error instead of aborting.
"""
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import traceback


def sh(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return {"rc": r.returncode, "out": r.stdout.strip()[-4000:], "err": r.stderr.strip()[-1000:]}
    except Exception as e:  # noqa
        return {"error": repr(e)}


def mod(name):
    try:
        m = importlib.import_module(name)
        return {"ok": True, "version": getattr(m, "__version__", None), "file": getattr(m, "__file__", None)}
    except Exception as e:  # noqa
        return {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:300]),
                "traceback_tail": traceback.format_exc()[-1200:]}


def main():
    out = sys.argv[1]
    rep = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
           "machine": platform.machine(), "cpu_count": os.cpu_count()}
    try:
        rep["os_release"] = open("/etc/os-release").read()[:600]
    except Exception:
        rep["os_release"] = None
    try:
        mem = {}
        for line in open("/proc/meminfo"):
            if line.startswith(("MemTotal", "MemAvailable")):
                k, v = line.split(":")
                mem[k] = v.strip()
        rep["meminfo"] = mem
    except Exception:
        rep["meminfo"] = None
    rep["disk"] = {}
    for p in ("/kaggle/working", "/tmp", "/"):
        if os.path.exists(p):
            du = shutil.disk_usage(p)
            rep["disk"][p] = {"total_gb": round(du.total / 2**30, 2), "free_gb": round(du.free / 2**30, 2)}
    rep["nvidia_smi_query"] = sh(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,compute_cap",
                                  "--format=csv,noheader"])
    rep["nvidia_smi_header"] = sh(["nvidia-smi"])
    rep["nvcc"] = sh(["nvcc", "--version"])
    rep["packages"] = {n: mod(n) for n in ("torch", "torchaudio", "k2", "kaldifeat", "lhotse", "sentencepiece",
                                           "pyarrow", "huggingface_hub", "numpy", "soundfile", "kaldialign")}
    t = {}
    try:
        import torch
        t["version"] = torch.__version__
        t["cuda_runtime"] = torch.version.cuda
        t["cudnn"] = torch.backends.cudnn.version()
        t["cuda_available"] = torch.cuda.is_available()
        t["device_count"] = torch.cuda.device_count()
        t["nccl_available"] = torch.distributed.is_available() and torch.distributed.is_nccl_available()
        try:
            t["nccl_version"] = list(torch.cuda.nccl.version())
        except Exception as e:  # noqa
            t["nccl_version"] = "ERR %r" % e
        gpus = []
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            g = {"index": i, "name": p.name, "capability": list(torch.cuda.get_device_capability(i)),
                 "total_memory_gb": round(p.total_memory / 2**30, 2), "multi_processor_count": p.multi_processor_count}
            if "--gpu-matmul" in sys.argv:
                try:
                    a = torch.randn(256, 256, device="cuda:%d" % i, dtype=torch.float16)
                    b = (a @ a)
                    torch.cuda.synchronize(i)
                    g["fp16_matmul_finite"] = bool(torch.isfinite(b).all().item())
                except Exception as e:  # noqa
                    g["fp16_matmul_finite"] = "ERR %r" % e
            gpus.append(g)
        t["gpus"] = gpus
        if torch.cuda.device_count() >= 2:
            try:
                t["p2p_access_0_1"] = bool(torch.cuda.can_device_access_peer(0, 1))
            except Exception as e:  # noqa
                t["p2p_access_0_1"] = "ERR %r" % e
    except Exception as e:  # noqa
        t["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
    rep["torch_detail"] = t
    rep["uv"] = shutil.which("uv")
    rep["git"] = sh(["git", "--version"])
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
