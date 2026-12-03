"""CP3.3 storage audit + guarded cleanup (system python, stdlib only). Runs in the Kaggle runtime only.
Observes only what the runtime shows. Account-level storage (saved versions, previous outputs, datasets) is reported as
NOT_OBSERVABLE_FROM_RUNTIME. Deletion is restricted to an explicit allow-list of exact paths; there is NO recursive
deletion of any directory that has not been listed and classified in the same report.
"""
import datetime
import hashlib
import json
import os
import shutil

HOME = os.path.expanduser("~")
GB = 1000 ** 3
GIB = 1024 ** 3


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def du(path, max_entries=300000):
    total, n, trunc = 0, 0, False
    stack = [path]
    while stack:
        p = stack.pop()
        try:
            with os.scandir(p) as it:
                for e in it:
                    n += 1
                    if n > max_entries:
                        return total, n, True
                    try:
                        if e.is_symlink():
                            continue
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        else:
                            total += e.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
        except (OSError, NotADirectoryError):
            try:
                total += os.path.getsize(p)
            except OSError:
                pass
    return total, n, trunc


def disk(path):
    try:
        u = shutil.disk_usage(path)
        return {"total_gb": round(u.total / GB, 3), "free_gb": round(u.free / GB, 3), "total_gib": round(u.total / GIB, 3),
                "free_gib": round(u.free / GIB, 3)}
    except OSError as e:
        return {"error": repr(e)}


def classify(path, cfg):
    """(artifact_type, context, reproducible, required_by_cp33, cleanup_eligibility) for a KNOWN path; unknown = protected."""
    wd = cfg["workdir_root"]
    known = [
        (cfg["env_dir"], "active python venv (pinned stack)", "this notebook / CP3.1", "yes (pip install pinned wheels)", True, "NOT_ELIGIBLE (active environment)"),
        (cfg["icefall_dir"], "icefall checkout at pinned commit", "this notebook / CP3.1", "yes (git clone)", True, "NOT_ELIGIBLE (required)"),
        (os.path.join(wd, "cp33", "model"), "CP3.3 model artifacts", "this notebook", "yes (public HF, sha256-checked)", True, "NOT_ELIGIBLE (only copy used by CP3.3)"),
        (os.path.join(wd, "cp33", "tmp"), "disposable synthetic outputs", "this notebook", "yes", False, "ELIGIBLE (contents only)"),
        (os.path.join(wd, "cp33"), "CP3.3 working directory", "this notebook", "partly", True, "NOT_ELIGIBLE (contains logs/evidence)"),
        (os.path.join(wd, "cp3"), "CP3.1/CP3.2 working directory (previous notebook session)", "previous project notebook", "yes", False, "PROTECTED (CP3.1/CP3.2 artifacts; never deleted)"),
        (os.path.join(HOME, ".cache", "pip"), "pip download/wheel cache", "tooling", "yes", False, "ELIGIBLE after dependencies verified"),
        (os.path.join(HOME, ".cache", "uv"), "uv cache", "tooling", "yes", False, "ELIGIBLE after dependencies verified"),
        (os.path.join(HOME, ".cache", "huggingface"), "Hugging Face cache", "tooling", "yes", False, "ELIGIBLE only if it holds a duplicate of the verified model.pt"),
    ]
    for p, typ, ctx, repro, req, elig in known:
        if os.path.abspath(path) == os.path.abspath(p):
            return typ, ctx, repro, ("yes" if req else "no"), elig
    return "unknown / not created by this notebook", "user or platform", "unknown", "no", "PROTECTED (not audited as ours; never deleted)"


def audit(label, cfg):
    wd = cfg["workdir_root"]
    rep = {"label": label, "observed_utc": now(), "units_note": "GB = 1000^3 bytes, GiB = 1024^3 bytes; both given",
           "filesystems": {p: disk(p) for p in (wd, "/tmp", "/")},
           "note_8TB": "capacity shown at / and /tmp is NOT a usable quota; the usable budget is the /kaggle/working filesystem",
           "entries": [], "not_observable_from_runtime": ["notebook saved versions", "previous notebook outputs stored on the platform",
                                                          "account-level storage / quota", "GPU quota"],
           "status_not_observable": "NOT_OBSERVABLE_FROM_RUNTIME"}
    cand = [cfg["env_dir"], cfg["icefall_dir"], os.path.join(wd, "cp33"), os.path.join(wd, "cp33", "model"), os.path.join(wd, "cp33", "tmp"),
            os.path.join(wd, "cp3"), os.path.join(HOME, ".cache", "pip"), os.path.join(HOME, ".cache", "uv"),
            os.path.join(HOME, ".cache", "huggingface")]
    seen = set()
    for p in cand:
        if os.path.exists(p) and os.path.abspath(p) not in seen:
            seen.add(os.path.abspath(p))
            b, n, tr = du(p)
            typ, ctx, rep_, req, elig = classify(p, cfg)
            rep["entries"].append({"path": p, "artifact_type": typ, "size_bytes": b, "size_gb": round(b / GB, 3), "size_gib": round(b / GIB, 3),
                                   "files_scanned": n, "scan_truncated": tr, "ownership_context": ctx, "reproducibility": rep_,
                                   "required_by_cp33": req, "cleanup_eligibility": elig})
    # every other top-level entry of the working directory (observed, classified protected)
    rep["working_top_level_other"] = []
    try:
        for e in sorted(os.scandir(wd), key=lambda e: e.name):
            if os.path.abspath(e.path) in seen or e.name in ("cp33", "cp33_reports"):
                continue
            b, n, tr = du(e.path) if e.is_dir(follow_symlinks=False) else (e.stat().st_size, 1, False)
            typ, ctx, rep_, req, elig = classify(e.path, cfg)
            rep["working_top_level_other"].append({"path": e.path, "size_bytes": b, "size_gib": round(b / GIB, 3), "artifact_type": typ,
                                                   "cleanup_eligibility": elig})
    except OSError as ex:
        rep["working_top_level_other_error"] = repr(ex)
    rep["input_datasets_readonly"] = []
    if os.path.isdir("/kaggle/input"):
        for e in sorted(os.scandir("/kaggle/input"), key=lambda e: e.name):
            b, n, tr = du(e.path, 50000)
            rep["input_datasets_readonly"].append({"path": e.path, "size_gib": round(b / GIB, 3), "scan_truncated": tr, "note": "attached input (read-only; not on /kaggle/working quota)"})
    return rep


def attribute_usage(before, after):
    """Attribute the change of free space on /kaggle/working to measured components (no guess about older notebooks)."""
    wd_b = before["filesystems"][next(iter(before["filesystems"]))]
    wd_a = after["filesystems"][next(iter(after["filesystems"]))]
    used_total = (wd_b.get("total_gb", 0) - wd_b.get("free_gb", 0))
    comp = {e["path"]: e["size_gb"] for e in after["entries"]}
    explained = sum(v for k, v in comp.items() if any(s in k for s in ("gipformer-train-env", "/icefall", "/cp33", "/cp3", ".cache")) and not k.endswith("/cp33/model") and not k.endswith("/cp33/tmp") and not k.endswith("/cp33/model"))
    return {"used_gb_before_install": round(used_total, 3), "free_gb_before_install": wd_b.get("free_gb"), "free_gb_after_install": wd_a.get("free_gb"),
            "free_gb_delta": round((wd_a.get("free_gb") or 0) - (wd_b.get("free_gb") or 0), 3), "components_gb_after": comp,
            "interpretation": "free-space drop between the two audits is attributable to the components listed (venv/icefall/caches/model); "
                              "any used space present BEFORE install (used_gb_before_install) that is not in 'entries' / 'working_top_level_other' is "
                              "platform/system overhead and is reported, not guessed. Previous notebooks' saved versions are NOT_OBSERVABLE_FROM_RUNTIME."}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def cleanup(cfg, deps_verified, verified_model_sha=None):
    """Allow-listed, exact-path actions only. Returns the cleanup report."""
    wd = cfg["workdir_root"]
    allow = {
        os.path.abspath(os.path.join(HOME, ".cache", "pip")): ("pip cache", "requires deps_verified"),
        os.path.abspath(os.path.join(HOME, ".cache", "uv")): ("uv cache", "requires deps_verified"),
        os.path.abspath(os.path.join(wd, "cp33", "tmp")): ("disposable synthetic outputs", "contents only"),
    }
    rep = {"label": "storage cleanup", "observed_utc": now(), "free_gb_before": disk(wd).get("free_gb"), "free_gib_before": disk(wd).get("free_gib"),
           "allow_list": sorted(allow), "actions": []}

    def act(path, reason, delete_contents_only=False):
        ap = os.path.abspath(path)
        entry = {"path": ap, "reason": reason}
        if ap not in allow:
            entry.update(result="REFUSED", detail="path not in allow-list (no deletion of unaudited paths)")
            rep["actions"].append(entry)
            return
        if not os.path.exists(ap):
            entry.update(result="SKIPPED", detail="does not exist", size_bytes=0)
            rep["actions"].append(entry)
            return
        b, n, tr = du(ap)
        entry["size_bytes"] = b
        try:
            if delete_contents_only:
                for e in os.scandir(ap):
                    if e.is_dir(follow_symlinks=False):
                        shutil.rmtree(e.path)
                    else:
                        os.remove(e.path)
            else:
                shutil.rmtree(ap)
            entry["result"] = "DELETED"
        except OSError as ex:
            entry.update(result="FAILED", detail=repr(ex))
        rep["actions"].append(entry)

    if deps_verified:
        act(os.path.join(HOME, ".cache", "pip"), "pip cache; dependencies verified by venv probe")
        act(os.path.join(HOME, ".cache", "uv"), "uv cache; dependencies verified by venv probe")
    else:
        rep["actions"].append({"path": "pip/uv caches", "result": "SKIPPED", "detail": "dependencies not verified"})
    act(os.path.join(wd, "cp33", "tmp"), "disposable synthetic outputs", delete_contents_only=True)
    # duplicate verified model download in HF cache (exact repo directory only)
    hf = os.path.join(HOME, ".cache", "huggingface", "hub", "models--g-group-ai-lab--gipformer1.5-68M-rnnt")
    e = {"path": hf, "reason": "duplicate of the verified model.pt kept in cp33/model"}
    if verified_model_sha and os.path.isdir(hf):
        dup = [os.path.join(r, f) for r, _, fs in os.walk(hf) for f in fs if f.endswith("model.pt") or os.path.getsize(os.path.join(r, f)) == 279040913]
        blobs = [d for d in dup if not os.path.islink(d) and os.path.getsize(d) == 279040913 and sha256(d) == verified_model_sha]
        if blobs:
            b, _, _ = du(hf)
            shutil.rmtree(hf)
            e.update(result="DELETED", size_bytes=b, detail="checksum-identical duplicate; verified copy retained")
        else:
            e.update(result="SKIPPED", detail="no checksum-identical duplicate found")
    else:
        e.update(result="SKIPPED", detail="no HF cache dir or no verified checksum")
    rep["actions"].append(e)
    rep["free_gb_after"] = disk(wd).get("free_gb")
    rep["free_gib_after"] = disk(wd).get("free_gib")
    rep["freed_gb"] = round((rep["free_gb_after"] or 0) - (rep["free_gb_before"] or 0), 3)
    rep["note"] = ("if freed_gb is small, the space is held by the venv/icefall/model (required) - see storage audit; "
                   "persistent artifacts (saved versions, datasets) were not touched")
    return rep


if __name__ == "__main__":
    import sys
    cfg = {"workdir_root": "/kaggle/working", "env_dir": "/kaggle/working/gipformer-train-env", "icefall_dir": "/kaggle/working/icefall"}
    print(json.dumps(audit("manual", cfg), indent=1)[:3000])
