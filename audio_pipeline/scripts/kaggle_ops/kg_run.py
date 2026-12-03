#!/usr/bin/env python3
"""Minimal Kaggle CLI (2.2.5) orchestration for ExerciseZCA. stdlib only. DRY-RUN BY DEFAULT: nothing is submitted without `submit --execute --authorization FILE`, and a run directory can be submitted at most once.
Never reads credentials (it only runs the `kaggle` binary); the wrapper allows only the read-only commands plus one guarded `kernels push`. Kaggle COMPLETE is never an acceptance verdict.
commands: inventory | prepare SPEC.json | quota | submit RUN_DIR [--execute --authorization FILE] | recover RUN_DIR | monitor RUN_DIR | logs RUN_DIR | fetch RUN_DIR | accept RUN_DIR"""
import argparse, contextlib, datetime, difflib, hashlib, io, json, os, re, subprocess, sys, time, zipfile

HERE = os.path.dirname(os.path.abspath(__file__)); AP = os.path.dirname(os.path.dirname(HERE)); REPO = os.path.dirname(AP)
DEFAULT_RUNS = os.path.join(REPO, "research", "training_feasibility", "reports", "kaggle_runs")
PINNED_REVISION = "21beffb18c4974550a4bec66adb59c516cad1947"; RESOLVED_VALUES = ("LICENSE_RESOLVED_WRITTEN_PERMISSION", "LICENSE_RESOLVED_INTERNAL_DATASET")
CLOSED_RIGHTS_LINE = '"license_status": "LICENSE_UNRESOLVED", "real_audio_execution_approved_by_user": False, "approved_dataset_revision": ""'
CLOSED_APPROVAL = "REAL_PILOT_APPROVED_BY_USER=False"
ALLOWED = {("quota",), ("kernels", "list"), ("kernels", "status"), ("kernels", "pull"), ("kernels", "push"), ("kernels", "logs"), ("kernels", "output"), ("kernels", "files"),
           ("datasets", "list"), ("datasets", "status"), ("datasets", "metadata"), ("datasets", "files"), ("datasets", "download")}
SECRET_PATTERNS = (r"hf_[A-Za-z0-9]{30,}", r"KGAT_[A-Za-z0-9]{8,}", r"\"key\\?\"\s*:\s*\\?\"[0-9a-f]{32}", r"ghp_[A-Za-z0-9]{30,}", r"github_pat_[A-Za-z0-9_]{40,}", r"AIza[0-9A-Za-z_-]{35}", r"Bearer [A-Za-z0-9._-]{20,}")

class Refused(RuntimeError): pass

def now(): return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def jload(p):
    with open(p, encoding="utf-8") as f: return json.load(f)
def jdump(p, o):
    with open(p + ".part", "w", encoding="utf-8") as f: json.dump(o, f, indent=1, sort_keys=True)
    os.replace(p + ".part", p)

class Kaggle:
    """Thin wrapper over the installed binary. `runner(argv, timeout) -> (rc, text)` is injectable (tests use a fake; no credentials are ever touched here)."""
    def __init__(self, runner=None, binary="kaggle"):
        self.runner = runner or self._run; self.binary = binary
    def _run(self, argv, timeout):
        try: r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e: return 124, "LOCAL_TIMEOUT after %ss" % e.timeout
        except OSError as e: return 127, "LOCAL_EXEC_ERROR %r" % e
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    def __call__(self, *args, timeout=300, allow_push=False):
        key = (args[0],) if args[0] == "quota" else tuple(args[:2])
        if key not in ALLOWED: raise Refused("command not in the allowlist: %s" % " ".join(key))
        if key == ("kernels", "push") and not allow_push: raise Refused("kernels push is only reachable through submit()")
        return self.runner([self.binary] + list(args), timeout)
    def json(self, *args, **kw):
        rc, out = self(*args, **kw); i = min([x for x in (out.find("["), out.find("{")) if x >= 0] or [-1])
        if rc != 0 or i < 0: raise Refused("unreadable CLI response for %s (rc=%s): %s" % (" ".join(args[:2]), rc, out.strip()[-200:]))
        return json.JSONDecoder().raw_decode(out[i:])[0]

def is_429(text): return "429" in text and ("Too Many Requests" in text or "rate limit" in text.lower())
def is_not_accessible(text): return any(s in text for s in ("Cannot access kernel", "don't have access to this resource", "was not found", "404 Client Error"))

# ------------------------------------------------------------------ state
def state_of(rd): return jload(os.path.join(rd, "state.json"))
def set_state(rd, status, **kw):
    s = state_of(rd) if os.path.exists(os.path.join(rd, "state.json")) else {"history": []}
    s.update(kw); s["status"] = status; s["history"].append({"utc": now(), "status": status}); jdump(os.path.join(rd, "state.json"), s); return s

# ------------------------------------------------------------------ notebook helpers
def nb_code(nb): return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
def nb_cells(nb): return [(c["cell_type"], ("".join(c["source"]) if isinstance(c["source"], list) else c["source"]).rstrip("\n")) for c in nb["cells"]]
def nb_config(nb):
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()): exec(nb_code(nb)[0], ns)                    # our own frozen / derived notebook: the CONFIG cell only
    return json.loads(json.dumps(ns["CONFIG"]))
def nb_build_id(nb):
    m = re.search(r'BUILD_IDENTITY = (\{.*?\n\})\nEMBEDDED_SHA256', next((c for c in nb_code(nb) if "BUILD_IDENTITY =" in c), ""), re.S)
    return json.loads(m.group(1))["build_id"] if m else None
def cli_normalised(nb):
    nb = json.loads(json.dumps(nb))
    for c in nb["cells"]:
        if "outputs" in c and c["cell_type"] == "code": c["outputs"] = []
        if isinstance(c.get("source"), list): c["source"] = "".join(c["source"])
    return nb

def derive_authorized_notebook(frozen_path, approval, repo=REPO):
    """The ONLY way a gate is ever opened: from an explicit pilot approval record, change exactly the two default-closed CONFIG strings. Returns (bytes, unified_diff, record). Fails closed."""
    need = ("license_status", "real_audio_execution_approved_by_user", "approved_dataset_revision", "real_pilot_approved_by_user", "approved_by", "approval_statement", "rights_evidence_file", "rights_evidence_sha256")
    missing = [k for k in need if k not in approval]
    if missing: raise Refused("pilot approval record is missing %s" % missing)
    if approval["license_status"] not in RESOLVED_VALUES: raise Refused("license_status %r is not a RESOLVED value" % approval["license_status"])
    if approval["real_audio_execution_approved_by_user"] is not True or approval["real_pilot_approved_by_user"] is not True: raise Refused("both approvals must be the literal true")
    if approval["approved_dataset_revision"] != PINNED_REVISION: raise Refused("approved_dataset_revision != pinned revision")
    if not str(approval["approved_by"]).strip() or not str(approval["approval_statement"]).strip(): raise Refused("approved_by and approval_statement are required")
    ev = os.path.join(repo, approval["rights_evidence_file"])
    if not os.path.isfile(ev) or sha_file(ev) != approval["rights_evidence_sha256"]: raise Refused("rights evidence file is missing or its sha256 differs")
    text = open(frozen_path, encoding="utf-8").read(); nb = json.loads(text); cells = [c for c in nb["cells"] if c["cell_type"] == "code"]; src = "".join(cells[0]["source"])
    if src.count(CLOSED_RIGHTS_LINE) != 1 or src.count(CLOSED_APPROVAL) != 1: raise Refused("the frozen CONFIG does not contain exactly the expected default-closed strings")
    new = src.replace(CLOSED_RIGHTS_LINE, '"license_status": "%s", "real_audio_execution_approved_by_user": True, "approved_dataset_revision": "%s"' % (approval["license_status"], PINNED_REVISION)).replace(CLOSED_APPROVAL, "REAL_PILOT_APPROVED_BY_USER=True")
    old_cells = nb_cells(json.loads(text)); cells[0]["source"] = new.splitlines(keepends=True); new_cells = nb_cells(nb)
    changed = [i for i, (a, b) in enumerate(zip(old_cells, new_cells)) if a != b]; diff = list(difflib.unified_diff(src.split("\n"), new.split("\n"), "frozen/CONFIG", "submitted/CONFIG", n=0, lineterm=""))
    minus = [l for l in diff if l.startswith("-") and not l.startswith("---")]
    if len(old_cells) != len(new_cells) or len(changed) != 1 or len(minus) != 2 or nb_build_id(nb) != nb_build_id(json.loads(text)): raise Refused("derived notebook differs in more than the two approved CONFIG lines")
    data = (json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    record = {"frozen_notebook_sha256": sha_file(frozen_path), "submitted_notebook_sha256": hashlib.sha256(data).hexdigest(), "changed_cell_index": changed[0], "changed_lines": 2, "build_id_unchanged": nb_build_id(nb),
              "approved_by": approval["approved_by"], "approval_statement": approval["approval_statement"], "rights_evidence_file": approval["rights_evidence_file"], "rights_evidence_sha256": approval["rights_evidence_sha256"]}
    return data, "\n".join(diff) + "\n", record

# ------------------------------------------------------------------ prepare (local only)
def prepare(spec, runs_root=DEFAULT_RUNS, repo=REPO):
    req = ("run_id", "owner", "notebook", "frozen_notebook_sha256", "build_id", "dataset_sources", "accelerator", "enable_internet", "timeout_seconds", "result_zip_name", "result_zip_destination", "expected")
    miss = [k for k in req if k not in spec]
    if miss: raise Refused("spec is missing %s" % miss)
    rid = spec["run_id"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{4,49}", rid): raise Refused("run_id must be 5-50 chars of [a-z0-9-] (it is also the NEW kernel slug)")
    if spec["accelerator"] not in ("cpu", "gpu"): raise Refused("accelerator must be 'cpu' or 'gpu' (TPU is not supported by this tool)")
    if spec["accelerator"] == "gpu" and not spec.get("machine_shape"): raise Refused("a GPU run needs an explicit machine_shape")
    if not isinstance(spec["timeout_seconds"], int) or not 60 <= spec["timeout_seconds"] <= 43200: raise Refused("timeout_seconds must be an int in [60, 43200]")
    ds = spec["dataset_sources"]
    if not isinstance(ds, list) or any(not re.fullmatch(r"[\w-]+/[\w-]+", d.get("ref", "")) or not isinstance(d.get("version"), int) or d.get("require_private") is not True for d in ds): raise Refused("every dataset source needs ref, expected integer version and require_private=true")
    for k in ("gates", "checker_overall"):
        if k not in spec["expected"]: raise Refused("expected.%s must be declared BEFORE submission" % k)
    rd = os.path.join(runs_root, rid); kid = "%s/%s" % (spec["owner"], rid)
    if os.path.exists(rd): raise Refused("run directory already exists (run identity must be unique): %s" % rd)
    for other in (os.listdir(runs_root) if os.path.isdir(runs_root) else []):
        p = os.path.join(runs_root, other, "spec.json")
        if os.path.isfile(p) and "%s/%s" % (jload(p)["owner"], jload(p)["run_id"]) == kid: raise Refused("kernel id %s already belongs to another run" % kid)
    dest = os.path.join(repo, spec["result_zip_destination"])
    if os.path.exists(dest): raise Refused("result destination already exists (evidence is never overwritten): %s" % dest)
    nbp = os.path.join(repo, spec["notebook"])
    if sha_file(nbp) != spec["frozen_notebook_sha256"]: raise Refused("notebook sha256 differs from the declared frozen hash")
    nb = jload(nbp); cfg = nb_config(nb)
    if nb_build_id(nb) != spec["build_id"]: raise Refused("build_id differs from the declared one")
    if cfg.get("REAL_PILOT_APPROVED_BY_USER") is not False or cfg.get("RIGHTS", {}).get("dataset", {}).get("license_status") != "LICENSE_UNRESOLVED": raise Refused("the frozen notebook must be default-closed")
    auth_record = None; diff = None
    if spec.get("pilot_approval_file"):
        data, diff, auth_record = derive_authorized_notebook(nbp, jload(os.path.join(repo, spec["pilot_approval_file"])), repo)
    else:
        with open(nbp, "rb") as f: data = f.read()
    sub_nb = json.loads(data.decode("utf-8"))
    if nb_cells(cli_normalised(sub_nb)) != nb_cells(sub_nb): raise Refused("CLI normalisation would change cell contents")
    sub = os.path.join(rd, "submission"); os.makedirs(sub)
    code = os.path.basename(nbp)
    with open(os.path.join(sub, code), "xb") as f: f.write(data)
    meta = {"id": kid, "title": rid, "code_file": code, "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": spec["accelerator"] == "gpu", "enable_tpu": False, "enable_internet": bool(spec["enable_internet"]),
            "keywords": [], "dataset_sources": [d["ref"] for d in ds], "kernel_sources": [], "competition_sources": [], "model_sources": []}
    for k in ("docker_image", "machine_shape"):
        if spec.get(k): meta[k] = spec[k]
    jdump(os.path.join(sub, "kernel-metadata.json"), meta); jdump(os.path.join(rd, "spec.json"), spec); jdump(os.path.join(rd, "expected.json"), spec["expected"])
    if diff is not None:
        with open(os.path.join(rd, "authorization_config.diff"), "x", encoding="utf-8") as f: f.write(diff)
        jdump(os.path.join(rd, "authorization_config.json"), auth_record)
    prov = {"prepared_utc": now(), "kernel_id": kid, "frozen_notebook_sha256": spec["frozen_notebook_sha256"], "submitted_notebook_sha256": sha_file(os.path.join(sub, code)), "metadata_sha256": sha_file(os.path.join(sub, "kernel-metadata.json")),
            "expected_sha256": sha_file(os.path.join(rd, "expected.json")), "spec_sha256": sha_file(os.path.join(rd, "spec.json")), "gates_opened_by_this_submission": diff is not None, "build_id": spec["build_id"]}
    jdump(os.path.join(rd, "provenance.json"), prov); set_state(rd, "PREPARED", kernel_id=kid); return rd

def check_integrity(rd):
    prov = jload(os.path.join(rd, "provenance.json")); sub = os.path.join(rd, "submission"); meta = jload(os.path.join(sub, "kernel-metadata.json"))
    if sorted(os.listdir(sub)) != sorted(["kernel-metadata.json", meta["code_file"]]): raise Refused("submission directory must hold exactly the notebook and kernel-metadata.json")
    for k, p in (("submitted_notebook_sha256", os.path.join(sub, meta["code_file"])), ("metadata_sha256", os.path.join(sub, "kernel-metadata.json")), ("expected_sha256", os.path.join(rd, "expected.json")), ("spec_sha256", os.path.join(rd, "spec.json"))):
        if sha_file(p) != prov[k]: raise Refused("%s changed after prepare: %s" % (k, p))
    return prov, meta, jload(os.path.join(rd, "spec.json"))

# ------------------------------------------------------------------ quota / inventory
def parse_quota(rows): return {r["resource"]: {"used_h": float(str(r["used"]).rstrip("h")), "remaining_h": float(str(r["remaining"]).rstrip("h"))} for r in rows}
def quota_preflight(kg, interval=120, sleep=time.sleep):
    a_t = now(); a = parse_quota(kg.json("quota", "--format", "json")); sleep(interval); b_t = now(); b = parse_quota(kg.json("quota", "--format", "json"))
    delta = round(b["GPU"]["used_h"] - a["GPU"]["used_h"], 4)
    return {"samples": [{"utc": a_t, "quota": a}, {"utc": b_t, "quota": b}], "interval_seconds": interval, "gpu_used_delta_h": delta, "gpu_consumption_detected": delta > 0,
            "note": "the CLI lists no interactive sessions: a delta of 0 does not prove that none exists; a positive delta does not identify the session"}
def inventory(kg):
    return {"utc": now(), "quota": kg.json("quota", "--format", "json"), "kernels": kg.json("kernels", "list", "--mine", "--page-size", "200", "--format", "json"), "datasets": kg.json("datasets", "list", "--mine", "--format", "json")}

# ------------------------------------------------------------------ submit
def check_authorization(path, prov, spec):
    a = jload(path)
    want = {"run_id": spec["run_id"], "kernel_id": prov["kernel_id"], "notebook_sha256": prov["submitted_notebook_sha256"], "metadata_sha256": prov["metadata_sha256"], "accelerator": spec["accelerator"], "timeout_seconds": spec["timeout_seconds"], "max_submissions": 1}
    bad = ["%s: authorization %r != prepared %r" % (k, a.get(k), v) for k, v in want.items() if a.get(k) != v or type(a.get(k)) is not type(v)]
    if not str(a.get("authorized_by", "")).strip() or not str(a.get("statement", "")).strip(): bad.append("authorized_by and statement (the user's words) are required")
    exp = a.get("expires_utc", "")
    if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", str(exp)) or exp <= now(): bad.append("expires_utc missing, malformed or in the past")
    if bad: raise Refused("authorization rejected: " + "; ".join(bad))
    return a

def remote_kernel_presence(kg, kid):
    """-> 'ABSENT' | 'PRESENT' | 'UNKNOWN' (never guesses)."""
    try: mine = kg.json("kernels", "list", "--mine", "--page-size", "200", "--format", "json")
    except Refused: return "UNKNOWN"
    if any(k.get("ref") == kid for k in mine): return "PRESENT"
    rc, out = kg("kernels", "status", kid)
    if "has status" in out: return "PRESENT"
    return "ABSENT" if is_not_accessible(out) and not is_429(out) else "UNKNOWN"

def check_datasets(kg, spec, rd):
    seen = []
    for d in spec["dataset_sources"]:
        st = kg.json("datasets", "status", d["ref"], "--format", "json"); md = os.path.join(rd, "remote", d["ref"].replace("/", "__")); os.makedirs(md, exist_ok=True)
        rc, out = kg("datasets", "metadata", d["ref"], "-p", md)
        if rc != 0: raise Refused("dataset metadata unreadable for %s" % d["ref"])
        info = jload(os.path.join(md, "dataset-metadata.json")); info = info.get("info", info)
        if st.get("status") != "ready" or st.get("current_version_number") != d["version"]: raise Refused("dataset %s is not ready at the expected version %s: %s" % (d["ref"], d["version"], st))
        if info.get("isPrivate") is not True: raise Refused("dataset %s is not private" % d["ref"])
        seen.append({"ref": d["ref"], "version": st["current_version_number"], "isPrivate": True})
    return seen

def submit(rd, kg, execute=False, authorization=None, quota_interval=120, sleep=time.sleep):
    prov, meta, spec = check_integrity(rd)
    cmd = ["kernels", "push", "-p", os.path.join(rd, "submission"), "-t", str(spec["timeout_seconds"])]
    if spec["accelerator"] == "gpu": cmd += ["--accelerator", spec["machine_shape"]]
    if not execute: return {"mode": "DRY_RUN", "would_run": "kaggle " + " ".join(cmd), "kernel_id": prov["kernel_id"], "network_calls": 0, "submitted": False, "authorization_template": {"run_id": spec["run_id"], "kernel_id": prov["kernel_id"], "notebook_sha256": prov["submitted_notebook_sha256"],
                              "metadata_sha256": prov["metadata_sha256"], "accelerator": spec["accelerator"], "timeout_seconds": spec["timeout_seconds"], "max_submissions": 1, "authorized_by": "", "statement": "", "expires_utc": ""}}
    if not authorization: raise Refused("--execute requires --authorization FILE recording the user's approval")
    st = state_of(rd)
    if st["status"] != "PREPARED" or os.path.exists(os.path.join(rd, "submission.lock")): raise Refused("this run has already been submitted or attempted (state %s): a new run id and a new authorization are required" % st["status"])
    auth = check_authorization(authorization, prov, spec)
    presence = remote_kernel_presence(kg, prov["kernel_id"])
    if presence != "ABSENT": raise Refused("kernel %s is %s on the remote: refusing to push (a push to an existing slug creates a new version)" % (prov["kernel_id"], presence))
    datasets = check_datasets(kg, spec, rd)
    quota = quota_preflight(kg, quota_interval, sleep); jdump(os.path.join(rd, "quota_preflight.json"), quota)
    if spec["accelerator"] == "gpu":
        if quota["samples"][1]["quota"]["GPU"]["remaining_h"] < spec["timeout_seconds"] / 3600.0: raise Refused("remaining GPU quota is below the run timeout")
        if quota["gpu_consumption_detected"] and auth.get("allow_unexplained_gpu_consumption") is not True: raise Refused("GPU quota is being consumed by something else: check Kaggle Active Events first")
    try:
        fd = os.open(os.path.join(rd, "submission.lock"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)      # taken BEFORE the push: from here on this run can never be pushed again
    except FileExistsError: raise Refused("submission lock exists: another submission was attempted")
    os.write(fd, (now() + " " + sha_file(authorization) + "\n").encode()); os.close(fd)
    with open(authorization, "rb") as f, open(os.path.join(rd, "authorization.json"), "xb") as g: g.write(f.read())
    set_state(rd, "SUBMITTING", datasets_at_submission=datasets, submitted_utc=now())
    rc, out = kg(*cmd, allow_push=True, timeout=600)
    with open(os.path.join(rd, "push.log"), "x", encoding="utf-8") as f: f.write("$ kaggle %s\nrc=%s\n%s" % (" ".join(cmd), rc, out))
    if "not valid dataset sources" in out: status = "BINDING_FAILED"                                    # the CLI still reports success: the kernel may run WITHOUT the dataset
    elif re.search(r"Kernel version( \d+)? successfully pushed", out): status = "SUBMITTED"
    elif "Kernel push error:" in out: status = "PUSH_REJECTED"
    else: status = "SUBMISSION_STATUS_UNKNOWN"
    m = re.search(r"Kernel version (\d+) successfully pushed", out)
    set_state(rd, status, version=int(m.group(1)) if m else None, push_rc=rc)
    return {"mode": "EXECUTE", "status": status, "version": int(m.group(1)) if m else None, "next": {"SUBMITTED": "monitor", "SUBMISSION_STATUS_UNKNOWN": "recover (never push again)"}.get(status, "stop and report to the user; do not push again")}

def recover(rd, kg):
    st = state_of(rd)
    if st["status"] not in ("SUBMITTING", "SUBMISSION_STATUS_UNKNOWN"): raise Refused("recover applies only to an unclear submission (state %s)" % st["status"])
    presence = remote_kernel_presence(kg, st["kernel_id"])
    if presence == "PRESENT": set_state(rd, "SUBMITTED", recovered=True)
    else: set_state(rd, "SUBMISSION_STATUS_UNKNOWN", last_recovery=presence)
    return {"remote": presence, "status": state_of(rd)["status"], "resubmitted": False, "advice": None if presence == "PRESENT" else "do NOT push again; ask the user to check Kaggle; any new attempt needs a new run id and a new authorization"}

# ------------------------------------------------------------------ monitor / logs / fetch
def monitor(rd, kg, interval=45, sleep=time.sleep, clock=time.monotonic, margin=900, max_errors=5):
    st = state_of(rd); spec = jload(os.path.join(rd, "spec.json"))
    if st["status"] not in ("SUBMITTED", "RUNNING", "MONITOR_UNKNOWN"): raise Refused("nothing to monitor in state %s" % st["status"])
    interval = max(30, interval); deadline = clock() + spec["timeout_seconds"] + margin; errors = 0; wait = interval
    while True:
        rc, out = kg("kernels", "status", st["kernel_id"], timeout=120); line = (out.strip().splitlines() or [""])[0]
        with open(os.path.join(rd, "status.log"), "a", encoding="utf-8") as f: f.write("%s %s\n" % (now(), line[:300]))
        m = re.search(r'has status "(?:KernelWorkerStatus\.)?([A-Z_]+)"', out)
        if m:
            errors, wait = 0, interval
            if m.group(1) == "COMPLETE": set_state(rd, "COMPLETE"); return "COMPLETE"
            if m.group(1) == "ERROR" or m.group(1).startswith("CANCEL"): set_state(rd, "REMOTE_" + m.group(1)); return "REMOTE_" + m.group(1)
        else:
            errors += 1; wait = min(300, wait * 2)
            if errors >= max_errors: set_state(rd, "MONITOR_UNKNOWN"); return "MONITOR_UNKNOWN"
        if clock() >= deadline: set_state(rd, "MONITOR_UNKNOWN", monitor_deadline_reached=True); return "MONITOR_UNKNOWN"
        sleep(wait)

def logs(rd, kg):
    st = state_of(rd); rc, out = kg("kernels", "logs", st["kernel_id"]); p = os.path.join(rd, "kernel_logs_%s.txt" % now().replace(":", ""))
    with open(p, "x", encoding="utf-8") as f: f.write(out)
    return {"path": p, "rc": rc, "bytes": len(out)}

def fetch(rd, kg, sleep=time.sleep, max_attempts=3, backoff=90, repo=REPO):
    """Retries ONLY the retrieval (bounded, with back-off). If the wanted file arrived intact, a later 429 from output paging is ignored. The remote run is never repeated."""
    st = state_of(rd); spec = jload(os.path.join(rd, "spec.json")); name = spec["result_zip_name"]; dest = os.path.join(repo, spec["result_zip_destination"])
    if st["status"] not in ("COMPLETE", "REMOTE_ERROR", "FETCH_FAILED"): raise Refused("fetch needs a finished run (state %s)" % st["status"])
    if os.path.exists(dest): raise Refused("result destination already exists: never overwritten")
    seen_429 = False
    for attempt in range(1, max_attempts + 1):
        out_dir = os.path.join(rd, "fetch", "attempt%d_%s" % (attempt, now().replace(":", ""))); os.makedirs(out_dir)
        rc, out = kg("kernels", "output", st["kernel_id"], "-p", out_dir, "--file-pattern", "^%s$" % re.escape(name), timeout=900); seen_429 = seen_429 or is_429(out)
        p = os.path.join(out_dir, name)
        try:
            intact = os.path.isfile(p) and zipfile.ZipFile(p).testzip() is None
        except zipfile.BadZipFile: intact = False
        if intact:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(p, "rb") as f, open(dest, "xb") as g: g.write(f.read())
            set_state(rd, "FETCHED", zip_sha256=sha_file(dest), fetch_attempts=attempt, saw_429=seen_429); return {"status": "FETCHED", "sha256": sha_file(dest), "attempts": attempt, "saw_429": seen_429}
        if attempt < max_attempts: sleep(backoff * attempt)
    set_state(rd, "FETCH_FAILED", saw_429=seen_429); return {"status": "FETCH_FAILED", "attempts": max_attempts, "saw_429": seen_429, "advice": "retry fetch later; never resubmit the run"}

# ------------------------------------------------------------------ independent acceptance
def secret_hits(root):
    hits = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            if os.path.getsize(p) < 5_000_000:
                t = open(p, "r", errors="replace").read()
                if any(re.search(x, t) for x in SECRET_PATTERNS): hits.append(os.path.relpath(p, root))
    return sorted(hits)

def accept(rd, repo=REPO, python=sys.executable, server_pull=None):
    prov, meta, spec = check_integrity(rd); exp = jload(os.path.join(rd, "expected.json")); zp = os.path.join(repo, spec["result_zip_destination"]); problems = []; facts = {}
    def need(name, ok, detail=""):
        if not ok: problems.append("%s%s" % (name, (": " + str(detail)[:300]) if detail != "" else ""))
    if not os.path.isfile(zp): raise Refused("result ZIP not found: %s" % zp)
    facts["zip_sha256"] = sha_file(zp); z = zipfile.ZipFile(zp); names = z.namelist()
    if z.testzip() is not None or any(n.startswith("/") or ".." in n.split("/") for n in names) or len(set(names)) != len(names): raise Refused("unsafe or corrupt ZIP")
    out = os.path.join(rd, "extracted_%s" % now().replace(":", "")); os.makedirs(out); z.extractall(out)
    L = lambda f: jload(os.path.join(out, f)) if os.path.isfile(os.path.join(out, f)) else {}
    am = L("artifact_manifest.json"); need("artifact_manifest", bool(am.get("files")) and all(n in names and hashlib.sha256(z.read(n)).hexdigest() == h for n, h in am.get("files", {}).items()) and set(names) - set(am.get("files", {})) <= {"artifact_manifest.json"})
    run = L("run_metadata.json"); facts["exec_id"] = run.get("exec_id")
    need("provenance_is_kaggle", run.get("provenance_kind") == "KAGGLE_EXECUTION" and run.get("executed_on_kaggle") is True)
    need("build_id", (run.get("build_identity") or {}).get("build_id") == spec["build_id"])
    nb = jload(os.path.join(rd, "submission", meta["code_file"])); need("config_snapshot_equals_submitted_config", L("config_snapshot.json") == nb_config(nb))
    gates = L("gates.json").get("gates"); need("gates", gates == exp["gates"], {"got": gates})
    stages = {k: v.get("status") for k, v in L("execution_ledger.json").get("stages", {}).items()}
    if "stages" in exp: need("stages", stages == exp["stages"], {"got": stages})
    if "real_audio_touched" in exp: need("real_audio_touched", run.get("real_audio_touched") is exp["real_audio_touched"], run.get("real_audio_touched"))
    chk_out = os.path.join(rd, "independent_check_%s.json" % now().replace(":", ""))
    r = subprocess.run([python, "-I", os.path.join(repo, spec.get("checker", "audio_pipeline/scripts/g13v3_acceptance_check.py")), zp, "--criteria", os.path.join(repo, spec.get("criteria", "audio_pipeline/config/g13_acceptance_criteria.json")), "--out", chk_out], capture_output=True, text=True, timeout=600)
    chk = jload(chk_out) if os.path.isfile(chk_out) else {}; need("checker_ran", bool(chk), r.stderr[-300:])
    facts["checker_overall"] = chk.get("overall"); facts["checker_reason"] = chk.get("reason"); emitted = {i["id"].split(".")[0]: i["ok"] for i in chk.get("integrity", [])}; facts["checker_integrity"] = emitted
    need("checker_overall", chk.get("overall") == exp["checker_overall"], chk.get("overall")); need("checker_integrity_all_ok", bool(emitted) and all(emitted.values()), [k for k, v in emitted.items() if not v])
    for i in exp.get("required_integrity", []): need("integrity_%s_evaluated_and_ok" % i, emitted.get(i) is True)
    if "checker_reason" in exp: need("checker_reason", chk.get("reason") == exp["checker_reason"], chk.get("reason"))
    if exp.get("mounted_bundle_dir"):
        b = os.path.join(repo, exp["mounted_bundle_dir"]); want = {os.path.relpath(os.path.join(a, f), b): {"bytes": os.path.getsize(os.path.join(a, f)), "sha256": sha_file(os.path.join(a, f))} for a, _, fs in os.walk(b) for f in fs}
        br = L("bundle_resolution.json"); need("mounted_inventory_equals_local_bundle", br.get("observed") == want and bool(want)); need("resolver_resolved", br.get("status") == "RESOLVED")
    if server_pull:
        got = jload(server_pull); need("server_cells_equal_submitted", nb_cells(got) == nb_cells(nb))
    facts["server_code_verified"] = bool(server_pull); hits = secret_hits(out); need("no_secret_patterns", not hits, hits)
    res = {"utc": now(), "verdict": "EXPECTATIONS_MET" if not problems else "MISMATCH", "problems": problems, "facts": facts, "note": "Kaggle COMPLETE is not used. EXPECTATIONS_MET means the evidence matches expected.json declared before submission; its meaning is that of expected.json (a gated deployment check is NOT a pilot PASS)."}
    jdump(os.path.join(rd, "acceptance_%s.json" % now().replace(":", "")), res); return res

# ------------------------------------------------------------------ CLI
def main(argv=None, runner=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("command", choices=["inventory", "prepare", "quota", "submit", "recover", "monitor", "logs", "fetch", "accept"]); a.add_argument("target", nargs="?")
    a.add_argument("--execute", action="store_true"); a.add_argument("--authorization"); a.add_argument("--runs-root", default=DEFAULT_RUNS); a.add_argument("--interval", type=int); a.add_argument("--server-pull")
    A = a.parse_args(argv); kg = Kaggle(runner)
    try:
        if A.command == "inventory": res = inventory(kg)
        elif A.command == "quota": res = quota_preflight(kg, A.interval if A.interval is not None else 120)
        elif not A.target: raise Refused("%s needs a target (spec file or run directory)" % A.command)
        elif A.command == "prepare": res = {"run_dir": prepare(jload(A.target), A.runs_root)}
        elif A.command == "submit": res = submit(A.target, kg, A.execute, A.authorization)
        elif A.command == "monitor": res = {"status": monitor(A.target, kg, A.interval or 45)}
        elif A.command == "accept": res = accept(A.target, server_pull=A.server_pull)
        else: res = {"recover": recover, "logs": logs, "fetch": fetch}[A.command](A.target, kg)
    except Refused as e:
        print(json.dumps({"refused": str(e)}, indent=1)); return 2
    print(json.dumps(res, indent=1, default=str))
    return 1 if res.get("verdict") == "MISMATCH" or res.get("status") in ("FETCH_FAILED", "MONITOR_UNKNOWN", "PUSH_REJECTED", "BINDING_FAILED", "SUBMISSION_STATUS_UNKNOWN") else 0

if __name__ == "__main__": sys.exit(main())
