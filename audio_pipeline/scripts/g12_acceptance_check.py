#!/usr/bin/env python3 -I
"""Independent acceptance checker for a G1.2 report ZIP/dir. Reads ONLY the returned evidence; never trusts a report's own verdict without integrity checks.
usage: g12_acceptance_check.py REPORTS.zip|DIR [--criteria CRITERIA.json] [--out OUT.json]
Overall: PASS (all required stages PASS + integrity OK + executed on Kaggle) | FAIL | BLOCKED | NOT_EXECUTED | LOCAL_TEST_ONLY (can never be PASS)."""
import hashlib, json, os, re, sys, tempfile, zipfile

FORBIDDEN_SUFFIX = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".parquet", ".pt", ".pth", ".safetensors", ".ckpt", ".npz", ".whl", ".zip")
CRED = [re.compile(r"hf_[A-Za-z0-9]{30,}"), re.compile(r"KAGGLE_KEY\s*[=:]\s*\S{8,}"), re.compile(r"\"key\"\s*:\s*\"[0-9a-f]{32}\""), re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")]
REQUIRED_SYNTH = ["recipe", "lhotse", "storage"]       # default (Preflight1 and older); a run may declare its own list in run_metadata.required_stages

def load(path):
    if os.path.isdir(path): return path, None
    td = tempfile.mkdtemp(prefix="g12chk_"); z = zipfile.ZipFile(path)
    names = z.namelist(); bad = [n for n in names if n.startswith("/") or ".." in n.split("/")]
    if bad: raise SystemExit("unsafe archive member names: %r" % bad[:3])
    z.extractall(td); return td, names

def check(path, criteria_path=None):
    d, names = load(path); I = []; R = {"integrity": I}
    def add(i, ok, detail): I.append({"id": i, "ok": bool(ok), "detail": str(detail)[:400]})
    rm = os.path.join(d, "run_metadata.json"); led = os.path.join(d, "execution_ledger.json")
    if not (os.path.isfile(rm) and os.path.isfile(led)):
        R["overall"] = "NOT_EXECUTED"; R["reason"] = "run_metadata.json / execution_ledger.json missing"; return R
    meta, ledger = json.load(open(rm)), json.load(open(led)); eid = meta.get("exec_id")
    add("I1.exec_id_present", bool(eid), eid); add("I2.ledger_exec_id_matches", ledger.get("exec_id") == eid, ledger.get("exec_id"))
    mode = meta.get("mode"); add("I3.mode_known", mode in ("SYNTHETIC_PREFLIGHT", "REAL_AUDIO_PILOT"), mode)
    stages = {}
    for f in sorted(os.listdir(d)):
        if f.startswith("stage_") and f.endswith(".json"):
            doc = json.load(open(os.path.join(d, f))); stages[f[6:-5]] = doc
    stale = [k for k, v in stages.items() if v.get("meta", {}).get("exec_id") != eid]; add("I4.no_stale_stage_reports", not stale, "stale=%s" % stale)
    wrong_mode = [k for k, v in stages.items() if v.get("meta", {}).get("mode") not in (mode,)]; add("I5.stage_mode_matches_run_mode", not wrong_mode, "wrong=%s" % wrong_mode)
    files = names if names is not None else [os.path.relpath(os.path.join(r, f), d) for r, _, fs in os.walk(d) for f in fs]
    forb = [n for n in files if n.lower().endswith(FORBIDDEN_SUFFIX)]; add("I6.no_audio_weights_archives_in_evidence", not forb, forb[:5])
    leaks = []
    for n in files:
        p = os.path.join(d, n)
        if os.path.isfile(p) and os.path.getsize(p) < 3_000_000:
            t = open(p, "r", errors="replace").read()
            leaks += [n for c in CRED if c.search(t)]
    add("I7.no_credentials", not leaks, sorted(set(leaks))[:5])
    kag = meta.get("provenance_kind") == "KAGGLE_EXECUTION" and meta.get("executed_on_kaggle") is True; add("I8.executed_on_kaggle", kag, meta.get("provenance_kind"))
    if mode == "SYNTHETIC_PREFLIGHT":
        add("I9.rights_gate_closed_in_synthetic_mode", meta.get("rights_gate_cleared") is False, meta.get("rights_gate_cleared"))
        add("I10.no_real_audio_stage", "real_audio_pilot" not in stages and not meta.get("real_audio_touched"), "stages=%s" % sorted(stages))
    sm = os.path.join(d, "source_manifest.json")
    if os.path.isfile(sm):
        man = json.load(open(sm)); add("I11.embedded_sources_verified", man.get("all_verified") is True, man.get("mismatches", []))
    else: add("I11.embedded_sources_verified", False, "source_manifest.json missing")
    bi = meta.get("build_identity")
    if bi is not None:
        import hashlib as _h
        exp = _h.sha256(json.dumps({"embedded": (json.load(open(sm)) if os.path.isfile(sm) else {}).get("embedded_expected"), "builder_sha256": bi.get("builder_sha256"), "name": bi.get("notebook_name")}, sort_keys=True).encode()).hexdigest()
        add("I13.build_identity_consistent", bi.get("build_id") == exp and "NOT_AVAILABLE" in str(bi.get("notebook_file_sha256")), "build_id recomputed from embedded manifest + builder hash; the notebook FILE hash is not observable at runtime")
    crit = json.load(open(criteria_path)) if criteria_path else None
    if crit and os.path.isfile(os.path.join(d, "acceptance_criteria_snapshot.json")):
        add("I12.criteria_unchanged", open(os.path.join(d, "acceptance_criteria_snapshot.json"), "rb").read() == open(criteria_path, "rb").read(), "snapshot == frozen criteria")
    per = {}
    required = list(meta.get("required_stages") or REQUIRED_SYNTH)
    if mode != "SYNTHETIC_PREFLIGHT" and "real_audio_pilot" not in required: required.append("real_audio_pilot")
    for k in required:
        v = stages.get(k)
        if v is None:
            ls = (ledger.get("stages", {}).get(k) or {}).get("status")
            per[k] = "BLOCKED" if ls == "BLOCKED" else "NOT_EXECUTED"; continue
        hard_bad = [c["id"] for c in v.get("checks", []) if c.get("hard") and c.get("ok") is not True]
        per[k] = "PASS" if v.get("status") == "PASS" and not hard_bad else "FAIL"
        if k == "real_audio_pilot":
            hi = v.get("pilot", {}).get("hard_integrity", {}); per[k] = "PASS" if per[k] == "PASS" and hi and all(hi.values()) else "FAIL"
    R["stages"] = per; R["prerequisite_ledger"] = {k: (v.get("status") if isinstance(v, dict) else v) for k, v in ledger.get("prerequisites", {}).items()}
    integ_ok = all(i["ok"] for i in I if i["id"] != "I8.executed_on_kaggle")
    pre_bad = [k for k, v in R["prerequisite_ledger"].items() if v in ("FAIL", "BLOCKED")]
    if not integ_ok: R["overall"] = "FAIL"; R["reason"] = [i["id"] for i in I if not i["ok"] and i["id"] != "I8.executed_on_kaggle"]
    elif not kag: R["overall"] = "LOCAL_TEST_ONLY"; R["reason"] = "not executed on Kaggle: no runtime claim may be PASS"
    elif pre_bad: R["overall"] = "BLOCKED"; R["reason"] = "prerequisites not passed: %s" % pre_bad
    elif any(v == "BLOCKED" for v in per.values()): R["overall"] = "BLOCKED"; R["reason"] = "stages blocked by prerequisites: %s" % [k for k, v in per.items() if v == "BLOCKED"]
    elif any(v == "NOT_EXECUTED" for v in per.values()): R["overall"] = "NOT_EXECUTED"; R["reason"] = [k for k, v in per.items() if v == "NOT_EXECUTED"]
    elif any(v == "FAIL" for v in per.values()): R["overall"] = "FAIL"; R["reason"] = [k for k, v in per.items() if v == "FAIL"]
    else: R["overall"] = "PASS"
    R["scope"] = "SYNTHETIC_PREFLIGHT: engineering/integration evidence only; says nothing about real-data readiness, FLAC ratio, throughput, or rights" if mode == "SYNTHETIC_PREFLIGHT" else "REAL_AUDIO_PILOT"
    R["exec_id"] = eid; R["mode"] = mode
    return R

if __name__ == "__main__":
    a = sys.argv[1:]; crit = a[a.index("--criteria") + 1] if "--criteria" in a else None; out = a[a.index("--out") + 1] if "--out" in a else None
    r = check(a[0], crit); s = json.dumps(r, indent=1, default=str)
    if out: open(out, "w").write(s)
    print(s); sys.exit(0 if r["overall"] == "PASS" else 1)
