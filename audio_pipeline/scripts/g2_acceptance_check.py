#!/usr/bin/env python3
"""Independent checker for the G2 decode evidence (stdlib only). It re-counts hypotheses itself; scoring is separate and local. usage: g2_acceptance_check.py ZIP|DIR --criteria C.json [--out OUT.json]"""
import hashlib, json, os, re, sys, tempfile, zipfile
BINARY = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".parquet", ".pt", ".pth", ".safetensors", ".ckpt", ".npz", ".whl", ".zip", ".flacshard", ".tar", ".gz")
SECRETS = (r"hf_[A-Za-z0-9]{30,}", r"KGAT_[A-Za-z0-9]{8,}", r"\"key\\?\"\s*:\s*\\?\"[0-9a-f]{32}", r"ghp_[A-Za-z0-9]{30,}", r"AIza[0-9A-Za-z_-]{35}", r"Bearer [A-Za-z0-9._-]{20,}")
MANDATORY = ["A0", "A0b", "A1", "A2", "A3", "A5"]
def check(path, criteria_path):
    if os.path.isdir(path): d = path; names = [os.path.relpath(os.path.join(r, f), path).replace(os.sep, "/") for r, _, fs in os.walk(path) for f in fs]
    else:
        z = zipfile.ZipFile(path); names = z.namelist()
        if z.testzip() is not None or any(n.startswith("/") or ".." in n.split("/") for n in names): raise ValueError("unsafe or corrupt ZIP")
        d = tempfile.mkdtemp(prefix="g2chk_"); z.extractall(d)
    I = []; add = lambda i, ok, det="": I.append({"id": i, "ok": bool(ok), "detail": str(det)[:400]})
    J = lambda n: json.load(open(os.path.join(d, n), encoding="utf-8")) if os.path.isfile(os.path.join(d, n)) else {}
    meta, led, sm, st, summ = J("run_metadata.json"), J("execution_ledger.json"), J("source_manifest.json"), J("stage_g2_decode.json"), J("g2_summary.json"); ex = meta.get("exec_id")
    add("I1.exec_id_present", ex, ex)
    add("I2.stage_reports_have_this_exec_id", st.get("meta", {}).get("exec_id") == ex and led.get("exec_id") == ex, ex)
    add("I6.no_audio_weights_archives_in_evidence", not [n for n in names if n.lower().endswith(BINARY)], [n for n in names if n.lower().endswith(BINARY)][:5])
    hits = [n for n in names if os.path.getsize(os.path.join(d, n)) < 30_000_000 and any(re.search(x, open(os.path.join(d, n), errors="replace").read()) for x in SECRETS)]
    add("I7.no_credentials", not hits, hits)
    add("I8.executed_on_kaggle", meta.get("executed_on_kaggle") is True and meta.get("provenance_kind") == "KAGGLE_EXECUTION", meta.get("provenance_kind"))
    add("I11.embedded_sources_verified", sm.get("all_verified") is True and sm.get("embedded_expected") == sm.get("actual"), sm.get("mismatches"))
    snap = os.path.join(d, "acceptance_criteria_snapshot.json"); h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    add("I12.criteria_unchanged", os.path.isfile(snap) and h(snap) == h(criteria_path), "snapshot == frozen criteria")
    bi = meta.get("build_identity") or {}; rid = hashlib.sha256(json.dumps({"embedded": sm.get("embedded_expected"), "builder_sha256": bi.get("builder_sha256"), "name": bi.get("notebook_name")}, sort_keys=True).encode()).hexdigest()
    add("I13.build_identity_consistent", bi.get("build_id") == rid, "")
    checks = {}
    for c in st.get("checks", []): checks.setdefault(c["id"].split(".")[0], []).append(c.get("ok") is True)
    for w in MANDATORY: add(w + ".present_and_ok", bool(checks.get(w)) and all(checks[w]), checks.get(w))
    add("S1.stage_status_pass_without_exception", st.get("status") == "PASS" and not any(c["id"].startswith("X.stage_exception") for c in st.get("checks", [])), st.get("hard_failures"))
    gates = J("gates.json").get("gates") or {}; add("S2.all_gates_open", bool(gates) and all(gates.values()), gates)
    pins = J("config_snapshot.json").get("PINS", {}); n_expected = pins.get("VALIDATION_COUNT")
    def hyps(name):
        p = os.path.join(d, "hyps_%s.jsonl" % name)
        return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.isfile(p) else None
    phases = summ.get("phases", {})
    for name in ("val_greedy", "val_beam4", "fleurs_greedy", "fleurs_beam4"):
        ph = phases.get(name, {}); H = hyps(name)
        if ph.get("status") != "COMPLETE":
            if name == "val_greedy": add("R_val_greedy.complete", False, ph)
            continue
        want = n_expected if name.startswith("val_") else summ.get("fleurs", {}).get("evaluated"); det = summ.get("determinism", {}).get(name, {})
        add("R_%s.each_utterance_once" % name, H is not None and len(H) == want and len({r["id"] for r in H}) == want, "%s of %s" % (None if H is None else len(H), want))
        add("R_%s.determinism" % name, det.get("different") == 0 and det.get("utterances_redecoded", 0) > 0, det)
    ids = {r["id"] for r in (hyps("val_greedy") or [])}; add("R_val_ids_digest_equals_dataset_validation", bool(ids) and hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest() == pins.get("VALIDATION_IDS_SHA256"), len(ids))
    add("R_weights_unchanged", summ.get("model", {}).get("weights_sha256_before") == summ.get("model", {}).get("weights_sha256_after") is not None and summ.get("model", {}).get("weights_sha256_before") is not None, "")
    bad = [i["id"] for i in I if not i["ok"]]
    return {"overall": "PASS" if not bad else ("LOCAL_TEST_ONLY" if bad == ["I8.executed_on_kaggle"] else "FAIL"), "reason": bad or None, "exec_id": ex, "integrity": I, "soft_checks": {c["id"]: c.get("state") for c in st.get("checks", []) if not c.get("hard", True)},
            "phases": {k: v.get("status") for k, v in phases.items()}, "scope": "decode integrity only; no quality threshold; metrics are computed locally against MACHINE-GENERATED references"}
if __name__ == "__main__":
    a = sys.argv[1:]; out = a[a.index("--out") + 1] if "--out" in a else None
    r = check(a[0], a[a.index("--criteria") + 1]); s = json.dumps(r, indent=1, default=str)
    if out: open(out, "w").write(s)
    print(s); sys.exit(0 if r["overall"] == "PASS" else 1)
