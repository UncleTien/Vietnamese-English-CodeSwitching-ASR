#!/usr/bin/env python3
"""Independent checker for the G3 training evidence (stdlib only): integrity, not model quality. Scoring and significance are computed separately and locally.
usage: g3_acceptance_check.py ZIP|DIR --criteria g3_protocol_v1.json [--out OUT.json]"""
import hashlib, json, os, re, sys, tempfile, zipfile
BINARY = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".parquet", ".pt", ".pth", ".safetensors", ".ckpt", ".npz", ".npy", ".whl", ".zip", ".flacshard", ".tar", ".gz")
SECRETS = (r"hf_[A-Za-z0-9]{30,}", r"KGAT_[A-Za-z0-9]{8,}", r"\"key\\?\"\s*:\s*\\?\"[0-9a-f]{32}", r"ghp_[A-Za-z0-9]{30,}", r"AIza[0-9A-Za-z_-]{35}", r"Bearer [A-Za-z0-9._-]{20,}")
def check(path, criteria_path):
    if os.path.isdir(path): d = path; names = [os.path.relpath(os.path.join(r, f), path).replace(os.sep, "/") for r, _, fs in os.walk(path) for f in fs]
    else:
        z = zipfile.ZipFile(path); names = z.namelist()
        if z.testzip() is not None or any(n.startswith("/") or ".." in n.split("/") for n in names): raise ValueError("unsafe or corrupt ZIP")
        d = tempfile.mkdtemp(prefix="g3chk_"); z.extractall(d)
    I = []; add = lambda i, ok, det="": I.append({"id": i, "ok": bool(ok), "detail": str(det)[:400]})
    J = lambda n: json.load(open(os.path.join(d, n), encoding="utf-8")) if os.path.isfile(os.path.join(d, n)) else {}
    meta, led, sm, st, summ = J("run_metadata.json"), J("execution_ledger.json"), J("source_manifest.json"), J("stage_g3_train.json"), J("g3_summary.json"); ex = meta.get("exec_id")
    h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    add("I1.exec_id_present", ex, ex)
    add("I2.stage_reports_have_this_exec_id", st.get("meta", {}).get("exec_id") == ex and led.get("exec_id") == ex, ex)
    add("I6.no_audio_weights_archives_in_evidence", not [n for n in names if n.lower().endswith(BINARY)], [n for n in names if n.lower().endswith(BINARY)][:5])
    hits = [n for n in names if os.path.getsize(os.path.join(d, n)) < 30_000_000 and any(re.search(x, open(os.path.join(d, n), errors="replace").read()) for x in SECRETS)]
    add("I7.no_credentials", not hits, hits)
    add("I8.executed_on_kaggle", meta.get("executed_on_kaggle") is True and meta.get("provenance_kind") == "KAGGLE_EXECUTION", meta.get("provenance_kind"))
    add("I11.embedded_sources_verified", sm.get("all_verified") is True and sm.get("embedded_expected") == sm.get("actual"), sm.get("mismatches"))
    snap = os.path.join(d, "acceptance_criteria_snapshot.json")
    add("I12.protocol_unchanged", os.path.isfile(snap) and h(snap) == h(criteria_path), "snapshot == frozen protocol")
    bi = meta.get("build_identity") or {}; rid = hashlib.sha256(json.dumps({"embedded": sm.get("embedded_expected"), "builder_sha256": bi.get("builder_sha256"), "name": bi.get("notebook_name")}, sort_keys=True).encode()).hexdigest()
    add("I13.build_identity_consistent", bi.get("build_id") == rid, "")
    checks = {}
    for c in st.get("checks", []): checks.setdefault(c["id"].split(".")[0], []).append(c.get("ok") is True)
    for w in ("A0", "A0b", "A1", "G30", "B1"): add(w + ".present_and_ok", bool(checks.get(w)) and all(checks[w]), checks.get(w))
    add("S1.no_stage_exception", st.get("status") == "PASS" and not any(c["id"].startswith("X.stage_exception") for c in st.get("checks", [])), st.get("hard_failures"))
    gates = J("gates.json").get("gates") or {}; add("S2.all_gates_open", bool(gates) and all(gates.values()), gates)
    cfg = J("config_snapshot.json"); G = cfg.get("G3", {}); jobs = {j["run_id"]: j for j in G.get("jobs", [])}; rows = {}
    refs_n = None
    smoke = J("smoke/smoke.json"); add("G30b.smoke_done", smoke.get("status") == "DONE", smoke.get("status"))
    val_ids = {json.loads(l)["id"] for l in open(os.path.join(d, "smoke", "hyps_val_A0.jsonl"), encoding="utf-8")} if os.path.isfile(os.path.join(d, "smoke", "hyps_val_A0.jsonl")) else set()
    dg = hashlib.sha256("\n".join(sorted(val_ids)).encode()).hexdigest()
    add("V1.validation_ids_digest", dg == cfg.get("PINS", {}).get("VALIDATION_IDS_SHA256"), len(val_ids))
    for rid_, j in jobs.items():
        r = J("runs/%s/run.json" % rid_); status = r.get("status", next((x["status"] for x in summ.get("jobs", []) if x["run_id"] == rid_), "MISSING")); rows[rid_] = status
        if status not in ("COMPLETE", "PARTIAL"): continue
        p = os.path.join(d, "runs", rid_, "hyps_val_final.jsonl"); H = [json.loads(l)["id"] for l in open(p, encoding="utf-8")] if os.path.isfile(p) else []
        add("R.%s.each_validation_utterance_once" % rid_, len(H) == len(val_ids) and set(H) == val_ids, len(H))
        add("R.%s.frozen_unchanged" % rid_, r.get("frozen_unchanged") is True, r.get("frozen_unchanged"))
        add("R.%s.config_matches_job" % rid_, all(r.get(k) == j[k] for k in ("method", "lr", "sampler", "seed_index")) and r.get("epochs_planned") == j["epochs"] and (status != "COMPLETE" or r.get("epochs_completed") == j["epochs"]), "")
        ck = r.get("checkpoint", {}); add("R.%s.checkpoint_recorded" % rid_, bool(ck.get("sha256")) and ck.get("bytes", 0) > 0, ck)
        log = os.path.join(d, "runs", rid_, "train_log.jsonl"); n = sum(1 for _ in open(log)) if os.path.isfile(log) else 0
        add("R.%s.loss_history_complete" % rid_, n == r.get("steps_completed") and n > 0, "%s rows, %s steps" % (n, r.get("steps_completed")))
        ag = r.get("reload_agreement_with_in_memory", {}); add("R.%s.checkpoint_reload_inference" % rid_, ag.get("compared", 0) > 0 and ag.get("identical", 0) >= 0.99 * ag["compared"], ag)
    bad = [i["id"] for i in I if not i["ok"]]
    return {"overall": "PASS" if not bad else ("LOCAL_TEST_ONLY" if bad == ["I8.executed_on_kaggle"] else "FAIL"), "reason": bad or None, "exec_id": ex, "integrity": I, "jobs": rows, "smoke": {m: v.get("status") for m, v in smoke.get("methods", {}).items()},
            "scope": "training-run integrity only; recognition quality is judged separately against MACHINE-GENERATED references"}
if __name__ == "__main__":
    a = sys.argv[1:]; out = a[a.index("--out") + 1] if "--out" in a else None
    r = check(a[0], a[a.index("--criteria") + 1]); s = json.dumps(r, indent=1, default=str)
    if out: open(out, "w").write(s)
    print(s); sys.exit(0 if r["overall"] == "PASS" else 1)
