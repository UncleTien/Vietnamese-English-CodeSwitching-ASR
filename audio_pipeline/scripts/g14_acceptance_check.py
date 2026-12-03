#!/usr/bin/env python3
"""Independent acceptance checker for G1.4 evidence ZIPs/directories (materialise run or cross-session verify run). stdlib only. It re-derives what it can from the evidence and never trusts a stage's own PASS alone:
every mandatory check id of g14_acceptance_criteria.json must be present and ok; retention, counts, caps and the PCM16 rule are recomputed from the reported numbers.
usage: g14_acceptance_check.py REPORTS.zip|DIR --criteria CRITERIA.json [--out OUT.json]   overall: PASS | FAIL | LOCAL_TEST_ONLY. A PASS is NOT TRAINING_DATA_READY (human QA) and says nothing about ASR."""
import hashlib, json, os, re, sys, tempfile, zipfile

MATERIALIZE = ["M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08", "M09", "M09b", "M10", "M11", "M12a", "M13", "Q1", "Q2", "P0", "P.P1_error_bound", "P.P2_sample_count", "P.P3_no_new_clipping", "P.P4_fbank_above_quantisation_floor",
               "T1", "T2", "T3", "T4", "C1", "C2", "C3", "C4", "C5", "C6"]
VERIFY = ["X0", "X2", "X3", "C1", "C2", "C3", "C4", "C5", "C6"]
BINARY = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".parquet", ".pt", ".pth", ".safetensors", ".ckpt", ".npz", ".whl", ".zip", ".flacshard", ".tar", ".gz")
SECRETS = (r"hf_[A-Za-z0-9]{30,}", r"KGAT_[A-Za-z0-9]{8,}", r"\"key\\?\"\s*:\s*\\?\"[0-9a-f]{32}", r"ghp_[A-Za-z0-9]{30,}", r"AIza[0-9A-Za-z_-]{35}", r"Bearer [A-Za-z0-9._-]{20,}")
TEXT_KEYS = {"text", "raw_text", "segment_text", "text_v5", "text_youtube", "text_gemini", "transcript"}

def load(path):
    if os.path.isdir(path): return path, [os.path.relpath(os.path.join(r, f), path).replace(os.sep, "/") for r, _, fs in os.walk(path) for f in fs]
    z = zipfile.ZipFile(path); names = z.namelist()
    if z.testzip() is not None or any(n.startswith("/") or ".." in n.split("/") for n in names): raise ValueError("unsafe or corrupt ZIP")
    d = tempfile.mkdtemp(prefix="g14chk_"); z.extractall(d); return d, names

def keys_in(o, found):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in TEXT_KEYS and isinstance(v, str) and v.strip(): found.add(k)
            keys_in(v, found)
    elif isinstance(o, list):
        for v in o: keys_in(v, found)

def check(path, criteria_path):
    d, names = load(path); I = []; add = lambda i, ok, det="": I.append({"id": i, "ok": bool(ok), "detail": str(det)[:400]})
    J = lambda n: json.load(open(os.path.join(d, n), encoding="utf-8")) if os.path.isfile(os.path.join(d, n)) else None
    meta = J("run_metadata.json") or {}; led = J("execution_ledger.json") or {}; ex = meta.get("exec_id")
    stage_files = [n for n in ("stage_g14_materialize.json", "stage_g14_verify.json") if n in names]; kind = "materialize" if "stage_g14_materialize.json" in names else "verify"
    add("I1.exec_id_present", ex, ex)
    docs = {n: J(n) for n in names if re.fullmatch(r"stage_[a-z0-9_]+\.json", n)}
    add("I2.every_stage_report_has_this_exec_id", bool(docs) and all(v.get("meta", {}).get("exec_id") == ex for v in docs.values()) and led.get("exec_id") == ex, sorted(docs))
    bins = [n for n in names if n.lower().endswith(BINARY)]; add("I6.no_audio_weights_archives_in_evidence", not bins, bins[:5])
    hits, texts = [], set()
    for n in names:
        p = os.path.join(d, n)
        if os.path.getsize(p) < 30_000_000:
            t = open(p, errors="replace").read()
            if any(re.search(x, t) for x in SECRETS): hits.append(n)
            if n.endswith(".json"):
                try: keys_in(json.loads(t), texts)
                except Exception: pass
            elif n.endswith(".jsonl"):
                for line in t.splitlines():
                    try: keys_in(json.loads(line), texts)
                    except Exception: pass
    add("I7.no_credentials", not hits, hits); add("I14.no_transcript_text_in_evidence", not texts, sorted(texts))
    add("I8.executed_on_kaggle", meta.get("executed_on_kaggle") is True and meta.get("provenance_kind") == "KAGGLE_EXECUTION", meta.get("provenance_kind"))
    sm = J("source_manifest.json") or {}; add("I11.embedded_sources_verified", sm.get("all_verified") is True and sm.get("embedded_expected") == sm.get("actual"), sm.get("mismatches"))
    snap = os.path.join(d, "acceptance_criteria_snapshot.json"); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    add("I12.criteria_unchanged", os.path.isfile(snap) and sha(snap) == sha(criteria_path), "snapshot == frozen criteria")
    bi = meta.get("build_identity") or {}
    rid = hashlib.sha256(json.dumps({"embedded": sm.get("embedded_expected"), "builder_sha256": bi.get("builder_sha256"), "name": bi.get("notebook_name")}, sort_keys=True).encode()).hexdigest()
    add("I13.build_identity_consistent", bi.get("build_id") == rid, "build_id recomputed from embedded manifest + builder hash")
    st = J("stage_g14_%s.json" % kind) or {}; checks = {}
    for c in st.get("checks", []): checks.setdefault(c["id"].split(".")[0] if not c["id"].startswith("P.") else c["id"], []).append(c.get("ok") is True)
    want = MATERIALIZE if kind == "materialize" else VERIFY
    for w in want:
        v = checks.get(w if w.startswith("P.") else w.split(".")[0]); add(w.replace("P.", "P_") + ".present_and_ok", bool(v) and all(v), "missing" if not v else "ok flags %s" % v)
    add("S1.stage_status_pass_without_exception", st.get("status") == "PASS" and not any(c["id"].startswith("X.stage_exception") for c in st.get("checks", [])), st.get("hard_failures"))
    gates = (J("gates.json") or {}).get("gates") or {}; add("S2.all_gates_open", bool(gates) and all(gates.values()), gates)
    soft = {c["id"]: c.get("state") for c in st.get("checks", []) if not c.get("hard", True)}
    if kind == "materialize":
        s = J("g14_summary.json") or {}; crit = json.load(open(criteria_path)); caps = crit["execution_budget"]["download_caps_bytes"]; io = s.get("io", {})
        add("R1.received_bytes_within_frozen_caps", 0 < io.get("audio_bytes_received_application_layer", 0) <= caps["audio"] and io.get("metadata_bytes_received_application_layer", 1 << 62) <= caps["metadata_including_id_footer_and_transcript_columns"] and io.get("all_206") is True, io.get("audio_bytes_received_application_layer"))
        plan = J("g14_plan.json") or {}; b = crit["execution_budget"]["pool"]
        add("R2.plan_equals_frozen_pool", plan.get("by_split") == {"train": b["train_samples"], "validation": b["validation_samples"]} and plan.get("planned_audio_bytes") == b["planned_audio_chunk_bytes"] and len(plan.get("row_groups_needed", [])) == b["needed_row_groups"], plan.get("by_split"))
        L = {}
        p = os.path.join(d, "audio_provenance", "ledger.jsonl")
        if os.path.isfile(p):
            for line in open(p):
                if line.strip(): r = json.loads(line); L[r["sample_id"]] = r
        ids = {x["sample_id"] for x in plan.get("samples", [])}
        add("R3.preserved_ledger_covers_the_plan_exactly", bool(ids) and set(L) == ids, "%d ledger rows, %d planned" % (len(L), len(ids)))
        pc = J("pcm16_report.json") or {}; fb = (pc.get("fbank") or {}).get("bins_above_floor") or {}
        add("R4.pcm16_rule_recomputed", pc.get("adopted") is True and (pc.get("max_abs_err_lsb16") or {}).get("max", 9) <= 1.0 + 1e-9 and fb.get("mean", 9) <= 0.05 and fb.get("p99", 9) <= 0.5, {"max_err_lsb": (pc.get("max_abs_err_lsb16") or {}).get("max"), "fbank": fb})
        rt = J("audio_retention.json") or {}
        add("M12b.retention_complete_and_no_audio_left", rt.get("status") == "COMPLETE" and rt.get("exec_id") == ex and (rt.get("after") or {}).get("audio_like_remaining") == [] and rt.get("audio_outside_run_root_in_workdir") == [], rt.get("issues"))
        sums = os.path.join(d, "export_SHA256SUMS.txt")
        add("R5.export_inventory_recorded", os.path.isfile(sums) and sha(sums) == (s.get("export") or {}).get("SHA256SUMS_sha256") and not any(l.split()[-1].lower().endswith((".wav", ".parquet", ".zip", ".gz")) for l in open(sums)), "")
    bad = [i["id"] for i in I if not i["ok"]]
    overall = "PASS" if not bad else ("LOCAL_TEST_ONLY" if bad == ["I8.executed_on_kaggle"] else "FAIL")
    return {"overall": overall, "reason": bad or None, "kind": kind, "exec_id": ex, "integrity": I, "soft_checks": soft, "stages": {k: v.get("status") for k, v in (led.get("stages") or {}).items()},
            "scope": "G1.4 data checks only. NOT TRAINING_DATA_READY (human QA pending); no ASR or fine-tuning claim."}

if __name__ == "__main__":
    a = sys.argv[1:]; out = a[a.index("--out") + 1] if "--out" in a else None
    r = check(a[0], a[a.index("--criteria") + 1]); s = json.dumps(r, indent=1, default=str)
    if out: open(out, "w").write(s)
    print(s); sys.exit(0 if r["overall"] == "PASS" else 1)
