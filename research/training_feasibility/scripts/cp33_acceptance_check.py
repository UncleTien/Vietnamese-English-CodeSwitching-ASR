#!/usr/bin/env python3
"""Independent acceptance checker for a CP3.3 Kaggle report ZIP. Read-only on the ZIP. Does NOT trust notebook-reported
PASS: every component is re-derived from raw fields with the pre-registered acceptance_criteria.json.
Usage: python3 -I cp33_acceptance_check.py ZIP CRITERIA.json OUT.json [--allow-fixture]
 --allow-fixture : only for tests; LOCAL_TEST_ONLY archives are otherwise never accepted as runtime evidence.
"""
import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from collections import OrderedDict

LEDGER_KEY = {"CP3.3-CORE": "stock", "CP3.3-WEIGHTED": "weighted", "CP3.3-LORA": "lora", "CP3.3-SPECTRAL": "spectral",
              "CP3.3-CSSVD": "cssvd", "CP3.3-OPTIMIZER": "optimizer", "CP3.3-DDP": "ddp", "CP3.3-RESOURCE": "resource"}
STAGE_FILES = {"stock": "stage_stock.json", "weighted": "stage_weighted.json", "lora": "stage_lora.json", "spectral": "stage_spectral.json",
               "cssvd": "stage_cssvd.json", "optimizer": "stage_optimizer.json", "ddp": "stage_ddp.json", "resource": "stage_resource.json"}


def sha256b(b):
    return hashlib.sha256(b).hexdigest()


class Z:
    def __init__(self, path):
        self.path = path
        self.z = zipfile.ZipFile(path)
        self.names = [i.filename for i in self.z.infolist() if not i.filename.endswith("/")]
        self.cache = {}

    def raw(self, n):
        return self.z.read(n)

    def json(self, n):
        if n not in self.cache:
            self.cache[n] = json.loads(self.raw(n).decode("utf-8"))
        return self.cache[n]

    def has(self, n):
        return n in self.names


def get(doc, path):
    cur = doc
    for k in path:
        if isinstance(cur, dict):
            if k not in cur:
                raise KeyError(k)
            cur = cur[k]
        elif isinstance(cur, list):
            cur = cur[k]
        else:
            raise KeyError(k)
    return cur


def op_eval(op, got, value, zf=None):
    if op == "eq":
        return got == value
    if op == "ne":
        return got != value
    if op == "lt":
        return got < value
    if op == "le":
        return got <= value
    if op == "gt":
        return got > value
    if op == "ge":
        return got >= value
    if op == "truthy":
        return bool(got)
    if op == "falsy":
        return not got
    if op == "in":
        return got in value
    if op == "len_ge":
        return len(got) >= value
    if op == "equals_other":
        return got == get(zf.json(value["file"]), value["path"])
    raise ValueError(op)


def eval_check(chk, zf):
    if not zf.has(chk["file"]):
        return "MISSING", "file %s not in archive" % chk["file"]
    try:
        got = get(zf.json(chk["file"]), chk["path"])
    except (KeyError, IndexError, TypeError):
        return "MISSING", "field %s absent" % "/".join(map(str, chk["path"]))
    except json.JSONDecodeError as e:
        return "FAIL", "unparseable JSON: %s" % e
    try:
        r = op_eval(chk["op"], got, chk["value"], zf)
    except Exception as e:  # noqa
        return "FAIL", "evaluation error: %r (got %r)" % (e, got)
    return ("PASS" if r else "FAIL"), "got=%r" % (got if not isinstance(got, (list, dict)) or len(str(got)) < 120 else str(got)[:120])


# ------------------------------------------------------------------ computed checks
def spectral_recompute(zf):
    out = []
    try:
        sv = zf.json("spectral_singular_values.json")
        rows = list(csv.DictReader(io.StringIO(zf.raw("spectral_per_matrix.csv").decode())))
    except Exception as e:  # noqa
        return [("SPEC-X1", "spectral files readable", "FAIL", repr(e), "required")]
    by = {r["name"]: r for r in rows}
    bad, nrow = [], 0
    for name, s in sv.items():
        r = by.get(name)
        if r is None:
            bad.append(name + ":no_csv_row")
            continue
        nrow += 1
        e = [v * v for v in s]
        tot = sum(e)
        sr = tot / e[0]
        d = len(s)
        k = int(0.4 * d)
        tail = sum(e[d - k:]) / tot if k else 0.0
        mono = all(s[i] >= s[i + 1] - 1e-9 for i in range(d - 1))
        shape_ok = int(r["d"]) == d and abs(float(r["stable_rank"]) - sr) / sr < 1e-4 and abs(float(r["tail_energy_frac@p=0.4"]) - tail) < 1e-4 and mono
        if not shape_ok:
            bad.append(name)
    out.append(("SPEC-X1", "recomputed stable rank / tail-energy(p=0.4) / monotone singular values from the stored values agree with the CSV for all matrices",
                "PASS" if not bad and nrow == len(sv) == len(rows) else "FAIL", "mismatch=%s n=%d" % (bad[:5], nrow), "required"))
    return out


def optimizer_all_combos_measured(zf):
    try:
        d = zf.json("stage_optimizer.json")
    except Exception as e:  # noqa
        return [("OPT-X1", "optimizer stage readable", "FAIL", repr(e), "required")]
    kinds = ("lora_zeroB", "lora_nonzero_identity", "cssvd")
    whichs = ("scaledadam_default", "scaledadam_adapter_lr_x10", "adamw")
    miss, nonfin = [], []
    for k in kinds:
        for w in whichs:
            rec = d.get("%s__%s" % (k, w))
            if not rec or "steps" not in rec or "error" in rec:
                miss.append("%s__%s" % (k, w))
            elif not all(s.get("finite") for s in rec["steps"]):
                nonfin.append("%s__%s" % (k, w))
    return [("OPT-X1", "all 9 (adapter x optimizer) combinations produced measurements (effective or not - that is a finding)",
             "PASS" if not miss else "FAIL", "missing=%s" % miss, "required"),
            ("OPT-X2", "no non-finite adapter parameter in any combination", "PASS" if not nonfin else "FAIL", "nonfinite=%s" % nonfin, "required")]


COMPUTED = {"spectral_recompute": spectral_recompute, "optimizer_all_combos_measured": optimizer_all_combos_measured}


# ------------------------------------------------------------------ integrity
def integrity(zf, crit_bytes, allow_fixture):
    res = []

    def add(i, d, ok, ev):
        res.append(OrderedDict(id=i, description=d, result="PASS" if ok else "FAIL", evidence=ev))
    add("I1", "ZIP CRC integrity", zf.z.testzip() is None, "testzip=%r" % zf.z.testzip())
    unsafe = [n for n in zf.names if n.startswith("/") or ".." in n.split("/") or "\\" in n or ":" in n.split("/")[0]]
    add("I2", "archive member paths are safe (no absolute, no '..', no backslash)", not unsafe, "unsafe=%s" % unsafe[:5])
    bad_json = []
    for n in zf.names:
        if n.endswith(".json"):
            try:
                zf.json(n)
            except Exception:
                bad_json.append(n)
    add("I3", "all .json members parse (no truncation)", not bad_json, "bad=%s" % bad_json[:5])
    try:
        man = zf.json("artifact_manifest.json")["files"]
        mism = [n for n, h in man.items() if n not in zf.names or sha256b(zf.raw(n)) != h]
        unl = [n for n in zf.names if n != "artifact_manifest.json" and n not in man]
        add("I4", "artifact manifest sha256 equals every member; no unlisted member", not mism and not unl, "mismatch=%s unlisted=%s" % (mism[:5], unl[:5]))
    except Exception as e:  # noqa
        add("I4", "artifact manifest sha256 equals every member", False, repr(e))
    try:
        rm = zf.json("run_metadata.json")
        kind = rm.get("provenance_kind")
        on_k = rm.get("executed_on_kaggle") is True and str(rm.get("workdir", "")).startswith("/kaggle/working")
        gpus = rm.get("gpus", [])
        add("I5", "run metadata: executed on Kaggle (/kaggle/working) with Tesla T4 GPU(s), provenance_kind != LOCAL_TEST_ONLY",
            (kind == "KAGGLE_EXECUTION" and on_k and any("Tesla T4" in g for g in gpus)) or (allow_fixture and kind == "LOCAL_TEST_ONLY"),
            "kind=%r on_kaggle=%r gpus=%r" % (kind, on_k, gpus))
        fixture = kind == "LOCAL_TEST_ONLY"
    except Exception as e:  # noqa
        add("I5", "run metadata readable", False, repr(e))
        fixture = False
    try:
        snap = zf.raw("acceptance_criteria_snapshot.json")
        add("I6", "criteria snapshot in the archive == the pre-registered criteria file (sha256)", sha256b(snap) == sha256b(crit_bytes), "zip=%s local=%s" % (sha256b(snap)[:12], sha256b(crit_bytes)[:12]))
    except Exception as e:  # noqa
        add("I6", "criteria snapshot present", False, repr(e))
    try:
        led = zf.json("execution_ledger.json")["stages"]
        inc = []
        for k, f in STAGE_FILES.items():
            if zf.has(f) and k in led and led[k].get("status") != zf.json(f).get("status"):
                inc.append("%s: ledger=%s file=%s" % (k, led[k].get("status"), zf.json(f).get("status")))
        add("I7", "ledger statuses equal the statuses inside the stage files", not inc, "inconsistent=%s" % inc)
    except Exception as e:  # noqa
        add("I7", "execution ledger readable", False, repr(e))
    try:
        sm = zf.json("source_manifest.json")["scripts"]
        incs = []
        for k, f in STAGE_FILES.items():
            if zf.has(f):
                h = zf.json(f).get("meta", {}).get("source_sha256", {})
                for fn, hv in h.items():
                    if fn in sm and sm[fn] != hv:
                        incs.append("%s:%s" % (f, fn))
        add("I8", "source hashes recorded by each stage equal the embedded source manifest", not incs, "mismatch=%s" % incs[:5])
    except Exception as e:  # noqa
        add("I8", "source manifest readable", False, repr(e))
    # I9/I10 apply to archives produced with execution ids (rerun2b_v2 onwards); legacy archives (run_1..run_3) have none and are checked as before.
    try:
        rm2 = zf.json("run_metadata.json")
        eid = rm2.get("exec_id")
    except Exception:
        rm2, eid = {}, None
    if eid:
        bad, late = [], []
        try:
            ledger = zf.json("execution_ledger.json")
            if ledger.get("exec_id") != eid:
                bad.append("ledger")
            lst = ledger.get("stages", {})
        except Exception:
            lst = {}
            bad.append("ledger-unreadable")
        t_start = rm2.get("started_utc_approx", "")
        for k, f in STAGE_FILES.items():
            if zf.has(f):
                try:
                    meta = zf.json(f).get("meta", {})
                except Exception:
                    meta = {}
                if meta.get("exec_id") != eid:
                    bad.append("%s(exec_id=%r)" % (f, meta.get("exec_id")))
                if t_start and meta.get("started_utc", "9") < t_start:
                    late.append("%s started %s before the execution start %s" % (f, meta.get("started_utc"), t_start))
        add("I9", "ledger and every stage report carry THIS archive's execution id and were produced after the execution started (rejects stale/foreign reports)", not bad and not late,
            "exec_id=%s mismatches=%s predating=%s" % (eid, bad[:6], late[:3]))
        bad10 = []
        for k, f in STAGE_FILES.items():
            ent = lst.get(k, {})
            if zf.has(f):
                if ent.get("report_sha256") != sha256b(zf.raw(f)):
                    bad10.append("%s: ledger sha != file" % f)
                if ent.get("exec_id") != eid:
                    bad10.append("%s: ledger exec_id" % k)
            elif ent.get("status") in ("PASS", "FAIL", "PARTIAL"):
                bad10.append("%s: ledger says %s but no report" % (k, ent.get("status")))
        add("I10", "ledger records the sha256 and execution id of every stage report it lists (stage invocation evidence)", not bad10, "problems=%s" % bad10[:6])
    return res, fixture


def evaluate(zip_path, crit_path, allow_fixture=False, snapshot_ref=None):
    crit_bytes = open(crit_path, "rb").read()
    snap_ref_bytes = open(snapshot_ref, "rb").read() if snapshot_ref else crit_bytes   # I6: the ZIP must carry the criteria it was run with
    crit = json.loads(crit_bytes)
    zf = Z(zip_path)
    integ, fixture = integrity(zf, snap_ref_bytes, allow_fixture)
    integ_ok = all(i["result"] == "PASS" for i in integ)
    try:
        ledger = zf.json("execution_ledger.json")["stages"]
    except Exception:
        ledger = {}
    def safe(f):
        try:
            d = zf.json(f)
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}
    tol_ver = {safe(f).get("tolerances_version") for f in STAGE_FILES.values() if zf.has(f)} - {None}
    tol_ok = tol_ver <= {crit["tolerances_version"]}
    comps = OrderedDict()
    for name, spec in crit["components"].items():
        key = LEDGER_KEY[name]
        sfile = STAGE_FILES[key]
        c = OrderedDict(description=spec["description"], checks=[], reasons=[])
        if not integ_ok:
            c["status"] = "FAIL"
            c["reasons"].append("INVALID_EVIDENCE: archive integrity/provenance checks failed")
            comps[name] = c
            continue
        if fixture and not allow_fixture:
            c["status"] = "NOT_EXECUTED"
            c["reasons"].append("LOCAL_TEST_ONLY archive is not runtime evidence")
            comps[name] = c
            continue
        led = ledger.get(key, {}).get("status")
        top = None
        if zf.has(sfile):
            try:
                top = zf.json(sfile).get("status")
            except Exception:
                top = "UNPARSEABLE"
        if not zf.has(sfile):
            c["status"] = "BLOCKED" if led == "BLOCKED" else "NOT_EXECUTED"
            c["reasons"].append("no %s in archive (ledger=%s)" % (sfile, led))
            comps[name] = c
            continue
        if top == "BLOCKED" and name != "CP3.3-WEIGHTED":
            c["status"] = "BLOCKED"
            c["reasons"].append("stage record status BLOCKED: %s" % zf.json(sfile).get("reason"))
            comps[name] = c
            continue
        req_fail, opt_fail = [], []
        results = []
        for chk in spec["checks"]:
            r, ev = eval_check(chk, zf)
            results.append(OrderedDict(id=chk["id"], desc=chk["desc"], level=chk["level"], result=r, evidence=ev))
            if r == "PASS":
                continue
            if chk["level"] == "required" and not (r == "MISSING" and chk["if_missing"] == "PARTIAL"):
                req_fail.append(chk["id"])
            else:
                opt_fail.append(chk["id"])
        for cn in spec.get("computed", []):
            for cid, desc, r, ev, lvl in COMPUTED[cn](zf):
                results.append(OrderedDict(id=cid, desc=desc, level=lvl, result=r, evidence=ev))
                if r != "PASS":
                    (req_fail if lvl == "required" else opt_fail).append(cid)
        missing_files = [f for f in spec["requires_files"] if not zf.has(f)]
        if missing_files:
            req_fail.append("files:" + ",".join(missing_files))
        c["checks"] = results
        if req_fail:
            c["status"] = "FAIL"
            c["reasons"].append("required checks failed: %s" % req_fail)
        elif opt_fail:
            c["status"] = "PARTIAL"
            c["reasons"].append("optional/secondary checks not passed: %s" % opt_fail)
        else:
            c["status"] = "PASS"
        if not tol_ok:
            c["status"] = "FAIL"
            c["reasons"].append("tolerances_version in stage records %s != criteria %s" % (tol_ver, crit["tolerances_version"]))
        comps[name] = c
    summary = OrderedDict(criteria_version=crit["version"], zip_sha256=sha256b(open(zip_path, "rb").read()), zip_size_bytes=len(open(zip_path, "rb").read()),
                          fixture=fixture, integrity=integ, integrity_ok=integ_ok, components=comps,
                          overall=("PASS" if all(c["status"] == "PASS" for c in comps.values()) else "NOT_ALL_PASS"),
                          note="PASS requires every component PASS; components are independent (a failing experimental component does not invalidate CORE).")
    return summary


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    allow_fixture = "--allow-fixture" in sys.argv
    zip_path, crit_path, out_path = args
    summary = evaluate(zip_path, crit_path, allow_fixture)
    json.dump(summary, open(out_path, "w"), indent=2)
    print(json.dumps({k: v["status"] for k, v in summary["components"].items()}), "| integrity_ok=%s" % summary["integrity_ok"])


if __name__ == "__main__":
    main()
