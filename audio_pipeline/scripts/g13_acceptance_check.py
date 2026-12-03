#!/usr/bin/env python3 -I
"""Independent acceptance checker for a G1.3 report ZIP/dir. Builds on the G1.2 checker (integrity I1-I13, stage statuses, required_stages, BLOCKED handling) and adds the pilot-specific integrity gates.
usage: g13_acceptance_check.py REPORTS.zip|DIR [--criteria g13_acceptance_criteria.json] [--out OUT.json]
Overall: PASS | FAIL | BLOCKED (e.g. rights gate closed: nothing ran) | NOT_EXECUTED | LOCAL_TEST_ONLY. A PASS says nothing about dataset readiness or ASR quality."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g12_acceptance_check as K12
GIB = 2 ** 30

def check(path, criteria_path=None):
    R = K12.check(path, criteria_path)
    if "integrity" not in R: return R
    d, _ = K12.load(path); I = R["integrity"]; add = lambda i, ok, detail: I.append({"id": i, "ok": bool(ok), "detail": str(detail)[:400]})
    rm = os.path.join(d, "run_metadata.json"); meta = json.load(open(rm)) if os.path.isfile(rm) else {}
    ps = os.path.join(d, "stage_real_audio_pilot.json"); pilot_ran = os.path.isfile(ps)
    if pilot_ran:
        st = json.load(open(ps)); pil = st.get("pilot", {})
        add("I20.rights_cleared_and_attestation_verified", meta.get("rights_gate_cleared") is True and meta.get("attestation_verified") is True and meta.get("real_audio_touched") is True, "rights=%s attestation=%s" % (meta.get("rights_gate_cleared"), meta.get("attestation_verified")))
        mp = os.path.join(d, "pilot_manifest.json")
        if os.path.isfile(mp):
            m = json.load(open(mp)); splits = {s["split"] for s in m.get("samples", [])}
            add("I21.manifest_train_validation_only_no_text", splits <= {"train", "validation"} and not any("text" in k for s in m.get("samples", [])[:3] for k in s), "splits=%s" % sorted(splits))
            add("I22.planned_download_within_cap", m.get("planned_download_bytes", 1 << 62) <= m.get("download_cap_bytes", 0), "planned %s cap %s" % (m.get("planned_download_bytes"), m.get("download_cap_bytes")))
        else: add("I21.manifest_train_validation_only_no_text", False, "pilot_manifest.json missing")
        res = pil.get("resources", {}); add("I23.headroom_held", res.get("disk_free_min_observed", 0) >= 5 * GIB and res.get("disk_free_min_observed", 0) >= res.get("min_free_required", 5 * GIB), "min free %s B" % res.get("disk_free_min_observed"))
        hi = pil.get("hf_io", {}); add("I24.audio_bytes_within_cap", hi.get("audio_bytes_fetched", 1 << 62) <= hi.get("cap", -1), "fetched %s cap %s" % (hi.get("audio_bytes_fetched"), hi.get("cap")))
    hs = os.path.join(d, "stage_hf_metadata.json")
    if os.path.isfile(hs):
        h = json.load(open(hs)); h4 = [c for c in h.get("checks", []) if c["id"].startswith("H4")]; add("I25.metadata_only_never_requested_audio_chunks", bool(h4) and all(c.get("ok") is True for c in h4), "H4 checks %s" % [c.get("ok") for c in h4])
    if any(not i["ok"] for i in I) and R.get("overall") in ("PASS", "NOT_EXECUTED"):
        R["overall"] = "FAIL"; R["reason"] = [i["id"] for i in I if not i["ok"]]
    R["scope"] = "G1.3 pilot: integrity and measurements for a ~1 h subset; NOT statistical representativeness, NOT dataset readiness, NOT ASR quality. Proposed thresholds remain unapproved."
    return R

if __name__ == "__main__":
    a = sys.argv[1:]; crit = a[a.index("--criteria") + 1] if "--criteria" in a else None; out = a[a.index("--out") + 1] if "--out" in a else None
    r = check(a[0], crit); s = json.dumps(r, indent=1, default=str)
    if out: open(out, "w").write(s)
    print(s); sys.exit(0 if r["overall"] == "PASS" else 1)
