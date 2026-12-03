#!/usr/bin/env python3 -I
"""G1.3 v3 acceptance checker: the v2 checker (I1-I34) + split-aware integrity (I35-I36). Duration targets are NEVER gates: only that the split-aware section is present, caps were respected and targets are recorded as non-minimum.
usage: g13v3_acceptance_check.py REPORTS.zip|DIR [--criteria CRITERIA.json] [--out OUT.json]"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g13v2_acceptance_check as K2, g12_acceptance_check as K12

def check(path, criteria_path=None):
    R = K2.check(path, criteria_path)
    if "integrity" not in R: return R
    d, _ = K12.load(path); I = R["integrity"]; add = lambda i, ok, detail: I.append({"id": i, "ok": bool(ok), "detail": str(detail)[:400]}); ps = os.path.join(d, "stage_real_audio_pilot.json"); mp = os.path.join(d, "pilot_manifest.json")
    if os.path.isfile(ps) and os.path.isfile(mp):
        m = json.load(open(mp)); sa = m.get("split_aware") or {}; cs = (sa.get("channel_share") or {}); pt = m.get("pilot_target") or {}; st = pt.get("split_targets") or {}
        add("I35.split_aware_channel_caps_respected_per_split_and_whole_pilot", bool(cs) and all(v.get("cap_respected") for v in (cs.get("per_split") or {}).values()) and (cs.get("whole_pilot") or {}).get("within_max_channel_share") is True, json.dumps(cs.get("whole_pilot")))
        add("I36.split_targets_recorded_and_not_a_minimum", set(st) == {"train", "validation"} and sum(st.values()) == pt.get("target_seconds") and pt.get("is_minimum") is False, "targets %s; selected by split %s" % (st, pt.get("selected_seconds_by_split")))
    elif os.path.isfile(ps): add("I35.split_aware_channel_caps_respected_per_split_and_whole_pilot", False, "pilot ran but pilot_manifest.json is missing")
    if any(not i["ok"] for i in I) and R.get("overall") in ("PASS", "NOT_EXECUTED"): R["overall"] = "FAIL"; R["reason"] = [i["id"] for i in I if not i["ok"]]
    return R

if __name__ == "__main__":
    a = sys.argv[1:]; crit = a[a.index("--criteria") + 1] if "--criteria" in a else None; out = a[a.index("--out") + 1] if "--out" in a else None
    r = check(a[0], crit); s = json.dumps(r, indent=1, default=str)
    if out: open(out, "w").write(s)
    print(s); sys.exit(0 if r["overall"] == "PASS" else 1)
