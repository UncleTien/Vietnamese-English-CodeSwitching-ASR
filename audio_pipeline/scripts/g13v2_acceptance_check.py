#!/usr/bin/env python3 -I
"""G1.3 v2 acceptance checker: the G1.3 checker (which builds on G1.2's I1-I13) + strict-isolation and accounting integrity. Bounds in the evidence may be EQUAL OR LOWER than the approved ones, never higher.
usage: g13v2_acceptance_check.py REPORTS.zip|DIR [--criteria CRITERIA.json] [--out OUT.json]"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g13_acceptance_check as K13, g12_acceptance_check as K12
MiB = 2 ** 20; APPROVED_DOWNLOAD, APPROVED_ROWGROUP = 512 * MiB, 64 * MiB

def check(path, criteria_path=None):
    R = K13.check(path, criteria_path)
    if "integrity" not in R: return R
    d, _ = K12.load(path); I = R["integrity"]; add = lambda i, ok, detail: I.append({"id": i, "ok": bool(ok), "detail": str(detail)[:400]}); ps = os.path.join(d, "stage_real_audio_pilot.json"); mp = os.path.join(d, "pilot_manifest.json")
    if os.path.isfile(ps) and os.path.isfile(mp):
        st = json.load(open(ps)); pil = st.get("pilot", {}); m = json.load(open(mp)); iso = m.get("isolation", {}); acc = pil.get("accounting", {}); ri = pil.get("isolation", {})
        comp = iso.get("composition_of_needed", {})
        add("I30.every_needed_row_group_has_zero_internal_test_and_unknown_rows", bool(comp) and all(c.get("by_split", {}).get("internal_test", 0) == 0 and c.get("unknown", 1) == 0 for c in comp.values()) and iso.get("internal_test_rows_in_needed_row_groups") == 0 and iso.get("unknown_rows") == 0, "%d row groups" % len(comp))
        add("I31.reader_level_recheck_covers_every_row_group_read", bool(ri.get("row_groups_read")) and ri.get("reader_level_checks_passed", 0) >= len(ri.get("row_groups_read", [])) and set(ri["row_groups_read"]) <= set(comp), "%s read, %s checks" % (len(ri.get("row_groups_read", [])), ri.get("reader_level_checks_passed")))
        ap = m.get("accounting_plan", {}); add("I32.bounds_not_above_approved", ap.get("max_download_bytes", 1 << 62) <= APPROVED_DOWNLOAD and ap.get("max_rowgroup_audio_bytes", 1 << 62) <= APPROVED_ROWGROUP, "download %s rowgroup %s" % (ap.get("max_download_bytes"), ap.get("max_rowgroup_audio_bytes")))
        add("I33.accounting_has_all_categories_and_respects_caps", all(k in acc for k in ("planned_audio_chunk_bytes", "audio_bytes_received_application_layer", "metadata_bytes_received_application_layer", "repeated_range_bytes")) and acc.get("audio_bytes_received_application_layer", 1 << 62) <= ap.get("max_download_bytes", 0) and acc.get("all_206") is True, json.dumps({k: acc.get(k) for k in ("planned_audio_chunk_bytes", "audio_bytes_received_application_layer", "metadata_bytes_received_application_layer")}))
        add("I34.target_is_not_a_minimum_and_no_bound_was_raised_to_reach_it", (m.get("pilot_target") or {}).get("is_minimum") is False, "selected %s s of target %s" % ((m.get("pilot_target") or {}).get("selected_seconds"), (m.get("pilot_target") or {}).get("target_seconds")))
    elif os.path.isfile(ps): add("I30.every_needed_row_group_has_zero_internal_test_and_unknown_rows", False, "pilot ran but pilot_manifest.json is missing")
    if any(not i["ok"] for i in I) and R.get("overall") in ("PASS", "NOT_EXECUTED"): R["overall"] = "FAIL"; R["reason"] = [i["id"] for i in I if not i["ok"]]
    return R

if __name__ == "__main__":
    a = sys.argv[1:]; crit = a[a.index("--criteria") + 1] if "--criteria" in a else None; out = a[a.index("--out") + 1] if "--out" in a else None
    r = check(a[0], crit); s = json.dumps(r, indent=1, default=str)
    if out: open(out, "w").write(s)
    print(s); sys.exit(0 if r["overall"] == "PASS" else 1)
