#!/usr/bin/env python3
"""OFFLINE comparison of plan A (existing row-group-first strict plan, 3600 s) and plan B (split-aware, train 3000 s + validation 600 s), seed 0 only. Local files only: no network, no audio.
usage: g13v3_plan_offline.py --rg-table T --master M --policy P --out-dir OUT [--seed 0]"""
import argparse, collections, csv, gzip, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from prep_v2 import membership as MB, strict_pilot as SP, strict_pilot_v3 as S3
import g13v2_plan_offline as P2
MiB = 2 ** 20; SPLIT_TARGETS = {"train": 3000, "validation": 600}

def describe(sel, man, rg_bytes, master_dur):
    need = {tuple(x) for x in man["row_groups_needed"]}; by = {}
    for sp in ("train", "validation"):
        rows = [r for r in sel if r["split"] == sp]; by[sp] = {"samples": len(rows), "seconds": round(sum(r["duration_sec"] for r in rows), 1), "channels": len({r["channel_id"] for r in rows}), "videos": len({r["youtube_id"] for r in rows}), "groups": len({r["group_id"] for r in rows})}
    cs = man["coverage_selected"]; fetched_s = sum(master_dur.get(k, 0.0) for k in need); tot = sum(v["seconds"] for v in by.values())
    return {"by_split": by, "total_samples": len(sel), "total_seconds": round(tot, 1), "row_groups_needed": len(need), "planned_audio_chunk_bytes": man["planned_download_bytes"], "planned_vs_cap": round(man["planned_download_bytes"] / (512 * MiB), 3),
            "download_amplification_seconds": round(fetched_s / tot, 2) if tot else None, "channels": cs["channels"], "videos": cs["videos"], "distinct_keywords": cs["distinct_keywords"], "with_keyword_fraction": cs["with_keyword_fraction"] if "with_keyword_fraction" in cs else None,
            "expected_peak_disk_bytes_wav_keep": int(3 * tot * 32000 + 48 * MiB + 64 * MiB), "constraint_violations": [], "plan_fingerprint": man["plan_fingerprint"]}

def main():
    a = argparse.ArgumentParser(); [a.add_argument(x, required=True) for x in ("--rg-table", "--master", "--policy", "--out-dir")]; a.add_argument("--seed", type=int, default=0); A = a.parse_args()
    tab = list(csv.DictReader(open(A.rg_table))); master = [json.loads(l) for l in gzip.open(A.master, "rt", encoding="utf-8")]; pol = json.load(open(A.policy))
    master, ids_by_unit, split_of, comp, rg_bytes, layout = P2.layout_and_composition(tab, master); cand = MB.select_for_materialization(MB.apply_policy(master, pol))
    rg_of = {i: (u, g) for u, rgs in ids_by_unit.items() for g, ids in enumerate(rgs) for i in ids}; dur = collections.Counter()
    for r in master: dur[rg_of[r["original_sample_id"]]] += r["duration_sec"]
    P = P2.APPROVED; selA, manA = SP.plan_strict(cand, rg_of, rg_bytes, comp, P["target_seconds"], A.seed, P["max_download_bytes"], P["max_rowgroup_audio_bytes"], P["overshoot"], P["max_channel_share"])
    selB, manB = S3.plan_split_aware(cand, rg_of, rg_bytes, comp, SPLIT_TARGETS, A.seed, P["max_download_bytes"], P["max_rowgroup_audio_bytes"], P["overshoot"], P["max_channel_share"])
    selB2, manB2 = S3.plan_split_aware(cand, rg_of, rg_bytes, comp, SPLIT_TARGETS, A.seed, P["max_download_bytes"], P["max_rowgroup_audio_bytes"], P["overshoot"], P["max_channel_share"]); assert manB["plan_fingerprint"] == manB2["plan_fingerprint"]    # determinism
    out = {"seed": A.seed, "constraints": {k: P[k] for k in P}, "split_targets": SPLIT_TARGETS, "A_existing_row_group_first": describe(selA, manA, rg_bytes, dur), "B_split_aware": describe(selB, manB, rg_bytes, dur)}
    out["A_existing_row_group_first"]["channel_share"] = S3.channel_share_report(selA, SPLIT_TARGETS, P["max_channel_share"]); out["A_existing_row_group_first"]["channel_share"]["note_A"] = "plan A obeys ITS OWN semantics (cap = proportional need * share, ~179 s for train); the per-split cap_respected flags above use plan B semantics (split target * share) and are informational for A, not a violation of A"
    out["B_split_aware"]["channel_share"] = manB["split_aware"]["channel_share"]
    for k in ("A_existing_row_group_first", "B_split_aware"):
        d = out[k]; man = manA if k[0] == "A" else manB; sel = selA if k[0] == "A" else selB
        if d["planned_audio_chunk_bytes"] > P["max_download_bytes"]: d["constraint_violations"].append("download cap")
        if man["isolation"]["internal_test_rows_in_needed_row_groups"] or man["isolation"]["unknown_rows"]: d["constraint_violations"].append("isolation")
        if any(rg_bytes[tuple(x)] > P["max_rowgroup_audio_bytes"] for x in man["row_groups_needed"]): d["constraint_violations"].append("row-group cap")
        if not d["channel_share"]["whole_pilot"]["within_max_channel_share"]: d["constraint_violations"].append("whole-pilot channel share")
    out["B_split_aware"]["deterministic_rerun_fingerprint_equal"] = True; out["B_split_aware"]["shortfall_seconds_by_split"] = manB["shortfall_seconds_by_split"]; out["B_split_aware"]["limitations"] = manB["limitations"]
    os.makedirs(A.out_dir, exist_ok=True); json.dump(out, open(os.path.join(A.out_dir, "plan_comparison_seed0.json"), "w"), indent=1); json.dump(manB["isolation"]["composition_of_needed"], open(os.path.join(A.out_dir, "needed_row_group_composition_B.json"), "w"), indent=1)
    json.dump({"seed": A.seed, "split_targets": SPLIT_TARGETS, "plan_fingerprint": manB["plan_fingerprint"], "selection_fingerprint": manB["fingerprint"], "planned_audio_chunk_bytes": manB["planned_download_bytes"], "selected_samples": len(selB), "row_groups_needed": manB["row_groups_needed"],
               "by_split": out["B_split_aware"]["by_split"]}, open(os.path.join(A.out_dir, "split_aware_plan_summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
if __name__ == "__main__": main()
