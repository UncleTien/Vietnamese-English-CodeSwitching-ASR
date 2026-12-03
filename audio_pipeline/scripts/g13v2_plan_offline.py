#!/usr/bin/env python3
"""OFFLINE deterministic STRICT pilot plan from the measured row-group table + the frozen master manifest (local files only: no network, no audio). Live ids == snapshot order (mapping verified FULL), so the
row-group composition is derived from the cumulative row counts. usage: g13v2_plan_offline.py --rg-table T --master M --policy P --out-dir OUT [--seed 0] [--sensitivity-seeds 1 2 3 4]"""
import argparse, collections, csv, gzip, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from prep_v2 import membership as MB, strict_pilot as SP
MiB = 2 ** 20
APPROVED = dict(target_seconds=3600, max_download_bytes=512 * MiB, max_rowgroup_audio_bytes=64 * MiB, overshoot=3.0, max_channel_share=0.05)

def layout_and_composition(tab, master):
    master = sorted(master, key=lambda r: int(r["source_row_locator"].split("#")[1])); ids_by_unit = collections.defaultdict(list); k = 0; rg_bytes = {}; layout = {}
    for t in tab:
        n = int(t["rows"]); ids_by_unit[t["unit"]].append([r["original_sample_id"] for r in master[k:k + n]]); k += n; rg_bytes[(t["unit"], int(t["row_group"]))] = int(t["audio_bytes"]); layout[(t["unit"], int(t["row_group"]))] = (n, int(t["audio_bytes"]))
    assert k == len(master); split_of = {r["original_sample_id"]: r["split"] for r in master}
    return master, ids_by_unit, split_of, SP.composition_from_live_ids(ids_by_unit, split_of), rg_bytes, layout

def plan_for(seed, cand, rg_of, rg_bytes, comp, params=APPROVED):
    return SP.plan_strict(cand, rg_of, rg_bytes, comp, params["target_seconds"], seed, params["max_download_bytes"], params["max_rowgroup_audio_bytes"], params["overshoot"], params["max_channel_share"])

def summarize(sel, man, comp, rg_bytes, master_dur_total_s):
    cs = man["coverage_selected"]; need = {tuple(x) for x in man["row_groups_needed"]}; fetched_s = sum(sum(r["duration_sec"] for r in []) for _ in [0])
    return {"seed": man["seed"], "selected_samples": len(sel), "selected_seconds": man["pilot_target"]["selected_seconds"], "target_is_minimum": False, "shortfall_seconds": man["pilot_target"]["shortfall_seconds_total"], "shortfall_by_split": man["shortfall_seconds_by_split"],
            "by_split": man["by_split"], "row_groups_needed": len(need), "planned_audio_chunk_bytes": man["planned_download_bytes"], "channels": cs["channels"], "videos": cs["videos"], "duration_bins": cs["duration_bins"], "with_keyword_fraction": cs["with_keyword_fraction"], "keyword_tokens": cs["keyword_tokens"],
            "distinct_keywords": cs["distinct_keywords"], "single_word_target_words": cs["single_word_keywords"], "multi_word_target_words": cs["multi_word_keywords"], "label_source": cs["label_source"], "overlap_class": cs["overlap_class"],
            "internal_test_rows_in_needed_row_groups": man["isolation"]["internal_test_rows_in_needed_row_groups"], "plan_fingerprint": man["plan_fingerprint"], "selection_fingerprint": man["fingerprint"]}

def main():
    a = argparse.ArgumentParser(); [a.add_argument(x, required=True) for x in ("--rg-table", "--master", "--policy", "--out-dir")]; a.add_argument("--seed", type=int, default=0); a.add_argument("--sensitivity-seeds", type=int, nargs="*", default=[1, 2, 3, 4]); A = a.parse_args()
    tab = list(csv.DictReader(open(A.rg_table))); master = [json.loads(l) for l in gzip.open(A.master, "rt", encoding="utf-8")]; pol = json.load(open(A.policy))
    master, ids_by_unit, split_of, comp, rg_bytes, layout = layout_and_composition(tab, master); exp1 = MB.apply_policy(master, pol); counts = MB.check_counts(exp1); cand = MB.select_for_materialization(exp1)
    rg_of = {i: (u, g) for u, rgs in ids_by_unit.items() for g, ids in enumerate(rgs) for i in ids}; clean = SP.clean_row_groups(comp); out = {"counts": counts, "row_groups": len(comp), "clean_row_groups": len(clean), "clean_pool_bytes": sum(rg_bytes[k] for k in clean), "approved_params": {k: v for k, v in APPROVED.items()}}
    sel, man = plan_for(A.seed, cand, rg_of, rg_bytes, comp); sec = sum(r["duration_sec"] for r in sel); fetched_s = sum(r["duration_sec"] for k in {tuple(x) for x in man["row_groups_needed"]} for r in master if rg_of[r["original_sample_id"]] == k)
    out["chosen_seed"] = summarize(sel, man, comp, rg_bytes, 0); out["chosen_seed"]["downloaded_audio_seconds_meta"] = round(fetched_s, 1); out["chosen_seed"]["download_amplification_seconds"] = round(fetched_s / sec, 2); out["chosen_seed"]["expected_peak_disk_bytes_wav_keep"] = int(3 * sec * 32000 + 48 * MiB + 64 * MiB)
    out["chosen_seed"]["expected_wav_bytes"] = int(sec * 32000); out["chosen_seed"]["plan_audio_download_vs_cap"] = round(man["planned_download_bytes"] / APPROVED["max_download_bytes"], 3); out["sensitivity"] = []
    for s in A.sensitivity_seeds:
        sl, mn = plan_for(s, cand, rg_of, rg_bytes, comp); out["sensitivity"].append({k: summarize(sl, mn, comp, rg_bytes, 0)[k] for k in ("seed", "selected_samples", "selected_seconds", "shortfall_seconds", "row_groups_needed", "planned_audio_chunk_bytes", "channels", "videos", "plan_fingerprint")})
    os.makedirs(A.out_dir, exist_ok=True); json.dump(out, open(os.path.join(A.out_dir, "strict_plan_summary.json"), "w"), indent=1); json.dump(man["isolation"]["composition_of_needed"], open(os.path.join(A.out_dir, "needed_row_group_composition.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("counts", "row_groups", "clean_row_groups", "clean_pool_bytes")})); print(json.dumps(out["chosen_seed"], indent=1)); [print(s) for s in out["sensitivity"]]
if __name__ == "__main__": main()
