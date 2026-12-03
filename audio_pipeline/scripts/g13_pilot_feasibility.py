#!/usr/bin/env python3
"""LOCAL pilot feasibility analysis from the MEASURED row-group table (g13_hfmeta_local.py) and the frozen exp1-p2-v1 train/validation membership (local master manifest metadata). No network, no audio, no transcripts.
Row r of the snapshot belongs to the row group given by the cumulative row counts of the verified shard order (the mapping was verified FULL). It reports, per candidate cap pair and seed: row groups needed, bytes/seconds to download, download amplification, selected duration/coverage, channel/video diversity, internal_test exposure inside fetched row groups.
usage: g13_pilot_feasibility.py --rg-table row_group_table.csv --master master_manifest.jsonl.gz --policy policy.json --out-dir OUT"""
import argparse, collections, csv, gzip, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from prep_v2 import membership as MB, pilot as PL
MiB = 2 ** 20

def main():
    a = argparse.ArgumentParser(); a.add_argument("--rg-table", required=True); a.add_argument("--master", required=True); a.add_argument("--policy", required=True); a.add_argument("--out-dir", required=True); a.add_argument("--expected-counts-json", default=None, help="tests only; default = the frozen 36,590/4,592/4,617"); A = a.parse_args()
    tab = list(csv.DictReader(open(A.rg_table))); master = [json.loads(l) for l in gzip.open(A.master, "rt", encoding="utf-8")]; pol = json.load(open(A.policy))
    master.sort(key=lambda r: int(r["source_row_locator"].split("#")[1])); rg_rows = []; k = 0; rg_of_idx = {}
    for t in tab:
        n = int(t["rows"]); rg_rows.append({"unit": t["unit"], "rg": int(t["row_group"]), "rows": n, "audio_bytes": int(t["audio_bytes"]), "est_s": float(t["est_audio_seconds"]), "lo": k, "hi": k + n}); k += n
    assert k == len(master), (k, len(master)); exp1 = MB.apply_policy(master, pol); MB.check_counts(exp1, json.load(open(A.expected_counts_json)) if A.expected_counts_json else MB.EXPECTED); cand = MB.select_for_materialization(exp1); cand_ids = {r["original_sample_id"] for r in cand}
    rg_of, rg_bytes, comp = {}, {}, {}
    for g in rg_rows:
        key = (g["unit"], g["rg"]); rg_bytes[key] = g["audio_bytes"]; c = collections.Counter(); sec = collections.Counter()
        for r in master[g["lo"]:g["hi"]]:
            sp = r["split"]; elig = r["original_sample_id"] in cand_ids; lab = sp if sp == "internal_test" else (sp if elig else sp + "_excluded"); c[lab] += 1; sec[lab] += r["duration_sec"]
            if elig: rg_of[r["original_sample_id"]] = key
        comp[key] = {"rows": g["rows"], "by": dict(c), "seconds_by": {k_: round(v, 1) for k_, v in sec.items()}, "meta_seconds": round(sum(sec.values()), 1), "audio_bytes": g["audio_bytes"]}
    pure = [k_ for k_, v in comp.items() if v["by"].get("internal_test", 0) == 0]; pure2 = pure   # "pure" = no internal_test row inside the row group (policy-excluded train/validation rows may be present: they are downloaded but never used)
    out = {"measured": {"row_groups": len(rg_rows), "rows": k, "audio_bytes": sum(g["audio_bytes"] for g in rg_rows), "audio_bytes_per_row_group": {"min": min(g["audio_bytes"] for g in rg_rows), "max": max(g["audio_bytes"] for g in rg_rows)}},
           "derived_note": "durations here come from the frozen master manifest `duration_sec` (dataset-provided metadata) - NOT from decoding audio; id-suffix durations are estimates",
           "candidate_membership": {"train_validation_eligible": len(cand), "seconds": round(sum(r["duration_sec"] for r in cand), 1), "by_split": dict(collections.Counter(r["split"] for r in cand))},
           "row_group_composition": {"rows_per_rg": 100, "rgs_with_zero_internal_test_rows": len(pure), "rgs_with_zero_internal_test_rows_is_the_pure_pool": len(pure2), "total_rgs": len(rg_rows),
                                     "internal_test_rows_in_all_rgs": sum(v["by"].get("internal_test", 0) for v in comp.values()), "mean_internal_test_share_per_rg": sum(v["by"].get("internal_test", 0) for v in comp.values()) / k,
                                     "mean_eligible_share_per_rg": sum(v["by"].get("train", 0) + v["by"].get("validation", 0) for v in comp.values()) / k}, "scenarios": []}
    caps = [("proposed 1 GiB / 320 MiB", 1024 * MiB, 320 * MiB), ("512 MiB", 512 * MiB, 320 * MiB), ("256 MiB", 256 * MiB, 320 * MiB), ("128 MiB", 128 * MiB, 320 * MiB)]
    for pure_only in (False, True):
        for overshoot in (1.5, 3.0):
            for label, dl, rgcap in caps:
                for seed in range(5):
                    eligible_rg = {kk: b for kk, b in rg_bytes.items() if b <= rgcap and (not pure_only or kk in set(pure2))}
                    sel, man = PL.plan_pilot_fetch([r for r in cand], {i: v for i, v in rg_of.items() if v in eligible_rg}, eligible_rg, 3600, seed, dl, 0.05, overshoot)
                    need = {tuple(x) for x in man["row_groups_needed"]}; fetched_b = sum(rg_bytes[x] for x in need); sel_s = sum(r["duration_sec"] for r in sel); fetched_meta_s = sum(comp[x]["meta_seconds"] for x in need)
                    it_rows = sum(comp[x]["by"].get("internal_test", 0) for x in need); it_s = sum(comp[x]["seconds_by"].get("internal_test", 0) for x in need); cs = man["coverage_selected"]
                    out["scenarios"].append({"caps": label, "pure_row_groups_only": pure_only, "overshoot": overshoot, "seed": seed, "selected_samples": len(sel), "selected_seconds": round(sel_s, 1), "shortfall_seconds": man["shortfall_seconds_by_split"], "row_groups_needed": len(need), "planned_download_bytes": man["planned_download_bytes"],
                                             "downloaded_audio_seconds_meta": round(fetched_meta_s, 1), "amplification_seconds": round(fetched_meta_s / sel_s, 2) if sel_s else 0, "channels": cs.get("channels", 0), "videos": cs.get("videos", 0), "with_keyword_fraction": cs.get("with_keyword_fraction", 0),
                                             "single_word_kw": cs.get("single_word_keywords", 0), "multi_word_kw": cs.get("multi_word_keywords", 0), "internal_test_rows_inside_fetched_row_groups": it_rows, "internal_test_seconds_inside_fetched_row_groups": round(it_s, 1),
                                             "peak_disk_estimate_bytes_wav_keep": int(3 * sel_s * 32000 + 48 * MiB + 64 * MiB)})
    cov = out["candidate_membership"]; os.makedirs(A.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(A.out_dir, "pilot_feasibility.json"), "w"), indent=1)
    summ = collections.defaultdict(list)
    for s in out["scenarios"]: summ[(s["caps"], s["pure_row_groups_only"], s["overshoot"])].append(s)
    for (c, p, o), v in summ.items():
        f = lambda k_: (min(x[k_] for x in v), max(x[k_] for x in v)); print(c, "| pure RGs only" if p else "| any RG", "| overshoot", o, "| selected s", f("selected_seconds"), "| RGs", f("row_groups_needed"), "| MiB", tuple(round(x / MiB) for x in f("planned_download_bytes")), "| amp(s)", f("amplification_seconds"), "| channels", f("channels"), "| videos", f("videos"), "| IT rows in fetched RGs", f("internal_test_rows_inside_fetched_row_groups"))
    print(json.dumps(out["row_group_composition"]))
if __name__ == "__main__": main()
