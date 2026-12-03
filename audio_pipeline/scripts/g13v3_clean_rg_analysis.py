#!/usr/bin/env python3
"""OFFLINE analysis of the 151 clean row groups by split (local files only; no network/audio). usage: g13v3_clean_rg_analysis.py --rg-table T --master M --policy P --out OUT.json"""
import argparse, collections, csv, gzip, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from prep_v2 import membership as MB, strict_pilot as SP
import g13v2_plan_offline as P2
def main():
    a = argparse.ArgumentParser(); [a.add_argument(x, required=True) for x in ("--rg-table", "--master", "--policy", "--out")]; A = a.parse_args()
    tab = list(csv.DictReader(open(A.rg_table))); master = [json.loads(l) for l in gzip.open(A.master, "rt", encoding="utf-8")]; pol = json.load(open(A.policy))
    master, ids_by_unit, split_of, comp, rg_bytes, layout = P2.layout_and_composition(tab, master); exp1 = MB.apply_policy(master, pol); cand = MB.select_for_materialization(exp1)
    rg_of = {i: (u, g) for u, rgs in ids_by_unit.items() for g, ids in enumerate(rgs) for i in ids}; clean = set(SP.clean_row_groups(comp)); within = {k for k in clean if rg_bytes[k] <= 64 * 2 ** 20}
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in cand:
        k = rg_of.get(r["original_sample_id"])
        if k in clean: by[k][r["split"]].append(r)
    out = {"clean_row_groups": len(clean), "clean_within_64MiB": len(within), "clean_pool_bytes": sum(rg_bytes[k] for k in clean), "splits": {}}
    for sp in ("train", "validation"):
        rows = [r for k in clean for r in by[k][sp]]; rgs = [k for k in clean if by[k][sp]]
        out["splits"][sp] = {"eligible_samples": len(rows), "eligible_seconds": round(sum(r["duration_sec"] for r in rows), 1), "row_groups_with_split": len(rgs), "audio_bytes_of_those_row_groups": sum(rg_bytes[k] for k in rgs),
                             "channels": len({r.get("channel_id") for r in rows}), "videos": len({r["youtube_id"] for r in rows}), "groups": len({r["group_id"] for r in rows}),
                             "top_channel_seconds": sorted(((round(s, 1), c) for c, s in collections.Counter({}).items()), reverse=True)[:0]}
        ch = collections.Counter()
        for r in rows: ch[r.get("channel_id")] += r["duration_sec"]
        out["splits"][sp]["top5_channel_seconds"] = [round(s, 1) for _, s in ch.most_common(5)]
        out["splits"][sp].pop("top_channel_seconds")
    both = [k for k in clean if by[k]["train"] and by[k]["validation"]]; out["row_groups_with_both"] = len(both); out["row_groups_with_validation_only"] = len([k for k in clean if by[k]["validation"] and not by[k]["train"]])
    out["row_groups_with_train_only"] = len([k for k in clean if by[k]["train"] and not by[k]["validation"]]); out["row_groups_with_neither_eligible"] = len([k for k in clean if not by[k]["train"] and not by[k]["validation"]])
    vrg = sorted((k for k in clean if by[k]["validation"]), key=lambda k: -sum(r["duration_sec"] for r in by[k]["validation"]))
    out["validation_row_group_table"] = [{"rg": "%s#%d" % k, "val_samples": len(by[k]["validation"]), "val_seconds": round(sum(r["duration_sec"] for r in by[k]["validation"]), 1), "train_samples": len(by[k]["train"]), "train_seconds": round(sum(r["duration_sec"] for r in by[k]["train"]), 1), "audio_bytes": rg_bytes[k]} for k in vrg]
    cum = 0; need_val = 600.0; mb = 0; acc = 0.0
    for k in vrg:
        acc += sum(r["duration_sec"] for r in by[k]["validation"]); mb += rg_bytes[k]
        if acc >= need_val: break
    out["cheapest_greedy_bytes_to_reach_600s_validation_if_unconstrained_by_channel_cap"] = {"bytes": mb, "seconds_reached": round(acc, 1), "row_groups": len([k for k in vrg if True][:0]) }
    json.dump(out, open(A.out, "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "validation_row_group_table"}, indent=1)); print(len(out["validation_row_group_table"]), "validation row groups"); [print(x) for x in out["validation_row_group_table"][:12]]
main()
