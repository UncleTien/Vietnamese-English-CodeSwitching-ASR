"""Stage C: per-seed values, mean and SAMPLE standard deviation (n = 3), T4 under the frozen definition, paired comparisons per seed. usage: multiseed.py METRICS.json OUT.json"""
import json, statistics, sys
M = json.load(open(sys.argv[1])); A0 = M["A0"]; R = M["runs"]
ARMS = {"CSSVD": ["g3b-C-u-s0", "g3c-C-u-s1", "g3c-C-u-s2"], "LoRA": ["g3b-L-u-s0", "g3c-L-u-s1", "g3c-L-u-s2"], "CSSVD + KBS (bổ sung ở seed 1, 2)": ["g3b-C-kbs-s0", "g3c-C-kbs-s1", "g3c-C-kbs-s2"]}
get = {"WER": lambda f: f["wer"], "CER": lambda f: f["cer"], "KW strict": lambda f: f["kw_strict"]["recall"], "KW normalized": lambda f: f["kw_norm"]["recall"], "WER tiếng Việt": lambda f: f["fleurs"]["wer"], "KFP % token": lambda f: f["t3_kfp"]["rate_pct_of_ref_tokens"]}
vn = lambda x, d=2: ("%.*f" % (d, x)).replace(".", ",").replace("-", "−"); sg = lambda x, d=2: ("+" if x >= 0 else "") + vn(x, d)
out = {"arms": {}, "t4": {}, "paired_by_seed": {}}
for arm, ids in ARMS.items():
    assert all(R[i]["status"] == "COMPLETE" for i in ids) and [R[i]["seed_index"] for i in ids] == [0, 1, 2]
    vals = {k: [g(R[i]["final"]) for i in ids] for k, g in get.items()}
    out["arms"][arm] = {k: {"seeds": v, "mean": statistics.mean(v), "sd": statistics.stdev(v)} for k, v in vals.items()}
    gains = [R[i]["final"]["vs_A0"]["kw_strict"] for i in ids]
    out["t4"][arm] = {"T1_gain_points_by_seed": [g["difference_points"] for g in gains], "ci95_by_seed": [g["ci95"] for g in gains], "sign_holds_across_3_seeds": all(g["difference_points"] > 0 for g in gains),
                      "T1_met_in_each_seed": [R[i]["final"]["criteria"]["T1"] for i in ids], "T2_met_in_each_seed": [R[i]["final"]["criteria"]["T2"] for i in ids], "T3_met_in_each_seed": [R[i]["final"]["criteria"]["T3"] for i in ids]}
for name in ("C_vs_L", "C_kbs_vs_uniform"):
    out["paired_by_seed"][name] = {str(s): M["matched_comparisons"]["%s_seed%d" % (name, s)]["a_minus_b"] for s in range(3)}
T = {}
rows = ["| Nhánh | Chỉ số | Seed 0 | Seed 1 | Seed 2 | Trung bình ± độ lệch chuẩn |", "|---|---|---|---|---|---|"]
for arm, d in out["arms"].items():
    for k in ("WER", "KW strict", "WER tiếng Việt"): rows.append("| %s | %s | %s | %s | %s ± %s |" % (arm, k, " | ".join(vn(x) for x in d[k]["seeds"]), vn(d[k]["mean"]), vn(d[k]["sd"])) if False else "| %s | %s | %s | %s ± %s |" % (arm, k, " | ".join(vn(x) for x in d[k]["seeds"]), vn(d[k]["mean"]), vn(d[k]["sd"])))
T["seeds"] = "\n".join(rows)
ci = lambda c: "[%s; %s]" % (vn(c[0]), vn(c[1]))
rows = ["| Phép so (A − B) | Seed | Δ WER [CI 95%] | Δ keyword recall strict [CI 95%] | Δ WER tiếng Việt [CI 95%] |", "|---|---|---|---|---|"]
for name, label in (("C_vs_L", "CSSVD − LoRA"), ("C_kbs_vs_uniform", "CSSVD: KBS − lấy đều")):
    for s, d in out["paired_by_seed"][name].items(): rows.append("| %s | %s | %s %s | %s %s | %s %s |" % (label, s, sg(d["wer"]["difference_points"]), ci(d["wer"]["ci95"]), sg(d["kw_strict"]["difference_points"]), ci(d["kw_strict"]["ci95"]), sg(d["fleurs_wer"]["difference_points"]), ci(d["fleurs_wer"]["ci95"])))
    ds = [d["kw_strict"]["difference_points"] for d in out["paired_by_seed"][name].values()]; dw = [d["wer"]["difference_points"] for d in out["paired_by_seed"][name].values()]
    out["paired_by_seed"][name + "_summary"] = {"kw_diff_mean": statistics.mean(ds), "kw_diff_sd": statistics.stdev(ds), "wer_diff_mean": statistics.mean(dw), "wer_diff_sd": statistics.stdev(dw)}
T["paired_seeds"] = "\n".join(rows); out["tables"] = T
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
print(T["seeds"]); print(); print(T["paired_seeds"]); print(); print(json.dumps(out["t4"], ensure_ascii=False)); print({k: v for k, v in out["paired_by_seed"].items() if k.endswith("summary")})
