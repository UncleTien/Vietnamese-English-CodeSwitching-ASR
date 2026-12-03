"""Additional analysis from saved hypotheses only (development validation, machine references). usage: deep_analysis.py METRICS.json OUT.json"""
import collections, json, os, sys, glob
HERE = os.path.dirname(os.path.abspath(__file__)); TF = os.path.dirname(HERE); REPO = os.path.dirname(os.path.dirname(TF))
for p in (os.path.join(TF, "g2"), os.path.join(REPO, "audio_pipeline", "g3_src")): sys.path.insert(0, p)
import g2_score as S
from g3 import metrics as M
MET = json.load(open(sys.argv[1])); Mn, dup, dis = S.load_context(); val = {s: r for s, r in Mn.items() if r["_split"] == "validation"}; train = [r for r in Mn.values() if r["_split"] == "train"]
train_text = [r["normalized_text"].split() for r in train]
types = {k for r in val.values() for k in r["normalized_target_words"]}
freq = {k: sum(M.count_strict(t, k) for t in train_text if k.split()[0] in t) for k in types}
jl = lambda p: {r["id"]: r["text"] for r in map(json.loads, open(p, encoding="utf-8"))}
def hyps(rid):
    if rid == "A0":
        d = next(os.path.join(REPO, r["evidence_dir"]) for r in MET["runs"].values() if r["run_id"].startswith("g3a-")); return jl(os.path.join(d, "smoke", "hyps_val_A0.jsonl"))
    return jl(os.path.join(REPO, MET["runs"][rid]["evidence_dir"], "runs", rid, "hyps_val_final.jsonl"))
IDS = ["A0", "g3b-A1-u-s0", "g3b-A3a-u-s0", "g3b-L-u-s0", "g3b-C-u-s0", "g3b-A1-kbs-s0", "g3b-C-kbs-s0", "g3b-A1sup-lrp00045-u-s0"]
U = {}   # run -> per (utterance, keyword) rows
for rid in IDS:
    H = {s: S.norm(t) for s, t in hyps(rid).items()}; rows = []; err = {}
    for s in sorted(val):
        ref = val[s]["normalized_text"].split()
        for k, m in collections.Counter(val[s]["normalized_target_words"]).items():
            d = min(m, M.count_strict(ref, k)); h = min(d, M.count_strict(H[s], k))
            if d: rows.append({"s": s, "k": k, "den": d, "hit": h, "c": val[s]["channel_id"], "f": freq[k]})
        err[s] = (M.lev(ref, H[s]), len(ref))
    U[rid] = (rows, err)
BANDS = ((0, 0, "0"), (1, 4, "1-4"), (5, 19, "5-19"), (20, 10 ** 9, ">=20"))
def paired_recall(a, b, keep=lambda r: True):
    A, B = U[a][0], U[b][0]; rows = [{"c": x["c"], "d": x["hit"] - y["hit"], "den": x["den"]} for x, y in zip(A, B) if keep(x)]
    return {"difference_points": 100 * sum(r["d"] for r in rows) / sum(r["den"] for r in rows), "ci95": [100 * v for v in S.boot(rows, "d", "den", "c")], "denominator": sum(r["den"] for r in rows)}
out = {}
out["C_minus_L_by_train_frequency"] = {n: paired_recall("g3b-C-u-s0", "g3b-L-u-s0", lambda r: lo <= r["f"] <= hi) for lo, hi, n in BANDS}
# per channel consistency of CSSVD - LoRA (word errors and keyword hits)
ch = collections.defaultdict(lambda: [0, 0, 0, 0])
for x, y in zip(U["g3b-C-u-s0"][0], U["g3b-L-u-s0"][0]): ch[x["c"]][0] += x["hit"] - y["hit"]; ch[x["c"]][1] += x["den"]
for s in val: ch[val[s]["channel_id"]][2] += U["g3b-C-u-s0"][1][s][0] - U["g3b-L-u-s0"][1][s][0]; ch[val[s]["channel_id"]][3] += U["g3b-C-u-s0"][1][s][1]
out["C_vs_L_by_channel"] = {"channels": len(ch), "recall_C_higher": sum(v[0] > 0 for v in ch.values()), "recall_equal": sum(v[0] == 0 for v in ch.values()), "recall_L_higher": sum(v[0] < 0 for v in ch.values()),
                            "wer_C_lower": sum(v[2] < 0 for v in ch.values()), "wer_equal": sum(v[2] == 0 for v in ch.values()), "wer_L_lower": sum(v[2] > 0 for v in ch.values())}
# leave-one-channel-out range of the C - L recall difference
tot_d = sum(v[0] for v in ch.values()); tot_n = sum(v[1] for v in ch.values()); loo = [100 * (tot_d - v[0]) / (tot_n - v[1]) for v in ch.values() if tot_n > v[1]]
out["C_minus_L_leave_one_channel_out_range"] = [min(loo), max(loo)]
# keyword hit overlap
hit = {r: {(x["s"], x["k"]) for x in U[r][0] if x["hit"] >= x["den"]} for r in IDS}
out["hit_overlap_C_L"] = {"both": len(hit["g3b-C-u-s0"] & hit["g3b-L-u-s0"]), "only_C": len(hit["g3b-C-u-s0"] - hit["g3b-L-u-s0"]), "only_L": len(hit["g3b-L-u-s0"] - hit["g3b-C-u-s0"])}
out["hits_lost_vs_A0"] = {r: {"gained": len(hit[r] - hit["A0"]), "lost": len(hit["A0"] - hit[r])} for r in IDS[1:]}
# KBS 2x2 with interaction (paired by channel)
def diff_rows(a, b): return [x["hit"] - y["hit"] for x, y in zip(U[a][0], U[b][0])]
d1, d2 = diff_rows("g3b-C-kbs-s0", "g3b-C-u-s0"), diff_rows("g3b-A1-kbs-s0", "g3b-A1-u-s0")
rows = [{"c": x["c"], "d": a - b, "den": x["den"]} for x, a, b in zip(U["A0"][0], d1, d2)]
out["kbs_interaction_recall_(C effect - Full effect)"] = {"difference_points": 100 * sum(r["d"] for r in rows) / sum(r["den"] for r in rows), "ci95": [100 * v for v in S.boot(rows, "d", "den", "c")]}
out["kbs_effect_by_train_frequency"] = {m: {n: paired_recall("g3b-%s-kbs-s0" % m, "g3b-%s-u-s0" % m, lambda r: lo <= r["f"] <= hi) for lo, hi, n in BANDS} for m in ("C", "A1")}
# efficiency and convergence
A0 = MET["A0"]; eff = {}
for rid in IDS[1:]:
    r = MET["runs"][rid]; f = r["final"]; gain = f["kw_strict"]["recall"] - A0["kw_strict"]["recall"]; vi = f["fleurs"]["wer"] - A0["fleurs"]["wer"]
    c = r["curve"]; eff[rid] = {"recall_gain": gain, "trainable_millions": r["trainable_params"] / 1e6, "recall_gain_per_million_params": gain / (r["trainable_params"] / 1e6), "wer_reduction": A0["wer"] - f["wer"], "vi_wer_increase": vi,
                                "recall_gain_per_point_of_vi_wer": gain / vi if vi > 0 else None, "last_epoch_recall_change": c[-1]["kw_strict_recall"] - c[-2]["kw_strict_recall"], "last_epoch_wer_change": c[-1]["wer"] - c[-2]["wer"], "last_epoch_val_loss_change": c[-1]["val_loss_per_frame"] - c[-2]["val_loss_per_frame"]}
out["efficiency_and_convergence"] = eff
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=1))
