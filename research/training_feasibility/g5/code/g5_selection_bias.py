#!/usr/bin/env python3
"""Pre-registered selection-bias analysis on DEVELOPMENT data only (validation + FLEURS dev), PARTIAL / CONDITIONAL: the 33-candidate set is held fixed.
usage: python3 -I g5_selection_bias.py"""
import collections, glob, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); G5 = os.path.dirname(HERE); TF = os.path.dirname(G5); REPO = os.path.dirname(os.path.dirname(TF))
sys.path.insert(0, os.path.join(TF, "g4/code"))
import g4_eval as E
sel = json.load(open(os.path.join(TF, "g4/results/g4_selection_after_E3.json")))["systems"]; names = sorted(sel); assert len(names) == 33
def hyps(k):
    p = os.path.join(TF, "g4/results/scores", ("G3_" + k if k.startswith("g3") else k) + ".json"); h = json.load(open(p))["hyps"]; return os.path.join(REPO, h["validation"]), os.path.join(REPO, h["fleurs"])
def sums(k, paths):
    res, P = E.evaluate(*paths); assert k == "A0" or abs(res["kw_strict"]["recall"] - sel[k]["kw_strict"]["recall"]) < 1e-9, k
    V = collections.defaultdict(lambda: [0, 0, 0, 0]); F = collections.defaultdict(lambda: [0, 0])
    for s, x in P["per"].items(): v = V[x["channel"]]; v[0] += x["hit"]; v[1] += x["den"]; v[2] += x["fp"]; v[3] += x["N"]
    for s, x in P["fleurs"].items(): f = F[x["sentence"]]; f[0] += x["we"]; f[1] += x["N"]
    return V, F
D = {k: sums(k, hyps(k)) for k in names}; D["A0"] = sums("A0", E.g3_hyps("A0"))
channels = sorted(D["A0"][0]); sentences = sorted(D["A0"][1])
def metrics(k, cw, sw):
    V, F = D[k]; h = d = fp = n = we = fn = 0
    for c, w in cw.items(): a = V[c]; h += w * a[0]; d += w * a[1]; fp += w * a[2]; n += w * a[3]
    for s, w in sw.items(): b = F[s]; we += w * b[0]; fn += w * b[1]
    return 100 * h / d, 100 * fp / n, 100 * we / fn
def choose(cw, sw):
    a0 = metrics("A0", cw, sw); M = {k: metrics(k, cw, sw) for k in names}
    feas = [k for k in names if M[k][2] - a0[2] <= 0.5 and M[k][1] - a0[1] <= 0.5]
    if not feas: return None, a0, M
    top = max(M[k][0] for k in feas); near = [k for k in feas if top - M[k][0] < 1.0]
    return sorted(near, key=lambda k: (M[k][2], k))[0], a0, M
full = choose({c: 1 for c in channels}, {s: 1 for s in sentences})[0]; assert full == "interp-e3-a050", full
rng = random.Random(0); B = 2000; rows = []; none = 0
for _ in range(B):
    cw = collections.Counter(rng.choice(channels) for _ in channels); sw = collections.Counter(rng.choice(sentences) for _ in sentences)
    oc = {c: 1 for c in channels if c not in cw}; os_ = {s: 1 for s in sentences if s not in sw}
    k, a0, M = choose(cw, sw)
    if k is None: none += 1; continue
    ob0 = metrics("A0", oc, os_); obk = metrics(k, oc, os_); obc = metrics("g3b-C-kbs-s0", oc, os_); obe = metrics("interp-e3-a050", oc, os_)
    rows.append({"selected": k, "in_gain_a0": M[k][0] - a0[0], "oob_gain_a0": obk[0] - ob0[0], "in_gain_ckbs": M[k][0] - M["g3b-C-kbs-s0"][0], "oob_gain_ckbs": obk[0] - obc[0], "in_fl": M[k][2] - a0[2], "oob_fl": obk[2] - ob0[2], "oob_T2": obk[2] - ob0[2] <= 0.5, "fixed_e3_oob_gain_a0": obe[0] - ob0[0], "fixed_e3_oob_gain_ckbs": obe[0] - obc[0]})
mean = lambda k: sum(r[k] for r in rows) / len(rows)
def pct(k):
    v = sorted(r[k] for r in rows); return [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]
freq = collections.Counter(r["selected"] for r in rows)
out = {"label": "PARTIAL / CONDITIONAL selection-bias analysis on development data: candidate set fixed; adaptive refinement, E3 source and alphas NOT re-generated; so optimism is likely UNDER-estimated", "B": B, "replicates_without_feasible_candidate": none,
       "full_data_selection_reproduced": full, "selection_frequency": {k: v / len(rows) for k, v in freq.most_common()},
       "keyword_gain_vs_A0": {"in_bag_mean": mean("in_gain_a0"), "out_of_bag_mean": mean("oob_gain_a0"), "optimism": mean("in_gain_a0") - mean("oob_gain_a0"), "oob_percentile_95": pct("oob_gain_a0"), "fixed_E3_oob_mean": mean("fixed_e3_oob_gain_a0")},
       "keyword_gain_vs_CSSVD_KBS": {"in_bag_mean": mean("in_gain_ckbs"), "out_of_bag_mean": mean("oob_gain_ckbs"), "optimism": mean("in_gain_ckbs") - mean("oob_gain_ckbs"), "oob_percentile_95": pct("oob_gain_ckbs"), "fixed_E3_oob_mean": mean("fixed_e3_oob_gain_ckbs"), "oob_share_not_above_zero": sum(r["oob_gain_ckbs"] <= 0 for r in rows) / len(rows)},
       "fleurs_dev_wer_difference_vs_A0": {"in_bag_mean": mean("in_fl"), "out_of_bag_mean": mean("oob_fl"), "oob_percentile_95": pct("oob_fl"), "share_of_oob_meeting_T2": sum(r["oob_T2"] for r in rows) / len(rows)}}
json.dump(out, open(os.path.join(G5, "results/selection_bias_dev.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
