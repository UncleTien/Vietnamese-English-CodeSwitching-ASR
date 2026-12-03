#!/usr/bin/env python3
"""G5.5 diagnostic error analysis on internal_test, run ONLY AFTER the confirmatory results were locked. Descriptive; nothing here selects or changes a model.
usage (isolated env): g5_error_analysis.py"""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import g5_score as G
import numpy as np, sentencepiece as spm
S, M = G.S, G.M
assert os.path.isfile(os.path.join(G.RES, "g5_metrics.json")) and not os.access(os.path.join(G.RES, "g5_metrics.json"), os.W_OK), "confirmatory results must be locked first"
sp = spm.SentencePieceProcessor(model_file=os.path.join(G.REPO, "research/dataset_v2/outputs/tokenizer_artifacts/bpe.model"))
rows = {r["sample_id"]: r for r in G.jl(os.path.join(G.PRIV, "eval", "internal_test.jsonl")) if r["primary"]}
H = {m: {r["id"]: S.norm(r["text"]) for r in G.jl(os.path.join(G.RES, "hyps/internal_test", m + ".jsonl"))} for m in G.IDS}
occ = []          # one row per labelled keyword (utterance, keyword) with a reference occurrence
for i, r in rows.items():
    ref = r["normalized_text"].split(); alts = [S.norm(v) for v in r["versions"].values() if v and str(v).strip()]; alts = [a for a in alts if a and a != ref]
    for k, c in collections.Counter(r["normalized_target_words"]).items():
        d = min(c, M.count_strict(ref, k))
        if not d: continue
        o = {"id": i, "kw": k, "den": d, "freq": G.train_freq(k), "pieces": len(sp.encode(k)), "chars": len(k.replace(" ", "")), "alt_versions": len(alts), "alt_with_kw": sum(M.count_strict(a, k) >= 1 for a in alts), "hit": {m: min(d, M.count_strict(H[m][i], k)) for m in G.IDS}}
        occ.append(o)
den = sum(o["den"] for o in occ); rec = lambda sel, m: (100.0 * sum(o["hit"][m] for o in sel) / sum(o["den"] for o in sel)) if sel else None
out = {"label": "DIAGNOSTIC, after lock; internal_test is now OBSERVED data", "occurrences": den}
# 1 miss categories (alignment, textual)
cats = {}
for m in ("A0", "E3", "CSSVD_KBS", "A1_LOW"):
    c = collections.Counter(); near = 0; total = 0
    for o in occ:
        if o["hit"][m] >= o["den"]: continue
        ref = rows[o["id"]]["normalized_text"].split(); hyp = H[m][o["id"]]; ops = S.utt_errors(ref, hyp)["ops"]; spans = S.occurrences(ref, o["kw"])
        matched = {a for op, a, _ in ops if op == "="}; bad = [x for x in spans if not all(j in matched for j in range(*x))] or spans
        for x in bad[:o["den"] - o["hit"][m]]:
            c[S.miss_category(ref, hyp, ops, x, o["kw"])] += 1; total += 1
            got = "".join(hyp[b] for op, a, b in ops if a is not None and x[0] <= a < x[1] and b is not None)
            want = o["kw"].replace(" ", ""); near += bool(got) and M.lev(want, got) <= max(1, len(want) // 4)
    cats[m] = {"misses": total, "categories": dict(c.most_common()), "near_spelling_misses(edit distance <= len/4)": near}
out["keyword_miss_categories"] = cats
# 2 subword length, within frequency groups
bands = (("train_unseen", 0, 0), ("rare_1_4", 1, 4), ("medium_5_19", 5, 19), ("frequent_20+", 20, 10 ** 9)); pb = (("1-3 pieces", 1, 3), ("4-5", 4, 5), ("6-7", 6, 7), ("8+", 8, 99))
out["recall_by_subword_pieces_within_frequency_group"] = {bn: {pn: {"occurrences": sum(o["den"] for o in sel), **{m: rec(sel, m) for m in ("A0", "E3")}} for pn, a, b in pb for sel in [[o for o in occ if lo <= o["freq"] <= hi and a <= o["pieces"] <= b]]} for bn, lo, hi in bands}
out["pieces_per_keyword_by_frequency_group"] = {bn: float(np.mean([o["pieces"] for o in occ if lo <= o["freq"] <= hi])) for bn, lo, hi in bands}
# 3 reference uncertainty: do the other machine versions contain the keyword?
grp = {"no_other_version_differs": [o for o in occ if o["alt_versions"] == 0], "all_differing_versions_contain_keyword": [o for o in occ if o["alt_versions"] and o["alt_with_kw"] == o["alt_versions"]], "some_differing_versions_lack_keyword": [o for o in occ if 0 < o["alt_with_kw"] < o["alt_versions"]], "no_differing_version_contains_keyword": [o for o in occ if o["alt_versions"] and o["alt_with_kw"] == 0]}
out["recall_by_reference_agreement"] = {k: {"occurrences": sum(o["den"] for o in v), **{m: rec(v, m) for m in ("A0", "E3")}} for k, v in grp.items()}
# 4 overlap between models: how many occurrences does no model get
none = sum(o["den"] - max(o["hit"].values()) for o in occ); anym = sum(max(o["hit"].values()) for o in occ)
out["across_six_models"] = {"recognised_by_at_least_one": anym, "share": 100.0 * anym / den, "recognised_by_none": none, "recognised_by_all": sum(min(o["hit"].values()) for o in occ), "note": "an oracle over six related models; NOT an achievable system"}
out["E3_vs_A0_occurrences"] = {"gained": sum(max(0, o["hit"]["E3"] - o["hit"]["A0"]) for o in occ), "lost": sum(max(0, o["hit"]["A0"] - o["hit"]["E3"]) for o in occ)}
# 5 where the 50 % target is missed
need = int(np.ceil(0.5 * den)); out["target_50"] = {"occurrences_needed": need, "E3_hits": sum(o["hit"]["E3"] for o in occ), "shortfall": need - sum(o["hit"]["E3"] for o in occ),
    "E3_misses_by_frequency_group": {bn: sum(o["den"] - o["hit"]["E3"] for o in occ if lo <= o["freq"] <= hi) for bn, lo, hi in bands}}
out["utterance_errors_primary"] = {m: json.load(open(os.path.join(G.RES, "g5_metrics.json")))["internal_test"]["primary"][m] and {k: json.load(open(os.path.join(G.RES, "g5_metrics.json")))["internal_test"]["primary"][m][k] for k in ("S", "D", "I")} for m in G.IDS}
json.dump(out, open(os.path.join(G.RES, "g5_error_analysis.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "utterance_errors_primary"}, indent=1))
