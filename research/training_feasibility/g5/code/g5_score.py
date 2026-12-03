#!/usr/bin/env python3
"""G5 scoring under the frozen protocol: ONE pass, only after all 12 hypothesis files exist; they are hashed and made read-only first.
usage (isolated env, numpy): g5_score.py selftest      (the scoring functions must reproduce the G3/G4 validation + FLEURS dev numbers)
                             g5_score.py score"""
import collections, glob, gzip, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); G5 = os.path.dirname(HERE); TF = os.path.dirname(G5); REPO = os.path.dirname(os.path.dirname(TF))
for p in (os.path.join(TF, "g2"), os.path.join(REPO, "audio_pipeline/g3_src"), os.path.join(REPO, "audio_pipeline/src")): sys.path.insert(0, p)
import numpy as np
import g2_score as S
from g3 import metrics as M
PROTO_P = os.path.join(REPO, "audio_pipeline/config/g5_protocol_v1.json"); PROTO = json.load(open(PROTO_P)); RES = os.path.join(G5, "results"); PRIV = os.path.join(REPO, "audio_pipeline/outputs/g5_test_data")
IDS = ["A0", "E3", "CSSVD_KBS", "E1", "CSSVD", "A1_LOW"]; B = PROTO["statistics"] and 10000
GROUPS = (("frequent", 20, 10 ** 9), ("medium", 5, 19), ("rare", 1, 4), ("train_unseen", 0, 0))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
Mn, _DUP, _DIS = S.load_context(); TRAIN = [r for r in Mn.values() if r["_split"] == "train"]
VOCAB = M.by_first(M.train_vocabulary([{"text": r["normalized_text"], "normalized_target_words": r["normalized_target_words"]} for r in TRAIN])); assert sum(len(v) for v in VOCAB.values()) == 1922
_TT = [" %s " % r["normalized_text"] for r in TRAIN]; _FC = {}
def train_freq(k):
    if k not in _FC: _FC[k] = sum(S.count_strict(t.split(), k) for t in _TT if (" %s " % k) in t)
    return _FC[k]

def cs_utts(refs_rows, hyps):
    """code-switching set. refs_rows: {id: {normalized_text, normalized_target_words, channel_id, group_id}}"""
    per = {}
    for i, r in refs_rows.items():
        ref = r["normalized_text"].split(); h = S.norm(hyps[i]); e = S.utt_errors(ref, h); cr, ch = "".join(ref), "".join(h)
        sh, sd, _ = M.recall_counts(ref, h, r["normalized_target_words"], M.count_strict); nh, nd, _ = M.recall_counts(ref, h, r["normalized_target_words"], M.count_normalized); fp, mm = M.keyword_false_positives(ref, h, VOCAB)
        kws = []
        for k, c in collections.Counter(r["normalized_target_words"]).items():
            d = min(c, M.count_strict(ref, k))
            if d: kws.append((k, d, min(d, M.count_strict(h, k))))
        per[i] = {"S": e["S"], "D": e["D"], "I": e["I"], "we": e["S"] + e["D"] + e["I"], "N": len(ref), "cerr": M.lev(cr, ch), "cN": len(cr), "hit": sh, "den": sd, "nhit": nh, "nden": nd, "fp": fp, "matches": mm, "kws": kws, "channel": r["channel_id"], "group": r.get("group_id"), "empty": not h}
    return per

def cs_summary(per, ids):
    t = collections.Counter()
    for i in ids:
        for k in ("S", "D", "I", "we", "N", "cerr", "cN", "hit", "den", "nhit", "nden", "fp", "matches"): t[k] += per[i][k]
    out = {"utterances": len(ids), "ref_words": t["N"], "wer": 100 * t["we"] / t["N"], "cer": 100 * t["cerr"] / t["cN"], "S": t["S"], "D": t["D"], "I": t["I"], "kw_strict_hits": t["hit"], "kw_strict_den": t["den"], "kw_strict_recall": 100 * t["hit"] / t["den"],
           "kw_norm_hits": t["nhit"], "kw_norm_den": t["nden"], "kw_norm_recall": 100 * t["nhit"] / t["nden"], "kfp_count": t["fp"], "kfp_rate": 100 * t["fp"] / t["N"], "empty_hypotheses": sum(per[i]["empty"] for i in ids), "groups": {}}
    for name, lo, hi in GROUPS:
        a = [(k, d, h) for i in ids for k, d, h in per[i]["kws"] if lo <= train_freq(k) <= hi]; d = sum(x[1] for x in a); h = sum(x[2] for x in a)
        out["groups"][name] = {"hits": h, "occurrences": d, "keyword_types": len({x[0] for x in a}), "recall": 100 * h / d if d else None}
    return out

def fl_utts(rows, hyps):
    per = {}
    for i, r in rows.items():
        ref = S.norm(r["transcription"]); h = S.norm(hyps[i]); e = S.utt_errors(ref, h); cr = "".join(ref)
        per[i] = {"S": e["S"], "D": e["D"], "I": e["I"], "we": e["S"] + e["D"] + e["I"], "N": len(ref), "cerr": M.lev(cr, "".join(h)), "cN": len(cr), "sentence": r["sentence_id"], "empty": not h}
    return per

def fl_summary(per, ids):
    t = collections.Counter()
    for i in ids:
        for k in ("S", "D", "I", "we", "N", "cerr", "cN"): t[k] += per[i][k]
    return {"utterances": len(ids), "ref_words": t["N"], "errors": t["we"], "wer": 100 * t["we"] / t["N"], "cer": 100 * t["cerr"] / t["cN"], "S": t["S"], "D": t["D"], "I": t["I"], "sentences": len({per[i]["sentence"] for i in ids})}

# ------------------------------------------------------------------ paired cluster bootstrap
class Boot:
    def __init__(self, cluster_of, ids):
        self.ids = list(ids); cl = sorted({cluster_of[i] for i in self.ids}); idx = {c: n for n, c in enumerate(cl)}; self.n = len(cl); self.map = np.array([idx[cluster_of[i]] for i in self.ids])
        rng = np.random.default_rng(0); self.W = rng.multinomial(self.n, np.full(self.n, 1.0 / self.n), size=B).astype(np.float64)       # B x clusters resample counts
    def sums(self, values): return np.bincount(self.map, weights=np.asarray(values, dtype=np.float64), minlength=self.n)
    def compare(self, num_a, num_b, den_a, den_b=None):
        """100*(sum num_a/sum den_a - sum num_b/sum den_b), paired."""
        den_b = den_a if den_b is None else den_b
        na, nb, da, db = self.sums(num_a), self.sums(num_b), self.sums(den_a), self.sums(den_b)
        point = 100.0 * (na.sum() / da.sum() - nb.sum() / db.sum())
        with np.errstate(divide="ignore", invalid="ignore"): d = 100.0 * ((self.W @ na) / (self.W @ da) - (self.W @ nb) / (self.W @ db))
        d = d[np.isfinite(d)]; v = np.sort(d); lo, hi = v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]
        p = min(1.0, 2 * min((1 + int((d <= 0).sum())) / (len(d) + 1), (1 + int((d >= 0).sum())) / (len(d) + 1)))
        rel = None if nb.sum() == 0 else 100.0 * point / (100.0 * nb.sum() / db.sum())
        return {"diff": float(point), "ci95": [float(lo), float(hi)], "p_two_sided": float(p), "relative_change_percent": None if rel is None else float(rel), "replicates": int(len(d))}

def cs_compare(boot, a, b):
    ids = boot.ids; col = lambda p, k: [p[i][k] for i in ids]; out = {}
    for name, num, den in (("kw_strict", "hit", "den"), ("kw_norm", "nhit", "nden"), ("wer", "we", "N"), ("cer", "cerr", "cN"), ("kfp_rate", "fp", "N")):
        out[name] = boot.compare(col(a, num), col(b, num), col(a, den))
    out["groups"] = {}
    for g, lo, hi in GROUPS:
        f = lambda p, j: [sum(x[j] for x in p[i]["kws"] if lo <= train_freq(x[0]) <= hi) for i in ids]
        out["groups"][g] = boot.compare(f(a, 2), f(b, 2), f(a, 1))
    return out

def fl_compare(boot, a, b):
    col = lambda p, k: [p[i][k] for i in boot.ids]
    return {"wer": boot.compare(col(a, "we"), col(b, "we"), col(a, "N")), "cer": boot.compare(col(a, "cerr"), col(b, "cerr"), col(a, "cN"))}

def selftest():
    G3 = json.load(open(os.path.join(TF, "g3/metrics_all.json"))); val = {s: r for s, r in Mn.items() if r["_split"] == "validation"}
    G2 = sorted(glob.glob(os.path.join(TF, "reports/kaggle_runs/g2-baseline-run1/extracted_*")))[-1]; fr = {r["id"]: r for r in jl(os.path.join(G2, "fleurs_vi_dev_refs.jsonl")) if not (r["overlap_train_pcm"] or r["overlap_train_text"])}
    sel = json.load(open(os.path.join(TF, "g4/results/g4_selection_after_E3.json")))["systems"]
    cases = {"A0": None, "g3b-C-u-s0": None, "interp-e3-a050": None}; res = {}
    for k in cases:
        if k == "A0": d = glob.glob(os.path.join(TF, "reports/kaggle_runs/g3-stageb-core-run1/extracted_*/smoke"))[0]; v, f = os.path.join(d, "hyps_val_A0.jsonl"), os.path.join(d, "hyps_fleurs_A0.jsonl")
        elif k.startswith("g3"): d = os.path.join(REPO, G3["runs"][k]["evidence_dir"], "runs", k); v, f = os.path.join(d, "hyps_val_final.jsonl"), os.path.join(d, "hyps_fleurs_final.jsonl")
        else: v, f = (os.path.join(TF, "g4/results/hyps", "%s_%s.jsonl" % (k, s)) for s in ("validation", "fleurs"))
        pv = cs_utts(val, {r["id"]: r["text"] for r in jl(v)}); sm = cs_summary(pv, sorted(val)); pf = fl_utts(fr, {r["id"]: r["text"] for r in jl(f)}); fs = fl_summary(pf, sorted(fr))
        ref = G3["A0"] if k == "A0" else (G3["runs"][k]["final"] if k in G3["runs"] else None)
        want = (ref["wer"], ref["cer"], ref["kw_strict"]["recall"], ref["t3_kfp"]["rate_pct_of_ref_tokens"], ref["fleurs"]["wer"]) if ref else (sel[k]["wer"], sel[k]["cer"], sel[k]["kw_strict"]["recall"], sel[k]["kfp_rate"], sel[k]["fleurs"]["wer"])
        got = (sm["wer"], sm["cer"], sm["kw_strict_recall"], sm["kfp_rate"], fs["wer"])
        assert all(abs(x - y) < 1e-9 for x, y in zip(got, want)), (k, got, want)
        if k != "A0": assert all((sm["groups"][g]["hits"], sm["groups"][g]["occurrences"]) == ((sel[k]["groups"][g]["hits"], sel[k]["groups"][g]["den"]) if k in sel else (None, None)) for g, _, _ in GROUPS if k in sel)
        res[k] = got
    print("SELFTEST_OK: G5 scoring reproduces stored validation + FLEURS dev metrics for", list(res))

def score():
    out_path = os.path.join(RES, "g5_metrics.json"); assert not os.path.exists(out_path), "scoring already done: no re-scoring (see protocol failure_handling)"
    freeze = {}
    for split in ("internal_test", "fleurs_test"):
        for m in IDS:
            p = os.path.join(RES, "hyps", split, m + ".jsonl"); meta = json.load(open(os.path.join(RES, "hyps", split, m + "_meta.json")))
            assert sha(p) == meta["hyps_sha256"] and meta["protocol_sha256"] == sha(PROTO_P), (split, m)
            os.chmod(p, 0o444); freeze["%s/%s" % (split, m)] = {"hyps_sha256": meta["hyps_sha256"], "weights_sha256": meta["weights_sha256"], "utterances": meta["utterances"], "decoded_local": meta["finished_local"]}
    assert len(freeze) == 12
    fz = os.path.join(RES, "hypotheses_frozen.json"); assert not os.path.exists(fz); json.dump({"frozen_local_before_scoring": time.strftime("%Y-%m-%d %H:%M:%S"), "files": freeze}, open(fz, "w"), indent=1); os.chmod(fz, 0o444)
    integ = json.load(open(os.path.join(RES, "test_data_integrity.json")))
    rows = {r["sample_id"]: r for r in jl(os.path.join(PRIV, "eval", "internal_test.jsonl"))}; fr = {r["sample_id"]: r for r in jl(os.path.join(PRIV, "eval", "fleurs_test.jsonl"))}
    for n in ("internal_test.jsonl", "fleurs_test.jsonl"): assert sha(os.path.join(PRIV, "eval", n)) == integ["eval_manifest_sha256"][n]
    primary = sorted(i for i, r in rows.items() if r["primary"]); sens = sorted(rows)
    H = {(sp, m): {r["id"]: r["text"] for r in jl(os.path.join(RES, "hyps", sp, m + ".jsonl"))} for sp in ("internal_test", "fleurs_test") for m in IDS}
    for (sp, m), h in H.items(): assert set(h) == set(rows if sp == "internal_test" else fr), (sp, m)
    CS = {m: cs_utts(rows, H["internal_test", m]) for m in IDS}; FL = {m: fl_utts(fr, H["fleurs_test", m]) for m in IDS}
    out = {"schema": "g5.metrics/1", "protocol_sha256": sha(PROTO_P), "references": "internal_test references are MACHINE-GENERATED; human audit NOT_PERFORMED", "internal_test": {}, "fleurs_test": {}, "comparisons": {}}
    for name, ids in (("primary", primary), ("sensitivity_all_decodable", sens)):
        out["internal_test"][name] = {m: cs_summary(CS[m], ids) for m in IDS}
    fids = sorted(fr); noshare = sorted(i for i in fr if not fr[i]["sentence_id_in_dev"])
    out["fleurs_test"] = {"primary": {m: fl_summary(FL[m], fids) for m in IDS}, "sensitivity_no_sentence_shared_with_dev": {m: fl_summary(FL[m], noshare) for m in IDS} if noshare else None}
    bc = Boot({i: rows[i]["channel_id"] for i in primary}, primary); bg = Boot({i: rows[i]["group_id"] for i in primary}, primary); bs = Boot({i: rows[i]["channel_id"] for i in sens}, sens)
    bf = Boot({i: fr[i]["sentence_id"] for i in fids}, fids); bfn = Boot({i: fr[i]["sentence_id"] for i in noshare}, noshare) if noshare else None
    pairs = [(m, "A0") for m in IDS if m != "A0"] + [("E3", c) for c in ("CSSVD_KBS", "E1", "CSSVD", "A1_LOW")]
    for a, b_ in pairs:
        key = "%s-%s" % (a, b_)
        out["comparisons"][key] = {"internal_test_channel": cs_compare(bc, CS[a], CS[b_]), "internal_test_group_sensitivity": {k: bg.compare([CS[a][i][n] for i in primary], [CS[b_][i][n] for i in primary], [CS[a][i][d] for i in primary]) for k, n, d in (("kw_strict", "hit", "den"), ("wer", "we", "N"))},
                                   "internal_test_sensitivity_set": {k: bs.compare([CS[a][i][n] for i in sens], [CS[b_][i][n] for i in sens], [CS[a][i][d] for i in sens]) for k, n, d in (("kw_strict", "hit", "den"), ("wer", "we", "N"), ("kfp_rate", "fp", "N"))},
                                   "fleurs_test": fl_compare(bf, FL[a], FL[b_]), "fleurs_test_no_shared_sentences": fl_compare(bfn, FL[a], FL[b_]) if bfn else None}
    out["clusters"] = {"internal_test_channels": bc.n, "internal_test_groups": bg.n, "fleurs_sentences": bf.n, "bootstrap_B": B}
    # ---- criteria on test, hierarchy, Holm
    crit = {}
    for m in IDS[1:]:
        c = out["comparisons"]["%s-A0" % m]; k = c["internal_test_channel"]["kw_strict"]; dfl = c["fleurs_test"]["wer"]; dk = c["internal_test_channel"]["kfp_rate"]
        crit[m] = {"T1": bool(k["diff"] >= 5.0 and (k["ci95"][0] > 0 or k["ci95"][1] < 0)), "T2_point": bool(dfl["diff"] <= 0.5), "T2_noninferiority_shown": bool(dfl["ci95"][1] <= 0.5), "T3": bool(dk["diff"] <= 0.5),
                   "kw_gain": k["diff"], "fleurs_wer_diff": dfl["diff"], "fleurs_wer_diff_ci95": dfl["ci95"], "kfp_diff": dk["diff"]}
    h1 = crit["E3"]["T1"]; fam = [("E3-CSSVD_KBS", out["comparisons"]["E3-CSSVD_KBS"]["internal_test_channel"]["kw_strict"]), ("E3-E1", out["comparisons"]["E3-E1"]["internal_test_channel"]["kw_strict"])]
    order = sorted(fam, key=lambda x: x[1]["p_two_sided"]); adj = {}; running = 0.0
    for rank, (n, r) in enumerate(order): running = max(running, min(1.0, (len(fam) - rank) * r["p_two_sided"])); adj[n] = running
    out["criteria_on_test"] = crit
    out["hierarchy"] = {"H1_E3_vs_A0_T1": h1, "H2_tested": bool(h1), "H2": {n: {"diff": r["diff"], "ci95": r["ci95"], "p_raw": r["p_two_sided"], "p_holm": adj[n], "superiority": bool(h1 and adj[n] < 0.05 and r["diff"] > 0)} for n, r in fam}}
    out["E3_overall_confirmed_T1_T2_T3"] = bool(h1 and crit["E3"]["T2_point"] and crit["E3"]["T3"])
    with open(os.path.join(RES, "per_utterance_internal_test.jsonl"), "w") as f:
        for i in sens: f.write(json.dumps({"id": i, "primary": rows[i]["primary"], "channel": rows[i]["channel_id"], **{m: {k: CS[m][i][k] for k in ("S", "D", "I", "N", "hit", "den", "fp", "cerr", "cN")} for m in IDS}}) + "\n")
    with open(os.path.join(RES, "per_utterance_fleurs_test.jsonl"), "w") as f:
        for i in fids: f.write(json.dumps({"id": i, "sentence": fr[i]["sentence_id"], **{m: {k: FL[m][i][k] for k in ("S", "D", "I", "N", "cerr", "cN")} for m in IDS}}) + "\n")
    json.dump(out, open(out_path, "w"), indent=1); os.chmod(out_path, 0o444)
    print("SCORED")
    for m in IDS:
        a = out["internal_test"]["primary"][m]; f = out["fleurs_test"]["primary"][m]
        print("%-10s KW %.2f (%d/%d) WER %.2f CER %.2f KFP %.3f | FLEURS-test WER %.3f CER %.2f" % (m, a["kw_strict_recall"], a["kw_strict_hits"], a["kw_strict_den"], a["wer"], a["cer"], a["kfp_rate"], f["wer"], f["cer"]))
    print(json.dumps(out["criteria_on_test"], indent=1)); print(json.dumps(out["hierarchy"], indent=1))

if __name__ == "__main__":
    {"selftest": selftest, "score": score}[sys.argv[1]]()
