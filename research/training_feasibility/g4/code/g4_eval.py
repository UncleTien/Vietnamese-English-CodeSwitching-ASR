#!/usr/bin/env python3
"""G4 scorer: the G3 scorer (g2_score + g3.metrics, same bootstrap) plus keyword-frequency groups with types/CI and paired differences. Development data only.
usage: python3 -I g4_eval.py --check            (reproduce G3 metrics exactly)
       python3 -I g4_eval.py OUT.json ID=VAL.jsonl,FLEURS.jsonl [...]"""
import collections, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TF = os.path.dirname(os.path.dirname(HERE)); REPO = os.path.dirname(os.path.dirname(TF))
for p in (os.path.join(TF, "g2"), os.path.join(REPO, "audio_pipeline", "g3_src")): sys.path.insert(0, p)
import g2_score as S
from g3 import metrics as M
PROTO = json.load(open(os.path.join(REPO, "audio_pipeline/config/g4_protocol_v1.json")))
G3 = json.load(open(os.path.join(TF, "g3/metrics_all.json")))
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
Mn, DUP, DIS = S.load_context()
VAL = {s: r for s, r in Mn.items() if r["_split"] == "validation"}; TRAIN = [r for r in Mn.values() if r["_split"] == "train"]
VOCAB = M.by_first(M.train_vocabulary([{"text": r["normalized_text"], "normalized_target_words": r["normalized_target_words"]} for r in TRAIN]))
FREFS = jl(os.path.join(sorted(glob.glob(os.path.join(TF, "reports/kaggle_runs/g2-baseline-run1/extracted_*")))[-1], "fleurs_vi_dev_refs.jsonl")); FR = {r["id"]: r for r in FREFS}
_tt = [" %s " % r["normalized_text"] for r in TRAIN]
FREQ = {k: sum(S.count_strict(t.split(), k) for t in _tt if (" %s " % k) in t) for k in {k for r in VAL.values() for k in r["normalized_target_words"]}}
GROUPS = (("frequent", 20, 10 ** 9), ("medium", 5, 19), ("rare", 1, 4), ("train_unseen", 0, 0))

def evaluate(val_path, fl_path):
    hy = {r["id"]: r["text"] for r in jl(val_path)}
    m, rows, refs, H = S.score_validation(hy, Mn, DUP, DIS)
    per, kws = {}, []
    for s in VAL:
        labels = VAL[s]["normalized_target_words"]; sh, sd, _ = M.recall_counts(refs[s], H[s], labels, M.count_strict); fp, mm = M.keyword_false_positives(refs[s], H[s], VOCAB)
        per[s] = {"hit": sh, "den": sd, "fp": fp, "matches": mm}
        for k, c in collections.Counter(labels).items():
            d = min(c, M.count_strict(refs[s], k))
            if d: kws.append({"id": s, "kw": k, "den": d, "hit": min(d, M.count_strict(H[s], k)), "channel": VAL[s]["channel_id"], "freq": FREQ[k]})
    for r in rows: per[r["id"]].update(we=r["we"], N=r["N"], cerr=r["cerr"], cN=r["cN"], channel=r["channel"])
    N = sum(x["N"] for x in per.values()); fp = sum(x["fp"] for x in per.values()); k = m["keyword_recall"]
    res = {"wer": 100 * m["overall"]["wer"], "cer": 100 * m["overall"]["cer"], "S": m["overall"]["S"], "D": m["overall"]["D"], "I": m["overall"]["I"],
           "kw_strict": {"hits": k["strict"]["hits"], "den": k["strict"]["denominator"], "recall": 100 * k["strict"]["recall"], "ci95": [100 * v for v in k["strict"]["ci95"]]},
           "kw_norm_recall": 100 * k["normalized"]["recall"], "kfp_rate": 100 * fp / N,
           "heuristic_token_accuracy": {g: 100 * m["heuristic_token_diagnostic"][g]["token_accuracy"] for g in ("heuristic_english", "other")}, "groups": {}}
    for name, lo, hi in GROUPS:
        a = [x for x in kws if lo <= x["freq"] <= hi]; den = sum(x["den"] for x in a); hit = sum(x["hit"] for x in a)
        res["groups"][name] = {"hits": hit, "den": den, "types": len({x["kw"] for x in a}), "recall": 100 * hit / den, "ci95": [100 * v for v in S.boot(a, "hit", "den", "channel")]}
    H_f = {r["id"]: r["text"] for r in jl(fl_path)}; fo = S.score_fleurs(H_f, FREFS)
    fper = {}
    for s in H_f:
        ref = S.norm(FR[s]["transcription"]); e = S.utt_errors(ref, S.norm(H_f[s])); fper[s] = {"we": e["S"] + e["D"] + e["I"], "N": len(ref), "sentence": FR[s]["sentence_id"], "S": e["S"], "D": e["D"], "I": e["I"]}
    res["fleurs"] = {"wer": 100 * fo["wer"], "cer": 100 * fo["cer"], "wer_ci95": [100 * v for v in fo["wer_ci95"]], "errors": sum(x["we"] for x in fper.values()), **{c: sum(x[c] for x in fper.values()) for c in "SDI"}}
    return res, {"per": per, "fleurs": fper, "kws": kws, "H": H}

def paired(a, b):
    """a - b, bootstrap 2000, seed 0, by channel (FLEURS: sentence id)."""
    ids = sorted(a["per"]); out = {}
    rows = [{"c": a["per"][s]["channel"], "dwe": a["per"][s]["we"] - b["per"][s]["we"], "N": a["per"][s]["N"], "dhit": a["per"][s]["hit"] - b["per"][s]["hit"], "den": a["per"][s]["den"], "dcer": a["per"][s]["cerr"] - b["per"][s]["cerr"], "cN": a["per"][s]["cN"], "dfp": a["per"][s]["fp"] - b["per"][s]["fp"]} for s in ids]
    for name, num, den in (("wer", "dwe", "N"), ("cer", "dcer", "cN"), ("kw_strict", "dhit", "den"), ("kfp_rate", "dfp", "N")):
        out[name] = {"diff": 100 * sum(r[num] for r in rows) / sum(r[den] for r in rows), "ci95": [100 * v for v in S.boot(rows, num, den, "c")]}
    fr = [{"c": a["fleurs"][s]["sentence"], "d": a["fleurs"][s]["we"] - b["fleurs"][s]["we"], "N": a["fleurs"][s]["N"]} for s in sorted(a["fleurs"])]
    out["fleurs_wer"] = {"diff": 100 * sum(r["d"] for r in fr) / sum(r["N"] for r in fr), "ci95": [100 * v for v in S.boot(fr, "d", "N", "c")]}
    assert [(x["id"], x["kw"]) for x in a["kws"]] == [(x["id"], x["kw"]) for x in b["kws"]]
    out["groups"] = {}
    for name, lo, hi in GROUPS:
        r = [{"c": x["channel"], "d": x["hit"] - y["hit"], "den": x["den"]} for x, y in zip(a["kws"], b["kws"]) if lo <= x["freq"] <= hi]
        out["groups"][name] = {"diff": 100 * sum(z["d"] for z in r) / sum(z["den"] for z in r), "ci95": [100 * v for v in S.boot(r, "d", "den", "c")]}
    return out

def criteria(res, vs_a0, a0):
    t1 = vs_a0["kw_strict"]; t3 = res["kfp_rate"] - a0["kfp_rate"]
    return {"T1": bool(t1["diff"] >= 5.0 and (t1["ci95"][0] > 0 or t1["ci95"][1] < 0)), "T2": bool(vs_a0["fleurs_wer"]["diff"] <= 0.5), "T3": bool(t3 <= 0.5),
            "targets": {"wer<=11": res["wer"] <= 11.0, "cer<=7.5": res["cer"] <= 7.5, "kw>=50": res["kw_strict"]["recall"] >= 50.0, "fleurs<=7.23": res["fleurs"]["wer"] <= 7.23}}

def g3_hyps(run_id):
    if run_id == "A0":
        d = glob.glob(os.path.join(TF, "reports/kaggle_runs/g3-stageb-core-run1/extracted_*/smoke"))[0]; return os.path.join(d, "hyps_val_A0.jsonl"), os.path.join(d, "hyps_fleurs_A0.jsonl")
    d = os.path.join(REPO, G3["runs"][run_id]["evidence_dir"], "runs", run_id); return os.path.join(d, "hyps_val_final.jsonl"), os.path.join(d, "hyps_fleurs_final.jsonl")

def check():
    n = 0
    for rid in ["A0"] + sorted(G3["runs"]):
        res, _ = evaluate(*g3_hyps(rid)); ref = G3["A0"] if rid == "A0" else G3["runs"][rid]["final"]
        for a, b in ((res["wer"], ref["wer"]), (res["cer"], ref["cer"]), (res["kw_strict"]["recall"], ref["kw_strict"]["recall"]), (res["fleurs"]["wer"], ref["fleurs"]["wer"]), (res["kfp_rate"], ref["t3_kfp"]["rate_pct_of_ref_tokens"])): assert abs(a - b) < 1e-9, (rid, a, b)
        for g, band in (("frequent", ">=20"), ("medium", "5-19"), ("rare", "1-4"), ("train_unseen", "0")): assert (res["groups"][g]["hits"], res["groups"][g]["den"]) == (ref["kw_by_train_frequency"][band]["hits"], ref["kw_by_train_frequency"][band]["den"]), (rid, g)
        n += 1
    print("G4 scorer reproduces G3 metrics exactly for", n, "systems")

if __name__ == "__main__":
    if sys.argv[1] == "--check": check(); sys.exit(0)
    a0r, a0p = evaluate(*g3_hyps("A0")); cr, cp = evaluate(*g3_hyps("g3b-C-u-s0")); out = {"schema": "g4.metrics/1", "data_role": "development / model selection; machine-generated validation references", "systems": {}}
    for arg in sys.argv[2:]:
        sid, paths = arg.split("=", 1); v, f = paths.split(",") if paths != "G3" else g3_hyps(sid)
        res, p = evaluate(v, f); res["vs_A0"] = paired(p, a0p); res["vs_CSSVD_s0"] = paired(p, cp); res["criteria"] = criteria(res, res["vs_A0"], a0r); res["hyps"] = {"validation": os.path.relpath(v, REPO), "fleurs": os.path.relpath(f, REPO)}; out["systems"][sid] = res
        print("%-34s WER %.2f CER %.2f KW %.2f FL %.4f KFP %.3f T %s" % (sid, res["wer"], res["cer"], res["kw_strict"]["recall"], res["fleurs"]["wer"], res["kfp_rate"], "".join("Y" if res["criteria"][t] else "n" for t in ("T1", "T2", "T3"))))
    json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
