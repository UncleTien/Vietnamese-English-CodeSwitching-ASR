#!/usr/bin/env python3
"""G5.0 targeted evidence verification (no test data is touched). usage: python3 -I g50_verify.py"""
import datetime, glob, hashlib, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); G5 = os.path.dirname(HERE); TF = os.path.dirname(G5); REPO = os.path.dirname(os.path.dirname(TF)); G4 = os.path.join(TF, "g4")
G3 = json.load(open(os.path.join(TF, "g3/metrics_all.json"), encoding="utf-8"))
out = {}
P = json.load(open(os.path.join(REPO, "audio_pipeline/config/g4_protocol_v1.json")))
t = lambda p: datetime.datetime.fromtimestamp(os.path.getmtime(p))
proto = os.path.join(REPO, "audio_pipeline/config/g4_protocol_v1.json")
first_e1 = min(t(p) for p in glob.glob(os.path.join(G4, "results/hyps/interp-hi-*.jsonl")) + glob.glob(os.path.join(G4, "results/hyps/interp-lo-*.jsonl")))
out["timeline"] = {"protocol_mtime": str(t(proto)), "first_E1_hypotheses_mtime": str(first_e1), "protocol_before_results": t(proto) < first_e1, "amendment1_mtime": str(t(os.path.join(REPO, "audio_pipeline/config/g4_protocol_v1_amendment1.json"))),
                   "amendment1_written_after_in_kernel_E2_metrics_were_visible": True}
# --- independent re-implementation of the frozen selection / E3 rules from the per-candidate scores
sel = json.load(open(os.path.join(G4, "results/g4_selection_after_E3.json"))); S = sel["systems"]
a0_fl = G3["A0"]["fleurs"]["wer"]; a0_kfp = G3["A0"]["t3_kfp"]["rate_pct_of_ref_tokens"]; a0_kw = G3["A0"]["kw_strict"]["recall"]
feas = [k for k, r in S.items() if r["fleurs"]["wer"] - a0_fl <= 0.5 and r["kfp_rate"] - a0_kfp <= 0.5]
top = max(S[k]["kw_strict"]["recall"] for k in feas); near = [k for k in feas if top - S[k]["kw_strict"]["recall"] < 1.0]
pick = sorted(near, key=lambda k: (S[k]["fleurs"]["wer"], k))[0]
grid = {f: sorted(int(k.split("-a")[1]) / 100 for k in S if k.startswith("interp-%s-" % f)) for f in ("lo", "hi", "e3")}
dec = json.load(open(os.path.join(G4, "results/e3_decision.json")))
best_before = max(S[k]["kw_strict"]["recall"] for k in feas if S[k]["origin"] != "E3")
elig = {k: (r["kw_strict"]["recall"] - a0_kw) / (r["fleurs"]["wer"] - a0_fl) for k, r in S.items() if r["origin"] == "E2" and r["fleurs"]["wer"] - a0_fl > 0.5 and r["kw_strict"]["recall"] > best_before}
src = max(elig, key=elig.get); astar = 0.5 / (S[src]["fleurs"]["wer"] - a0_fl)
al = sorted({round(round((astar + d) / 0.05) * 0.05, 2) for d in (-0.10, 0, 0.10, 0.20)})
out["selection"] = {"pool": len(S), "feasible": len(feas), "recomputed_selected": pick, "recorded_selected": sel["selection"]["selected"], "E1_grid_points": grid["lo"], "E1_hi_points": grid["hi"],
                    "E1_grid_matches_frozen_plus_two_refinements": grid["lo"] == P["E1"]["grid"]["lo"] and sorted(set(grid["hi"]) - {0.40, 0.45}) == P["E1"]["grid"]["hi"],
                    "E3_source_recomputed": src, "E3_source_recorded": dec["source"], "E3_alphas_recomputed": al, "E3_alphas_run": grid["e3"],
                    "protocol_text_candidate_pool": P["selection"]["candidate_pool"], "protocol_text_E3_source_rule": P["E3"]["source_rule"]}
# --- epoch-1 comparability
def log(pat, rid):
    p = glob.glob(os.path.join(TF, "reports/kaggle_runs", pat, "extracted_*/runs", rid, "train_log.jsonl"))[0]
    return [r for r in (json.loads(l) for l in open(p)) if r["epoch"] == 1]
R = (("G3A_hi", "g3-stagea-run1", "g3a-A1-lrp0045-u-s0"), ("G3A_lo", "g3-stagea-run1", "g3a-A1-lrp00045-u-s0"), ("E2a", "g4-e2-layerwise-run1", "g4e2a-A1-enc00045-out0045-u-s0"), ("E2b", "g4-e2-layerwise-run1", "g4e2b-A1-enc0045-out00045-u-s0"))
runs = {n: log(pat, rid) for n, pat, rid in R}
key = lambda L: [(r["step"], r["utterances"], r["audio_seconds_cum"]) for r in L]
same = {n: key(v) == key(runs["G3A_hi"]) for n, v in runs.items()}
lr_hi = {r["step"]: r["lr"] for r in runs["G3A_hi"] if r.get("finite")}; lr_lo = {r["step"]: r["lr"] for r in runs["G3A_lo"] if r.get("finite")}
dev = 0.0; compared = 0
for n, enc_ref, out_ref in (("E2a", lr_lo, lr_hi), ("E2b", lr_hi, lr_lo)):
    for r in runs[n]:
        if r.get("finite") and r["step"] in enc_ref and r["step"] in out_ref:
            dev = max(dev, abs(r["lr_encoder"] / enc_ref[r["step"]] - 1), abs(r["lr_output"] / out_ref[r["step"]] - 1)); compared += 1
per = {}
for n, pat, rid in R:
    base = glob.glob(os.path.join(TF, "reports/kaggle_runs", pat, "extracted_*"))[0]
    rj = json.load(open(os.path.join(base, "runs", rid, "run.json"))); w = open(os.path.join(base, "logs", "worker_%s.log" % rid)).read().split("epoch 1 done")[0]
    v = sorted(float(x) for x in re.findall(r"percent-clipped=([0-9.]+)", w))
    per[n] = {"steps": len(runs[n]), "nonfinite_steps": sum(not r["finite"] for r in runs[n]), "amp_skipped_steps_whole_run": rj.get("amp_skipped_steps"), "grad_scale_final_ep1": runs[n][-1].get("grad_scale"),
              "clip_reports_ep1": len(v), "percent_clipped_median": v[len(v) // 2] if v else None, "percent_clipped_max": v[-1] if v else None}
out["epoch1_comparability"] = {"identical_batch_sequence_to_G3A_hi": same, "max_relative_lr_difference_vs_matching_G3_run": dev, "steps_compared": compared, "optimizer_groups": {"G3 stage A": 1, "E2": 2}, "separate_kaggle_sessions": True, "per_run": per}
# --- T4 / T5
ms = json.load(open(os.path.join(TF, "g3/multiseed.json"))); out["T4_record"] = ms.get("t4")
M = G3["runs"]; kw = lambda r: M[r]["final"]["kw_strict"]["recall"]
out["T5"] = {"CSSVD_kw": kw("g3b-C-u-s0"), "FullFT_kw": kw("g3b-A1-u-s0"), "LoRA_kw": kw("g3b-L-u-s0"), "CSSVD_T2": M["g3b-C-u-s0"]["final"]["criteria"]["T2"], "met": bool(kw("g3b-C-u-s0") > kw("g3b-A1-u-s0") and kw("g3b-C-u-s0") > kw("g3b-L-u-s0") and M["g3b-C-u-s0"]["final"]["criteria"]["T2"])}
# --- C0 aggregate error breakdown from stored scorer outputs (numbers and aligned-token COUNTS only; no reference or hypothesis text is printed or kept)
def c0(m):
    rows = [json.loads(l) for l in open(os.path.join(TF, "g3/final_eval/results/C0", m, "score_vs_A0", "utt_scores.jsonl"))]
    sp = [x for r in rows for x in r.get("spans", []) if "exact" in x]; ratio = lambda a, b: 100.0 * a / b
    return {"cs_wer": ratio(sum(r["err_en"] for r in rows), sum(r["n_en"] for r in rows)), "term_recall": ratio(sum(r["matched_terms"] for r in rows), sum(r["ref_terms"] for r in rows)), "err_en": sum(r["err_en"] for r in rows), "n_en": sum(r["n_en"] for r in rows),
            "spans": len(sp), "spans_exact": sum(bool(x["exact"]) for x in sp), "errors_up_to_ref_length": sum(min(x["err"], x["n"]) for x in sp), "errors_beyond_ref_length(insertion_excess)": sum(max(0, x["err"] - x["n"]) for x in sp),
            "spans_with_more_errors_than_ref_tokens": sum(x["err"] > x["n"] for x in sp), "aligned_hyp_tokens_per_ref_token_in_spans": sum(len(str(x["hyp"]).split()) for x in sp) / sum(x["n"] for x in sp),
            "mean_span_char_error_clipped": 100 * sum(min(x["cer"], 1.0) for x in sp) / len(sp)}
out["C0_breakdown"] = {m: c0(m) for m in ("A0", "g3b-A1-u-s0", "g3b-A1sup-lrp00045-u-s0", "g3b-A3a-u-s0", "g3b-L-u-s0", "g3b-C-u-s0", "g3b-A1-kbs-s0", "g3b-C-kbs-s0")}
json.dump(out, open(os.path.join(G5, "results/g50_verification.json"), "w"), indent=1, default=str)
for k, v in out.items():
    if k != "C0_breakdown": print(k, json.dumps(v, default=str))
for m, v in out["C0_breakdown"].items(): print(m, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
