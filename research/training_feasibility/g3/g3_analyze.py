#!/usr/bin/env python3
"""Local scoring of G3 evidence under the frozen protocol g3_protocol_v1. All validation numbers are against MACHINE-GENERATED references.
usage: python3 -I research/training_feasibility/g3/g3_analyze.py OUT.json EVIDENCE_DIR [EVIDENCE_DIR ...]"""
import collections, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TF = os.path.dirname(HERE); REPO = os.path.dirname(os.path.dirname(TF))
for p in (os.path.join(TF, "g2"), os.path.join(REPO, "audio_pipeline", "g3_src")): sys.path.insert(0, p)
import g2_score as S
from g3 import metrics as M

PROTO = json.load(open(os.path.join(REPO, "audio_pipeline/config/g3_protocol_v1.json")))
G2DIR = sorted(glob.glob(os.path.join(TF, "reports/kaggle_runs/g2-baseline-run1/extracted_*")))[-1]
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]

def main(out_path, dirs):
    Mn, dup, dis = S.load_context(); val = {s: r for s, r in Mn.items() if r["_split"] == "validation"}; train = [r for r in Mn.values() if r["_split"] == "train"]
    vocab = M.by_first(M.train_vocabulary([{"text": r["normalized_text"], "normalized_target_words": r["normalized_target_words"]} for r in train]))
    fref = jl(os.path.join(G2DIR, "fleurs_vi_dev_refs.jsonl")); frefs = {r["id"]: r for r in fref}

    def evaluate(val_path, fl_path):
        hy = {r["id"]: r["text"] for r in jl(val_path)}
        m, rows, refs, H = S.score_validation(hy, Mn, dup, dis)
        per = {}
        for s in val:
            labels = val[s]["normalized_target_words"]; sh, sd, _ = M.recall_counts(refs[s], H[s], labels, M.count_strict); fp, mm = M.keyword_false_positives(refs[s], H[s], vocab)
            per[s] = {"hit": sh, "den": sd, "fp": fp, "matches": mm}
        for r in rows: per[r["id"]].update(we=r["we"], N=r["N"], cerr=r["cerr"], cN=r["cN"], channel=r["channel"])
        fp = sum(x["fp"] for x in per.values()); mm = sum(x["matches"] for x in per.values()); N = sum(x["N"] for x in per.values())
        k = m["keyword_recall"]
        res = {"wer": 100 * m["overall"]["wer"], "wer_ci95": [100 * v for v in m["overall"]["wer_ci95"]], "cer": 100 * m["overall"]["cer"], "cer_ci95": [100 * v for v in m["overall"]["cer_ci95"]], "S": m["overall"]["S"], "D": m["overall"]["D"], "I": m["overall"]["I"],
               "kw_strict": {"hits": k["strict"]["hits"], "den": k["strict"]["denominator"], "recall": 100 * k["strict"]["recall"], "ci95": [100 * v for v in k["strict"]["ci95"]]},
               "kw_norm": {"hits": k["normalized"]["hits"], "den": k["normalized"]["denominator"], "recall": 100 * k["normalized"]["recall"], "ci95": [100 * v for v in k["normalized"]["ci95"]]},
               "kw_by_train_frequency": {b: {"hits": v["hits"], "den": v["denominator"], "recall": 100 * v["recall"] if v["recall"] is not None else None} for b, v in k["strict"]["by_train_frequency"].items()},
               "t3_kfp": {"count": fp, "rate_pct_of_ref_tokens": 100 * fp / N, "vocab_matches": mm, "share_of_matches_pct": 100 * fp / mm if mm else None},
               "miss_categories": m["english_keyword_error_analysis"]["categories"], "top_confusions": m["english_keyword_error_analysis"]["most_common_confusions"][:15],
               "heuristic_token_accuracy": {g: 100 * m["heuristic_token_diagnostic"][g]["token_accuracy"] for g in ("heuristic_english", "other")},
               "near_duplicate_sensitivity": m["near_duplicate_sensitivity"], "wer_by_disagreement_tercile": {n: 100 * v["wer"] for n, v in m["reference_uncertainty_indicators"]["wer_by_label_version_disagreement_tercile"].items()}}
        fl = None
        if fl_path and os.path.isfile(fl_path):
            H_f = {r["id"]: r["text"] for r in jl(fl_path)}; fo = S.score_fleurs(H_f, fref)
            fper = {s: {"we": (lambda e: e["S"] + e["D"] + e["I"])(S.utt_errors(S.norm(frefs[s]["transcription"]), S.norm(H_f[s]))), "N": len(S.norm(frefs[s]["transcription"])), "sentence": frefs[s]["sentence_id"]} for s in H_f}
            res["fleurs"] = {"wer": 100 * fo["wer"], "wer_ci95": [100 * v for v in fo["wer_ci95"]], "cer": 100 * fo["cer"], "cer_ci95": [100 * v for v in fo["cer_ci95"]], "utterances": fo["utterances"]}
            fl = fper
        return res, per, fl, H

    a0_dir = next(d for d in dirs if os.path.isfile(os.path.join(d, "smoke", "hyps_val_A0.jsonl")))
    A0, p0, f0, H0 = evaluate(os.path.join(a0_dir, "smoke", "hyps_val_A0.jsonl"), os.path.join(a0_dir, "smoke", "hyps_fleurs_A0.jsonl"))
    g2h = {r["id"]: r["tokens"] for r in jl(os.path.join(G2DIR, "hyps_val_greedy.jsonl"))}
    A0["identical_to_G2_hypotheses"] = sum(g2h[r["id"]] == r["tokens"] for r in jl(os.path.join(a0_dir, "smoke", "hyps_val_A0.jsonl")))

    def paired(p, f, base_p, base_f):
        """difference p - base, bootstrap 2000 x seed 0 by channel (FLEURS: by sentence id)."""
        ids = sorted(p)
        rows = [{"c": p[s]["channel"], "dwe": p[s]["we"] - base_p[s]["we"], "N": p[s]["N"], "dhit": p[s]["hit"] - base_p[s]["hit"], "den": p[s]["den"], "dcer": p[s]["cerr"] - base_p[s]["cerr"], "cN": p[s]["cN"], "dfp": p[s]["fp"] - base_p[s]["fp"]} for s in ids]
        out = {}
        for name, num, den in (("wer", "dwe", "N"), ("cer", "dcer", "cN"), ("kw_strict", "dhit", "den"), ("kfp_rate", "dfp", "N")):
            ci = S.boot(rows, num, den, "c"); out[name] = {"difference_points": 100 * sum(r[num] for r in rows) / sum(r[den] for r in rows), "ci95": [100 * v for v in ci]}
        if f and base_f:
            fr = [{"c": f[s]["sentence"], "d": f[s]["we"] - base_f[s]["we"], "N": f[s]["N"]} for s in sorted(f)]
            out["fleurs_wer"] = {"difference_points": 100 * sum(r["d"] for r in fr) / sum(r["N"] for r in fr), "ci95": [100 * v for v in S.boot(fr, "d", "N", "c")]}
        return out

    runs = {}; cache = {}
    for d in dirs:
        for rp in sorted(glob.glob(os.path.join(d, "runs", "*", "run.json"))):
            r = json.load(open(rp)); rid = r["run_id"]; rd = os.path.dirname(rp)
            out = {k: r.get(k) for k in ("run_id", "method", "lr", "sampler", "seed_index", "status", "error", "epochs_planned", "epochs_completed", "steps_completed", "audio_exposure_seconds", "trainable_params", "train_wall_seconds", "job_wall_seconds", "peak_train_vram_mib",
                                          "amp_skipped_steps", "frozen_unchanged", "checkpoint", "reload_agreement_with_in_memory", "device_name", "plan_sha256", "val_loss_per_frame_step0")}
            out["curve"] = [{"epoch": e["epoch"], "train_loss_per_frame": e["train_loss_per_frame"], "val_loss_per_frame": e["val_loss_per_frame"], "wer": e["validation"]["wer"], "kw_strict_recall": e["validation"]["kw_strict_recall"], "train_wall_seconds": e["train_wall_seconds"]} for e in r.get("epochs", [])]
            out["evidence_dir"] = os.path.relpath(d, REPO)
            if r.get("status") in ("COMPLETE", "PARTIAL"):
                res, p, f, H = evaluate(os.path.join(rd, "hyps_val_final.jsonl"), os.path.join(rd, "hyps_fleurs_final.jsonl")); cache[rid] = (p, f, H)
                assert abs(res["wer"] - r["final_validation"]["wer"]) < 0.02 and res["kw_strict"]["hits"] == r["final_validation"]["kw_strict_hits"], ("local and in-kernel scores disagree", rid, res["wer"], r["final_validation"])
                res["vs_A0"] = paired(p, f, p0, f0); res["identical_hypotheses_to_A0"] = sum(H[s] == H0[s] for s in H)
                t1 = res["vs_A0"]["kw_strict"]; t2 = res["vs_A0"].get("fleurs_wer"); t3 = res["t3_kfp"]["rate_pct_of_ref_tokens"] - A0["t3_kfp"]["rate_pct_of_ref_tokens"]
                res["criteria"] = {"T1": bool(t1["difference_points"] >= 5.0 and (t1["ci95"][0] > 0 or t1["ci95"][1] < 0)), "T2": None if not t2 else bool(t2["difference_points"] <= 0.5), "T3": bool(t3 <= 0.5), "T3_increase_points": t3}
                out["final"] = res
            runs[rid] = out
    # ---- frozen LR selection rule, applied to the stage-A screening runs
    selection = {}
    for m in ("A1", "A3a", "L", "C"):
        c = [r for r in runs.values() if r["method"] == m and r["run_id"].startswith("g3a-") and r["status"] == "COMPLETE"]
        if not c: continue
        ok = [r for r in c if r["final"]["wer"] <= A0["wer"] + 0.5]
        best = sorted(ok, key=lambda r: (-r["final"]["kw_strict"]["recall"], r["final"]["wer"]))[0] if ok else sorted(c, key=lambda r: r["final"]["wer"])[0]
        selection[m] = {"lr": best["lr"], "run_id": best["run_id"], "rule_branch": "within WER guard: highest strict keyword recall" if ok else "no candidate within WER guard: lowest WER", "candidates": [{"lr": r["lr"], "wer": r["final"]["wer"], "kw_strict": r["final"]["kw_strict"]["recall"]} for r in c]}
    # ---- matched comparisons between methods (same stage, same budget)
    pairs = {}
    def cmp(a, b, name):
        if a in cache and b in cache: pairs[name] = {"a": a, "b": b, "a_minus_b": paired(cache[a][0], cache[a][1], cache[b][0], cache[b][1])}
    # the post-hoc supplementary arm (amendment AM1-1) has a different learning rate: it is NEVER used as the matched control of a pre-registered comparison
    B = {(r["method"], r["sampler"], r["seed_index"]): r["run_id"] for r in runs.values() if r["run_id"].startswith(("g3b-", "g3c-")) and "A1sup" not in r["run_id"] and r["status"] == "COMPLETE"}
    assert len(B) == sum(r["run_id"].startswith(("g3b-", "g3c-")) and "A1sup" not in r["run_id"] and r["status"] == "COMPLETE" for r in runs.values()), "two runs share (method, sampler, seed)"
    sup = next((r["run_id"] for r in runs.values() if "A1sup" in r["run_id"] and r["status"] == "COMPLETE"), "-")
    for other, n in ((B.get(("C", "uniform", 0), "-"), "C_vs_A1sup_posthoc"), (B.get(("C", "kbs", 0), "-"), "C_kbs_vs_A1sup_posthoc")): cmp(other, sup, n)
    cmp(B.get(("C", "kbs", 0), "-"), B.get(("A1", "kbs", 0), "-"), "C_kbs_vs_A1_kbs_seed0")
    for si in (0, 1, 2):
        g = lambda m, s: B.get((m, s, si), "-")
        for a, b, n in ((g("C", "uniform"), g("A1", "uniform"), "C_vs_A1"), (g("C", "uniform"), g("L", "uniform"), "C_vs_L"), (g("L", "uniform"), g("A1", "uniform"), "L_vs_A1"), (g("C", "uniform"), g("A3a", "uniform"), "C_vs_A3a"),
                        (g("C", "kbs"), g("C", "uniform"), "C_kbs_vs_uniform"), (g("A1", "kbs"), g("A1", "uniform"), "A1_kbs_vs_uniform")): cmp(a, b, "%s_seed%d" % (n, si))
    json.dump({"schema": "g3.metrics/1", "reference_status": "validation references are MACHINE-GENERATED and not human verified; validation was used for LR selection (development results)", "A0": A0, "runs": runs, "lr_selection": selection, "matched_comparisons": pairs}, open(out_path, "w"), ensure_ascii=False, indent=1)
    print("%-26s %-9s %6s %6s %7s %7s %6s %s" % ("run", "status", "WER", "CER", "KWstr", "KWnorm", "VI", "T1/T2/T3"))
    print("%-26s %-9s %6.2f %6.2f %7.2f %7.2f %6.2f" % ("A0", "-", A0["wer"], A0["cer"], A0["kw_strict"]["recall"], A0["kw_norm"]["recall"], A0["fleurs"]["wer"]))
    for rid, r in sorted(runs.items()):
        f = r.get("final")
        if not f: print("%-26s %-9s %s" % (rid, r["status"], (r.get("error") or "")[:80])); continue
        c = f["criteria"]; print("%-26s %-9s %6.2f %6.2f %7.2f %7.2f %6.2f %s/%s/%s  dKW %+.2f [%.2f, %.2f] dVI %+.2f" % (rid, r["status"], f["wer"], f["cer"], f["kw_strict"]["recall"], f["kw_norm"]["recall"], f.get("fleurs", {}).get("wer", float("nan")), *("Y" if c[k] else "n" for k in ("T1", "T2", "T3")),
                                                                      f["vs_A0"]["kw_strict"]["difference_points"], *f["vs_A0"]["kw_strict"]["ci95"], f["vs_A0"].get("fleurs_wer", {}).get("difference_points", float("nan"))))
    print("selection:", json.dumps({m: (v["lr"], v["rule_branch"]) for m, v in selection.items()}, ensure_ascii=False))

if __name__ == "__main__": main(sys.argv[1], sys.argv[2:])
