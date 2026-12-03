#!/usr/bin/env python3
"""E2 descriptive analysis (amendment AM1-3): 2x2 at epoch 1 with paired differences, epochs 1-3 learning curves against the G3 controls. usage: python3 -I e2_analysis.py"""
import glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import g4_eval as E, g4_analyze as A
G4 = os.path.dirname(HERE); TF = os.path.dirname(G4); REPO = os.path.dirname(os.path.dirname(TF))
RUN = {"e2a": "g4e2a-A1-enc00045-out0045-u-s0", "e2b": "g4e2b-A1-enc0045-out00045-u-s0"}
ev = lambda rid, k: E.evaluate(*(os.path.join(G4, "results/hyps", "%s-ep%d-local_%s.jsonl" % (rid, k, s)) for s in ("validation", "fleurs")))
cells = {"lo_lo": E.evaluate(*E.g3_hyps("g3a-A1-lrp00045-u-s0")), "hi_hi": E.evaluate(*E.g3_hyps("g3a-A1-lrp0045-u-s0")), "encLo_outHi": ev(RUN["e2a"], 1), "encHi_outLo": ev(RUN["e2b"], 1)}   # (encoder LR, output LR)
out = {"schema": "g4.e2_analysis/1", "epoch1_cells": {k: {"wer": r["wer"], "cer": r["cer"], "kw": r["kw_strict"]["recall"], "fleurs": r["fleurs"]["wer"], "fleurs_errors": r["fleurs"]["errors"]} for k, (r, _) in cells.items()}, "epoch1_paired": {}}
for name, a, b in (("encoder_hi_vs_lo__output_lo", "encHi_outLo", "lo_lo"), ("encoder_hi_vs_lo__output_hi", "hi_hi", "encLo_outHi"), ("output_hi_vs_lo__encoder_lo", "encLo_outHi", "lo_lo"), ("output_hi_vs_lo__encoder_hi", "hi_hi", "encHi_outLo")):
    P = E.paired(cells[a][1], cells[b][1]); out["epoch1_paired"][name] = {m: P[m] for m in ("wer", "kw_strict", "fleurs_wer")}
# curves
G3 = E.G3["runs"]; curves = {}
for key, rid in (("G3 hi/hi", "g3b-A1-u-s0"), ("G3 lo/lo", "g3b-A1sup-lrp00045-u-s0")):
    curves[key] = [{"epoch": c["epoch"], "wer": c["wer"], "kw": c["kw_strict_recall"], "val_loss": c["val_loss_per_frame"], "train_loss": c["train_loss_per_frame"], "fleurs": None} for c in G3[rid]["curve"]]
    curves[key][3]["fleurs"] = G3[rid]["final"]["fleurs"]["wer"]
curves["G3 hi/hi"][0]["fleurs_stageA"] = out["epoch1_cells"]["hi_hi"]["fleurs"]; curves["G3 lo/lo"][0]["fleurs_stageA"] = out["epoch1_cells"]["lo_lo"]["fleurs"]
runs = A.e2_runs()
for key, rid in (("E2a encLo/outHi", RUN["e2a"]), ("E2b encHi/outLo", RUN["e2b"])):
    r, d = runs[rid]; curves[key] = []
    for e in r["epochs"]:
        res, _ = ev(rid, e["epoch"]); curves[key].append({"epoch": e["epoch"], "wer": res["wer"], "cer": res["cer"], "kw": res["kw_strict"]["recall"], "val_loss": e["val_loss_per_frame"], "train_loss": e["train_loss_per_frame"], "fleurs": res["fleurs"]["wer"], "groups": {g: v["recall"] for g, v in res["groups"].items()}, "train_wall_s": e["train_wall_seconds"], "model_sha256": e["model_checkpoint"]["sha256"], "trainstate_sha256": e["train_state"]["sha256"], "model_file": e["model_checkpoint"]["file"], "global_step": e["global_step"]})
out["curves"] = curves
# resources and clipping
Edir = glob.glob(os.path.join(TF, "reports/kaggle_runs/g4-e2-layerwise-run1/extracted_*"))[0]; S = json.load(open(os.path.join(Edir, "g3_summary.json")))
out["resources"] = {"stage_elapsed_s": S["elapsed_s"], "gpu_device_seconds_jobs": S.get("gpu_device_seconds_used_by_jobs"), "kaggle_quota_hours_before": 5.29, "kaggle_quota_hours_after": 6.29, "gpu_device_hours_e2": 2.0}
for k, rid in RUN.items():
    log = open(os.path.join(Edir, "logs", "worker_%s.log" % rid)).read(); v = sorted(float(x) for x in re.findall(r"percent-clipped=([0-9.]+)", log))
    rows = [json.loads(l) for l in open(os.path.join(Edir, "runs", rid, "train_log.jsonl"))]
    out["resources"][k] = {"steps_logged": len(rows), "steps_by_epoch": {str(ep): sum(x["epoch"] == ep for x in rows) for ep in (1, 2, 3, 4)}, "nonfinite_steps": sum(not x["finite"] for x in rows), "max_lr_ratio_deviation": max(abs((x["lr_output"] / x["lr_encoder"]) / (10 if k == "e2a" else 0.1) - 1) for x in rows if x["finite"]),
                           "percent_clipped_reports": len(v), "percent_clipped_median": v[len(v) // 2] if v else None, "percent_clipped_max": v[-1] if v else None}
json.dump(out, open(os.path.join(G4, "results/e2_analysis.json"), "w"), indent=1)
print(json.dumps(out["epoch1_cells"]));
for n, P in out["epoch1_paired"].items(): print(n, {m: (round(x["diff"], 2), [round(c, 2) for c in x["ci95"]]) for m, x in P.items()})
for k, c in curves.items(): print(k, [(x["epoch"], round(x["wer"], 2), round(x["kw"], 2), x["fleurs"] and round(x["fleurs"], 2)) for x in c])
print(json.dumps(out["resources"]))
