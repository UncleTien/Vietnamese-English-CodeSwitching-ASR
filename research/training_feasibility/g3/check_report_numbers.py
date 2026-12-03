"""Every headline number of every finished run must appear in the report source (formatted the Vietnamese way)."""
import json, sys
M = json.load(open("research/training_feasibility/g3/metrics_all.json")); rep = open("report/ExerciseZCA_Research_Report.md", encoding="utf-8").read().replace("−", "-")
vn = lambda x, d=2: ("%.*f" % (d, x)).replace(".", ",")
want = []
for r in M["runs"].values():
    f = r.get("final")
    if not f or r["run_id"].startswith("g3c-"): continue
    row = "| %s | %s | %s | %s | %s |" % (vn(f["wer"]), vn(f["cer"]), vn(f["kw_strict"]["recall"]), vn(f["kw_norm"]["recall"]), vn(f["fleurs"]["wer"])); want.append((r["run_id"], row))
    if r["run_id"].startswith("g3b-"):
        for k in ("wer", "kw_strict", "fleurs_wer"):
            d = f["vs_A0"][k]; want.append((r["run_id"] + ":vsA0:" + k, "[%s; %s]" % (vn(d["ci95"][0]), vn(d["ci95"][1]))))
for k, v in M["matched_comparisons"].items():
    if "seed0" not in k and "posthoc" not in k: continue
    for m, d in v["a_minus_b"].items():
        if m in ("wer", "kw_strict", "fleurs_wer") and not (k.startswith(("L_vs", "C_vs", "A1_kbs", "C_kbs")) is False): want.append((k + ":" + m, "[%s; %s]" % (vn(d["ci95"][0]), vn(d["ci95"][1]))))
miss = [w for w in want if w[1] not in rep]
print("checked", len(want), "missing", miss)
for a in ("11,79%", "37,6%", "7,12%", "12,27%", "31,3%", "6,97%", "10,83%", "61,9%", "10,46%", "13,87%", "21,4%", "6,73%", "6,3 điểm", "4,1–8,1", "6,34 điểm [4,07; 8,06]", "24,24 điểm", "3,33 điểm"):
    if a not in rep: print("text number not found:", a)
