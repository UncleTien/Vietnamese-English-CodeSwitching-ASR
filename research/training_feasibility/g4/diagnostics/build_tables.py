#!/usr/bin/env python3
"""Generate G4_02_results_tables.md from existing metric files only (no new decoding or scoring). usage: python3 -I build_tables.py"""
import json, os, glob
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
M = json.load(open("research/training_feasibility/g3/metrics_all.json", encoding="utf-8")); S = json.load(open("research/training_feasibility/g3/multiseed.json", encoding="utf-8"))
B = json.load(open("research/training_feasibility/g3/final_eval/results/benchmark_tables.json", encoding="utf-8")); BM = json.load(open("research/training_feasibility/g3/final_eval/results/benchmark_metrics.json", encoding="utf-8"))
vn = lambda x, d=2: ("%.*f" % (d, x)).replace(".", ",")
yes = lambda b: "✓" if b else "✗"
NAME = {"A1": "Full FT", "A3a": "Partial FT", "L": "LoRA", "C": "CSSVD"}
def name(k, r): return NAME[r["method"]] + (" LR %s" % str(r["lr"]).replace(".", ",")) + (" + KBS" if r["sampler"] == "kbs" else "") + " · %d ep · seed %d" % (r["epochs_completed"], r["seed_index"])
out = ["# G4 — Bảng tổng hợp (sinh tự động từ metric đã có; không giải mã hay chấm lại)", "", "Sinh bằng `diagnostics/build_tables.py`. Validation: tham chiếu do máy tạo, đã dùng để chọn learning rate.", ""]
out += ["## 1. Mọi lượt G3 so với mục tiêu tối ưu G4 (aspirational; không thay T1–T5)", "", "| Lượt | WER ≤ 11 | CER ≤ 7,5 | KW strict ≥ 50 | FLEURS WER ≤ 7,23 | KFP (%) | T3 |", "|---|---|---|---|---|---|---|"]
A = M["A0"]; out.append("| Mô hình gốc | %s %s | %s %s | %s %s | %s %s | %s | – |" % (vn(A["wer"]), yes(A["wer"] <= 11), vn(A["cer"]), yes(A["cer"] <= 7.5), vn(A["kw_strict"]["recall"]), yes(A["kw_strict"]["recall"] >= 50), vn(A["fleurs"]["wer"]), yes(A["fleurs"]["wer"] <= 7.23), vn(A["t3_kfp"]["rate_pct_of_ref_tokens"])))
allmet = []
for k, r in sorted(M["runs"].items()):
    f = r["final"]; c = (f["wer"] <= 11, f["cer"] <= 7.5, f["kw_strict"]["recall"] >= 50, f["fleurs"]["wer"] <= 7.23)
    if all(c): allmet.append(k)
    out.append("| %s | %s %s | %s %s | %s %s | %s %s | %s | %s |" % (name(k, r), vn(f["wer"]), yes(c[0]), vn(f["cer"]), yes(c[1]), vn(f["kw_strict"]["recall"]), yes(c[2]), vn(f["fleurs"]["wer"]), yes(c[3]), vn(f["t3_kfp"]["rate_pct_of_ref_tokens"]), yes(f["criteria"]["T3"])))
best = max((r["final"]["kw_strict"]["recall"] for r in M["runs"].values() if r["final"]["fleurs"]["wer"] <= 7.23))
out += ["", "Số lượt đạt đủ bốn mục tiêu: **%d**. Keyword recall cao nhất trong các lượt có FLEURS WER ≤ 7,23: **%s%%**." % (len(allmet), vn(best)), ""]
out += ["## 2. Đường cong theo epoch (validation; FLEURS chỉ đo ở checkpoint cuối)", "", "| Lượt (stage B, seed 0) | Chỉ số | ep1 | ep2 | ep3 | ep4 |", "|---|---|---|---|---|---|"]
for k, r in sorted(M["runs"].items()):
    if not k.startswith("g3b-"): continue
    for key, lab, d in (("wer", "WER", 2), ("kw_strict_recall", "KW strict", 2), ("train_loss_per_frame", "train loss/khung", 4), ("val_loss_per_frame", "val loss/khung", 4)):
        out.append("| %s | %s | " % (name(k, r), lab) + " | ".join(vn(e[key], d) for e in r["curve"]) + " |")
out += ["", "## 3. Stage C (3 seed; khởi tạo adapter giống nhau giữa các seed)", "", "| Nhánh | Chỉ số | Seed 0 | Seed 1 | Seed 2 | Trung bình ± SD |", "|---|---|---|---|---|---|", "\n".join(S["tables"]["seeds"].split("\n")[2:]), "",
        "| Phép so (A − B) | Seed | Δ WER [CI 95%] | Δ KW strict [CI 95%] | Δ WER FLEURS [CI 95%] |", "|---|---|---|---|---|", "\n".join(S["tables"]["paired_seeds"].split("\n")[2:]), ""]
out += ["## 4. Gipbench C1/C0 (đầy đủ; **đã quan sát**, không dùng để chọn bất cứ gì trong G4)", "", "Scorer ghép có bản vá rc2 chưa phát hành: không phải kết quả chính thức. Một seed.", ""]
for key, title in (("C1_main", "C1 — trung bình đều 4 lĩnh vực"), ("C1_domains_cswer", "C1 — CS-WER theo lĩnh vực [CI 95% từng model]"), ("C1_paired", "C1 — ghép cặp (gộp toàn bộ câu)"), ("C0_main", "C0 — ViMedCSS hard"), ("C0_paired", "C0 — ghép cặp")):
    out += ["### " + title, "", B[key], ""]
out += ["### C1 — gộp toàn bộ câu", "", "| Model | CS-WER | WER | N-WER | Term recall |", "|---|---|---|---|---|"]
for m, v in BM["tracks"]["C1"]["models"].items(): out.append("| %s | " % m + " | ".join(vn(v["overall"][x]) for x in ("cs_wer", "wer", "n_wer", "term_recall")) + " |")
for t, T in BM["tracks"].items():
    I = T.get("interaction_2x2_EXPLORATORY", {})
    out.append("\nTương tác 2×2 (thăm dò) %s: " % t + "; ".join("%s %s [%s; %s]" % (k, vn(v["interaction_points"]), vn(v["ci95"][0]), vn(v["ci95"][1])) for k, v in I.items()))
open("research/training_feasibility/g4/G4_02_results_tables.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("runs meeting all four targets:", allmet, "| best KW with FLEURS<=7.23:", round(best, 2))
