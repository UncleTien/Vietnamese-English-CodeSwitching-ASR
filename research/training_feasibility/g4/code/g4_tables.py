#!/usr/bin/env python3
"""Markdown tables for the G4 stage reports, generated from g4_selection*.json. usage: python3 -I g4_tables.py SELECTION.json ID [ID ...]"""
import json, sys
vn = lambda x, d=2: ("%.*f" % (d, x)).replace(".", ",").replace("-", "−")
sg = lambda x, d=2: ("+" if x >= 0 else "") + vn(x, d)
ci = lambda c: "[%s; %s]" % (vn(c[0], 1), vn(c[1], 1))
LABEL = {"A0": "Mô hình gốc", "g3b-A1-u-s0": "Full FT (LR cao)", "g3b-A1sup-lrp00045-u-s0": "Full FT LR thấp", "g3b-C-u-s0": "CSSVD", "g3b-C-kbs-s0": "CSSVD + KBS"}
def label(k):
    if k in LABEL: return LABEL[k]
    if k.startswith("interp-"): fam, a = k.split("-")[1], int(k.split("-a")[1]) / 100; return "Nội suy %s α=%s" % ({"hi": "LR cao", "lo": "LR thấp", "e3": "E3"}[fam], vn(a))
    if k.startswith("g4e2"): return ("E2a (enc thấp, ra cao)" if k.startswith("g4e2a") else "E2b (enc cao, ra thấp)") + " ep" + k.rsplit("-ep", 1)[1]
    return k
def tables(sel, ids):
    S = sel["systems"]; yes = lambda b: "✓" if b else "✗"; out = {}
    t = ["| Ứng viên | WER | CER | KW strict | FLEURS WER | KFP | T1 | T2 | T3 |", "|---|---|---|---|---|---|---|---|---|"]
    for k in ids:
        r = S[k]; c = r["criteria"]; t.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (label(k), vn(r["wer"]), vn(r["cer"]), vn(r["kw_strict"]["recall"]), vn(r["fleurs"]["wer"]), vn(r["kfp_rate"]), yes(c["T1"]), yes(c["T2"]), yes(c["T3"])))
    out["main"] = "\n".join(t)
    t = ["| Ứng viên | Δ KW so với CSSVD [CI 95%] | Δ WER so với CSSVD [CI 95%] | Δ FLEURS WER so với CSSVD [CI 95%] | Δ FLEURS WER so với gốc [CI 95%] |", "|---|---|---|---|---|"]
    for k in ids:
        if k == "g3b-C-u-s0": continue
        v = S[k]["vs_CSSVD_s0"]; a = S[k]["vs_A0"]; f = lambda x: "%s [%s; %s]" % (sg(x["diff"]), vn(x["ci95"][0]), vn(x["ci95"][1]))
        t.append("| %s | %s | %s | %s | %s |" % (label(k), f(v["kw_strict"]), f(v["wer"]), f(v["fleurs_wer"]), f(a["fleurs_wer"])))
    out["paired"] = "\n".join(t)
    t = ["| Ứng viên | Từ khoá hay gặp (≥20; 147 loại, 268 lượt) | Vừa (5–19; 493 loại, 893 lượt) | Hiếm (1–4; 127 loại, 211 lượt) | Chưa có trong train (28 loại, 47 lượt) |", "|---|---|---|---|---|"]
    for k in ids: t.append("| %s | " % label(k) + " | ".join("%s %s" % (vn(S[k]["groups"][g]["recall"], 1), ci(S[k]["groups"][g]["ci95"])) for g in ("frequent", "medium", "rare", "train_unseen")) + " |")
    out["groups"] = "\n".join(t)
    t = ["| Ứng viên | Δ hay gặp so với gốc | Δ vừa | Δ hiếm | Δ chưa có trong train |", "|---|---|---|---|---|"]
    for k in ids: t.append("| %s | " % label(k) + " | ".join("%s %s" % (sg(S[k]["vs_A0"]["groups"][g]["diff"], 1), ci(S[k]["vs_A0"]["groups"][g]["ci95"])) for g in ("frequent", "medium", "rare", "train_unseen")) + " |")
    out["groups_vs_a0"] = "\n".join(t)
    t = ["| Ứng viên | FLEURS: tổng lỗi | S | D | I | Validation: token ngoài tiếng Anh đúng (%, heuristic) | Lỗi validation S / D / I |", "|---|---|---|---|---|---|---|"]
    for k in ids:
        r = S[k]; t.append("| %s | %d | %d | %d | %d | %s | %d / %d / %d |" % (label(k), r["fleurs"]["errors"], r["fleurs"]["S"], r["fleurs"]["D"], r["fleurs"]["I"], vn(r["heuristic_token_accuracy"]["other"]), r["S"], r["D"], r["I"]))
    out["vietnamese"] = "\n".join(t)
    return out
if __name__ == "__main__":
    for n, tb in tables(json.load(open(sys.argv[1])), sys.argv[2:]).items(): print("\n### " + n + "\n" + tb)
