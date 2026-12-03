"""Markdown tables for G5, generated from the locked metric files."""
import json, os
G5 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(G5, "results"); TF = os.path.dirname(G5)
M = json.load(open(os.path.join(R, "g5_metrics.json"))); SB = json.load(open(os.path.join(R, "selection_bias_dev.json"))); EA = json.load(open(os.path.join(R, "g5_error_analysis.json"))); IN = json.load(open(os.path.join(R, "test_data_integrity.json")))
DEV = json.load(open(os.path.join(TF, "g4/results/g4_selection_after_E3.json")))["systems"]; G3 = json.load(open(os.path.join(TF, "g3/metrics_all.json")))
IDS = ["A0", "E3", "E1", "CSSVD_KBS", "CSSVD", "A1_LOW"]
NAME = {"A0": "Mô hình gốc (A0)", "E3": "**E3** (được xác nhận)", "E1": "E1", "CSSVD_KBS": "CSSVD + KBS", "CSSVD": "CSSVD", "A1_LOW": "Full FT LR thấp"}
PLAIN = dict(NAME, E3="E3")
DEVKEY = {"E3": "interp-e3-a050", "E1": "interp-hi-a040", "CSSVD_KBS": "g3b-C-kbs-s0", "CSSVD": "g3b-C-u-s0", "A1_LOW": "g3b-A1sup-lrp00045-u-s0"}
vn = lambda x, d=2: ("%.*f" % (d, x)).replace(".", ",").replace("-", "−")
sg = lambda x, d=2: ("+" if x >= 0 else "") + vn(x, d)
ci = lambda c, d=2: "[%s; %s]" % (vn(c[0], d), vn(c[1], d))
dci = lambda x: "%s %s" % (sg(x["diff"]), ci(x["ci95"]))
pv = lambda p: "< 0,001" if p < 0.001 else vn(p, 3)
yn = lambda b: "đạt" if b else "**không**"
def T():
    o = {}
    t = ["| Mô hình | KW strict (%) | KW normalized (%) | WER | CER | KFP (%) | FLEURS test WER | FLEURS test CER |", "|---|---|---|---|---|---|---|---|"]
    for m in IDS:
        a = M["internal_test"]["primary"][m]; f = M["fleurs_test"]["primary"][m]
        t.append("| %s | %s (%d/%d) | %s | %s | %s | %s | %s | %s |" % (NAME[m], vn(a["kw_strict_recall"]), a["kw_strict_hits"], a["kw_strict_den"], vn(a["kw_norm_recall"]), vn(a["wer"]), vn(a["cer"]), vn(a["kfp_rate"], 3), vn(f["wer"]), vn(f["cer"])))
    o["main"] = "\n".join(t)
    t = ["| Mô hình | T1 (Δ KW so với A0) | T2 (Δ FLEURS test WER [CI 95%]) | Non-inferiority ≤ +0,5 | T3 (Δ KFP) |", "|---|---|---|---|---|"]
    for m in IDS[1:]:
        c = M["criteria_on_test"][m]; t.append("| %s | %s: %s | %s: %s %s | %s | %s: %s |" % (NAME[m], yn(c["T1"]), sg(c["kw_gain"]), yn(c["T2_point"]), sg(c["fleurs_wer_diff"]), ci(c["fleurs_wer_diff_ci95"]), "cho thấy được" if c["T2_noninferiority_shown"] else "chưa cho thấy", yn(c["T3"]), sg(c["kfp_diff"], 3)))
    o["criteria"] = "\n".join(t)
    k = M["comparisons"]["E3-A0"]["internal_test_channel"]["kw_strict"]
    t = ["| Giả thuyết | Δ KW strict [CI 95%] | p thô | p sau Holm | Kết luận |", "|---|---|---|---|---|", "| H1: E3 − A0 (T1) | %s | %s | – | %s |" % (dci(k), pv(k["p_two_sided"]), "đạt" if M["hierarchy"]["H1_E3_vs_A0_T1"] else "không đạt")]
    for n, lab in (("E3-CSSVD_KBS", "H2a: E3 − CSSVD+KBS"), ("E3-E1", "H2b: E3 − E1")):
        h = M["hierarchy"]["H2"][n]; t.append("| %s | %s | %s | %s | %s |" % (lab, dci(h), pv(h["p_raw"]), pv(h["p_holm"]), "E3 hơn" if h["superiority"] else "**chưa chứng minh** E3 hơn"))
    o["hierarchy"] = "\n".join(t)
    t = ["| So sánh (A − B) | Δ KW strict | Δ WER | Δ CER | Δ KFP | Δ FLEURS test WER |", "|---|---|---|---|---|---|"]
    for key in M["comparisons"]:
        a, b = key.split("-"); c = M["comparisons"][key]; x = c["internal_test_channel"]
        t.append("| %s − %s | %s | %s | %s | %s | %s |" % (PLAIN[a], PLAIN[b].replace("Mô hình gốc (A0)", "A0"), dci(x["kw_strict"]), dci(x["wer"]), dci(x["cer"]), dci(x["kfp_rate"]), dci(c["fleurs_test"]["wer"])))
    o["paired"] = "\n".join(t)
    g = M["internal_test"]["primary"]["A0"]["groups"]
    head = ["%s (%d loại, %d lượt)" % (lab, g[k]["keyword_types"], g[k]["occurrences"]) for k, lab in (("frequent", "Hay gặp ≥ 20"), ("medium", "Vừa 5–19"), ("rare", "Hiếm 1–4"), ("train_unseen", "Chưa có trong train"))]
    t = ["| Mô hình | " + " | ".join(head) + " |", "|---|---|---|---|---|"]
    for m in IDS: t.append("| %s | " % PLAIN[m] + " | ".join(vn(M["internal_test"]["primary"][m]["groups"][k]["recall"], 1) for k in ("frequent", "medium", "rare", "train_unseen")) + " |")
    o["groups"] = "\n".join(t)
    t = ["| So sánh | Δ hay gặp | Δ vừa | Δ hiếm | Δ chưa có trong train |", "|---|---|---|---|---|"]
    for key in ("E3-A0", "E3-CSSVD_KBS", "E3-E1", "E3-CSSVD", "E3-A1_LOW"):
        x = M["comparisons"][key]["internal_test_channel"]["groups"]; a, b = key.split("-")
        t.append("| %s − %s | " % (PLAIN[a], PLAIN[b].replace("Mô hình gốc (A0)", "A0")) + " | ".join(dci(x[k]) for k in ("frequent", "medium", "rare", "train_unseen")) + " |")
    o["groups_paired"] = "\n".join(t)
    t = ["| Mô hình | KW dev | KW test | Mức hơn A0 trên dev | Mức hơn A0 trên test | Chênh (test − dev) | Δ FLEURS WER dev | Δ FLEURS WER test |", "|---|---|---|---|---|---|---|---|"]
    a0d = G3["A0"]["kw_strict"]["recall"]; a0f = G3["A0"]["fleurs"]["wer"]; a0t = M["internal_test"]["primary"]["A0"]["kw_strict_recall"]
    t.append("| A0 | %s | %s | – | – | – | – | – |" % (vn(a0d), vn(a0t)))
    for m in IDS[1:]:
        d = DEV[DEVKEY[m]]; tk = M["internal_test"]["primary"][m]["kw_strict_recall"]; gd = d["kw_strict"]["recall"] - a0d; gt = tk - a0t
        t.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (PLAIN[m], vn(d["kw_strict"]["recall"]), vn(tk), sg(gd), sg(gt), sg(gt - gd), sg(d["fleurs"]["wer"] - a0f), sg(M["criteria_on_test"][m]["fleurs_wer_diff"])))
    o["dev_test"] = "\n".join(t)
    return o
