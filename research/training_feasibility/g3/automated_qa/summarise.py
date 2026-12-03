"""Post-processing of automated_qa_results.json -> automated_qa_report.md. Rule-based tagging of independent-ASR failures (hallucination phrases / repetition loops): those cases are UNCERTAIN, not evidence against the reference."""
import collections, json, os, statistics
H = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(os.path.join(H, "automated_qa_results.json"))); S = R["samples"]
def asr_failure(t):
    w = t.split()
    return "SUBSCRIBE CHO KÊNH" in t or any(w[i:i + 4] == [w[i]] * 4 for i in range(max(0, len(w) - 3)))
for r in S:
    r["independent_asr_failure_suspected"] = asr_failure(r["independent_asr"])
    if not r["audio"]["readable"]: v = "AUDIO_PROBLEM"
    elif r["independent_asr_failure_suspected"]: v = "UNCERTAIN_ASR_FAILED"
    elif r["disagreement_cer"] <= 0.15: v = "CONSISTENT"
    elif r["disagreement_cer"] <= 0.35: v = "PARTLY_CONSISTENT"
    else: v = "DISAGREES_NEEDS_LISTENING"
    r["automated_verdict"] = v
json.dump(R, open(os.path.join(H, "automated_qa_results.json"), "w"), ensure_ascii=False, indent=1)
def block(g):
    c = [r["disagreement_cer"] for r in g if not r["independent_asr_failure_suspected"]]
    v = collections.Counter(r["automated_verdict"] for r in g)
    return {"n": len(g), "median_cer": round(statistics.median(c), 3) if c else None, **{k: v.get(k, 0) for k in ("CONSISTENT", "PARTLY_CONSISTENT", "DISAGREES_NEEDS_LISTENING", "UNCERTAIN_ASR_FAILED")}}
groups = [("Tất cả", S), ("20 mẫu ngẫu nhiên (10 validation + 10 đối chứng)", [r for r in S if r["screen_set"]])] + [(k, [r for r in S if k in r["strata"]]) for k in sorted({x for r in S for x in r["strata"].replace(";", "|").split("|")})]
tab = [(n, block(g)) for n, g in groups]
kw = [k for r in S if not r["independent_asr_failure_suspected"] for k in r["keywords"]]; inref = [k for k in kw if k["in_reference"]]; notref = [k for k in kw if not k["in_reference"]]
summary = {"overall": tab[0][1], "screen20": tab[1][1], "keywords_in_reference": len(inref), "keywords_in_reference_confirmed": sum(k["in_independent_asr"] for k in inref), "keywords_absent_from_reference": len(notref), "keywords_absent_from_reference_heard_by_asr": sum(k["in_independent_asr"] for k in notref),
           "flags": dict(collections.Counter(f for r in S for f in r["flags"])), "pairs": dict(collections.Counter(p["classification"] for p in R["pairs"])), "pairs_median_window_corr_min": min(p["waveform"]["median_abs_window_corr"] for p in R["pairs"] if p["waveform"]),
           "asr_failures": sum(r["independent_asr_failure_suspected"] for r in S), "status": "AUTOMATED_QA_COMPLETED"}
json.dump(summary, open(os.path.join(H, "automated_qa_summary.json"), "w"), ensure_ascii=False, indent=1)
L = ["# Automated QA (KHÔNG phải Human QA) — 2026-11-28", "", "**Trạng thái: `AUTOMATED_QA_COMPLETED`.** Human QA vẫn là `DEFERRED_BY_USER`; không người nào nghe; không ô REVIEW nào được điền (SHA-256 hai form không đổi, ghi trong JSON).", "",
     "## Phạm vi và công cụ", "- %d mẫu trong gói QA và %d cặp gần trùng khác video." % (len(S), len(R["pairs"])), "- ASR độc lập: faster-whisper `%s` (CTranslate2, CPU int8, `language=vi`, beam 5, nhiệt độ 0). **Không dùng Gipformer.** Audio không rời khỏi máy; chỉ tải model." % R["model"],
     "- Audio: đọc được, sample rate, thời lượng, RMS, tỉ lệ khung im lặng, tỉ lệ mẫu gần trần.", "- So văn bản (cùng normaliser `prep_v2.textnorm`): CER/WER bất đồng, tỉ lệ độ dài, keyword nhãn có trong reference / trong ASR.", "- Cặp: PCM giống hệt?, tương quan chéo dạng sóng quanh offset của fingerprint (cửa sổ 1 s), 4-gram chung giữa hai bản ASR.", "- Phân loại: CONSISTENT (CER ≤ 0.15), PARTLY_CONSISTENT (≤ 0.35), DISAGREES_NEEDS_LISTENING, UNCERTAIN_ASR_FAILED (ASR sinh câu bịa quen thuộc hoặc lặp vòng). Ngưỡng do trợ lý đặt, không được hiệu chuẩn.",
     "", "## Kết quả theo nhóm", "| Nhóm | n | CER trung vị* | Nhất quán | Một phần | Bất đồng, cần nghe | ASR thất bại |", "|---|---|---|---|---|---|---|"]
for n, b in tab: L.append("| %s | %d | %s | %d | %d | %d | %d |" % (n, b["n"], b["median_cer"], b["CONSISTENT"], b["PARTLY_CONSISTENT"], b["DISAGREES_NEEDS_LISTENING"], b["UNCERTAIN_ASR_FAILED"]))
L += ["", "\\* Bỏ các mẫu ASR thất bại. Chỉ nhóm 20 mẫu ngẫu nhiên là mẫu ngẫu nhiên; các tầng còn lại được chọn theo rủi ro, **không** quy tỉ lệ cho dataset.", "",
      "- Keyword (bỏ mẫu ASR thất bại): %d lượt có trong reference, ASR độc lập cũng ra %d; %d lượt nhãn **không** có trong reference, ASR lại nghe ra %d." % (len(inref), summary["keywords_in_reference_confirmed"], len(notref), summary["keywords_absent_from_reference_heard_by_asr"]),
      "- Cờ: " + ", ".join("%s %d" % kv for kv in sorted(summary["flags"].items())), "", "## Mẫu ASR thất bại hoặc bất đồng nhiều"]
for r in S:
    if r["automated_verdict"] in ("UNCERTAIN_ASR_FAILED", "DISAGREES_NEEDS_LISTENING"): L.append("- dòng %d (%s; %s): CER %.2f, %s" % (r["n"], r["manifest"], r["strata"], r["disagreement_cer"], r["automated_verdict"]))
L += ["", "## 9 cặp gần trùng khác video (đều train–train)", "| Cặp | Phân loại | Giây chồng được so | Tương quan dạng sóng (trung vị cửa sổ) | Tỉ lệ cửa sổ > 0.5 | BER fingerprint | PCM giống hệt | Transcript giống hệt |", "|---|---|---|---|---|---|---|---|"]
for p in R["pairs"]: w = p["waveform"] or {}; L.append("| %d | %s | %s | %s | %s | %.4f | %s | %s |" % (p["pair"], p["classification"], w.get("overlap_seconds_compared"), w.get("median_abs_window_corr"), w.get("share_windows_abs_corr_gt_0.5"), p["fingerprint_ber"], p["pcm_identical"], p["reference_texts_identical"]))
L += ["", "Cả 9 cặp có tương quan dạng sóng trung vị ≥ %.3f ở đoạn chồng: đây là audio chung thật (không có cặp nào trùng hệt PCM). Nội dung chung là lời nói hay nhạc hiệu chưa được người xác định." % summary["pairs_median_window_corr_min"], "",
      "## Hạn chế", "- ASR độc lập cũng sai, nhất là code-switching và đoạn ngắn; bất đồng **không** chứng minh reference sai, đồng thuận không chứng minh reference đúng.", "- Không đo được độ chính xác transcript; không thay Human QA; chỉ 78/14,033 mẫu, đa số chọn theo rủi ro.", "",
      "## Khuyến nghị sử dụng", "Không phát hiện lỗi buộc dừng toàn bộ nghiên cứu trong phạm vi kiểm. Giữ membership và policy; giữ trạng thái `APPROVED_FOR_EXPERIMENTAL_USE_WITH_LIMITATIONS`. Các dòng 'bất đồng' và 'ASR thất bại' ở tầng 'các phiên bản nhãn lệch nhiều' là ứng viên ưu tiên nếu sau này có người nghe.", "", "Evidence: `automated_qa_results.json`, `automated_qa_summary.json`, `automated_qa.py`, `summarise.py`."]
open(os.path.join(H, "automated_qa_report.md"), "w").write("\n".join(L) + "\n"); print(json.dumps(summary, ensure_ascii=False)); print("\n".join(L[10:24]))
