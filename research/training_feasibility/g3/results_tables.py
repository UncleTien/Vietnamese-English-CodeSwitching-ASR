#!/usr/bin/env python3
"""Markdown result tables generated from metrics_all.json (no hand-copied numbers). usage: results_tables.py METRICS.json OUT.json  -> {name: markdown rows}"""
import json, sys

M = json.load(open(sys.argv[1])); A0 = M["A0"]
NAME = {"A1": "Full FT", "A3a": "Partial FT", "L": "LoRA", "C": "CSSVD"}
vn = lambda x, d=2: ("%.*f" % (d, x)).replace(".", ",")
sg = lambda x, d=2: ("+" if x >= 0 else "−") + vn(abs(x), d)
th = lambda n: f"{int(n):,}".replace(",", ".")
lr = lambda v: ("%g" % v).replace(".", ",")
ci = lambda c: "[%s; %s]" % (vn(c[0]).replace("-", "−"), vn(c[1]).replace("-", "−"))

def label(r):
    s = NAME[r["method"]] + (" + KBS" if r["sampler"] == "kbs" else "")
    if "A1sup" in r["run_id"]: s += " (bổ sung)"
    if r.get("seed_index"): s += ", seed %d" % r["seed_index"]
    return s

ORDER = {"A1": 0, "A3a": 1, "L": 2, "C": 3}
key = lambda r: (r.get("seed_index", 0), r["sampler"] == "kbs", "A1sup" in r["run_id"], ORDER[r["method"]], -r["lr"])
done = [r for r in M["runs"].values() if r.get("final")]
A = sorted([r for r in done if r["run_id"].startswith("g3a-")], key=key); B = sorted([r for r in done if r["run_id"].startswith(("g3b-", "g3c-"))], key=key)
mark = lambda c: " / ".join("—" if c[k] is None else ("đạt" if c[k] else "không") for k in ("T1", "T2", "T3"))
out = {}

def main_row(r):
    f = r["final"]
    return "| %s | %s | %s | %s | %s | %s | %s | %s |" % (label(r), lr(r["lr"]), vn(f["wer"]), vn(f["cer"]), vn(f["kw_strict"]["recall"]), vn(f["kw_norm"]["recall"]), vn(f["fleurs"]["wer"]), mark(f["criteria"]))
base = "| Mô hình gốc | – | %s | %s | %s | %s | %s | – |" % (vn(A0["wer"]), vn(A0["cer"]), vn(A0["kw_strict"]["recall"]), vn(A0["kw_norm"]["recall"]), vn(A0["fleurs"]["wer"]))
HEAD = "| Mô hình | LR | WER | CER | KW strict | KW normalized | WER tiếng Việt | T1 / T2 / T3 |\n|---|---|---|---|---|---|---|---|"
out["stage_a"] = "\n".join([HEAD, base] + [main_row(r) for r in A])
out["stage_b"] = "\n".join([HEAD, base] + [main_row(r) for r in B])

rows = ["| Mô hình | Δ WER [CI 95%] | Δ keyword recall strict [CI 95%] | Δ WER tiếng Việt [CI 95%] | Chèn sai từ khoá (% token) |", "|---|---|---|---|---|"]
for r in B:
    v = r["final"]["vs_A0"]
    rows.append("| %s | %s %s | %s %s | %s %s | %s |" % (label(r), sg(v["wer"]["difference_points"]), ci(v["wer"]["ci95"]), sg(v["kw_strict"]["difference_points"]), ci(v["kw_strict"]["ci95"]), sg(v["fleurs_wer"]["difference_points"]), ci(v["fleurs_wer"]["ci95"]), vn(r["final"]["t3_kfp"]["rate_pct_of_ref_tokens"])))
out["paired_a0"] = "\n".join(rows)

rows = ["| Mô hình | Số bước | Giờ audio phơi nhiễm | Tham số huấn luyện | Bộ nhớ GPU đỉnh (MiB) | Thời gian huấn luyện (phút) | Checkpoint (MB) |", "|---|---|---|---|---|---|---|"]
for r in B:
    rows.append("| %s | %s | %s | %s | %s | %s | %s |" % (label(r), th(r["steps_completed"]), vn(r["audio_exposure_seconds"] / 3600, 1), th(r["trainable_params"]), th(round(r["peak_train_vram_mib"])), vn(r["train_wall_seconds"] / 60, 1), vn(r["checkpoint"]["bytes"] / 1e6, 1)))
out["resources"] = "\n".join(rows)

NICE = {"C_vs_A1": "CSSVD − Full FT", "C_vs_L": "CSSVD − LoRA", "L_vs_A1": "LoRA − Full FT", "C_vs_A3a": "CSSVD − Partial FT", "C_kbs_vs_uniform": "CSSVD: KBS − lấy đều", "A1_kbs_vs_uniform": "Full FT: KBS − lấy đều",
        "C_vs_A1sup_posthoc": "CSSVD − Full FT bổ sung (hậu nghiệm)", "C_kbs_vs_A1sup_posthoc": "CSSVD + KBS − Full FT bổ sung (hậu nghiệm)", "C_kbs_vs_A1_kbs": "CSSVD + KBS − Full FT + KBS"}
rows = ["| Phép so (A − B) | Δ WER [CI 95%] | Δ keyword recall strict [CI 95%] | Δ WER tiếng Việt [CI 95%] |", "|---|---|---|---|"]
for k, v in M["matched_comparisons"].items():
    seed = None; base_k = k
    if "_seed" in k: base_k, seed = k.rsplit("_seed", 1)
    d = v["a_minus_b"]; nm = NICE.get(base_k, base_k) + (", seed %s" % seed if seed not in (None, "0") else "")
    rows.append("| %s | %s %s | %s %s | %s %s |" % (nm, sg(d["wer"]["difference_points"]), ci(d["wer"]["ci95"]), sg(d["kw_strict"]["difference_points"]), ci(d["kw_strict"]["ci95"]), sg(d["fleurs_wer"]["difference_points"]), ci(d["fleurs_wer"]["ci95"])))
out["matched"] = "\n".join(rows)

bands = [("0", "0"), ("1-4", "1–4"), ("5-19", "5–19"), (">=20", "≥ 20")]
a0b = A0["kw_by_train_frequency"]
rows = ["| Mô hình | " + " | ".join("%s lần (n = %d)" % (n, a0b[b]["den"]) for b, n in bands) + " |", "|---|---|---|---|---|", "| Mô hình gốc | " + " | ".join(vn(a0b[b]["recall"], 1) for b, _ in bands) + " |"]
for r in B: rows.append("| %s | " % label(r) + " | ".join(vn(r["final"]["kw_by_train_frequency"][b]["recall"], 1) for b, _ in bands) + " |")
out["by_freq"] = "\n".join(rows)

cats = [("replaced_by_ascii", "Thay bằng token ASCII khác"), ("deleted", "Bị bỏ"), ("replaced_by_vietnamese", "Thay bằng tiếng Việt có dấu"), ("inflection", "Khác biến tố"), ("spacing", "Chỉ khác viết rời/liền")]
get = lambda mc, p: sum(v for k, v in mc.items() if k.startswith(p))
rows = ["| Mô hình | " + " | ".join(n for _, n in cats) + " | Tổng trượt |", "|---|---|---|---|---|---|---|", "| Mô hình gốc | " + " | ".join(th(get(A0["miss_categories"], p)) for p, _ in cats) + " | %s |" % th(sum(A0["miss_categories"].values()))]
for r in B: rows.append("| %s | " % label(r) + " | ".join(th(get(r["final"]["miss_categories"], p)) for p, _ in cats) + " | %s |" % th(sum(r["final"]["miss_categories"].values())))
out["errors"] = "\n".join(rows)
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
for k, v in out.items(): print("\n###", k, "\n" + v)
