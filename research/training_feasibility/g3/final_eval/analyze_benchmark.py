#!/usr/bin/env python3
"""Collect the scorer outputs into one metrics JSON + markdown tables. Every number comes from the composed gipbench scorer, except the 2x2 interaction (EXPLORATORY; same bootstrap unit, 1000 iterations, seed 0).
Only numeric fields of utt_scores.jsonl are used. usage: analyze_benchmark.py"""
import collections, json, os, random
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results"); PROFILE = "gipbench_strict_v1"
FREEZE = json.load(open(os.path.join(HERE, "model_selection_freeze_v1_FROZEN.json")))
NAMES = {"A0": "Mô hình gốc (A0)", "g3b-A1-u-s0": "Full FT", "g3b-A1sup-lrp00045-u-s0": "Full FT LR thấp (bổ sung)", "g3b-L-u-s0": "LoRA", "g3b-C-u-s0": "CSSVD", "g3b-C-kbs-s0": "CSSVD + KBS", "g3b-A3a-u-s0": "Partial FT", "g3b-A1-kbs-s0": "Full FT + KBS"}
ORDER = ["A0", "g3b-A1-u-s0", "g3b-A1sup-lrp00045-u-s0", "g3b-A3a-u-s0", "g3b-L-u-s0", "g3b-C-u-s0", "g3b-A1-kbs-s0", "g3b-C-kbs-s0"]
METRICS = ["cs_wer", "wer", "cer", "n_wer", "term_recall", "span_acc", "term_acc_macro", "span_cer"]
vn = lambda x, d=2: "–" if x is None else ("%.*f" % (d, x)).replace(".", ",").replace("-", "−")
sg = lambda x, d=2: ("+" if x >= 0 else "") + vn(x, d)
ci = lambda c: "" if not c else " [%s; %s]" % (vn(c[0]), vn(c[1]))
load = lambda p: json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None
out = {"schema": "g3.benchmark_metrics/1", "status": "composed scorer (v1.1.2 + rc1 + rc2-candidate; rc2 NOT an official release); not official or certified benchmark results", "tracks": {}}
tables = {}
for track in ("C1", "C0"):
    T = {"models": {}, "pairs": {}, "datasets": []}
    for m in ORDER:
        s = load(os.path.join(RES, track, m, "score_vs_A0", "summary.json"))
        if not s: continue
        assert s["mode"] == "final", (track, m, s["mode"])
        P = s["profiles"][PROFILE]; meta = load(os.path.join(RES, track, m, "run_meta.json"))
        T["scorer_meta"] = {k: s.get(k) for k in ("scorer", "manifest_sha256", "manifest_state", "catalog_sha256", "boot_unit", "iters", "seed")}
        T["models"][m] = {"warnings": s.get("warnings"), "hyps_sha256": s["hyps_sha256"], "rtf": meta["rtf"], "resampled_files": meta["resampled_files"], "overall": P["overall"], "macro_by_dataset": P.get("macro_by_dataset"),
                          "by_dataset": {k.split(":", 1)[1]: v for k, v in P.items() if k.startswith("dataset:")}, "by_group": {k: v for k, v in P.items() if k.split(":")[0] in ("topic", "tag_review")},
                          "legacy_v0_overall": s["profiles"].get("legacy_v0", {}).get("overall"), "legacy_v0_macro": s["profiles"].get("legacy_v0", {}).get("macro_by_dataset"), "paired_vs_A0": s.get("paired")}
    if not T["models"]: continue
    pd = os.path.join(RES, track, "pairs")
    for n in sorted(os.listdir(pd)) if os.path.isdir(pd) else []:
        s = load(os.path.join(pd, n, "summary.json"))
        if s: assert s["mode"] == "final"; T["pairs"][n] = s["paired"]
    # ---- exploratory 2x2 interaction on CS-WER and WER: (C_kbs - C) - (Full_kbs - Full)
    cells = {k: os.path.join(RES, track, m, "score_vs_A0", "utt_scores.jsonl") for k, m in (("C", "g3b-C-u-s0"), ("Ck", "g3b-C-kbs-s0"), ("F", "g3b-A1-u-s0"), ("Fk", "g3b-A1-kbs-s0"))}
    if all(os.path.isfile(p) for p in cells.values()):
        U = {k: {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))} for k, p in cells.items()}
        ids = sorted(U["C"]); assert all(sorted(U[k]) == ids for k in U)
        res = {}
        for name, num, den in (("cs_wer", "err_en", "n_en"), ("wer", "err", "n")):
            units = collections.defaultdict(lambda: collections.Counter())
            for i in ids:
                u = units[U["C"][i]["unit"]]
                for k in U: u[k + "n"] += U[k][i][num]; u[k + "d"] += U[k][i][den]
            keys = sorted(units)
            def stat(sample):
                t = collections.Counter()
                for u in sample: t.update(units[u])
                r = {k: 100.0 * t[k + "n"] / t[k + "d"] for k in U}
                return (r["Ck"] - r["C"]) - (r["Fk"] - r["F"])
            rnd = random.Random(0); boots = sorted(stat([rnd.choice(keys) for _ in keys]) for _ in range(1000))
            res[name] = {"interaction_points": stat(keys), "ci95": [boots[24], boots[974]], "units": len(keys)}
        T["interaction_2x2_EXPLORATORY"] = res
    T["datasets"] = sorted(next(iter(T["models"].values()))["by_dataset"])
    out["tracks"][track] = T
    # ---- tables
    macro = track == "C1"
    def val(M, metric):
        if macro:                                   # pre-registered aggregate of C1: macro over the four datasets (no CI)
            vs = [d.get(metric) for d in M["by_dataset"].values() if d.get(metric) is not None]
            return sum(vs) / len(vs) if vs else None
        return M["overall"].get(metric)
    rows = ["| Mô hình | CS-WER | WER | CER | N-WER | Term recall | Span accuracy | Term acc. macro | Span CER |", "|" + "---|" * 9]
    for m in ORDER:
        if m in T["models"]: rows.append("| %s | " % NAMES[m] + " | ".join(vn(val(T["models"][m], k)) for k in METRICS) + " |")
    tables[track + "_main"] = "\n".join(rows)
    rows = ["| Mô hình | " + " | ".join(d for d in T["datasets"]) + " |", "|" + "---|" * (1 + len(T["datasets"]))]
    for m in ORDER:
        if m in T["models"]: rows.append("| %s | " % NAMES[m] + " | ".join(vn(T["models"][m]["by_dataset"][d].get("cs_wer")) + ci(T["models"][m]["by_dataset"][d].get("cs_wer_ci95")) for d in T["datasets"]) + " |")
    tables[track + "_domains_cswer"] = "\n".join(rows)
    def paired_row(label, P):
        g = {p["metric"]: p for p in P["overall"]}
        return "| %s | " % label + " | ".join(sg(g[k]["delta"]) + ci(g[k]["ci95"]) if k in g else "–" for k in ("cs_wer", "wer", "cer")) + " |"
    rows = ["| So sánh (A − B) | Δ CS-WER [CI 95%] | Δ WER [CI 95%] | Δ CER [CI 95%] |", "|---|---|---|---|"]
    for m in ORDER[1:]:
        if m in T["models"]: rows.append(paired_row("%s − A0" % NAMES[m], T["models"][m]["paired_vs_A0"]))
    for n, P in T["pairs"].items():
        a, b = n.split("__minus__"); rows.append(paired_row("%s − %s" % (NAMES[a], NAMES[b]), P))
    tables[track + "_paired"] = "\n".join(rows)
json.dump(out, open(os.path.join(RES, "benchmark_metrics.json"), "w"), ensure_ascii=False, indent=1)
json.dump(tables, open(os.path.join(RES, "benchmark_tables.json"), "w"), ensure_ascii=False, indent=1)
for k, v in tables.items(): print("\n###", k, "\n" + v)
for t, T in out["tracks"].items():
    if "interaction_2x2_EXPLORATORY" in T: print(t, "interaction (exploratory):", T["interaction_2x2_EXPLORATORY"])
