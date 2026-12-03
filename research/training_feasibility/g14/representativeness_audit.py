#!/usr/bin/env python3
"""G1.4 step 2: is the strict clean-row-group pool (A) representative of the full eligible train/validation pool (F)? LOCAL METADATA ONLY (no network, no audio, no benchmark).
internal_test is used ONLY as video/channel/group identifiers (isolation). usage: representativeness_audit.py OUT_DIR"""
import bisect, collections, csv, gzip, hashlib, json, math, os, random, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(REPO, "audio_pipeline", "src"))
from prep_v2 import membership as MB

BINS = ((0, 4, "<4s"), (4, 8, "4-8s"), (8, 12, "8-12s"), (12, 1e9, ">=12s"))
def dbin(d): return next(n for lo, hi, n in BINS if lo <= d < hi)
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()

def load():
    mp = os.path.join(REPO, "audio_pipeline/outputs/prep_v2_run1/stages/manifest/master_manifest.jsonl.gz")
    rows = [json.loads(l) for l in gzip.open(mp, "rt")]
    pol = json.load(open(os.path.join(REPO, "audio_pipeline/dist/g13v5-pilot-bundle/exp1_p2_v1_policy.json")))
    ex = MB.apply_policy(rows, pol); MB.check_counts(ex)
    tp = os.path.join(REPO, "audio_pipeline/dist/g13v5-pilot-bundle/hf_metadata_evidence/row_group_table.csv")
    tab = {(t["unit"], int(t["row_group"])): int(t["rows"]) for t in csv.DictReader(open(tp))}
    bounds, off = [], 0
    for u in sorted({k[0] for k in tab}):
        for g in sorted(g for uu, g in tab if uu == u): bounds.append((off, u, g)); off += tab[(u, g)]
    assert off == len(rows)
    starts = [b[0] for b in bounds]
    def rg(r):
        b = bounds[bisect.bisect_right(starts, int(r["source_row_locator"].split("#")[1])) - 1]; return (b[1], b[2])
    rgof = {r["sample_id"]: rg(r) for r in rows}
    mixed = {rgof[r["sample_id"]] for r in rows if r["split"] == "internal_test"}
    clean = set(tab) - mixed
    return rows, MB.select_for_materialization(ex), rgof, clean, {"master_manifest_sha256": sha(mp), "row_group_table_sha256": sha(tp), "row_groups": len(tab), "clean_row_groups": len(clean)}

def feats(r):
    words = len((r["normalized_text"] or "").split()); kw = len(r["normalized_target_words"] or []); en = len(r["detected_english_words"] or [])
    return {"duration_sec": r["duration_sec"], "words": words, "chars": len(r["normalized_text"] or ""), "words_per_sec": words / r["duration_sec"], "kw_per_sample": kw,
            "en_words_per_sample": en, "en_density": en / words if words else 0.0, "has_2plus_en": float(en >= 2), "has_en_phrase": float(any(s["n_tokens"] >= 2 for s in (r["detected_english_spans"] or []))),
            "has_number": float(bool(r["contains_number"]))}

def summ(v):
    v = sorted(v); n = len(v); q = lambda p: v[min(n - 1, int(round(p * (n - 1))))]
    return {"mean": st.fmean(v), "p10": q(.1), "median": q(.5), "p90": q(.9), "sd": st.pstdev(v)}

def smd(a, f):
    s = math.sqrt((st.pvariance(a) + st.pvariance(f)) / 2); return (st.fmean(a) - st.fmean(f)) / s if s else 0.0

def kwc(rs): return collections.Counter(w for r in rs for w in (r["normalized_target_words"] or []))

def jsd(a, f):
    na, nf = sum(a.values()), sum(f.values()); out = 0.0
    for k in set(a) | set(f):
        p, q = a[k] / na, f[k] / nf; m = (p + q) / 2
        if p: out += .5 * p * math.log2(p / m)
        if q: out += .5 * q * math.log2(q / m)
    return out

def keyword_block(A, F):
    ca, cf = kwc(A), kwc(F); occ = sum(cf.values())
    bands = (("1", 1, 1), ("2-4", 2, 4), ("5-9", 5, 9), ("10-19", 10, 19), ("20+", 20, 10 ** 9))
    by_band = {}
    for n, lo, hi in bands:
        ty = [k for k, c in cf.items() if lo <= c <= hi]; by_band[n] = {"types_in_F": len(ty), "types_present_in_A": sum(1 for k in ty if ca[k]), "fraction": (sum(1 for k in ty if ca[k]) / len(ty)) if ty else None}
    return {"occurrences_F": occ, "occurrences_A": sum(ca.values()), "types_F": len(cf), "types_A": len(ca), "type_coverage": len(ca) / len(cf),
            "F_occurrences_whose_type_is_in_A": sum(c for k, c in cf.items() if ca[k]) / occ, "by_full_pool_frequency_band": by_band,
            "A_types_with_at_least": {str(t): sum(1 for c in ca.values() if c >= t) for t in (1, 3, 5, 10, 20)}, "F_types_with_at_least": {str(t): sum(1 for c in cf.values() if c >= t) for t in (1, 3, 5, 10, 20)},
            "jensen_shannon_bits": jsd(ca, cf),
            "top20_F_types_missing_in_A": [[k, c] for k, c in cf.most_common() if not ca[k]][:20],
            "most_underrepresented_frequent_types": sorted(([k, c, ca[k], round((ca[k] / sum(ca.values())) / (c / occ), 3)] for k, c in cf.items() if c >= 10), key=lambda x: x[3])[:15]}

def cluster_block(A, F):
    out = {}
    for key in ("youtube_id", "channel_id", "group_id"):
        a = collections.Counter(); f = collections.Counter()
        for c, rs in ((a, A), (f, F)):
            for r in rs: c[r[key] or "(missing)"] += r["duration_sec"]
        def prof(c):
            tot = sum(c.values()); sh = [v / tot for v in c.values()]; return {"n": len(c), "top1_share": max(sh), "top10_share": sum(sorted(sh, reverse=True)[:10]), "effective_n_inverse_simpson": 1 / sum(s * s for s in sh)}
        out[key] = {"A": prof(a), "F": prof(f)}
    return out

def categorical(A, F, key):
    ca, cf = collections.Counter(key(r) for r in A), collections.Counter(key(r) for r in F)
    return {str(k): {"A_n": ca[k], "A_share": ca[k] / len(A), "F_n": cf[k], "F_share": cf[k] / len(F),
                     "smd": (ca[k] / len(A) - cf[k] / len(F)) / math.sqrt(max(1e-12, ((ca[k] / len(A)) * (1 - ca[k] / len(A)) + (cf[k] / len(F)) * (1 - cf[k] / len(F))) / 2))} for k in sorted(cf, key=str)}

def cluster_null(F, n_target, stats_fn, draws=500, seed=0):
    groups = collections.defaultdict(list)
    for r in F: groups[r["group_id"]].append(r)
    keys = sorted(groups, key=str); rnd = random.Random(seed); vals = collections.defaultdict(list)
    for _ in range(draws):
        order = keys[:]; rnd.shuffle(order); sel = []
        for k in order:
            if len(sel) >= n_target: break
            sel += groups[k]
        for k, v in stats_fn(sel).items(): vals[k].append(v)
    return vals

def main(out_dir):
    rules = json.load(open(os.path.join(HERE, "representativeness_rules.json")))
    rows, elig, rgof, clean, inputs = load()
    rep = {"schema": "g14.representativeness/1", "rules_sha256": sha(os.path.join(HERE, "representativeness_rules.json")), "inputs": inputs, "splits": {}}
    pools = {}
    for sp in ("train", "validation"):
        F = [r for r in elig if r["split"] == sp]; A = [r for r in F if rgof[r["sample_id"]] in clean]; pools[sp] = (A, F)
        fa, ff = [feats(r) for r in A], [feats(r) for r in F]
        cache = {r["sample_id"]: feats(r) for r in F}; cf = kwc(F); occF = sum(cf.values())
        def stats(sel, cache=cache, cf=cf, occF=occF):
            ca = kwc(sel); d = {k: st.fmean(cache[r["sample_id"]][k] for r in sel) for k in next(iter(cache.values()))}
            d["kw_type_coverage"] = len(ca) / len(cf); d["kw_occurrence_reach"] = sum(c for k, c in cf.items() if ca[k]) / occF; d["kw_jsd_bits"] = jsd(ca, cf)
            return d
        obs = stats(A); null = cluster_null(F, len(A), stats)
        metrics = {}
        for k in obs:
            v = sorted(null[k]); lo, hi = v[int(.025 * (len(v) - 1))], v[int(math.ceil(.975 * (len(v) - 1)))]
            m = {"A": obs[k], "cluster_null_p2_5": lo, "cluster_null_median": v[len(v) // 2], "cluster_null_p97_5": hi, "outside_cluster_null": not (lo <= obs[k] <= hi)}
            if k in fa[0]:
                a, f = [x[k] for x in fa], [x[k] for x in ff]; m.update({"A_dist": summ(a), "F_dist": summ(f), "smd": smd(a, f), "smd_flag": abs(smd(a, f)) > 0.1})
            metrics[k] = m
        cats = {"duration_bin": categorical(A, F, lambda r: dbin(r["duration_sec"])), "label_source": categorical(A, F, lambda r: r["label_source"]),
                "overlap_class": categorical(A, F, lambda r: r["overlap_class"]), "keyword_annotation_confidence": categorical(A, F, lambda r: r["keyword_annotation_confidence_category"])}
        rep["splits"][sp] = {"samples": {"A": len(A), "F": len(F), "fraction": len(A) / len(F)}, "hours": {"A": sum(r["duration_sec"] for r in A) / 3600, "F": sum(r["duration_sec"] for r in F) / 3600},
                             "per_sample_metrics": metrics, "categorical": cats, "keywords": keyword_block(A, F), "clusters": cluster_block(A, F),
                             "smd_flags": [k for k, m in metrics.items() if m.get("smd_flag")] + ["%s=%s" % (c, k) for c, t in cats.items() for k, v in t.items() if abs(v["smd"]) > 0.1],
                             "outside_cluster_null": [k for k, m in metrics.items() if m["outside_cluster_null"]]}
    # keyword transfer between A-train and A-validation (descriptive)
    ta, va = kwc(pools["train"][0]), kwc(pools["validation"][0]); n = sum(va.values())
    rep["A_validation_keywords_vs_A_train"] = {"validation_occurrences": n, "seen_in_A_train_share": sum(c for k, c in va.items() if ta[k]) / n, "unseen_in_A_train_share": sum(c for k, c in va.items() if not ta[k]) / n,
                                               "seen_1_to_4_times_share": sum(c for k, c in va.items() if 1 <= ta[k] <= 4) / n, "seen_20plus_share": sum(c for k, c in va.items() if ta[k] >= 20) / n,
                                               "validation_types": len(va), "validation_types_unseen": sum(1 for k in va if not ta[k])}
    # isolation
    iso = {}
    test = [r for r in rows if r["split"] == "internal_test"]
    for key in ("youtube_id", "channel_id", "group_id"):
        s = lambda rs: {r[key] for r in rs if r[key]}
        tr, vl, te = s(pools["train"][0]), s(pools["validation"][0]), s(test)
        iso[key] = {"A_train_x_A_validation": len(tr & vl), "A_train_x_internal_test": len(tr & te), "A_validation_x_internal_test": len(vl & te),
                    "rows_missing_value": {"A_train": sum(not r[key] for r in pools["train"][0]), "A_validation": sum(not r[key] for r in pools["validation"][0]), "internal_test": sum(not r[key] for r in test)}}
    iso["transcript_dup_group_x_split"] = len({r["transcript_dup_group_id"] for r in pools["train"][0] if r["transcript_dup_group_id"]} & {r["transcript_dup_group_id"] for r in pools["validation"][0] if r["transcript_dup_group_id"]})
    rep["isolation"] = iso
    rep["topic_metadata"] = "NOT_AVAILABLE: the manifest has no topic/domain field; topic distribution is NOT assessed (video titles are not in the metadata)"
    # stop rules
    A_tr, F_tr = pools["train"]; t = rep["splits"]["train"]; stops = {}
    stops["STOP1_isolation"] = any(v for k in ("youtube_id", "channel_id", "group_id") for kk, v in iso[k].items() if kk != "rows_missing_value")
    missing = [(c, k) for c in ("duration_bin", "label_source", "overlap_class") for k, v in t["categorical"][c].items() if v["F_share"] >= 0.05 and v["A_n"] == 0]
    stops["STOP2_missing_stratum"] = bool(missing)
    stops["STOP3_keyword_reach"] = t["keywords"]["F_occurrences_whose_type_is_in_A"] < 0.5
    stops["STOP4_validation_signal"] = rep["splits"]["validation"]["keywords"]["occurrences_A"] < 1000
    rep["stop_rules"] = stops; rep["decision"] = "STOP_BEFORE_MATERIALIZATION" if any(stops.values()) else "NO_STOP_RULE_TRIGGERED"
    os.makedirs(out_dir, exist_ok=True)
    json.dump(rep, open(os.path.join(out_dir, "representativeness_report.json"), "w"), ensure_ascii=False, indent=1, sort_keys=True)
    ids = sorted((r["sample_id"], sp) for sp, (A, _) in pools.items() for r in A)
    with open(os.path.join(out_dir, "pool_A_ids.csv"), "w") as f: f.write("sample_id,split\n" + "".join("%s,%s\n" % x for x in ids))
    return rep

if __name__ == "__main__":
    r = main(sys.argv[1]); print(r["decision"], r["stop_rules"])
