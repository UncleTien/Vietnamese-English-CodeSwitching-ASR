#!/usr/bin/env python3
"""G2 local scoring. All numbers are against MACHINE-GENERATED references (validation) or the published FLEURS transcription. Same normaliser (prep_v2.textnorm) on both sides. Metrics are those listed in g2_acceptance_criteria.json.
Reuses the unit-tested alignment (scripts/efp_reference.align) and the approved keyword matcher (g14/keyword_policy_reference). usage: g2_score.py EVIDENCE_DIR OUT_DIR"""
import bisect, collections, csv, glob, gzip, hashlib, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TF = os.path.dirname(HERE); REPO = os.path.dirname(os.path.dirname(TF))
for p in (os.path.join(REPO, "audio_pipeline", "src"), os.path.join(TF, "scripts"), os.path.join(TF, "g14")): sys.path.insert(0, p)
from prep_v2 import textnorm
from efp_reference import align
from keyword_policy_reference import count_strict, count_normalized, recall_counts

NCFG = json.load(open(os.path.join(REPO, "audio_pipeline/config/prep_v2.json")))["stages"]["normalize"]
BANDS = ((0, 0, "0"), (1, 4, "1-4"), (5, 19, "5-19"), (20, 10 ** 9, ">=20"))
SUFFIXES = ("S", "ES", "D", "ED", "ING", "R", "ER", "LY")

def norm(t): return textnorm.normalize(t or "", NCFG)["normalized_text"].split()

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

def utt_errors(ref, hyp):
    ops = align(ref, hyp); c = collections.Counter(o for o, _, _ in ops)
    cr, ch = "".join(ref), "".join(hyp)
    return {"S": c["S"], "D": c["D"], "I": c["I"], "N": len(ref), "cerr": lev(cr, ch), "cN": len(cr), "ops": ops}

def rate(rows, num="we", den="N", weight=None):
    w = (lambda r: r[weight]) if weight else (lambda r: 1.0)
    n = sum(w(r) * r[num] for r in rows); d = sum(w(r) * r[den] for r in rows)
    return n / d if d else None

def boot(rows, num, den, cluster, B=2000, seed=0):
    """percentile 95% interval, resampling whole clusters."""
    g = collections.defaultdict(lambda: [0.0, 0.0])
    for r in rows: g[r[cluster]][0] += r[num]; g[r[cluster]][1] += r[den]
    keys = sorted(g, key=str); rnd = random.Random(seed); vals = []
    for _ in range(B):
        n = d = 0.0
        for _k in range(len(keys)):
            a, b = g[keys[rnd.randrange(len(keys))]]; n += a; d += b
        if d: vals.append(n / d)
    vals.sort()
    return [vals[int(.025 * (len(vals) - 1))], vals[int(.975 * (len(vals) - 1))]] if vals else None

def summarise(rows, cluster):
    r = {"utterances": len(rows), "ref_words": sum(x["N"] for x in rows), "S": sum(x["S"] for x in rows), "D": sum(x["D"] for x in rows), "I": sum(x["I"] for x in rows), "wer": rate(rows), "cer": rate(rows, "cerr", "cN"), "ref_chars": sum(x["cN"] for x in rows)}
    if len({x[cluster] for x in rows}) > 1: r["wer_ci95"] = boot(rows, "we", "N", cluster); r["cer_ci95"] = boot(rows, "cerr", "cN", cluster)
    return r

def occurrences(tokens, kw, joined=False):
    """start/end token indices of non-overlapping strict occurrences."""
    k = kw.split(); i = 0; out = []
    while k and i + len(k) <= len(tokens):
        if tokens[i:i + len(k)] == k: out.append((i, i + len(k))); i += len(k)
        else: i += 1
    return out

def miss_category(ref, hyp, ops, span, kw):
    """what happened to ONE reference keyword occurrence that the hypothesis did not reproduce strictly."""
    if count_normalized(hyp, kw) > count_strict(hyp, kw): return "spacing_only (normalized match)"
    base = kw.replace(" ", "")
    for t in hyp:
        a, b = sorted((t, base), key=len)
        if a != b and len(a) >= 3 and b.startswith(a) and b[len(a):] in SUFFIXES: return "inflection_or_suffix"
    inside = False; got = []
    for op, i, j in ops:
        if i is not None:
            inside = span[0] <= i < span[1]
            if inside and j is not None: got.append(hyp[j])
        elif inside and j is not None: got.append(hyp[j])
    if not got: return "deleted"
    if any(not t.isascii() for t in got): return "replaced_by_vietnamese_with_diacritics"
    return "replaced_by_ascii_tokens (another English word or undiacritised Vietnamese: ambiguous)"

def load_context():
    ids = dict(l.strip().split(",") for l in list(open(os.path.join(TF, "g14/representativeness/pool_A_ids.csv")))[1:])
    E = sorted(glob.glob(os.path.join(TF, "reports/kaggle_runs/g14-materialize-run2/extracted_*")))[-1]
    excluded = {r["sample_id"] for r in (json.loads(l) for l in open(os.path.join(E, "audio_provenance/ledger.jsonl"))) if r["clipping_fraction"] >= 0.01}
    M = {}
    for l in gzip.open(os.path.join(REPO, "audio_pipeline/outputs/prep_v2_run1/stages/manifest/master_manifest.jsonl.gz"), "rt"):
        r = json.loads(l)
        if r["sample_id"] in ids and r["sample_id"] not in excluded: r["_split"] = ids[r["sample_id"]]; M[r["sample_id"]] = r
    dup = [m for m in json.load(open(os.path.join(E, "duplicates_report.json")))["near"]["matches"]]
    dis = json.load(open(os.path.join(TF, "g14/transcript/label_disagreement.json")))
    return M, dup, dis

def clusters(ids, pairs):
    par = {s: s for s in ids}
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for m in pairs:
        if m["a"] in par and m["b"] in par: par[f(m["a"])] = f(m["b"])
    c = collections.defaultdict(list)
    for s in ids: c[f(s)].append(s)
    return c

def score_validation(hyps, M, dup, dis):
    val = {s: r for s, r in M.items() if r["_split"] == "validation"}; train = [r for r in M.values() if r["_split"] == "train"]
    assert set(hyps) == set(val), "hypotheses do not cover exactly the 1,436 validation utterances"
    refs = {s: r["normalized_text"].split() for s, r in val.items()}
    assert all(norm(r["normalized_text"]) == refs[s] for s, r in val.items()), "normaliser is not idempotent on the references"
    H = {s: norm(hyps[s]) for s in val}
    rows = []
    for s in sorted(val):
        e = utt_errors(refs[s], H[s]); e.update(id=s, we=e["S"] + e["D"] + e["I"], channel=val[s]["channel_id"], label_source=val[s]["label_source"], overlap=val[s]["overlap_class"],
                                                  has_missing_kw=any(count_strict(refs[s], k) == 0 for k in val[s]["normalized_target_words"]), disagreement=dis.get(s, 0.0)); rows.append(e)
    out = {"overall": summarise(rows, "channel"), "empty_hypotheses": sum(not H[s] for s in val)}
    # ---------------- keyword recall (policy v1)
    train_text = [" %s " % r["normalized_text"] for r in train]; types = {k for r in val.values() for k in r["normalized_target_words"]}
    freq = {k: sum(count_strict(t.split(), k) for t in train_text if (" %s " % k) in t) for k in types}
    kw = {}; per_kw = []; cats = collections.Counter(); confusion = collections.Counter(); excl_hyp = collections.Counter()
    for name, f in (("strict", count_strict), ("normalized", count_normalized)):
        agg = []
        for s in sorted(val):
            labels = val[s]["normalized_target_words"]
            for k, m in collections.Counter(labels).items():
                d = min(m, f(refs[s], k)); h = min(d, f(H[s], k)); agg.append({"id": s, "kw": k, "den": d, "hit": h, "exc": m - d, "channel": val[s]["channel_id"], "freq": freq[k]})
        def block(a):
            den = sum(x["den"] for x in a); hit = sum(x["hit"] for x in a)
            r = {"hits": hit, "denominator": den, "recall": hit / den if den else None}
            if len({x["channel"] for x in a if x["den"]}) > 1: r["ci95"] = boot(a, "hit", "den", "channel")
            return r
        kw[name] = {**block(agg), "excluded_occurrences": sum(x["exc"] for x in agg), "labelled_occurrences": sum(x["den"] + x["exc"] for x in agg),
                    "by_train_frequency": {n: block([x for x in agg if lo <= x["freq"] <= hi]) for lo, hi, n in BANDS}, "seen_in_train": block([x for x in agg if x["freq"] > 0]), "unseen_in_train": block([x for x in agg if x["freq"] == 0]),
                    "by_label_source": {ls: block([x for x in agg if val[x["id"]]["label_source"] == ls]) for ls in sorted({r["label_source"] for r in val.values()})}}
        if name == "strict": per_kw = agg
    # ---------------- English error analysis on the strict misses
    ops_of = {r["id"]: r["ops"] for r in rows}
    for x in per_kw:
        if not x["den"] or x["hit"] >= x["den"]: continue
        s, k = x["id"], x["kw"]; occ = occurrences(refs[s], k)
        # choose the occurrences that the alignment did not match completely
        matched = {i for o, i, _ in ops_of[s] if o == "="}; bad = [sp for sp in occ if not all(i in matched for i in range(*sp))] or occ
        for sp in bad[:x["den"] - x["hit"]]:
            c = miss_category(refs[s], H[s], ops_of[s], sp, k); cats[c] += 1
            got = [H[s][j] for o, i, j in ops_of[s] if i is not None and sp[0] <= i < sp[1] and j is not None]; confusion["%s -> %s" % (k, " ".join(got) or "∅")] += 1
    # excluded (label absent from the reference): does the hypothesis contain the labelled keyword?  indicator of a possibly wrong reference OR of a wrong label that the model reproduces
    for s in val:
        for k, m in collections.Counter(val[s]["normalized_target_words"]).items():
            miss = m - min(m, count_normalized(refs[s], k))
            if miss: excl_hyp["occurrences"] += miss; excl_hyp["hypothesis_contains_label"] += min(miss, count_normalized(H[s], k))
    out["keyword_recall"] = kw; out["english_keyword_error_analysis"] = {"strict_misses": sum(cats.values()), "categories": dict(cats.most_common()), "most_common_confusions": confusion.most_common(25), "method": "category from the word alignment; textual, not a listening judgement"}
    # ---------------- HEURISTIC English / non-English token diagnostic
    en = collections.Counter()
    for r in rows:
        s = r["id"]; flag = set()
        for sp in val[s]["detected_english_spans"]: flag.update(range(sp["token_start"], sp["token_end"]))
        for o, i, _ in r["ops"]:
            if i is None: continue
            g = "heuristic_english" if i in flag else "other"; en[g + "_ref_tokens"] += 1; en[g + "_correct"] += o == "="
    out["heuristic_token_diagnostic"] = {"label": "HEURISTIC (detected_english_spans is an unvalidated heuristic; insertions are not attributed). NOT English span recognition, NOT CS-WER.",
                                         **{g: {"ref_tokens": en[g + "_ref_tokens"], "correct": en[g + "_correct"], "token_accuracy": en[g + "_correct"] / en[g + "_ref_tokens"], "error_rate_S_plus_D": 1 - en[g + "_correct"] / en[g + "_ref_tokens"]} for g in ("heuristic_english", "other")}}
    # ---------------- near-duplicate sensitivity
    cl = clusters(sorted(val), dup); size = {s: len(v) for v in cl.values() for s in v}
    for r in rows: r["w"] = 1.0 / size[r["id"]]
    one = {min(v, key=lambda s: hashlib.sha256(s.encode()).hexdigest()) for v in cl.values()}
    out["near_duplicate_sensitivity"] = {"clusters_of_size_over_1": sum(len(v) > 1 for v in cl.values()), "samples_in_them": sum(len(v) for v in cl.values() if len(v) > 1), "wer_all": rate(rows), "wer_weight_1_over_k": rate(rows, weight="w"), "wer_one_per_cluster": rate([r for r in rows if r["id"] in one]), "one_per_cluster_utterances": len(one)}
    # leave-one-channel-out for the largest channels
    bych = collections.Counter()
    for r in rows: bych[r["channel"]] += r["N"]
    out["leave_one_channel_out_top5"] = [{"channel_share_of_ref_words": n / out["overall"]["ref_words"], "wer_without": rate([r for r in rows if r["channel"] != c]), "wer_of_channel": rate([r for r in rows if r["channel"] == c])} for c, n in bych.most_common(5)]
    w = sorted(rate([r for r in rows if r["channel"] == c]) for c in bych); out["per_channel_wer"] = {"channels": len(w), "min": w[0], "median": w[len(w) // 2], "max": w[-1]}
    # ---------------- reference-uncertainty indicators
    ds = sorted(r["disagreement"] for r in rows); t1, t2 = ds[len(ds) // 3], ds[2 * len(ds) // 3]
    alt = collections.Counter(); best_e = 0
    for r in rows:
        s = r["id"]; others = [norm(val[s].get(c)) for c in ("text_v5", "text_youtube", "text_gemini") if val[s].get(c) and str(val[s].get(c)).strip()]
        others = [o for o in others if o and o != refs[s]]
        base = r["we"]; e = [(sum(1 for o_, _, _ in align(o, H[s]) if o_ != "="), len(o)) for o in others]
        if others:
            alt["utterances_with_a_different_version"] += 1; alt["hypothesis_closer_to_another_version_than_to_reference"] += any(x < base for x, _ in e); alt["hypothesis_matches_another_version_exactly_but_not_reference"] += base > 0 and any(x == 0 for x, _ in e)
    out["reference_uncertainty_indicators"] = {"note": "INDICATORS ONLY. Other versions are also machine produced; agreement with them does not show who is right.",
        "wer_by_label_source": {k: {"utterances": sum(r["label_source"] == k for r in rows), "wer": rate([r for r in rows if r["label_source"] == k])} for k in sorted({r["label_source"] for r in rows})},
        "wer_utterances_with_a_labelled_keyword_absent_from_reference": {str(k): {"utterances": sum(r["has_missing_kw"] == k for r in rows), "wer": rate([r for r in rows if r["has_missing_kw"] == k])} for k in (True, False)},
        "wer_by_label_version_disagreement_tercile": {n: {"utterances": len(g), "wer": rate(g)} for n, g in (("low", [r for r in rows if r["disagreement"] <= t1]), ("mid", [r for r in rows if t1 < r["disagreement"] <= t2]), ("high", [r for r in rows if r["disagreement"] > t2]))},
        "excluded_keyword_occurrences": dict(excl_hyp), "alternative_version_agreement": dict(alt)}
    out["wer_by_overlap_class"] = {k: {"utterances": sum(r["overlap"] == k for r in rows), "wer": rate([r for r in rows if r["overlap"] == k])} for k in sorted({r["overlap"] for r in rows})}
    return out, rows, refs, H

def score_fleurs(hyps, refs_rows):
    R = {r["id"]: r for r in refs_rows if not (r["overlap_train_pcm"] or r["overlap_train_text"])}
    assert set(hyps) == set(R)
    rows = []
    for s in sorted(R):
        e = utt_errors(norm(R[s]["transcription"]), norm(hyps[s])); e.update(id=s, we=e["S"] + e["D"] + e["I"], sentence=R[s]["sentence_id"]); rows.append(e)
    out = summarise(rows, "sentence"); out["distinct_sentence_ids"] = len({r["sentence"] for r in rows}); out["interval_cluster"] = "sentence id"
    return out

def main(ev, out_dir):
    M, dup, dis = load_context(); os.makedirs(out_dir, exist_ok=True)
    jl = lambda n: [json.loads(l) for l in open(os.path.join(ev, n), encoding="utf-8")] if os.path.isfile(os.path.join(ev, n)) else None
    rep = {"schema": "g2.metrics/1", "reference_status": "validation references are MACHINE-GENERATED and not human verified", "validation": {}, "fleurs_vi_dev": {}}
    per = {}
    for cfg in ("greedy", "beam4"):
        H = jl("hyps_val_%s.jsonl" % cfg)
        if H is None: rep["validation"][cfg] = {"status": "NOT_EXECUTED"}; continue
        m, rows, refs, hyp = score_validation({r["id"]: r["text"] for r in H}, M, dup, dis); rep["validation"][cfg] = m; per[cfg] = (rows, refs, hyp)
    refs_f = jl("fleurs_vi_dev_refs.jsonl")
    for cfg in ("greedy", "beam4"):
        H = jl("hyps_fleurs_%s.jsonl" % cfg)
        rep["fleurs_vi_dev"][cfg] = score_fleurs({r["id"]: r["text"] for r in H}, refs_f) if H is not None and refs_f is not None else {"status": "NOT_MEASURABLE"}
    if refs_f is not None: rep["fleurs_vi_dev"]["overlap_with_dataset_v1_train"] = {"audio_pcm": sum(r["overlap_train_pcm"] for r in refs_f), "exact_normalised_text": sum(r["overlap_train_text"] for r in refs_f), "rows": len(refs_f), "genders": dict(collections.Counter(r["gender"] for r in refs_f))}
    if len(per) == 2:
        a = {r["id"]: r for r in per["greedy"][0]}; b = {r["id"]: r for r in per["beam4"][0]}
        d = [{"channel": a[s]["channel"], "diff": b[s]["we"] - a[s]["we"], "N": a[s]["N"]} for s in a]
        rep["validation"]["beam4_minus_greedy"] = {"wer_difference": sum(x["diff"] for x in d) / sum(x["N"] for x in d), "ci95_paired_by_channel": boot(d, "diff", "N", "channel"), "identical_hypotheses": sum(per["greedy"][2][s] == per["beam4"][2][s] for s in a)}
    rep["NOT_MEASURABLE"] = {"english_span_recognition_all_english_words": "no reliable token-level English annotation", "cs_wer": "no token-level language annotation", "efp_1000": "lexicon, Vietnamese syllable checker and frozen scorer normaliser missing"}
    json.dump(rep, open(os.path.join(out_dir, "g2_metrics.json"), "w"), ensure_ascii=False, indent=1)
    if "greedy" in per:
        rows, refs, hyp = per["greedy"]
        with open(os.path.join(out_dir, "g2_validation_per_utterance_greedy.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["id", "errors", "ref_words", "S", "D", "I", "label_source", "reference_machine_generated", "hypothesis"])
            for r in sorted(rows, key=lambda r: (-r["we"] / max(1, r["N"]), r["id"])): w.writerow([r["id"], r["we"], r["N"], r["S"], r["D"], r["I"], r["label_source"], " ".join(refs[r["id"]]), " ".join(hyp[r["id"]])])
    return rep

if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
