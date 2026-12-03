#!/usr/bin/env python3
"""Why is a labelled English keyword absent from the chosen transcript? (pool A; local metadata of OUR dataset only; no benchmark, no ASR, no LLM.)
Neither the transcript nor the keyword label is treated as ground truth: categories describe the TEXTUAL relationship only; only listening can decide who is right.
usage: keyword_analysis.py OUT_DIR"""
import collections, csv, gzip, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(REPO, "audio_pipeline", "src"))
from prep_v2 import textnorm, keywords as KW

CATS = ("1_NORMALIZATION_MISMATCH", "2_ANNOTATION_SURFACE_DIFFERS_FROM_LABEL", "3_SPELLING_OR_LEXICAL_VARIANT", "4_PRESENT_IN_ANOTHER_MACHINE_VERSION", "5_UNRESOLVED")
SUFFIXES = ("S", "ES", "D", "ED", "ING", "R", "ER", "LY")

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

def has_seq(text, kw): return (" %s " % kw) in (" %s " % text)

def joined_match(tokens, kw):
    """the keyword equals a run of consecutive tokens once spaces are removed (compound spacing only)."""
    target = kw.replace(" ", "")
    for i in range(len(tokens)):
        s = ""
        for j in range(i, len(tokens)):
            s += tokens[j]
            if s == target: return " ".join(tokens[i:j + 1])
            if len(s) >= len(target): break
    return None

def variant(tokens, kw):
    """closest run of 1..(n+1) tokens: inflection suffix difference, or character similarity >= 0.75 (both sides >= 3 letters). -> (kind, span) or None."""
    n = len(kw.split()); best = None; k = kw.replace(" ", "")
    for w in range(max(1, n - 1), n + 2):
        for i in range(len(tokens) - w + 1):
            span = " ".join(tokens[i:i + w]); s = span.replace(" ", "")
            if min(len(s), len(k)) < 3 or not s.isascii(): continue                     # Vietnamese syllables are never treated as spelling variants of an English word
            short, long_ = sorted((s, k), key=len)
            if long_.startswith(short) and long_[len(short):] in SUFFIXES: return ("inflection", span)
            sim = 1 - lev(s, k) / max(len(s), len(k))
            if sim >= 0.75 and (best is None or sim > best[0]): best = (sim, span)
    return ("similar_spelling", best[1]) if best else None

def categorise(transcript_norm, kw, surface_norm, others):
    """-> (category, evidence). `others` = {version: normalised text} of the OTHER machine-produced label versions."""
    tokens = transcript_norm.split()
    j = joined_match(tokens, kw)
    if j: return CATS[0], "spacing: '%s'" % j
    if surface_norm and surface_norm != kw and has_seq(transcript_norm, surface_norm): return CATS[1], "annotation surface '%s' is in the transcript" % surface_norm
    v = variant(tokens, kw)
    if v: return CATS[2], "%s: '%s'" % v
    found = sorted(n for n, t in others.items() if has_seq(t, kw))
    if found: return CATS[3], "present in: " + ", ".join(found)
    return CATS[4], ""

def main(out):
    ids = dict(l.strip().split(",") for l in list(open(os.path.join(HERE, "representativeness", "pool_A_ids.csv")))[1:])
    ncfg = json.load(open(os.path.join(REPO, "audio_pipeline/config/prep_v2.json")))["stages"]["normalize"]
    nz = lambda t: textnorm.normalize(t, ncfg)["normalized_text"] if t and str(t).strip() else ""
    snap = {}
    for l in gzip.open(os.path.join(REPO, "research/dataset_v2/outputs/cache/code_switch_OM_metadata_snapshot.jsonl.gz"), "rt"):
        r = json.loads(l)
        if r["id"] in ids: snap[r["id"]] = r
    M = {}
    for l in gzip.open(os.path.join(REPO, "audio_pipeline/outputs/prep_v2_run1/stages/manifest/master_manifest.jsonl.gz"), "rt"):
        r = json.loads(l)
        if r["sample_id"] in ids: M[r["sample_id"]] = r
    rows, total, per_split_total = [], 0, collections.Counter()
    for sid in sorted(ids):
        m = M[sid]; s = snap[m["original_sample_id"]]; t = m["normalized_text"]
        surf = {x.get("word"): x.get("surface") for x in (s.get("targets") or [])}
        others = {c: nz(s.get(c)) for c in ("text_v5", "text_youtube", "text_gemini") if s.get(c) and str(s.get(c)).strip()}
        for word, kw in zip(m["target_words"], m["normalized_target_words"]):
            total += 1; per_split_total[ids[sid]] += 1
            if has_seq(t, kw): continue
            sn = KW.norm_word(surf[word]) if surf.get(word) else ""
            cat, ev = categorise(t, kw, sn, others)
            rows.append({"sample_id": sid, "split": ids[sid], "keyword_label": word, "keyword_normalized": kw, "annotation_surface": surf.get(word) or "", "category": cat, "evidence": ev,
                         "also_present_in_another_version": "|".join(sorted(n for n, x in others.items() if has_seq(x, kw))), "label_source": m["label_source"], "keyword_match_status_in_manifest": m["keyword_match_status"], "transcript_normalized": t})
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "keyword_mismatches.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    by = collections.Counter(r["category"] for r in rows)
    rep = {"schema": "g14.keyword_mismatch/1", "keyword_occurrences": total, "absent_from_transcript": len(rows), "share_absent": len(rows) / total,
           "by_category": {c: {"n": by[c], "share_of_absent": by[c] / len(rows), "train": sum(r["category"] == c and r["split"] == "train" for r in rows), "validation": sum(r["category"] == c and r["split"] == "validation" for r in rows),
                               "also_in_another_version": sum(r["category"] == c and bool(r["also_present_in_another_version"]) for r in rows),
                               "examples": [[r["keyword_normalized"], r["evidence"]] for r in rows if r["category"] == c][:8]} for c in CATS},
           "by_split": {sp: {"occurrences": per_split_total[sp], "absent": sum(r["split"] == sp for r in rows)} for sp in ("train", "validation")},
           "absent_rate_by_label_source": {k: round(sum(r["label_source"] == k for r in rows) / n, 4) for k, n in collections.Counter(M[s]["label_source"] for s in ids for _ in M[s]["target_words"]).items()},
           "samples_affected": len({r["sample_id"] for r in rows}),
           "rules": "categories are assigned in order 1..5, first match wins; they describe text relations only; none establishes what was spoken",
           "not_used": ["benchmark data", "ASR output", "LLM"]}
    json.dump(rep, open(os.path.join(out, "keyword_mismatch_report.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))

if __name__ == "__main__": main(sys.argv[1])
