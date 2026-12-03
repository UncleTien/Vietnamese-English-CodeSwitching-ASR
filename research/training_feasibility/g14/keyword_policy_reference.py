#!/usr/bin/env python3
"""Reference definition of the APPROVED keyword policy v1 matching rules (strict and space-insensitive) and the denominators on the G1.4 export. Local metadata only; no audio, no benchmark, no model output.
Inputs are ALREADY normalised by prep_v2.textnorm (applied symmetrically to references, keywords and, later, hypotheses). usage: keyword_policy_reference.py"""
import glob, gzip, json, os, collections
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))

def count_strict(tokens, kw):
    """non-overlapping occurrences of the keyword as a contiguous whole-token sequence."""
    k = kw.split(); i = n = 0
    while k and i + len(k) <= len(tokens):
        if tokens[i:i + len(k)] == k: n += 1; i += len(k)
        else: i += 1
    return n

def count_normalized(tokens, kw):
    """non-overlapping runs of contiguous tokens whose concatenation equals the keyword with spaces removed (includes every strict match). No inflection, no fuzzy matching, no sub-token matching."""
    t = kw.replace(" ", ""); i = n = 0
    while t and i < len(tokens):
        s, j = "", i
        while j < len(tokens) and len(s) < len(t): s += tokens[j]; j += 1
        if s == t: n += 1; i = j
        else: i += 1
    return n

def recall_counts(ref_tokens, hyp_tokens, labels, counter):
    """per utterance: for each distinct keyword, denom = min(times labelled, occurrences in the reference); hits = min(denom, occurrences in the hypothesis). -> (hits, denom, excluded)."""
    hits = den = exc = 0
    for kw, m in collections.Counter(labels).items():
        d = min(m, counter(ref_tokens, kw)); den += d; exc += m - d; hits += min(d, counter(hyp_tokens, kw)) if hyp_tokens is not None else 0
    return hits, den, exc

def main():
    ids = dict(l.strip().split(",") for l in list(open(os.path.join(HERE, "representativeness", "pool_A_ids.csv")))[1:])
    E = sorted(glob.glob(os.path.join(REPO, "research/training_feasibility/reports/kaggle_runs/g14-materialize-run2/extracted_*")))[-1]
    excluded = {r["sample_id"] for r in (json.loads(l) for l in open(os.path.join(E, "audio_provenance", "ledger.jsonl"))) if r["clipping_fraction"] >= 0.01}
    out = {sp: collections.Counter() for sp in ("train", "validation")}
    for l in gzip.open(os.path.join(REPO, "audio_pipeline/outputs/prep_v2_run1/stages/manifest/master_manifest.jsonl.gz"), "rt"):
        r = json.loads(l); s = r["sample_id"]
        if s not in ids or s in excluded: continue
        toks = r["normalized_text"].split(); c = out[ids[s]]; c["utterances"] += 1; c["labelled_occurrences"] += len(r["normalized_target_words"])
        c["labelled_with_sequence_present_at_least_once_(G1.4_statistic)"] += sum(count_strict(toks, k) > 0 for k in r["normalized_target_words"])
        for name, f in (("strict", count_strict), ("normalized", count_normalized)):
            _, d, x = recall_counts(toks, None, r["normalized_target_words"], f); c[name + "_denominator"] += d; c[name + "_excluded"] += x
    assert out["train"]["utterances"] == 12597 and out["validation"]["utterances"] == 1436
    return {k: dict(v) for k, v in out.items()}

if __name__ == "__main__": print(json.dumps(main(), indent=1))
