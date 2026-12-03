#!/usr/bin/env python3
"""The G3 heuristic English-token diagnostic (same grouping code as g3/english_breakdown.py) applied to G4 candidates. HEURISTIC spans are unvalidated: diagnostic only."""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); G4 = os.path.dirname(HERE); sys.path.insert(0, HERE)
import g4_eval as E
S, M = E.S, E.M
vocab = set(M.train_vocabulary([{"text": r["normalized_text"], "normalized_target_words": r["normalized_target_words"]} for r in E.TRAIN])); vtok = {t for k in vocab for t in k.split()}
train_tokens = {t for r in E.TRAIN for t in r["normalized_text"].split()}
groups = {}
for s, r in E.VAL.items():
    ref = r["normalized_text"].split(); g = ["rest"] * len(ref)
    for sp in r["detected_english_spans"]:
        for i in range(sp["token_start"], sp["token_end"]): g[i] = "other_english_in_train_kw_vocab" if ref[i] in vtok else ("other_english_outside_vocab_seen_in_train_text" if ref[i] in train_tokens else "english_never_in_train_text")
    for k in r["normalized_target_words"]:
        for a, b in S.occurrences(ref, k):
            for i in range(a, b): g[i] = "labelled_keyword"
    groups[s] = (ref, g)
def correct(path):
    hy = {r["id"]: r["text"] for r in E.jl(path)}; out = {}
    for s, (ref, g) in groups.items():
        ok = {i for o, i, _ in S.align(ref, S.norm(hy[s])) if o == "="}
        out[s] = [(x, i in ok) for i, x in enumerate(g)]
    return out
sel = json.load(open(os.path.join(G4, "results/g4_selection_after_E3.json")))["systems"]
paths = {"A0": E.g3_hyps("A0")[0], "g3b-C-u-s0": E.g3_hyps("g3b-C-u-s0")[0], "g3b-C-kbs-s0": E.g3_hyps("g3b-C-kbs-s0")[0]}
for k in ("interp-hi-a040", "interp-e3-a050"): paths[k] = os.path.join(G4, "results/hyps", k + "_validation.jsonl")
C = {k: correct(p) for k, p in paths.items()}; ref_rows = json.load(open(os.path.join(os.path.dirname(G4), "g3/english_breakdown.json")))
G = ["labelled_keyword", "other_english_in_train_kw_vocab", "other_english_outside_vocab_seen_in_train_text", "english_never_in_train_text", "rest"]; res = {}
for k, c in C.items():
    res[k] = {}
    for g in G:
        n = sum(x == g for s in c for x, _ in c[s]); ok = sum(o for s in c for x, o in c[s] if x == g); res[k][g] = {"tokens": n, "accuracy": round(100 * ok / n, 2), "correct": ok}
for k in ("A0", "g3b-C-u-s0", "g3b-C-kbs-s0"):
    for g in G: assert res[k][g]["accuracy"] == ref_rows[k][g]["accuracy"], ("differs from the G3 diagnostic", k, g)
paired = {}
for k in ("interp-hi-a040", "interp-e3-a050"):
    for base in ("A0", "g3b-C-u-s0"):
        rows = [{"c": E.VAL[s]["channel_id"], "d": sum(o for x, o in C[k][s] if x == "english_never_in_train_text") - sum(o for x, o in C[base][s] if x == "english_never_in_train_text"), "n": sum(x == "english_never_in_train_text" for x, _ in C[k][s])} for s in sorted(groups)]
        paired["%s_minus_%s" % (k, base)] = {"diff": 100 * sum(r["d"] for r in rows) / sum(r["n"] for r in rows), "ci95": [100 * v for v in S.boot(rows, "d", "n", "c")]}
json.dump({"label": "HEURISTIC diagnostic (unvalidated English spans)", "accuracy": res, "never_in_train_text_paired": paired}, open(os.path.join(G4, "results/g4_english_breakdown.json"), "w"), indent=1)
for k, v in res.items(): print(k, {g[:22]: (x["tokens"], x["accuracy"]) for g, x in v.items()})
for k, v in paired.items(): print(k, round(v["diff"], 2), [round(c, 2) for c in v["ci95"]])
