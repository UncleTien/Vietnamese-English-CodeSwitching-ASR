"""Does the gain go beyond the labelled keywords? Splits reference tokens of the validation set into (a) tokens inside a labelled keyword, (b) other HEURISTIC-English tokens whose type is in the train keyword vocabulary, (c) other heuristic-English tokens outside it, (d) all remaining tokens.
Token accuracy = reference token aligned as correct. HEURISTIC spans are unvalidated: diagnostic only. usage: english_breakdown.py METRICS.json"""
import json, os, sys, collections, glob
HERE = os.path.dirname(os.path.abspath(__file__)); TF = os.path.dirname(HERE); REPO = os.path.dirname(os.path.dirname(TF))
for p in (os.path.join(TF, "g2"), os.path.join(REPO, "audio_pipeline", "g3_src")): sys.path.insert(0, p)
import g2_score as S
from g3 import metrics as M
MET = json.load(open(sys.argv[1])); Mn, dup, dis = S.load_context(); val = {s: r for s, r in Mn.items() if r["_split"] == "validation"}; train = [r for r in Mn.values() if r["_split"] == "train"]
vocab = set(M.train_vocabulary([{"text": r["normalized_text"], "normalized_target_words": r["normalized_target_words"]} for r in train])); vtok = {t for k in vocab for t in k.split()}
train_tokens = {t for r in train for t in r["normalized_text"].split()}
groups = {}
for s, r in val.items():
    ref = r["normalized_text"].split(); g = ["rest"] * len(ref)
    for sp in r["detected_english_spans"]:
        for i in range(sp["token_start"], sp["token_end"]): g[i] = "other_english_in_train_kw_vocab" if ref[i] in vtok else ("other_english_outside_vocab_seen_in_train_text" if ref[i] in train_tokens else "english_never_in_train_text")
    for k in r["normalized_target_words"]:
        for a, b in S.occurrences(ref, k):
            for i in range(a, b): g[i] = "labelled_keyword"
    groups[s] = (ref, g)
def acc(hy):
    c = collections.Counter()
    for s, (ref, g) in groups.items():
        ops = S.align(ref, S.norm(hy[s])); ok = {i for o, i, _ in ops if o == "="}
        for i, x in enumerate(g): c[x, "n"] += 1; c[x, "ok"] += i in ok
    return {x: {"tokens": c[x, "n"], "accuracy": round(100 * c[x, "ok"] / c[x, "n"], 2)} for x in sorted({k for k, _ in c})}
jl = lambda p: {r["id"]: r["text"] for r in map(json.loads, open(p))}
out = {}
for rid in ["A0"] + sorted(k for k, v in MET["runs"].items() if v.get("final") and not k.startswith("g3a-")):
    if rid == "A0":
        d = next(os.path.join(REPO, r["evidence_dir"]) for r in MET["runs"].values() if r["run_id"].startswith("g3a-")); p = os.path.join(d, "smoke", "hyps_val_A0.jsonl")
    else: p = os.path.join(REPO, MET["runs"][rid]["evidence_dir"], "runs", rid, "hyps_val_final.jsonl")
    out[rid] = acc(jl(p))
json.dump(out, open(os.path.join(HERE, "english_breakdown.json"), "w"), indent=1)
for k, v in out.items(): print(k, {g: (x["tokens"], x["accuracy"]) for g, x in v.items()})
