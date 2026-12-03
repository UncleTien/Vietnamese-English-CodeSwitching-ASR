"""How does Vietnamese (FLEURS) degrade? Compares each final model with A0 on the same utterances. Textual diagnostic. usage: vi_forgetting.py METRICS.json"""
import collections, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TF = os.path.dirname(HERE); REPO = os.path.dirname(os.path.dirname(TF))
for p in (os.path.join(TF, "g2"), os.path.join(REPO, "audio_pipeline", "g3_src")): sys.path.insert(0, p)
import g2_score as S
MET = json.load(open(sys.argv[1])); jl = lambda p: {r["id"]: r["text"] for r in map(json.loads, open(p))}
G2 = sorted(glob.glob(os.path.join(TF, "reports/kaggle_runs/g2-baseline-run1/extracted_*")))[-1]
refs = {r["id"]: S.norm(r["transcription"]) for r in map(json.loads, open(os.path.join(G2, "fleurs_vi_dev_refs.jsonl")))}
Mn, _, _ = S.load_context(); train_tok = collections.Counter(t for r in Mn.values() if r["_split"] == "train" for t in r["normalized_text"].split())
kw_tok = {t for r in Mn.values() if r["_split"] == "train" for k in r["normalized_target_words"] for t in k.split()}
def analyse(H):
    c = collections.Counter(); ex = collections.Counter()
    for i, ref in refs.items():
        h = S.norm(H[i])
        for o, a, b in S.align(ref, h):
            if o == "=": continue
            c["errors"] += 1
            if b is not None:
                t = h[b]; c["wrong_output_tokens"] += 1; c["wrong_output_ascii"] += t.isascii(); c["wrong_output_is_train_keyword_token"] += t in kw_tok
                if a is not None and t in kw_tok: ex["%s -> %s" % (ref[a], t)] += 1
    return c, ex
d = next(os.path.join(REPO, r["evidence_dir"]) for r in MET["runs"].values() if r["run_id"].startswith("g3a-"))
H0 = jl(os.path.join(d, "smoke", "hyps_fleurs_A0.jsonl")); out = {}
for rid in ["A0"] + sorted(k for k, v in MET["runs"].items() if v.get("final") and not k.startswith("g3a-")):
    H = H0 if rid == "A0" else jl(os.path.join(REPO, MET["runs"][rid]["evidence_dir"], "runs", rid, "hyps_fleurs_final.jsonl"))
    c, ex = analyse(H); out[rid] = dict(c, top_vi_to_train_keyword=ex.most_common(8), utterances_changed_vs_A0=sum(H[i] != H0[i] for i in refs))
    print(rid, dict(c), ex.most_common(6))
json.dump(out, open(os.path.join(HERE, "vi_forgetting.json"), "w"), ensure_ascii=False, indent=1)
