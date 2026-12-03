"""Compare LOCAL CPU hypotheses with the Kaggle GPU hypotheses of the same checkpoint, on text metrics and utterance by utterance. usage: portability_compare.py METRICS.json LOCAL_OUT_DIR OUT.json"""
import collections, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TF = os.path.dirname(HERE); REPO = os.path.dirname(os.path.dirname(TF))
for p in (os.path.join(TF, "g2"), os.path.join(REPO, "audio_pipeline", "g3_src")): sys.path.insert(0, p)
import g2_score as S
from g3 import metrics as M
MET = json.load(open(sys.argv[1])); L = sys.argv[2]; Mn, _, _ = S.load_context(); val = {s: r for s, r in Mn.items() if r["_split"] == "validation"}
G2 = sorted(glob.glob(os.path.join(TF, "reports/kaggle_runs/g2-baseline-run1/extracted_*")))[-1]
fref = {r["id"]: r for r in map(json.loads, open(os.path.join(G2, "fleurs_vi_dev_refs.jsonl")))}
jl = lambda p: {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
def kaggle(rid, split):
    if rid == "A0":
        d = next(os.path.join(REPO, r["evidence_dir"]) for r in MET["runs"].values() if r["run_id"].startswith("g3a-")); return jl(os.path.join(d, "smoke", "hyps_%s_A0.jsonl" % ("val" if split == "validation" else "fleurs")))
    return jl(os.path.join(REPO, MET["runs"][rid]["evidence_dir"], "runs", rid, "hyps_%s_final.jsonl" % ("val" if split == "validation" else "fleurs")))
def score(split, H):
    ids = sorted(H)
    refs = {i: (val[i]["normalized_text"] if split == "validation" else " ".join(S.norm(fref[i]["transcription"]))) for i in ids}
    hy = {i: " ".join(S.norm(H[i]["text"])) for i in ids}; lab = {i: (val[i]["normalized_target_words"] if split == "validation" else []) for i in ids}
    return M.quick_scores(refs, hy, lab), hy, refs
out = {}
for f in sorted(glob.glob(os.path.join(L, "*_validation.jsonl"))):
    tag = os.path.basename(f)[:-len("_validation.jsonl")]; rid = tag.replace("_batch1", ""); res = {"model": rid, "local_batching": "one utterance per batch" if tag.endswith("_batch1") else "same composition as the kernel"}
    for split in ("validation", "fleurs"):
        p = os.path.join(L, "%s_%s.jsonl" % (tag, split))
        if not os.path.isfile(p): continue
        a, b = kaggle(rid, split), jl(p); assert set(a) == set(b)
        qa, ha, refs = score(split, a); qb, hb, _ = score(split, b)
        diff_utts = [i for i in a if a[i]["tokens"] != b[i]["tokens"]]; word_diff = sum(M.lev(ha[i].split(), hb[i].split()) for i in diff_utts)
        keys = ("wer", "cer") + (("kw_strict_recall", "kw_strict_hits") if split == "validation" else ())
        res[split] = {"utterances": len(a), "identical_token_sequences": len(a) - len(diff_utts), "words_differing_between_the_two_outputs": word_diff, "ref_words": qa["ref_words"],
                      "kaggle": {k: qa[k] for k in keys}, "local_cpu": {k: qb[k] for k in keys}, "delta_local_minus_kaggle": {k: qb[k] - qa[k] for k in keys},
                      "utterances_where_local_has_fewer_word_errors": sum(M.lev(refs[i].split(), hb[i].split()) < M.lev(refs[i].split(), ha[i].split()) for i in diff_utts),
                      "utterances_where_local_has_more_word_errors": sum(M.lev(refs[i].split(), hb[i].split()) > M.lev(refs[i].split(), ha[i].split()) for i in diff_utts)}
    out[tag] = res
    v = res["validation"]; fl = res.get("fleurs", {})
    print("%-32s val identical %d/%d dWER %+.3f dKW %+.3f (%+d hits) | fleurs identical %s dWER %s" % (tag, v["identical_token_sequences"], v["utterances"], v["delta_local_minus_kaggle"]["wer"], v["delta_local_minus_kaggle"]["kw_strict_recall"], v["delta_local_minus_kaggle"]["kw_strict_hits"],
          fl.get("identical_token_sequences"), round(fl["delta_local_minus_kaggle"]["wer"], 3) if fl else None))
json.dump(out, open(sys.argv[3], "w"), indent=1)
