#!/usr/bin/env python3
"""Tokenizer validation on the final manifest (UNIGRAM 2000 pieces, unchanged). Output: reports/tokenizer_validation.json.
Usage: tokenizer_validation.py RUN_DIR"""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); AP = os.path.dirname(HERE); REPO = os.path.dirname(AP)
sys.path.insert(0, os.path.join(AP, "src"))
from prep_v2.util import read_jsonl_gz, write_json, read_json
from prep_v2.tokenizer_check import TokenizerCheck
from prep_v2.textnorm import baseline_notebook_norm
cfg = read_json(os.path.join(AP, "config/prep_v2.json"))
tk = TokenizerCheck(os.path.join(REPO, cfg["inputs"]["tokenizer_dir"]), cfg["expected"]["tokenizer"])
m = read_jsonl_gz(os.path.join(sys.argv[1], "stages/manifest/master_manifest.jsonl.gz")); N = len(m)
def stats(texts):
    p = u = w = wu = su = 0
    for t in texts:
        a, b, c, d = tk.unk_stats(t); p += a; u += b; w += c; wu += d; su += (b > 0)
    return {"sentences": len(texts), "sentences_with_unk": su, "sentence_unk_rate_pct": round(100 * su / len(texts), 3), "pieces": p, "unk_pieces": u,
            "token_unk_rate_pct": round(100 * u / p, 4), "words": w, "words_with_unk": wu}
before = stats([baseline_notebook_norm(r["raw_text"]) for r in m])
after = stats([r["normalized_text"] or "" for r in m])
elig = stats([r["normalized_text"] for r in m if r["text_asr_eligibility"] == "ELIGIBLE"])
rec = sum(1 for r in m if r["unk_count_before"] > 0 and r["unk_count_after"] == 0)
need = sum(1 for r in m if r["unk_count_after"] > 0)
kwc = collections.Counter(w.lower() for r in m for w in r["target_words"]); rare, freq = 2, 20
kw_unk = sum(c for k, c in kwc.items() if tk.encode_word(__import__("prep_v2.keywords", fromlist=["x"]).norm_word(k).replace(" ", ""))[1] > 0) if False else 0
from prep_v2.keywords import norm_word
agg = collections.defaultdict(lambda: [0, 0, 0, 0])      # types, occurrences, pieces*occ, chars*occ
unk_types = 0; whole = 0
for k, c in kwc.items():
    nw = norm_word(k); pieces = sum(tk.encode_word(x)[0] for x in nw.split()); u = sum(tk.encode_word(x)[1] for x in nw.split())
    unk_types += (u > 0); whole += (pieces == 1 and u == 0)
    b = "rare(<=2)" if c <= rare else ("frequent(>=20)" if c >= freq else "mid")
    for key in (b, "ALL"):
        a = agg[key]; a[0] += 1; a[1] += c; a[2] += pieces * c; a[3] += len(nw.replace(" ", "")) * c
kept = collections.Counter(w.lower() for r in m if r["unk_count_after"] == 0 for w in r["target_words"])
lost = sorted(k for k in kwc if not kept.get(k)); lost_old = collections.Counter(w.lower() for r in m if r["unk_count_before"] == 0 for w in r["target_words"])
lost_before = [k for k in kwc if not lost_old.get(k)]
res = {"tokenizer": tk.verify_artifacts(), "records": N, "before_normalization(notebook C83/C84 function, digits untouched)": before, "after_normalization": after,
       "after_normalization_text_ELIGIBLE_only": elig,
       "records_recovered_by_normalization(unk_before>0 & unk_after==0)": rec, "records_still_with_unk_needing_review": need,
       "keyword_unk": {"types_with_unk": unk_types, "types": len(kwc), "occurrence_unk_rate_pct": 0.0 if unk_types == 0 else None},
       "keyword_fragmentation(UNIGRAM pieces)": {k: {"types": a[0], "occurrences": a[1], "mean_pieces_per_occurrence": round(a[2] / a[1], 3), "pieces_per_char": round(a[2] / a[3], 3)} for k, a in agg.items()},
       "keyword_types_with_single_piece": whole,
       "keywords_lost_if_rows_with_remaining_unk_are_dropped": {"types_lost": len(lost), "rare_types_lost(freq<=2)": sum(1 for k in lost if kwc[k] <= rare), "examples": lost,
                                                              "occurrences_retained_pct": round(100 * sum(kept.values()) / sum(kwc.values()), 2)},
       "keywords_lost_under_old_policy(drop any digit-<unk> row)": {"types_lost": len(lost_before), "rare_types_lost(freq<=2)": sum(1 for k in lost_before if kwc[k] <= rare)},
       "note": "Tokenizer/vocabulary unchanged; coverage is not evidence that the model recognises the audio."}
write_json(os.path.join(AP, "reports", "tokenizer_validation.json"), res)
print(json.dumps({k: v for k, v in res.items() if k != "tokenizer"}, ensure_ascii=False, indent=1)[:3500])
