#!/usr/bin/env python3
"""Task H helper: text-level facts relevant to M1 feasibility with CodeSwitch_OM only (no sampler/mining implemented)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I mode drops script dir
import collections, json, re, unicodedata
from common import *
from lang_heuristic import classify

rows = load_snapshot(); N = len(rows)
kwfreq = collections.Counter(w.lower() for r in rows for w in r["target_words"])
n_en = []; low_cs = 0; zero_en = 0; low_cs_one_target = 0
for r in rows:
    toks = re.split(r"\s+", unicodedata.normalize("NFC", r["text"]).strip())
    en = sum(1 for t in toks if classify(t) in ("acronym", "en_strong"))
    n_en.append(en)
    zero_en += (en == 0)
    low_cs += (en <= 1)
    low_cs_one_target += (en <= 1 and len(r["target_words"]) == 1)
dist = collections.Counter(min(e, 8) for e in n_en)
rare_utts = {t: sum(1 for r in rows if min(kwfreq[w.lower()] for w in r["target_words"]) <= t) for t in (2, 5, 10, 20)}
out = {"rows": N, "utterances_without_any_target_word": sum(1 for r in rows if not r["target_words"]),
       "heuristic_likely_english_token_count_per_utterance_distribution(0..8+)": {str(k): v for k, v in sorted(dist.items())},
       "utterances_with_zero_heuristic_english_tokens": zero_en, "utterances_with_<=1_heuristic_english_token": low_cs,
       "utterances_with_<=1_heuristic_english_token_and_exactly_1_target": low_cs_one_target,
       "note": "Even utterances with few heuristic English tokens contain >=1 labelled English target by construction; none is verified Vietnamese-only. "
               "Heuristic is text-level, misses transliteration/short ambiguous English words.",
       "utterances_whose_rarest_keyword_has_global_freq<=t": rare_utts,
       "keyword_global_frequency_max": max(kwfreq.values()), "keyword_types": len(kwfreq),
       "interpretation": "Per-keyword frequency is nearly flat (max %d): the dataset looks already capped/balanced on target_words (INFERRED; construction rule undocumented)." % max(kwfreq.values())}
write_json("m1_feasibility_stats.json", out)
print(json.dumps(out, ensure_ascii=False, indent=1))
