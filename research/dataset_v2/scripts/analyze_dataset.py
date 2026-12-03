#!/usr/bin/env python3
"""Tasks D1-D3: EDA of the current CodeSwitch_OM snapshot (metadata + transcripts only; no audio)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I mode drops script dir
import collections, json, math, random, re, statistics, unicodedata
from common import *
from lang_heuristic import classify, load_english_wordlist
from svgplot import bar_svg

rows = load_snapshot()
N = len(rows)
rng = random.Random(CFG["random_seed"])
EN = load_english_wordlist()

def q(vals, ps=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)):
    s = sorted(vals); n = len(s)
    return {f"p{int(p*100)}": round(s[min(int(p * n), n - 1)], 3) for p in ps}

# ---------------- D1 general ----------------
dur = [r["duration"] for r in rows]
tot_h = sum(dur) / 3600
vids = collections.Counter(r["youtube_id"] for r in rows)
VCH, chan_incons = video_channel_map(rows)
chans = collections.Counter(VCH.get(r["youtube_id"], "") for r in rows)
chans.pop("", None)
ls = collections.Counter(r["label_source"] for r in rows)
fields = ["id", "text", "target_words", "targets", "youtube_id", "youtube_url", "channel", "yt_start", "yt_end", "duration",
          "text_youtube", "text_v5", "text_gemini", "label_source"]
missing = {f: sum(1 for r in rows if r.get(f) in (None, "", [])) for f in fields}
def parse_id(i):
    try:
        v, a, b = i.rsplit("_", 2); return v, int(a), int(b)
    except Exception:
        return None
bad_id = id_vid_mismatch = id_time_mismatch = dur_mismatch = nonpos = 0
for r in rows:
    p = parse_id(r["id"])
    if not p: bad_id += 1; continue
    if p[0] != r["youtube_id"]: id_vid_mismatch += 1
    if abs(p[1] / 1000 - r["yt_start"]) > 0.01 or abs(p[2] / 1000 - r["yt_end"]) > 0.01: id_time_mismatch += 1
    if abs((p[2] - p[1]) / 1000 - r["duration"]) > 0.05: dur_mismatch += 1
    if r["duration"] <= 0: nonpos += 1
iq1, iq3 = sorted(dur)[N // 4], sorted(dur)[3 * N // 4]
lo_fence, hi_fence = iq1 - 1.5 * (iq3 - iq1), iq3 + 1.5 * (iq3 - iq1)
outside_doc = [r for r in rows if r["duration"] < 5 or r["duration"] > 15]
dup_id = N - len({r["id"] for r in rows})
dup_vd = N - len({(r["youtube_id"], round(r["duration"], 3)) for r in rows})
dup_text_exact = N - len({r["text"] for r in rows})
dup_text_norm = N - len({cmp_norm(r["text"]) for r in rows})
dup_groups = collections.Counter(cmp_norm(r["text"]) for r in rows)
top_dups = [(k, v) for k, v in dup_groups.most_common(15) if v > 1]
vid_sizes = sorted(vids.values(), reverse=True)
chan_sizes = sorted(chans.values(), reverse=True)
d1 = {
    "dataset_revision_note": "see dataset_version_report.json",
    "rows": N, "total_hours_from_metadata": round(tot_h, 3),
    "duration_sec": {"mean": round(statistics.mean(dur), 3), "median": round(statistics.median(dur), 3), "min": round(min(dur), 3),
                     "max": round(max(dur), 3), "stdev": round(statistics.pstdev(dur), 3), **q(dur)},
    "duration_outside_documented_5_15s": {"count": len(outside_doc), "pct": pct(len(outside_doc), N),
                                         "min": round(min(dur), 3), "max": round(max(dur), 3)},
    "duration_iqr_fences": [round(lo_fence, 3), round(hi_fence, 3)],
    "unique_youtube_id": len(vids), "unique_channel(non-empty, video-level map)": len(chans), "channel_metadata_issues": chan_incons,
    "segments_per_video": {"mean": round(N / len(vids), 2), "median": statistics.median(vid_sizes), "max": vid_sizes[0],
                           "top10_videos_share_pct": pct(sum(vid_sizes[:10]), N)},
    "segments_per_channel(video-level channel map)": {"max": chan_sizes[0], "top1_share_pct": pct(chan_sizes[0], N), "top10_share_pct": pct(sum(chan_sizes[:10]), N),
                             "top50_share_pct": pct(sum(chan_sizes[:50]), N), "channels_with_le_10_segments": sum(1 for v in chan_sizes if v <= 10)},
    "label_source": {k: {"n": v, "pct": pct(v, N)} for k, v in ls.most_common()},
    "missing_values_per_field": missing,
    "duplicates": {"id": dup_id, "youtube_id+duration": dup_vd, "exact_text_extra_rows": dup_text_exact,
                   "normalized_text_extra_rows": dup_text_norm, "top_duplicated_normalized_texts": top_dups},
    "invalid_records": {"unparseable_id": bad_id, "id_youtube_id_mismatch": id_vid_mismatch,
                        "id_time_vs_yt_start_end_mismatch(>10ms)": id_time_mismatch,
                        "id_span_vs_duration_mismatch(>50ms)": dur_mismatch, "nonpositive_duration": nonpos},
    "speaker_or_topic_metadata": "NOT AVAILABLE (no speaker/topic columns; do not infer from channel/video_id)",
    "top_channels": chans.most_common(25),
}
buckets = collections.Counter(min(int(d), 20) for d in dur)
bar_svg(f"{FIG}/duration_hist.svg", "Duration distribution (1-s bins; metadata)", [f"{k}-{k+1}s" if k < 20 else "20s+" for k in range(0, 21)],
        [buckets.get(k, 0) for k in range(0, 21)], "duration", "segments")
bar_svg(f"{FIG}/channel_concentration_top30.svg", "Segments per channel (top 30)", [c for c, _ in chans.most_common(30)],
        [v for _, v in chans.most_common(30)], "channel", "segments")
bar_svg(f"{FIG}/label_source.svg", "label_source distribution", [k for k, _ in ls.most_common()], [v for _, v in ls.most_common()], "", "segments", log=True)

# ---------------- D2 keywords ----------------
TW = [[w for w in (r["target_words"] or [])] for r in rows]
# targets[] vs target_words consistency
tw_vs_targets_mismatch = sum(1 for r in rows if [t["word"] for t in r["targets"]] != (r["target_words"] or []))
tw_vs_targets_len_mismatch = sum(1 for r in rows if len(r["targets"]) != len(r["target_words"] or []))

def in_tokens(word, toks_str):
    w = cmp_norm(word)
    if not w: return False
    return (" " + w + " ") in (" " + toks_str + " ")

kwstats = {}
cons = collections.Counter(); cons_by_ls = collections.defaultdict(collections.Counter)
absent_examples = []
surface_forms = collections.defaultdict(collections.Counter)
for r, tws in zip(rows, TW):
    ctext = cmp_norm(r["text"])
    ctxt = {f: cmp_norm(r[f]) for f in ("text_youtube", "text_v5", "text_gemini")}
    for t in r["targets"]:
        w = t["word"]; surface_forms[w.lower()][t["surface"]] += 1
    for w in tws:
        k = w.lower()
        s = kwstats.setdefault(k, {"occ": 0, "utts": set(), "vids": collections.Counter(), "chans": set(), "in_text": 0, "in_substr": 0, "ls": collections.Counter(), "orig_forms": collections.Counter()})
        s["occ"] += 1; s["utts"].add(r["id"]); s["vids"][r["youtube_id"]] += 1; s["chans"].add(r["channel"]); s["ls"][r["label_source"]] += 1
        s["orig_forms"][w] += 1
        surf = next((t["surface"] for t in r["targets"] if t["word"] == w), w)
        if in_tokens(w, ctext) or in_tokens(surf, ctext):
            status = "token_match_in_text"; s["in_text"] += 1
        elif cmp_norm(w) in ctext or cmp_norm(surf) in ctext:
            status = "substring_only"; s["in_substr"] += 1
        else:
            others = [f for f, v in ctxt.items() if in_tokens(w, v) or in_tokens(surf, v)]
            status = "absent_in_text_but_in_" + "+".join(others) if others else "absent_everywhere"
            if len(absent_examples) < 4000: absent_examples.append((r["id"], w, surf, r["label_source"], status, r["text"], r["text_youtube"]))
        cons[status.split("_in_")[0] if status.startswith("absent_in") else status] += 1
        cons_by_ls[r["label_source"]][status if not status.startswith("absent_in_text_but") else "absent_in_text_but_in_other_source"] += 1

total_occ = sum(s["occ"] for s in kwstats.values())
unique_kw = len(kwstats)
freq_sorted = sorted(kwstats.items(), key=lambda kv: -kv[1]["occ"])
rare_max, freq_min = CFG["rare_keyword_max_freq"], CFG["frequent_keyword_min_freq"]
def is_acr(k, s):
    return any(f.isupper() and len(f) >= 2 for f in s["orig_forms"]) or any(sf.isupper() and len(sf) >= 2 for sf in surface_forms[k])
kw_rows = []
for k, s in freq_sorted:
    top_vid_share = max(s["vids"].values()) / s["occ"]
    bucket = "rare" if s["occ"] <= rare_max else ("frequent" if s["occ"] >= freq_min else "mid")
    kw_rows.append([k, s["occ"], len(s["utts"]), len(s["vids"]), len(s["chans"]), round(top_vid_share, 3),
                    int(" " in k.strip()), int(is_acr(k, s)), len(k), bucket, s["in_text"], s["in_substr"], round(s["in_text"] / s["occ"], 3),
                    "|".join(f"{a}:{b}" for a, b in s["orig_forms"].most_common(3)), "|".join(f"{a}:{b}" for a, b in surface_forms[k].most_common(3))])
write_csv("keyword_frequency.csv", ["keyword_lower", "occurrences", "utterances", "videos", "channels", "top_video_share", "is_multiword", "acronym_flag",
                                    "n_chars", "bucket(rare<=%d,frequent>=%d)" % (rare_max, freq_min), "occ_token_match_in_text", "occ_substring_only", "token_match_rate",
                                    "label_forms_top3", "surface_forms_top3"], kw_rows)
occ_arr = [s["occ"] for _, s in freq_sorted]
cum = 0; cov = {}
for i, o in enumerate(occ_arr, 1):
    cum += o
    for p in (50, 80, 90, 95):
        if p not in cov and cum >= total_occ * p / 100: cov[p] = i
n_target_per_utt = collections.Counter(len(t) for t in TW)
word_counts = [len(tokens(r["text"])) for r in rows]
density = [len(tw) / max(wc, 1) for tw, wc in zip(TW, word_counts)]
hapax = sum(1 for o in occ_arr if o == 1)
multi_kw = [k for k, _ in freq_sorted if " " in k.strip()]
acr_kw = [k for k, s in freq_sorted if is_acr(k, s)]
case_var_kw = sum(1 for k, s in kwstats.items() if len(s["orig_forms"]) > 1)
surface_var_kw = sum(1 for k in kwstats if len(surface_forms[k]) > 1)
rare_kw = sum(1 for o in occ_arr if o <= rare_max); freq_kw = sum(1 for o in occ_arr if o >= freq_min)
rare_occ = sum(o for o in occ_arr if o <= rare_max)
rare_utts = len({u for k, s in kwstats.items() if s["occ"] <= rare_max for u in s["utts"]})
ls_kw = {l: len({k for k, s in kwstats.items() if s["ls"].get(l)}) for l in ls}
bins = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 10**9)]
freq_bins = {}
for lo, hi in bins:
    ks = [o for o in occ_arr if lo <= o <= hi]
    freq_bins[f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"] = {"keyword_types": len(ks), "occurrences": sum(ks), "occurrence_share_pct": pct(sum(ks), total_occ)}
hyph_kw = [k for k, _ in freq_sorted if "-" in k]
d2 = {
    "semantics_verified_from_dataset_card": {
        "target_words": "list of English target words in the sentence; `word` is a canonical form",
        "targets": "per word: word, surface (as aligned against YouTube caption; may differ from golden `text`), start/end (s in clip), align_score 0-1 from wav2vec2 forced alignment",
        "label_source": "provenance of golden `text` (agree_3 / merge_deepseek / merge_glm / gemini / youtube); NOT a keyword label, labels not human-reviewed per card",
        "all_keywords_match": "NOT present in the current revision (old manifest only); semantics INFERRED, see old-manifest check in dataset_version_report.json",
        "origin_of_target_words": "NOT DOCUMENTED on the card beyond 'English target words'; derivation procedure unknown (INFERRED: aligned against YouTube caption). Not gold.",
    },
    "utterances_with_keyword_label": sum(1 for t in TW if t), "utterances_without_keyword_label": sum(1 for t in TW if not t),
    "keyword_occurrences": total_occ, "unique_keywords_lowercased": unique_kw,
    "keywords_per_utterance": {str(k): v for k, v in sorted(n_target_per_utt.items())},
    "multi_keyword_utterances(>=2)": sum(v for k, v in n_target_per_utt.items() if k >= 2),
    "keyword_frequency_bins(types, occurrences)": freq_bins, "max_keyword_frequency": occ_arr[0],
    "hyphenated_keywords(single token with '-')": {"count": len(hyph_kw), "examples": hyph_kw[:12]},
    "hapax_keywords(freq=1)": hapax, "hapax_pct_of_vocab": pct(hapax, unique_kw),
    f"rare_keywords(freq<={rare_max})": rare_kw, "rare_pct_of_vocab": pct(rare_kw, unique_kw), "rare_occurrence_share_pct": pct(rare_occ, total_occ),
    "utterances_containing_a_rare_keyword": rare_utts,
    f"frequent_keywords(freq>={freq_min})": freq_kw,
    "keywords_to_cover_pct_of_occurrences": {f"{p}%": v for p, v in cov.items()},
    "top30_keywords": [(k, s["occ"]) for k, s in freq_sorted[:30]],
    "top30_cumulative_share_pct": pct(sum(s["occ"] for _, s in freq_sorted[:30]), total_occ),
    "multiword_keywords": {"count": len(multi_kw), "examples": multi_kw[:15]},
    "acronym_flagged_keywords": {"count": len(acr_kw), "examples": acr_kw[:25], "rule": "any label/surface form fully upper-case, len>=2"},
    "keywords_with_multiple_label_case_forms": case_var_kw, "keywords_with_multiple_surface_forms": surface_var_kw,
    "labelled_density_target_words_per_word(lower bound of CS density)": {"mean": round(statistics.mean(density), 4), "median": round(statistics.median(density), 4), **q(density)},
    "words_per_utterance": {"mean": round(statistics.mean(word_counts), 2), "median": statistics.median(word_counts), **q(word_counts)},
    "unique_keywords_per_label_source": ls_kw,
    "targets_array_vs_target_words": {"order_or_value_mismatch": tw_vs_targets_mismatch, "length_mismatch": tw_vs_targets_len_mismatch},
    "keyword_vs_golden_text_consistency(occurrence-level)": dict(cons),
    "keyword_vs_golden_text_consistency_by_label_source": {l: dict(c) for l, c in cons_by_ls.items()},
    "video_concentration": {"keywords_whose_top_video_has_>50pct_of_occurrences(freq>=3)": sum(1 for r in kw_rows if r[1] >= 3 and r[5] > 0.5)},
}
write_csv("keyword_label_absent_examples.csv", ["id", "word", "surface", "label_source", "status", "text", "text_youtube"], absent_examples[:1500])
rank_lab = [str(i) for i in range(1, 41)]
bar_svg(f"{FIG}/keyword_top40.svg", "Top-40 keyword occurrences", [k for k, _ in freq_sorted[:40]], occ_arr[:40], "keyword", "occurrences")
hist = collections.Counter(min(o, 30) for o in occ_arr)
bar_svg(f"{FIG}/keyword_freq_of_freq.svg", "Keyword long tail: number of keywords with frequency f (30 = 30+)", [str(i) if i < 30 else "30+" for i in range(1, 31)], [hist.get(i, 0) for i in range(1, 31)], "keyword frequency", "unique keywords", log=True)

# ---- heuristic English tagging vs labels ----
cls_total = collections.Counter(); strong_uncovered_utts = 0; strong_tokens_total = 0; strong_covered = 0
rows_missed = []; label_types = collections.Counter(); amb_in_dict = 0
target_token_sets = []
for r, tws in zip(rows, TW):
    covered = set()
    for t in r["targets"]:
        covered.update(tokens(t["word"])); covered.update(tokens(t["surface"]))
    for w in tws: covered.update(tokens(w))
    strong = []
    for tok in re.split(r"\s+", unicodedata.normalize("NFC", r["text"]).strip()):
        c = classify(tok); cls_total[c] += 1
        if c in ("acronym", "en_strong"):
            strong.append(cmp_norm(tok))
        if c == "ascii_ambig" and tok.lower().strip(".,!?\"'") in EN: amb_in_dict += 1
    strong = [s for s in strong if s]
    strong_tokens_total += len(strong)
    unc = [s for s in strong for s2 in [s] if not all(p in covered for p in s2.split())]
    strong_covered += len(strong) - len(unc)
    if unc: strong_uncovered_utts += 1; rows_missed.append((r["id"], r["label_source"], "|".join(unc), "|".join(tws), r["text"]))
    # type of the labelled keywords under heuristic
    for w in tws:
        label_types[classify(w if w.isupper() else w)] += 1
write_csv("heuristic_possible_unlabelled_english.csv", ["id", "label_source", "uncovered_likely_english_tokens", "target_words", "text"], rows_missed[:3000])
d2["heuristic_english_tagging(text-level only; rules in scripts/lang_heuristic.py)"] = {
    "token_class_counts_in_golden_text": dict(cls_total),
    "likely_english_tokens(acronym+en_strong)": strong_tokens_total,
    "of_which_covered_by_target_words_or_surface": strong_covered, "coverage_pct": pct(strong_covered, strong_tokens_total),
    "utterances_with_likely_english_token_not_in_target_words": strong_uncovered_utts, "pct_of_utterances": pct(strong_uncovered_utts, N),
    "ascii_ambiguous_tokens_that_are_in_web2_wordlist": amb_in_dict,
    "labelled_keywords_class_under_heuristic(lowercase words; acronym class not reliable here)": dict(label_types),
    "caveat": "The heuristic cannot see transliterated English (written in Vietnamese orthography), proper names or toneless Vietnamese. "
              "'Not covered' means UNLABELLED-BUT-LIKELY-ENGLISH or heuristic false positive; needs listening/reading review.",
}

# ---------------- D3 transcript quality ----------------
def nfc_bad(t): return unicodedata.normalize("NFC", t) != t
punct_re = re.compile(r"[.,!?;:\"“”‘’()\[\]…]")
from lang_heuristic import VI_LETTERS
allowed = set(VI_LETTERS) | set("abcdefghijklmnopqrstuvwxyz") | set("0123456789 ")
chars = collections.Counter(); odd_rows = 0
case_info = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
for r in rows:
    t = unicodedata.normalize("NFC", r["text"])
    odd = False
    for c in t:
        lc = c.lower()
        if lc not in allowed and not punct_re.match(c) and c not in "-'%/&+@#$*=<>_~|\\":
            chars[c] += 1; odd = True
    if odd: odd_rows += 1
by_ls_q = {}
for l in ls:
    sub = [r for r in rows if r["label_source"] == l]
    n = len(sub)
    by_ls_q[l] = {
        "n": n, "has_punctuation_pct": pct(sum(1 for r in sub if punct_re.search(r["text"])), n),
        "starts_upper_pct": pct(sum(1 for r in sub if r["text"][:1].isupper()), n),
        "ends_with_period_pct": pct(sum(1 for r in sub if r["text"].rstrip().endswith(".")), n),
        "contains_digit_pct": pct(sum(1 for r in sub if re.search(r"\d", r["text"])), n),
        "mean_words": round(statistics.mean(len(tokens(r["text"])) for r in sub), 2),
    }
whitespace = {"leading_trailing": sum(1 for r in rows if r["text"] != r["text"].strip()), "double_space": sum(1 for r in rows if "  " in r["text"]),
              "newline_or_tab": sum(1 for r in rows if re.search(r"[\n\t\r]", r["text"]))}
upper_tokens_en = collections.defaultdict(collections.Counter)
for r in rows:
    for tok in r["text"].split():
        if classify(tok) in ("en_strong", "acronym") or classify(tok) == "ascii_ambig":
            k = cmp_norm(tok)
            if k: upper_tokens_en[k][re.sub(r"^[^\w]+|[^\w]+$", "", unicodedata.normalize("NFC", tok))] += 1
case_inconsistent = [(k, dict(v)) for k, v in upper_tokens_en.items() if len({f for f in v if f.lower() != f or True} ) > 1 and len(v) > 1]
case_inconsistent.sort(key=lambda kv: -sum(kv[1].values()))
# spelling-variant groups by alnum-key (e.g. e-mail/email)
alnum = collections.defaultdict(collections.Counter)
for r in rows:
    for t in r["targets"]:
        alnum[re.sub(r"[^a-z0-9]", "", t["word"].lower())][t["word"]] += 1
spell_groups = [(k, dict(v)) for k, v in alnum.items() if len(v) > 1]
# edit distance between golden text and the three sources (token-level)
def wer(a, b):
    a, b = a.split(), b.split()
    if not a and not b: return 0.0
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1] / max(len(a), 1)
ls_src = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    g = cmp_norm(r["text"])
    for f in ("text_youtube", "text_v5", "text_gemini"):
        ls_src[r["label_source"]][f].append(wer(g, cmp_norm(r[f])) if r[f] else None)
src_rows = []
for l in ls:
    row = [l, ls[l]]
    for f in ("text_youtube", "text_v5", "text_gemini"):
        v = [x for x in ls_src[l][f] if x is not None]
        row += [len(v), round(statistics.mean(v), 4) if v else "", round(statistics.median(v), 4) if v else "", round(sum(1 for x in v if x == 0) / len(v), 4) if v else ""]
    # keyword-absent rate and mean align score
    sub = [r for r in rows if r["label_source"] == l]
    al = [t["align_score"] for r in sub for t in r["targets"]]
    row += [round(statistics.mean(al), 4), round(statistics.median(al), 4), round(sum(1 for a in al if a < 0.1) / len(al), 4)]
    src_rows.append(row)
write_csv("label_source_quality.csv", ["label_source", "n_utts"] + [f"{f}_{m}" for f in ("youtube", "v5", "gemini") for m in ("n", "meanWERvsGolden", "medianWER", "exact_norm_match_rate")] + ["mean_align_score", "median_align_score", "frac_align_lt_0.1"], src_rows)
al_all = [t["align_score"] for r in rows for t in r["targets"]]
bad_t = sum(1 for r in rows for t in r["targets"] if not (0 <= t["start"] < t["end"] <= r["duration"] + 0.05))
d3 = {
    "empty_text": sum(1 for r in rows if not r["text"].strip()),
    "non_NFC_text": sum(1 for r in rows if nfc_bad(r["text"])),
    "whitespace_issues": whitespace,
    "abnormal_char_utterances": odd_rows, "abnormal_char_top30": chars.most_common(30),
    "by_label_source": by_ls_q,
    "english_case_variants(ASCII tokens with >1 surface-case forms; top25)": case_inconsistent[:25], "english_case_variant_token_count": len(case_inconsistent),
    "keyword_spelling_variant_groups(key=alnum lowercase; e.g. e-mail vs email; top20)": spell_groups[:20], "keyword_spelling_variant_group_count": len(spell_groups),
    "targets_time_invalid(start>=end or beyond clip)": bad_t,
    "align_score": {"mean": round(statistics.mean(al_all), 4), "median": round(statistics.median(al_all), 4), **q(al_all), "frac_lt_0.1": round(sum(1 for a in al_all if a < 0.1) / len(al_all), 4)},
    "validation_levels": {"1_metadata": "VERIFIED here (counts, ids, durations)", "2_text_level": "VERIFIED here (unicode, whitespace, duplicates, agreement with other sources)",
                          "3_audio_technical": "NOT DONE for full data (only sampled clips in audio_reuse_check.json)", "4_audio_transcript_alignment": "NOT VERIFIED (only wav2vec2 align_score of the YouTube caption surface, provided by dataset)",
                          "5_human_english_span": "NOT VERIFIED (card: labels not listened to by humans)"},
}
# heuristic validity sample (for manual text-level review)
smp = rng.sample(range(N), 60)
chk = []
for i in smp:
    r = rows[i]
    chk.append([r["id"], r["label_source"], "|".join(r["target_words"]), " ".join(f"{t}/{classify(t)}" for t in r["text"].split() if classify(t) not in ("vi_diacritic",))[:300], r["text"]])
write_csv("heuristic_check_sample_60.csv", ["id", "label_source", "target_words", "non_vi_tokens/class", "text"], chk)

# QA sample proposal: stratify label_source x rarest-keyword bucket
def rarest_bucket(r):
    occs = [kwstats[w.lower()]["occ"] for w in r["target_words"] if w.lower() in kwstats]
    m = min(occs) if occs else 0
    return "rare" if m <= rare_max else ("frequent_only" if m >= freq_min else "mid")
strata = collections.defaultdict(list)
for i, r in enumerate(rows):
    strata[(r["label_source"], rarest_bucket(r))].append(i)
quota_ls = {"agree_3": 30, "merge_deepseek": 30, "merge_glm": 30, "gemini": 9, "youtube": 20}
qa = []; picked = set()
def add(i, stratum):
    if i in picked: return
    picked.add(i); r = rows[i]
    qa.append([r["id"], i, stratum, r["label_source"], rarest_bucket(r), r["channel"], round(r["duration"], 2), "|".join(r["target_words"]), r["text"]])
for (l, b), idxs in sorted(strata.items()):
    per = max(round(quota_ls.get(l, 10) / 3), 3) if l in ("agree_3", "merge_deepseek", "merge_glm") else quota_ls.get(l, 10) // 3 or 3
    for i in rng.sample(idxs, min(per, len(idxs))): add(i, f"A_source_x_rarest_keyword:{l}|{b}")
id2i = {r["id"]: i for i, r in enumerate(rows)}
absent_ids = sorted({a[0] for a in absent_examples})
extra = [("B_keyword_absent_from_golden_text", [id2i[x] for x in absent_ids], 25),
         ("C_low_forced_alignment(max align_score<0.05)", [i for i, r in enumerate(rows) if max(t["align_score"] for t in r["targets"]) < 0.05], 20),
         ("D_contains_digits(<unk> under train_norm)", [i for i, r in enumerate(rows) if re.search(r"\d", r["text"])], 15),
         ("E_multi_keyword_utterance", [i for i, r in enumerate(rows) if len(r["target_words"]) >= 2], 15),
         ("F_abnormal_characters", [i for i, r in enumerate(rows) if any(c in "{}ɪəɔːʌʊɑʃ" or ord(c) > 0x024F and not (0x1E00 <= ord(c) <= 0x1EFF) for c in r["text"])], 10)]
for name, idxs, k in extra:
    for i in rng.sample(idxs, min(k, len(idxs))): add(i, name)
write_csv("qa_sample_proposal.csv", ["id", "dataset_row_idx", "stratum", "label_source", "rarest_keyword_bucket", "channel", "duration", "target_words", "text"], qa)
d4 = {"qa_sample_proposal_rows": len(qa), "qa_rows_by_stratum_family": dict(collections.Counter(r[2].split(":")[0] for r in qa)), "extra_stratum_pool_sizes": {n: len(i) for n, i, _ in extra}, "strata_sizes": {f"{l}|{b}": len(v) for (l, b), v in sorted(strata.items())},
      "note": "Proposal only; sizes illustrative (not a statistical power calculation). Requires approval before any listening/annotation."}
write_json("dataset_quality_summary.json", {"snapshot_rows": N, "D1_general": d1, "D2_keywords": d2, "D3_transcript_quality": d3, "D3_qa_proposal": d4})
print("D1", json.dumps({k: d1[k] for k in ("rows", "total_hours_from_metadata", "unique_youtube_id", "unique_channel(non-empty, video-level map)")}))
print("D2", {k: d2[k] for k in ("utterances_with_keyword_label", "keyword_occurrences", "unique_keywords_lowercased")})
