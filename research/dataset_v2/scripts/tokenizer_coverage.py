#!/usr/bin/env python3
"""Task E: Gipformer1.5 SentencePiece tokenizer coverage on CodeSwitch_OM text (no model weights needed).
Tokenizer artifacts: outputs/tokenizer_artifacts (bpe.model, tokens.txt) from g-group-ai-lab/gipformer1.5-68M-rnnt @ dd9227dc...
Normalisation `train_norm` copies the notebook C83/C84 function exactly (NFC, upper, [^\\w\\s]->space, collapse ws).
Coverage != acoustic recognition ability."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I mode drops script dir
import collections, json, re, statistics, unicodedata
import sentencepiece as spm
from common import *
from svgplot import bar_svg

TOK = os.path.join(OUT, "tokenizer_artifacts")
sp = spm.SentencePieceProcessor(model_file=os.path.join(TOK, "bpe.model"))
UNK = sp.unk_id()
tokens_txt = [l.rstrip("\n").rsplit(" ", 1) for l in open(os.path.join(TOK, "tokens.txt"), encoding="utf-8")]
tok_match = all(i < sp.get_piece_size() and sp.id_to_piece(i) == t[0] and int(t[1]) == i for i, t in enumerate(tokens_txt)) and len(tokens_txt) == sp.get_piece_size()

def train_norm(t):                       # notebook C83/C84 (VERIFIED by source reading)
    t = unicodedata.normalize("NFC", str(t)).upper()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()
def score_norm(t):                       # notebook C29 scoring-style (lowercase, keep '-')
    t = unicodedata.normalize("NFKC", str(t)).casefold()
    t = re.sub(r"[^\w\s-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()
def raw_norm(t): return unicodedata.normalize("NFC", str(t)).strip()
NORMS = {"raw_NFC": raw_norm, "lower_scoring_style": score_norm, "train_norm(NFC+UPPER+nopunct)": train_norm}

rows = load_snapshot(); N = len(rows)
cache = {}
def enc_word(w):
    r = cache.get(w)
    if r is None:
        ids = sp.encode(w, out_type=int); r = (ids, sum(1 for i in ids if i == UNK)); cache[w] = r
    return r

res = {}
per_row_unk_train = []
for name, fn in NORMS.items():
    s_unk = 0; tok_total = 0; unk_total = 0; words_total = 0; unk_words = 0
    for r in rows:
        ws = fn(r["text"]).split()
        u_here = 0
        for w in ws:
            ids, u = enc_word(w)
            tok_total += len(ids); unk_total += u; u_here += u; words_total += 1; unk_words += (u > 0)
        s_unk += (u_here > 0)
        if name.startswith("train"): per_row_unk_train.append(u_here)
    res[name] = {"sentences": N, "sentences_with_unk": s_unk, "sentence_unk_rate_pct": pct(s_unk, N),
                 "words": words_total, "tokens": tok_total, "unk_tokens": unk_total, "token_unk_rate_pct": round(100 * unk_total / tok_total, 4),
                 "words_with_unk": unk_words, "word_unk_rate_pct": round(100 * unk_words / words_total, 4)}

# characters that produce <unk> under train_norm
chars = collections.Counter()
for r in rows:
    for c in sorted(set(train_norm(r["text"]))):
        if c != " " and UNK in sp.encode(c, out_type=int): chars[c] += 1
unk_chars_top = chars.most_common(30)

# keyword-level
kw = collections.defaultdict(lambda: {"occ": 0, "forms": collections.Counter()})
for r in rows:
    for w in r["target_words"]:
        kw[w.lower()]["occ"] += 1; kw[w.lower()]["forms"][w] += 1
    for t in r["targets"]:
        kw[t["word"].lower()]["forms"][t["surface"]] += 0 if t["surface"] in kw[t["word"].lower()]["forms"] else 1
rare_max, freq_min = CFG["rare_keyword_max_freq"], CFG["frequent_keyword_min_freq"]
def acr(k): return any(f.isupper() and len(f) >= 2 for f in kw[k]["forms"])
kw_rows = []; agg = collections.defaultdict(lambda: collections.Counter())
for k, s in sorted(kw.items(), key=lambda kv: -kv[1]["occ"]):
    w = train_norm(k)
    ids = sp.encode(w, out_type=int); pcs = sp.encode(w, out_type=str)
    unk = UNK in ids
    ch = len(w.replace(" ", "")); n = len(ids)
    b = "rare" if s["occ"] <= rare_max else ("frequent" if s["occ"] >= freq_min else "mid")
    frag = "whole_word_piece" if n == 1 and not unk else ("2-3_pieces" if n <= 3 else ("4-5_pieces" if n <= 5 else "6+_pieces"))
    if unk: frag = "contains_UNK"
    kw_rows.append([k, s["occ"], b, int(" " in k), int(acr(k)), ch, n, round(n / max(ch, 1), 3), int(unk), frag, " ".join(pcs)])
    for key in (b, "ALL"):
        agg[key]["types"] += 1; agg[key]["occ"] += s["occ"]; agg[key]["unk_types"] += unk; agg[key]["unk_occ"] += s["occ"] * unk
        agg[key]["pieces_occ_weighted"] += n * s["occ"]; agg[key]["chars_occ_weighted"] += ch * s["occ"]
        agg[key][frag] += 1
    if acr(k):
        agg["acronym_flagged"]["types"] += 1; agg["acronym_flagged"]["occ"] += s["occ"]; agg["acronym_flagged"]["unk_types"] += unk
        agg["acronym_flagged"]["pieces_occ_weighted"] += n * s["occ"]; agg["acronym_flagged"]["chars_occ_weighted"] += ch * s["occ"]
write_csv("keyword_tokenizer_coverage.csv", ["keyword_lower", "occurrences", "freq_bucket", "multiword", "acronym_flag", "n_chars", "n_pieces", "pieces_per_char", "has_unk", "fragmentation", "pieces(train_norm)"], kw_rows)
kw_cov = {}
for key, a in agg.items():
    kw_cov[key] = {"keyword_types": a["types"], "occurrences": a["occ"], "types_with_unk": a["unk_types"], "type_unk_rate_pct": pct(a["unk_types"], a["types"]),
                   "occurrence_unk_rate_pct": pct(a["unk_occ"], a["occ"]), "mean_pieces_per_keyword_occurrence": round(a["pieces_occ_weighted"] / a["occ"], 3),
                   "mean_pieces_per_char_occ_weighted": round(a["pieces_occ_weighted"] / a["chars_occ_weighted"], 3),
                   **{f: a[f] for f in ("whole_word_piece", "2-3_pieces", "4-5_pieces", "6+_pieces", "contains_UNK") if f in a}}

# Vietnamese-word fragmentation baseline (non-keyword words, train_norm)
tg = {train_norm(w) for r in rows for w in r["target_words"]}
vi_p = vi_n = 0
from lang_heuristic import classify
vi_cnt = collections.Counter()
for r in rows[:20000]:
    for w in r["text"].split():
        if classify(w) == "vi_diacritic":
            ids, u = enc_word(train_norm(w)) if train_norm(w) else ([], 0)
            if ids: vi_p += len(ids); vi_n += 1
vi_base = round(vi_p / vi_n, 3)

# keyword-occurrence UNK and sentence UNK attribution
occ_unk = occ_total = 0
sent_unk_kw_only = sent_unk_other_only = sent_unk_both = 0
unk_rows = []
for r, u in zip(rows, per_row_unk_train):
    kws = {train_norm(w) for w in r["target_words"]}
    kw_unk_here = 0
    for w in r["target_words"]:
        ids, uu = enc_word(train_norm(w)) if " " not in train_norm(w) else (None, sum(enc_word(x)[1] for x in train_norm(w).split()))
        occ_total += 1; occ_unk += (uu > 0); kw_unk_here += (uu > 0)
    if u:
        other = u - sum(enc_word(x)[1] for k in kws for x in k.split())
        if kw_unk_here and other <= 0: sent_unk_kw_only += 1
        elif kw_unk_here and other > 0: sent_unk_both += 1
        else: sent_unk_other_only += 1
        unk_rows.append(r)
# UNK caused only by ASCII digits vs other characters (digits are absent from the vocab)
digit_only = other_chars = 0; digit_any = 0
for r in unk_rows:
    bad = {c for c in train_norm(r["text"]) if c != " " and UNK in sp.encode(c, out_type=int)}
    if bad and all(c.isdigit() for c in bad): digit_only += 1
    if any(c.isdigit() for c in bad): digit_any += 1
    if any(not c.isdigit() for c in bad): other_chars += 1
digit_summary = {"sentences_with_unk": len(unk_rows), "unk_only_from_digits": digit_only, "unk_involving_digits": digit_any, "unk_involving_non_digit_chars": other_chars,
                 "sentences_remaining_with_unk_if_digits_were_verbalised(hypothetical)": other_chars, "pct_of_all_sentences_remaining": pct(other_chars, N)}
# effect of dropping any-UNK sentences (notebook policy)
dist = collections.Counter(min(u, 3) for u in per_row_unk_train)
drop_ids = {r["id"] for r in unk_rows}
kw_all = collections.Counter(w.lower() for r in rows for w in r["target_words"])
kw_kept = collections.Counter(w.lower() for r in rows if r["id"] not in drop_ids for w in r["target_words"])
lost_types = [k for k in kw_all if kw_kept.get(k, 0) == 0]
def bucket(c): return "rare" if c <= rare_max else ("frequent" if c >= freq_min else "mid")
b_all = collections.Counter(bucket(c) for c in kw_all.values()); b_lost = collections.Counter(bucket(kw_all[k]) for k in lost_types)
ls_all = collections.Counter(r["label_source"] for r in rows); ls_drop = collections.Counter(r["label_source"] for r in unk_rows)
VCH, _ = video_channel_map(rows)
ch_all = collections.Counter(VCH.get(r["youtube_id"], "_video_" + r["youtube_id"]) for r in rows); ch_drop = collections.Counter(VCH.get(r["youtube_id"], "_video_" + r["youtube_id"]) for r in unk_rows)
kw_share_shift = []
for k, c in kw_all.most_common(10):
    kw_share_shift.append((k, c, kw_kept.get(k, 0)))
drop_summary = {
    "policy": "drop any sentence with >=1 <unk> after train_norm (as notebook C84/C86)",
    "sentences_dropped": len(unk_rows), "sentences_dropped_pct": pct(len(unk_rows), N),
    "unk_per_sentence_distribution(0,1,2,3+)": {str(k): v for k, v in sorted(dist.items())},
    "digits_vs_other_chars": digit_summary,
    "unk_source_attribution": {"keyword_only": sent_unk_kw_only, "non_keyword_only": sent_unk_other_only, "both": sent_unk_both},
    "keyword_occurrences_total": sum(kw_all.values()), "keyword_occurrences_retained": sum(kw_kept.values()),
    "keyword_types_total": len(kw_all), "keyword_types_lost_entirely": len(lost_types),
    "rare_types_total": b_all["rare"], "rare_types_lost_entirely": b_lost["rare"], "mid_types_lost": b_lost["mid"], "frequent_types_lost": b_lost["frequent"],
    "dropped_pct_by_label_source": {k: pct(ls_drop.get(k, 0), v) for k, v in ls_all.items()},
    "channels_total": len(ch_all), "channels_with_all_sentences_dropped": sum(1 for c, v in ch_all.items() if ch_drop.get(c, 0) == v),
    "lost_keyword_examples": lost_types[:40],
    "text_level_only_note": "Dropped counts are computed on the golden text; keyword types lost = types whose every utterance contains an <unk> token.",
}
write_csv("unk_dropped_sentences.csv", ["id", "label_source", "channel", "unk_chars_in_train_norm", "text"],
          [[r["id"], r["label_source"], r["channel"], "".join(sorted({c for c in train_norm(r["text"]) if c != " " and UNK in sp.encode(c, out_type=int)})), r["text"]] for r in unk_rows[:5000]])
n_vi_whole = sum(1 for i in range(sp.get_piece_size()) if sp.id_to_piece(i).lstrip("▁").isalpha() and len(sp.id_to_piece(i).lstrip("▁")) >= 3)
out = {
    "tokenizer": {"type": "SentencePiece (BPE per notebook/Icefall; model type read below)", "vocab_size": sp.get_piece_size(), "blank_id": 0, "sos_eos_id": 1, "unk_id": UNK,
                  "bpe_model_sha256": sha256_file(os.path.join(TOK, "bpe.model")), "tokens_txt_sha256": sha256_file(os.path.join(TOK, "tokens.txt")),
                  "tokens_txt_matches_bpe_model_all_2000": tok_match, "source": "g-group-ai-lab/gipformer1.5-68M-rnnt revision dd9227dcd8705c13f33bdbe59728d546ab94480f (MIT per HF card)",
                  "model_pt_checked": False, "model_pt_note": "model.pt (279 MB) NOT downloaded; vocab_size=2000 consistent with config.json and notebook C56/C57 but output-layer match to this bpe.model is NOT independently verified here."},
    "n_pieces_alphabetic_len>=3(whole-word-like)": n_vi_whole,
    "sample_size": N, "normalisations": res, "unk_chars_under_train_norm_top30": unk_chars_top,
    "keyword_coverage_train_norm": kw_cov,
    "keyword_occurrence_unk_rate_pct": pct(occ_unk, occ_total),
    "mean_pieces_per_vietnamese_diacritic_word_(first20k_rows)": vi_base,
    "drop_unk_effect": drop_summary,
    "status": "VERIFIED computation on text; tokenizer coverage is not evidence of acoustic recognition",
}
# model type
m = spm.SentencePieceProcessor(model_file=os.path.join(TOK, "bpe.model"))
try:
    from sentencepiece import sentencepiece_model_pb2 as pb
    proto = pb.ModelProto(); proto.ParseFromString(open(os.path.join(TOK, "bpe.model"), "rb").read())
    out["tokenizer"]["model_type_proto"] = pb.TrainerSpec.ModelType.Name(proto.trainer_spec.model_type)
    out["tokenizer"]["byte_fallback"] = proto.trainer_spec.byte_fallback
    out["tokenizer"]["normalizer"] = proto.normalizer_spec.name
    out["tokenizer"]["add_dummy_prefix"] = proto.normalizer_spec.add_dummy_prefix
except Exception as e:
    out["tokenizer"]["model_type_proto"] = f"not read ({type(e).__name__})"
write_json("tokenizer_coverage.json", out)
bar_svg(f"{FIG}/tokenizer_sentence_unk_by_normalisation.svg", "Sentence-level <unk> rate by normalisation (%)",
        list(res.keys()), [res[k]["sentence_unk_rate_pct"] for k in res], "", "% sentences with >=1 <unk>")
print(json.dumps({k: res[k] for k in res}, indent=1)); print(json.dumps(drop_summary, ensure_ascii=False, indent=1)[:1800])
