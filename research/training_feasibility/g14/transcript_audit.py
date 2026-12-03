#!/usr/bin/env python3
"""G1.4 transcript audit of pool A with the REAL Gipformer SentencePiece model (local metadata only; no audio). Also writes the pins the Kaggle kernel must reproduce from the LIVE source text.
usage: transcript_audit.py OUT_DIR"""
import collections, gzip, hashlib, json, os, re, statistics as st, sys, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(REPO, "audio_pipeline", "src")); sys.path.insert(0, os.path.join(REPO, "audio_pipeline", "g14_src"))
from prep_v2 import textnorm, keywords as kw, langdetect as ld
from g14 import core as G
import sentencepiece as spm

TOK = os.path.join(REPO, "research", "dataset_v2", "outputs", "tokenizer_artifacts")

def q(v):
    v = sorted(v); n = len(v); f = lambda p: v[min(n - 1, int(round(p * (n - 1))))]
    return {"min": v[0], "p10": f(.1), "median": f(.5), "p90": f(.9), "p99": f(.99), "max": v[-1], "mean": round(st.fmean(v), 4)}

def edit_ratio(a, b):
    """word-level Levenshtein distance / len(a)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1] / max(1, len(a))

def main(out):
    M = [json.loads(l) for l in gzip.open(os.path.join(REPO, "audio_pipeline/outputs/prep_v2_run1/stages/manifest/master_manifest.jsonl.gz"), "rt")]
    ids = dict(l.strip().split(",") for l in list(open(os.path.join(HERE, "representativeness", "pool_A_ids.csv")))[1:])
    rows = sorted((r for r in M if r["sample_id"] in ids), key=lambda r: r["sample_id"]); assert len(rows) == len(ids)
    sp = spm.SentencePieceProcessor(model_file=os.path.join(TOK, "bpe.model")); unk = sp.unk_id()
    ncfg = json.load(open(os.path.join(REPO, "audio_pipeline/config/prep_v2.json")))["stages"]["normalize"]
    c = collections.Counter(); toks, words, wps, tps, frames_ratio, flags = [], [], [], [], [], {}; kw_total = kw_kept = 0; en_total = en_kept = 0; disagree = {}; pins = []
    for r in rows:
        raw = r["raw_text"]; n = textnorm.normalize(raw, ncfg); t = n["normalized_text"]; ann = kw.annotate(raw, n, r["target_words"], None)
        c["empty"] += not t.strip(); c["differs_from_frozen_manifest_text"] += t != r["normalized_text"]
        c["keyword_normalization_differs_from_manifest"] += ann["normalized_target_words"] != r["normalized_target_words"]
        c["has_digit_after_norm"] += bool(re.search(r"\d", t)); c["has_punct_or_symbol_after_norm"] += bool(re.search(r"[^\w\s]|_", t)); c["has_lowercase_after_norm"] += t != t.upper(); c["not_nfc"] += t != unicodedata.normalize("NFC", t)
        c["raw_contains_number"] += bool(n["contains_number"]); c["number_status=" + n["number_normalization_status"]] += 1; c["number_confidence=" + n["normalization_confidence_category"]] += 1
        ids_ = sp.encode(t, out_type=int); nu = sum(i == unk for i in ids_); c["samples_with_unk"] += nu > 0; c["unk_tokens"] += nu; c["tokens"] += len(ids_)
        c["decode_roundtrip_mismatch"] += " ".join(sp.decode(ids_).split()) != " ".join(t.split())
        toks.append(len(ids_)); words.append(len(t.split())); wps.append(len(t.split()) / r["duration_sec"]); tps.append(len(ids_) / r["duration_sec"])
        # encoder output frames at 100 fbank fps, Zipformer2 conv embed (T-7)//2 then output downsampling by 2 (ceil)
        T = int(round(r["duration_sec"] * 100)); enc = ((T - 7) // 2 + 1) // 2; frames_ratio.append(len(ids_) / enc); c["tokens_exceed_encoder_frames"] += len(ids_) > enc
        # keyword preservation: every labelled keyword's normalised form present as a word sequence
        words_t = " %s " % t
        for w in ann["normalized_target_words"]:
            kw_total += 1; kw_kept += (" %s " % w) in words_t
        # English preservation: raw tokens the heuristic calls English must survive (case/punctuation aside)
        for s in n["segments"]:
            if s["kind"] != "number" and ld.english_kind(s["raw"]):
                core_up = re.sub(r"[^\w]|_", "", unicodedata.normalize("NFC", s["raw"]).upper())
                if core_up: en_total += 1; en_kept += core_up == "".join(s["norm_tokens"])
        # diacritic/letter preservation for number-free, symbol-free transcripts: same letters before and after
        if not n["contains_number"]:
            letters = lambda x: "".join(ch for ch in unicodedata.normalize("NFC", x).upper() if ch.isalpha())
            c["number_free_samples"] += 1; c["number_free_letter_sequence_changed"] += letters(raw) != letters(t)
        # disagreement between label versions: an INDICATOR for human review only (all versions are machine produced; none is ground truth)
        ds = []
        for col in ("text_v5", "text_youtube", "text_gemini"):
            if r.get(col) and str(r[col]).strip():
                other = textnorm.normalize(r[col], ncfg)["normalized_text"].split()
                if other: ds.append(edit_ratio(t.split(), other))
        if ds: disagree[r["sample_id"]] = round(max(ds), 4)
        pins.append(G.text_pin_row(r["sample_id"], raw, t, ann["normalized_target_words"]))
    dv = sorted(disagree.values())
    rep = {"schema": "g14.transcript_audit/1", "samples": len(rows), "by_split": dict(collections.Counter(ids.values())),
           "tokenizer": {"bpe_sha256": hashlib.sha256(open(os.path.join(TOK, "bpe.model"), "rb").read()).hexdigest(), "vocab_size": sp.get_piece_size(), "unk_id": unk},
           "counts": dict(sorted(c.items())), "unk_rate_tokens": c["unk_tokens"] / c["tokens"], "token_count": q(toks), "word_count": q(words), "words_per_second": {k: round(v, 3) for k, v in q(wps).items()}, "tokens_per_second": {k: round(v, 3) for k, v in q(tps).items()},
           "tokens_over_encoder_frames_ratio": {k: round(v, 3) for k, v in q(frames_ratio).items()},
           "keyword_preservation": {"labelled_keyword_occurrences": kw_total, "present_in_normalized_text": kw_kept, "share": kw_kept / kw_total},
           "english_token_preservation": {"heuristic_english_raw_tokens": en_total, "unchanged_apart_from_case_and_punctuation": en_kept, "share": en_kept / en_total},
           "label_version_disagreement": {"samples_with_another_version": len(dv), "word_edit_ratio_vs_most_different_version": q(dv) if dv else None, "note": "INDICATOR only: all label versions are machine produced; neither agreement nor disagreement is ground truth; no ASR/LLM was run by this task"},
           "pins": {"text_pin_sha256": G.text_pin_digest(pins), "rows": len(pins)}}
    os.makedirs(out, exist_ok=True)
    json.dump(rep, open(os.path.join(out, "transcript_audit_report.json"), "w"), ensure_ascii=False, indent=1, sort_keys=True)
    json.dump(disagree, open(os.path.join(out, "label_disagreement.json"), "w"), sort_keys=True)
    print(json.dumps(rep, ensure_ascii=False, indent=1))

if __name__ == "__main__": main(sys.argv[1])
