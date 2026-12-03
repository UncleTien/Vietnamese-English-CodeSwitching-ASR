#!/usr/bin/env python3
"""Task G: ILLUSTRATIVE selection scenarios + split dry-run. NOT an official selection/split; no row-level lists are written.
All caps/ratios below are sensitivity parameters for discussion, NOT decisions. Text/metadata only."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I mode drops script dir
import collections, hashlib, json, random, re, unicodedata
import sentencepiece as spm
from common import *

rows = load_snapshot(); N = len(rows)
sp = spm.SentencePieceProcessor(model_file=os.path.join(OUT, "tokenizer_artifacts", "bpe.model")); UNK = sp.unk_id()
def tn(t):
    t = unicodedata.normalize("NFC", str(t)).upper(); t = re.sub(r"[^\w\s]", " ", t); return re.sub(r"\s+", " ", t).strip()
cache = {}
def has_unk(t):
    for w in tn(t).split():
        r = cache.get(w)
        if r is None: r = cache[w] = UNK in sp.encode(w, out_type=int)
        if r: return True
    return False
def unk_nondigit(t):
    for w in tn(t).split():
        w2 = re.sub(r"\d", "", w)
        if w2 and UNK in sp.encode(w2, out_type=int): return True
    return False
def in_tok(w, ctext): return (" " + cmp_norm(w) + " ") in (" " + ctext + " ")

VCH, _ = video_channel_map(rows)
def chan(r): return VCH.get(r["youtube_id"]) or "_video_" + r["youtube_id"]
kwfreq = collections.Counter(w.lower() for r in rows for w in r["target_words"])
rare_max = CFG["rare_keyword_max_freq"]
seen_text = set(); info = []
for r in rows:
    nt = cmp_norm(r["text"]); ct = nt
    dup = nt in seen_text; seen_text.add(nt)
    strict_ok = all(in_tok(t["word"], ct) or in_tok(t["surface"], ct) for t in r["targets"])
    info.append({"r": r, "unk_any": has_unk(r["text"]), "unk_nondigit": unk_nondigit(r["text"]), "dup_text": dup, "label_strict": strict_ok,
                 "min_kw_freq": min(kwfreq[w.lower()] for w in r["target_words"]), "fallback_label": r["label_source"] in ("youtube", "gemini")})

def stats(sel, name, note):
    ch = collections.Counter(chan(i["r"]) for i in sel)
    kw = collections.Counter(w.lower() for i in sel for w in i["r"]["target_words"])
    hrs = sum(i["r"]["duration"] for i in sel) / 3600
    return {"scenario": name, "note": note, "rows": len(sel), "rows_pct_of_all": pct(len(sel), N), "hours": round(hrs, 2), "wav_gb_16k_mono_pcm16": round(hrs * 3600 * 32000 / 1e9, 2),
            "videos": len({i["r"]["youtube_id"] for i in sel}), "channels": len(ch), "top10_channel_share_pct": pct(sum(v for _, v in ch.most_common(10)), len(sel)),
            "keyword_types": len(kw), "keyword_types_pct_of_all": pct(len(kw), len(kwfreq)),
            f"rare_types_retained(global freq<={rare_max})": sum(1 for k in kw if kwfreq[k] <= rare_max), f"rare_types_total": sum(1 for v in kwfreq.values() if v <= rare_max),
            "keyword_occurrences": sum(kw.values()), "rows_with_digits_unk_pending": sum(1 for i in sel if i["unk_any"]),
            "label_source_mix_pct": {k: pct(v, len(sel)) for k, v in collections.Counter(i["r"]["label_source"] for i in sel).items()}}

out = []
S0 = info; out.append(stats(S0, "S0_all_rows", "no filtering; 12.85% rows currently contain digit/other <unk> under train_norm until digits are verbalised"))
S1 = [i for i in info if not i["unk_nondigit"] and not i["dup_text"]]
out.append(stats(S1, "S1_all_eligible(text-level)", "drop rows with non-digit <unk> chars (35) and extra copies of exact-normalised duplicate text; digit rows KEPT pending verbalisation"))
S1b = [i for i in S1 if not i["unk_any"]]
out.append(stats(S1b, "S1b_S1_minus_digit_rows", "alternative: drop all rows with any <unk> (notebook policy) instead of verbalising digits"))
S2 = [i for i in S1 if i["label_strict"] and not i["fallback_label"]]
out.append(stats(S2, "S2_S1_clean_labels", "S1 + every target token appears in golden text + exclude youtube/gemini fallback label_source"))
rng = random.Random(CFG["random_seed"])
for cap in (200, 100, 50):
    for mode in ("random", "rare_first"):
        by = collections.defaultdict(list)
        for i in S2: by[chan(i["r"])].append(i)
        sel = []
        for c, lst in by.items():
            lst = lst[:]; rng.shuffle(lst)
            if mode == "rare_first": lst.sort(key=lambda i: i["min_kw_freq"])
            sel.extend(lst[:cap])
        out.append(stats(sel, f"S3_{mode}_cap{cap}_per_channel", f"ILLUSTRATIVE: S2 then at most {cap} rows per channel ({mode}); cap value is a sensitivity parameter, not a decision"))
write_json("selection_scenarios.json", out)
cols = ["scenario", "rows", "rows_pct_of_all", "hours", "wav_gb_16k_mono_pcm16", "videos", "channels", "top10_channel_share_pct", "keyword_types", "keyword_types_pct_of_all", f"rare_types_retained(global freq<={rare_max})", "keyword_occurrences", "rows_with_digits_unk_pending"]
write_csv("selection_scenarios.csv", cols, [[s[c] for c in cols] for s in out])

# ---------- split dry-run (aggregate only) ----------
def h(g, salt): return int(hashlib.sha256(f"{salt}|{g}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
def simulate(key, name, base=S1, val=0.05, test=0.05):
    grp = collections.defaultdict(str)
    sp_rows = collections.defaultdict(list)
    for i in base:
        r = i["r"]; g = key(r); u = h(g, CFG["random_seed"])
        s = "test" if u < test else ("validation" if u < test + val else "train"); sp_rows[s].append(i)
    kw = {s: collections.Counter(w.lower() for i in l for w in i["r"]["target_words"]) for s, l in sp_rows.items()}
    res = {"grouping": name, "ratios_dry_run(train/val/test)": f"{1-val-test:.2f}/{val:.2f}/{test:.2f}", "rows": {s: len(l) for s, l in sp_rows.items()},
           "hours": {s: round(sum(i["r"]["duration"] for i in l) / 3600, 2) for s, l in sp_rows.items()},
           "videos": {s: len({i["r"]["youtube_id"] for i in l}) for s, l in sp_rows.items()}, "channels": {s: len({chan(i["r"]) for i in l}) for s, l in sp_rows.items()}}
    for s in ("validation", "test"):
        occ = sum(kw[s].values()); un = sum(v for k, v in kw[s].items() if k not in kw["train"])
        res[f"{s}_keyword_occurrences_unseen_in_train_pct"] = pct(un, occ); res[f"{s}_keyword_types_unseen_in_train"] = sum(1 for k in kw[s] if k not in kw["train"])
    chs = {s: {chan(i["r"]) for i in l} for s, l in sp_rows.items()}
    res["channel_overlap(train&val,train&test,val&test)"] = [len(chs["train"] & chs["validation"]), len(chs["train"] & chs["test"]), len(chs["validation"] & chs["test"])]
    res["video_overlap(train&test)"] = len({i["r"]["youtube_id"] for i in sp_rows["train"]} & {i["r"]["youtube_id"] for i in sp_rows["test"]})
    return res
sims = [simulate(lambda r: r["youtube_id"], "group=video"),
        simulate(chan, "group=channel (video-level channel map; no-channel video -> video)"),
        simulate(lambda r: r["id"], "NO grouping (row-level; for comparison only: leaks overlapping clips)")]
write_json("split_dry_run.json", {"note": "Dry-run for property measurement only. No official split created; no row assignment saved. Ratios and salt are illustrative.", "base": "S1_all_eligible", "simulations": sims})
for s in out: print(s["scenario"], s["rows"], s["hours"], s["keyword_types"], s[f"rare_types_retained(global freq<={rare_max})"], s["channels"], s["top10_channel_share_pct"])
for s in sims: print(json.dumps(s, ensure_ascii=False)[:700])
