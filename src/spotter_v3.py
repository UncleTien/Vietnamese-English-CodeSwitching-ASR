"""Spotter with three PRE-REGISTERED candidate scoring rules. Search, pruning, boundary checks and merge are v2.
paper     : S = sum(logp) + cb * (number of non-blank FRAMES)            (arXiv 2406.07096; long, slowly spoken entries accumulate bonus)
per_token : S = sum(logp) + cb * (number of TOKENS)                      (adaptation: bounded bonus, mirrors the per-token weight used for the greedy rival)
mean_floor: paper score, and a hit is kept only if mean logp of its non-blank frames >= floor   (adaptation: duration-normalised acoustic confidence)"""
import math
import numpy as np
import spotter_v2 as V2
from spotter_v2 import Hit, SpotterConfig, Trie

RULES = ("paper", "per_token", "mean_floor")


def spot(logp, trie, cfg=SpotterConfig(), rule="paper", floor=math.log(0.1), blank=0):
    assert rule in RULES
    active, best, bt = {}, {}, math.log(cfg.blank_threshold) if cfg.blank_threshold < 1 else 0.0
    for t in range(len(logp)):
        row, new = logp[t], {}
        def push(key, val):
            if key not in new or val[0] > new[key][0]: new[key] = val
        cur = dict(active)
        if row[blank] <= bt or cfg.blank_threshold >= 1: cur.setdefault((0, blank), (0.0, t, 0.0, 0))
        for (node, last), (score, start, ac, nf) in cur.items():
            if node:
                push((node, blank), (score + row[blank], start, ac, nf))
                if last != blank:
                    push((node, last), (score + row[last] + (cfg.cb_weight if rule != "per_token" else 0.0), start, ac + row[last], nf + 1))
            for tok, child in trie.next[node].items():
                if tok == last or row[tok] < cfg.min_token_logp: continue
                push((child, tok), (score + row[tok] + cfg.cb_weight, start if node else t, ac + row[tok], nf + 1))
        if not new: active = {}; continue
        top = max(v[0] for v in new.values()); active = {k: v for k, v in new.items() if v[0] >= top - cfg.beam}
        for (node, last), (score, start, ac, nf) in active.items():
            w = trie.word[node]
            if w is None or last == blank: continue
            if rule == "mean_floor" and ac / nf < floor: continue
            k = (w, start)
            if k not in best or score > best[k].score: best[k] = Hit(w, float(score), start, t)
    return list(best.values())


def bias_decode(logp, tokens, frames, pieces, trie, cfg=SpotterConfig(), rule="paper", floor=math.log(0.1), blank=0):
    base = V2.transducer_words(tokens, frames, pieces); ids = V2.last_tokens(trie)
    cand = [h for h in spot(logp, trie, cfg, rule, floor, blank) if V2.ends_at_word_boundary(logp, h, ids[h.word], pieces, blank)]
    hits = V2.resolve(cand, V2.ctc_words(logp, pieces, cfg, blank))
    partly = lambda h: any(min(h.end, e) >= max(h.start, s) for _, s, e in base) and not any(h.start <= (s + e) / 2 <= h.end for _, s, e in base)
    new = [h for h in hits if not partly(h) and not any(w == h.word and h.start <= (s + e) / 2 <= h.end for w, s, e in base)]
    return V2.merge(base, new), new
