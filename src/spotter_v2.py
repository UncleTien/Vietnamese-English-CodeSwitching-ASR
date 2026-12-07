"""v2 of the minimal CTC keyword spotter (public-data track). NumPy only, offline. Changes against v1: an END word-boundary check (a hit is rejected when the greedy CTC
path continues the same word), and the merge never ADDS a word next to a transducer word it only partly overlaps.

Written for this project following Algorithm 1 and section 2 of Andrusenko et al., "Fast Context-Biasing for CTC and Transducer ASR models with CTC-based Word Spotter"
(arXiv:2406.07096), with NVIDIA NeMo's Apache-2.0 implementation read as a reference (no code copied). NOT an exact reproduction. Differences: no non-blank root
threshold shortcut for repeated states, pruning keeps the best hypothesis per (trie node, last symbol), single transcription per word (no alternative spellings),
overlap resolution is greedy by score, and the merge replaces transducer words whose frame midpoint falls inside the spotted interval."""
import math
from dataclasses import dataclass
import numpy as np

BOW = "▁"


@dataclass(frozen=True)
class SpotterConfig:
    cb_weight: float = 3.0            # bonus per non-blank frame (paper's value on their dev set; NOT tuned here)
    ctc_ali_weight: float = 0.5       # bonus per non-blank token when scoring the greedy CTC words
    beam: float = 7.0
    blank_threshold: float = 0.80     # do not start a word on a frame whose blank probability exceeds this
    min_token_logp: float = math.log(0.001)


class Trie:
    def __init__(self, words):
        """words: {word: [token ids]}"""
        self.next = [{}]; self.word = [None]
        for w in sorted(words):
            n = 0
            for t in words[w]:
                if t not in self.next[n]:
                    self.next[n][t] = len(self.next); self.next.append({}); self.word.append(None)
                n = self.next[n][t]
            if n: self.word[n] = w


@dataclass(frozen=True)
class Hit:
    word: str
    score: float
    start: int
    end: int


def spot(logp, trie, cfg=SpotterConfig(), blank=0):
    """logp: (T, V) log-probabilities -> list of candidate Hits (best score per (word, start))."""
    active, best_hit, bt = {}, {}, math.log(cfg.blank_threshold) if cfg.blank_threshold < 1 else 0.0
    for t in range(len(logp)):
        row = logp[t]; new = {}
        def push(key, score, start):
            if key not in new or score > new[key][0]: new[key] = (score, start)
        cur = dict(active)
        if row[blank] <= bt or cfg.blank_threshold >= 1: cur.setdefault((0, blank), (0.0, t))
        for (node, last), (score, start) in cur.items():
            if node:                                                      # blank and self-loop keep the node
                push((node, blank), score + row[blank], start)
                if last != blank: push((node, last), score + row[last] + cfg.cb_weight, start)
            for tok, child in trie.next[node].items():
                if tok == last: continue                                  # the same symbol again needs a blank in between
                if row[tok] < cfg.min_token_logp: continue
                s0 = start if node else t
                push((child, tok), score + row[tok] + cfg.cb_weight, s0)
        if not new: active = {}; continue
        top = max(s for s, _ in new.values())
        active = {k: v for k, v in new.items() if v[0] >= top - cfg.beam}
        for (node, last), (score, start) in active.items():
            w = trie.word[node]
            if w is not None and last != blank:
                k = (w, start)
                if k not in best_hit or score > best_hit[k].score: best_hit[k] = Hit(w, float(score), start, t)
    return list(best_hit.values())


def ctc_words(logp, pieces, cfg=SpotterConfig(), blank=0):
    """greedy CTC word alignment: [(word, start, end, score)]; score = sum of non-blank frame logp + weight per token."""
    best = np.argmax(logp, axis=1); words, prev = [], blank
    for t, k in enumerate(best):
        k = int(k)
        if k != blank:
            p = pieces[k]; new_token = k != prev
            if new_token and (p.startswith(BOW) or not words): words.append([p.lstrip(BOW), t, t, 0.0])
            elif not words: words.append([p.lstrip(BOW), t, t, 0.0])
            elif new_token: words[-1][0] += p
            words[-1][2] = t; words[-1][3] += float(logp[t, k]) + (cfg.ctc_ali_weight if new_token else 0.0)
        prev = k
    return [tuple(w) for w in words]


def resolve(hits, alignment):
    """keep non-overlapping hits (best score first), then drop hits that score below the greedy CTC words they overlap."""
    kept = []
    for h in sorted(hits, key=lambda h: (-h.score, h.start, h.word)):
        if all(h.end < k.start or h.start > k.end for k in kept): kept.append(h)
    out = []
    for h in kept:
        rival = 0.0
        for _, s, e, score in alignment:
            inter = min(h.end, e) - max(h.start, s) + 1
            if inter > 0: rival += score * inter / (e - s + 1)
        if h.score >= rival: out.append(h)
    return sorted(out, key=lambda h: h.start)


def ends_at_word_boundary(logp, hit, last_token, pieces, blank=0):
    """False when the first new non-blank symbol of the greedy path after the hit is a continuation piece (the word goes on)."""
    for t in range(hit.end + 1, len(logp)):
        k = int(np.argmax(logp[t]))
        if k == blank: last_token = blank; continue
        if k == last_token: continue
        return pieces[k].startswith(BOW)
    return True


def transducer_words(tokens, frames, pieces):
    """[(word, start_frame, end_frame)] from transducer greedy tokens and their emission frames."""
    words = []
    for tok, f in zip(tokens, frames):
        p = pieces[tok]
        if p.startswith(BOW) or not words: words.append([p.lstrip(BOW), f, f])
        else: words[-1][0] += p; words[-1][2] = f
    return [tuple(w) for w in words if w[0]]


def merge(words, hits):
    """replace transducer words whose midpoint lies in a hit interval with the hit; a hit overlapping nothing is inserted in time order."""
    items = [(s, 0, w) for w, s, e in words if not any(h.start <= (s + e) / 2 <= h.end for h in hits)]
    items += [(h.start, 1, h.word) for h in hits]
    return [w for _, _, w in sorted(items, key=lambda x: (x[0], x[1]))]


def last_tokens(trie):
    """{word: last token id}, computed once per trie."""
    if not hasattr(trie, "_last"):
        into = {child: tok for m in trie.next for tok, child in m.items()}
        trie._last = {w: into[n] for n, w in enumerate(trie.word) if w is not None}
    return trie._last


def bias_decode(logp, tokens, frames, pieces, trie, cfg=SpotterConfig(), blank=0):
    base = transducer_words(tokens, frames, pieces)
    ids = last_tokens(trie)
    cand = [h for h in spot(logp, trie, cfg, blank) if ends_at_word_boundary(logp, h, ids[h.word], pieces, blank)]
    hits = resolve(cand, ctc_words(logp, pieces, cfg, blank))
    partly = lambda h: any(min(h.end, e) >= max(h.start, s) for _, s, e in base) and not any(h.start <= (s + e) / 2 <= h.end for _, s, e in base)
    hits = [h for h in hits if not partly(h)]
    already = lambda h: any(w == h.word and h.start <= (s + e) / 2 <= h.end for w, s, e in base)
    new = [h for h in hits if not already(h)]
    return merge(base, new), new
