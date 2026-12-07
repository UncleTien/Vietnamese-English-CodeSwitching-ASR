"""Confidence-aware extension of the frozen CTC word spotter (separate namespace; spotter_v2/v3 are imported and NOT modified).

Stages (kept separate on purpose):
  1. acoustic evidence   -> candidate_features()      CTC forced alignment, greedy-path likelihood ratio, blank/posterior statistics
  2. keyword scoring     -> V3.spot()                  unchanged spotter score S
  3. confidence estimate -> confidence.py (P1) / GlossarySizePrior (P5)   optional, off by default
  4. acceptance decision -> decide()                   only REMOVES hits that the original pipeline would accept (never adds)
  5. transcript fusion   -> V2.merge()                 unchanged

With no acceptor the output equals spotter_v3.bias_decode exactly (tested). Diagnostics never influence the decoding path."""
import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import spotter_v2 as V2, spotter_v3 as V3
from spotter_v2 import SpotterConfig, Trie, Hit

REASONS = ("ACCEPTED", "REJ_BOUNDARY", "REJ_OVERLAP_SUPPRESSED", "REJ_BELOW_RIVAL", "REJ_PARTIAL_BASELINE_OVERLAP", "REJ_ALREADY_PRESENT", "REJ_P5_PRIOR", "REJ_P1_CONFIDENCE")

DEFS = {   # single source of truth for CTC_DIAGNOSTIC_FEATURE_SPEC.md ; all log-probabilities are natural logs over CTC frames (frame rate not assumed)
    "word": "glossary word of the candidate (private run-time identifier, not a feature)",
    "start,end": "first/last CTC frame of the candidate (inclusive)",
    "frames": "end - start + 1",
    "tokens": "number of subword tokens of the word (len of its trie path)",
    "raw_score": "S: spotter score of the candidate = sum of log p over the candidate path + cb_weight per non-blank frame (paper rule) or per token (per_token); as returned by spotter_v3.spot",
    "score_per_frame": "S / frames (normalised score; NOT a probability)",
    "score_per_token": "S / tokens",
    "ctc_forced_logp": "E: log-probability of the best CTC alignment of the word's tokens inside [start,end] (Viterbi, blank-interleaved, no bonus); -inf if the interval is too short",
    "greedy_logp": "R_g: sum over frames of max_k log p(k|t) in [start,end] (best unconstrained frame-wise path; no bonus)",
    "acoustic_llr": "E - R_g (<= 0): log-likelihood ratio of the keyword alignment against the frame-wise best path; 0 means the keyword IS the best path",
    "mean_nonblank_post": "mean posterior (exp log p) of the keyword token on its non-blank frames of the forced alignment",
    "min_token_post": "minimum over tokens of the best posterior that token reaches on its frames of the forced alignment",
    "blank_mean": "mean blank posterior over [start,end]",
    "blank_max": "max blank posterior over [start,end]",
    "rival_score": "greedy CTC words overlapping the interval, score-weighted by overlap (exactly the quantity spotter_v2.resolve compares S with); includes ctc_ali_weight per token",
    "margin": "S - rival_score (the original acceptance test is margin >= 0)",
    "n_overlapping_candidates": "other raw candidates (any word) whose interval overlaps [start,end]",
    "best_competitor_score": "highest raw_score among those overlapping candidates (None if none)",
    "competitor_margin": "S - best_competitor_score (None if none)",
    "n_base_words_replaced": "transducer greedy words whose frame midpoint lies inside [start,end]",
    "base_overlap": "none | contained (only replaced words) | partial (a baseline word overlaps the interval without its midpoint inside)",
    "glossary_size": "number of words in the trie",
    "n_raw_candidates": "raw candidates produced by the spotter for this utterance (before any rejection)",
    "length_matched_words": "glossary words whose token count is within +-1 of this candidate's",
    "prefix_group_size": "glossary words sharing the first two tokens with this word (including itself)",
    "position_frac": "start / number of frames",
    "decision": "accepted | rejected",
    "reason": "one of REASONS: the FIRST stage that rejected it (stage order: boundary, overlap, rival, baseline-partial, already-present, P5, P1)",
}
NOT_AVAILABLE_WITHOUT_RERUN = ["transducer posteriors of the replaced baseline words (the greedy search is not re-run here)", "second-best path scores beyond the greedy CTC words (lattice not stored)"]

def word_tokens(trie):
    if not hasattr(trie, "_wtoks"):
        out = {}
        def walk(n, path):
            if trie.word[n] is not None: out[trie.word[n]] = tuple(path)
            for t, c in trie.next[n].items(): walk(c, path + [t])
        walk(0, []); trie._wtoks = out
    return trie._wtoks

def ctc_forced(logp, toks, blank=0):
    """Viterbi forced alignment of `toks` over all frames of logp (T, V). -> (best log-prob, per-frame state labels) ; -inf if impossible."""
    T, L = len(logp), len(toks); S = 2 * L + 1; NEG = -1e30
    lab = [blank if s % 2 == 0 else toks[s // 2] for s in range(S)]
    d = np.full((T, S), NEG); bp = np.zeros((T, S), int)
    d[0, 0] = logp[0, blank]
    if S > 1: d[0, 1] = logp[0, lab[1]]
    for t in range(1, T):
        for s in range(S):
            cands = [(d[t - 1, s], s)]
            if s >= 1: cands.append((d[t - 1, s - 1], s - 1))
            if s >= 2 and lab[s] != blank and lab[s] != lab[s - 2]: cands.append((d[t - 1, s - 2], s - 2))
            v, p = max(cands); d[t, s] = v + logp[t, lab[s]] if v > NEG / 2 else NEG; bp[t, s] = p
    end = [S - 1] + ([S - 2] if S > 1 else []); s = max(end, key=lambda k: d[T - 1, k]); best = d[T - 1, s]
    if best < NEG / 2: return -math.inf, None
    path = [s]
    for t in range(T - 1, 0, -1): s = bp[t, s]; path.append(s)
    return float(best), [lab[k] for k in path[::-1]], path[::-1]

def candidate_features(logp, h, toks, trie, cfg, alignment, base, raw, nframes, blank=0):
    seg = logp[h.start:h.end + 1]; F = h.end - h.start + 1; out = {"word": h.word, "start": h.start, "end": h.end, "frames": F, "tokens": len(toks), "raw_score": float(h.score), "score_per_frame": float(h.score) / F, "score_per_token": float(h.score) / max(1, len(toks))}
    fa = ctc_forced(seg, list(toks), blank); gl = float(seg.max(axis=1).sum()); out["greedy_logp"] = gl
    if fa[0] == -math.inf: out.update(ctc_forced_logp=-math.inf, acoustic_llr=-math.inf, mean_nonblank_post=None, min_token_post=None)
    else:
        E, labels, states = fa; nb = [(t, l) for t, l in enumerate(labels) if l != blank]; post = [math.exp(seg[t, l]) for t, l in nb]
        per_tok = {}
        for (t, l), s in zip(nb, [states[t] for t, _ in nb]): per_tok[s] = max(per_tok.get(s, 0.0), math.exp(seg[t, l]))
        out.update(ctc_forced_logp=E, acoustic_llr=E - gl, mean_nonblank_post=float(np.mean(post)) if post else None, min_token_post=min(per_tok.values()) if per_tok else None)
    pb = np.exp(seg[:, blank]); out.update(blank_mean=float(pb.mean()), blank_max=float(pb.max()))
    rival = 0.0
    for _, s, e, sc in alignment:
        inter = min(h.end, e) - max(h.start, s) + 1
        if inter > 0: rival += sc * inter / (e - s + 1)
    out.update(rival_score=float(rival), margin=float(h.score) - float(rival))
    ov = [r for r in raw if r is not h and not (r.end < h.start or r.start > h.end)]; out["n_overlapping_candidates"] = len(ov); bc = max((r.score for r in ov), default=None)
    out["best_competitor_score"] = None if bc is None else float(bc); out["competitor_margin"] = None if bc is None else float(h.score) - float(bc)
    inside = [w for w, s, e in base if h.start <= (s + e) / 2 <= h.end]; touch = [w for w, s, e in base if min(h.end, e) >= max(h.start, s)]
    out["n_base_words_replaced"] = len(inside); out["base_overlap"] = "none" if not touch else ("contained" if len(touch) == len(inside) else "partial")
    wt = word_tokens(trie); out["glossary_size"] = len(wt); out["n_raw_candidates"] = len(raw)
    out["length_matched_words"] = sum(abs(len(t) - len(toks)) <= 1 for t in wt.values()); out["prefix_group_size"] = sum(t[:2] == tuple(toks[:2]) for t in wt.values()); out["position_frac"] = h.start / max(1, nframes)
    return out

class GlossarySizePrior:
    """P5. Additional rejector: accept only if margin >= penalty, penalty = eta * log(max(N_eff, 1) / n_ref), clipped at >= 0 (so it can only remove hits).
    N_eff estimators: 'size' (|L|), 'length_matched' (words of similar token count compete for a segment of that length), 'prefix_collapsed' (length-matched words
    sharing their first `k` tokens count once: prefix-sharing candidates are dependent trials). eta = 0 disables the mechanism (original outputs). eta and n_ref are
    calibration parameters and are NOT set from any evaluation data in this repository."""
    def __init__(self, eta=0.0, estimator="size", n_ref=1.0, k=2): assert estimator in ("size", "length_matched", "prefix_collapsed") and eta >= 0; self.eta, self.estimator, self.n_ref, self.k = float(eta), estimator, float(n_ref), k
    def n_eff(self, feat, trie):
        wt = word_tokens(trie)
        if self.estimator == "size": return len(wt)
        L = feat["tokens"]; lm = [t for t in wt.values() if abs(len(t) - L) <= 1]
        return len(lm) if self.estimator == "length_matched" else len({t[:self.k] for t in lm})
    def penalty(self, feat, trie): return 0.0 if self.eta == 0 else max(0.0, self.eta * math.log(max(self.n_eff(feat, trie), 1) / self.n_ref))
    def accepts(self, feat, trie): return feat["margin"] >= self.penalty(feat, trie)

def bias_decode_ca(logp, tokens, frames, pieces, trie, cfg=SpotterConfig(), rule="paper", floor=math.log(0.1), blank=0, p5=None, p1=None, diagnostics=True):
    """Same contract as spotter_v3.bias_decode, plus diagnostics. Returns (words, accepted hits, diagnostics list or None)."""
    base = V2.transducer_words(tokens, frames, pieces); ids = V2.last_tokens(trie); raw = V3.spot(logp, trie, cfg, rule, floor, blank)
    ok_b = [V2.ends_at_word_boundary(logp, h, ids[h.word], pieces, blank) for h in raw]; cand = [h for h, ok in zip(raw, ok_b) if ok]
    alignment = V2.ctc_words(logp, pieces, cfg, blank); resolved = V2.resolve(cand, alignment)
    partly = lambda h: any(min(h.end, e) >= max(h.start, s) for _, s, e in base) and not any(h.start <= (s + e) / 2 <= h.end for _, s, e in base)
    already = lambda h: any(w == h.word and h.start <= (s + e) / 2 <= h.end for w, s, e in base)
    new = [h for h in resolved if not partly(h) and not already(h)]
    diag = None
    if diagnostics or p5 is not None or p1 is not None:
        wt = word_tokens(trie); kept = []
        for h in sorted(cand, key=lambda h: (-h.score, h.start, h.word)):
            if all(h.end < k.start or h.start > k.end for k in kept): kept.append(h)
        resolved_set = {id(h) for h in resolved}; kept_set = {id(h) for h in kept}; new_set = {id(h) for h in new}; feats = {}
        for h, ok in zip(raw, ok_b):
            f = candidate_features(logp, h, wt[h.word], trie, cfg, alignment, base, raw, len(logp), blank)
            if not ok: f["decision"], f["reason"] = "rejected", "REJ_BOUNDARY"
            elif id(h) not in kept_set: f["decision"], f["reason"] = "rejected", "REJ_OVERLAP_SUPPRESSED"
            elif id(h) not in resolved_set: f["decision"], f["reason"] = "rejected", "REJ_BELOW_RIVAL"
            elif partly(h): f["decision"], f["reason"] = "rejected", "REJ_PARTIAL_BASELINE_OVERLAP"
            elif already(h): f["decision"], f["reason"] = "rejected", "REJ_ALREADY_PRESENT"
            else: f["decision"], f["reason"] = "accepted", "ACCEPTED"
            feats[id(h)] = f
        assert {i for i, f in feats.items() if f["decision"] == "accepted"} == new_set, "diagnostic classification disagrees with the original pipeline"
        final = []
        for h in new:
            f = feats[id(h)]
            if p5 is not None and not p5.accepts(f, trie): f["decision"], f["reason"] = "rejected", "REJ_P5_PRIOR"; continue
            if p1 is not None and not p1.accepts(f): f["decision"], f["reason"] = "rejected", "REJ_P1_CONFIDENCE"; continue
            final.append(h)
        new = final; diag = [feats[id(h)] for h in raw]
    return V2.merge(base, new), new, (diag if diagnostics else None)
