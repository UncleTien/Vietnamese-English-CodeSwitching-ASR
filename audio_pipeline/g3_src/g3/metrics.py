"""G3 metric primitives (stdlib only). Same normalised-text inputs and matching rules as the APPROVED keyword policy v1 (count_strict / count_normalized are copies of the reference implementation; a local test checks equality)."""
import collections

def count_strict(tokens, kw):
    k = kw.split(); i = n = 0
    while k and i + len(k) <= len(tokens):
        if tokens[i:i + len(k)] == k: n += 1; i += len(k)
        else: i += 1
    return n

def count_normalized(tokens, kw):
    t = kw.replace(" ", ""); i = n = 0
    while t and i < len(tokens):
        s, j = "", i
        while j < len(tokens) and len(s) < len(t): s += tokens[j]; j += 1
        if s == t: n += 1; i = j
        else: i += 1
    return n

def recall_counts(ref, hyp, labels, counter):
    hits = den = exc = 0
    for kw, m in collections.Counter(labels).items():
        d = min(m, counter(ref, kw)); den += d; exc += m - d; hits += min(d, counter(hyp, kw))
    return hits, den, exc

def lev(r, h):
    prev = list(range(len(h) + 1))
    for i, x in enumerate(r, 1):
        c = [i]
        for j, y in enumerate(h, 1): c.append(min(prev[j] + 1, c[-1] + 1, prev[j - 1] + (x != y)))
        prev = c
    return prev[-1]

def keyword_false_positives(ref, hyp, vocab_by_first):
    """T3 proxy (frozen): for every keyword type w of the TRAIN strict vocabulary V, fp_w = max(0, count_strict(hyp,w) - count_strict(ref,w)).
    vocab_by_first: {first_token: [keyword,...]}. -> (false positives, hypothesis matches of V)"""
    fp = matches = 0
    for first in set(hyp):
        for w in vocab_by_first.get(first, ()):
            h = count_strict(hyp, w); matches += h; fp += max(0, h - count_strict(ref, w))
    return fp, matches

def train_vocabulary(train_rows):
    """strict train keyword types: labelled keywords that occur as a whole-token sequence in their own training transcript."""
    return sorted({k for r in train_rows for k in r["normalized_target_words"] if count_strict(r["text"].split(), k) > 0})

def by_first(vocab):
    d = collections.defaultdict(list)
    for w in vocab: d[w.split()[0]].append(w)
    return dict(d)

def quick_scores(refs, hyps, labels, vocab_first=None):
    """refs/hyps: {id: normalised text}; labels: {id: [keyword]}. Micro-averaged."""
    S = collections.Counter()
    for i, rt in refs.items():
        r, h = rt.split(), hyps[i].split()
        S["we"] += lev(r, h); S["N"] += len(r); S["ce"] += lev("".join(r), "".join(h)); S["C"] += len("".join(r))
        for name, f in (("strict", count_strict), ("norm", count_normalized)):
            a, b, c = recall_counts(r, h, labels.get(i, []), f); S[name + "_hit"] += a; S[name + "_den"] += b
        if vocab_first is not None:
            fp, m = keyword_false_positives(r, h, vocab_first); S["kfp"] += fp; S["kw_matches"] += m
    out = {"utterances": len(refs), "ref_words": S["N"], "wer": 100 * S["we"] / max(1, S["N"]), "cer": 100 * S["ce"] / max(1, S["C"]),
           "kw_strict_hits": S["strict_hit"], "kw_strict_den": S["strict_den"], "kw_strict_recall": 100 * S["strict_hit"] / S["strict_den"] if S["strict_den"] else None,
           "kw_norm_hits": S["norm_hit"], "kw_norm_den": S["norm_den"], "kw_norm_recall": 100 * S["norm_hit"] / S["norm_den"] if S["norm_den"] else None}
    if vocab_first is not None: out.update({"kfp_count": S["kfp"], "kfp_rate_pct_of_ref_tokens": 100 * S["kfp"] / max(1, S["N"]), "vocab_matches_in_hyp": S["kw_matches"], "kfp_share_of_vocab_matches_pct": 100 * S["kfp"] / S["kw_matches"] if S["kw_matches"] else None})
    return out
