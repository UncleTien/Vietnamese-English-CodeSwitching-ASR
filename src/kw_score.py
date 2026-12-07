"""Keyword recall / precision / F1 and insertion rate from word alignments, plus WER and CER. Stdlib only. A listed phrase may be several words."""
import collections


def align(ref, hyp):
    """[(op, i, j)] Levenshtein backtrace; op in '=', 'S', 'D', 'I'."""
    n, m = len(ref), len(hyp)
    D = [[i + j if i == 0 or j == 0 else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), D[i - 1][j] + 1, D[i][j - 1] + 1)
    ops, i, j = [], n, m
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", i - 1, j - 1)); i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            ops.append(("D", i - 1, None)); i -= 1
        else:
            ops.append(("I", None, j - 1)); j -= 1
    return ops[::-1]


def spans(words, phrase):
    p, k, out, i = phrase.split(), len(phrase.split()), [], 0
    while i + k <= len(words):
        if words[i:i + k] == p: out.append((i, i + k)); i += k
        else: i += 1
    return out


def score_utterance(ref, hyp, phrases):
    ops = align(ref, hyp); match = {i: j for o, i, j in ops if o == "="}
    c = collections.Counter(words=len(ref), errors=sum(o != "=" for o, _, _ in ops), chars=len("".join(ref)))
    c["char_errors"] = sum(o != "=" for o, _, _ in align(list("".join(ref)), list("".join(hyp))))
    for p in phrases:
        r, h = spans(ref, p), spans(hyp, p)
        hits = 0
        for a, b in r:
            js = [match.get(i) for i in range(a, b)]
            if None not in js and js == list(range(js[0], js[0] + b - a)) and (js[0], js[0] + b - a) in h: hits += 1
        c["ref_kw"] += len(r); c["hyp_kw"] += len(h); c["tp"] += hits; c["fp"] += len(h) - hits; c["fn"] += len(r) - hits
    return c


def summarise(counts):
    t = collections.Counter()
    for c in counts: t.update(c)
    ratio = lambda a, b: None if not b else 100.0 * a / b
    rec, pre = ratio(t["tp"], t["tp"] + t["fn"]), ratio(t["tp"], t["tp"] + t["fp"])
    return {"counts": dict(t), "recall": rec, "precision": pre, "f1": None if not rec or not pre else 2 * rec * pre / (rec + pre),
            "false_listed_per_100_ref_words": ratio(t["fp"], t["words"]), "wer": ratio(t["errors"], t["words"]), "cer": ratio(t["char_errors"], t["chars"])}
