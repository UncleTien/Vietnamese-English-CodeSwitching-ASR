"""REFERENCE implementation of the PROPOSED auxiliary metric EFP_1000 (specification: ../efp_metric_spec.md). It is NOT the Gipbench scorer, does not change it or T3, and has been run only on synthetic strings.
Inputs are ALREADY NORMALISED strings (the frozen normaliser is applied by the caller, symmetrically). The English lexicon and the Vietnamese-syllable test are INJECTED: this module ships neither."""

def align(ref, hyp):
    """Levenshtein with unit costs. Deterministic backtrace from the end: diagonal (match/substitution) first, then deletion, then insertion. -> [(op, ref_index|None, hyp_index|None)] with op in {'=', 'S', 'D', 'I'}."""
    n, m = len(ref), len(hyp); d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1): d[i][0] = i
    for j in range(1, m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1): d[i][j] = min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]): ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", i - 1, j - 1)); i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1: ops.append(("D", i - 1, None)); i -= 1
        else: ops.append(("I", None, j - 1)); j -= 1
    return ops[::-1]

def token_class(tok, lexicon, is_vi_syllable):
    """'english' = in the frozen lexicon AND not a valid Vietnamese syllable AND >= 2 ASCII letters; 'ambiguous' = in the lexicon but also a valid Vietnamese syllable (never counted); 'vietnamese'; 'other' (non-Vietnamese, not in the lexicon)."""
    vi = bool(is_vi_syllable(tok)); en = len(tok) >= 2 and tok.isascii() and tok.isalpha() and tok in lexicon
    if en: return "ambiguous" if vi else "english"
    return "vietnamese" if vi else "other"

def score(pairs, lexicon, is_vi_syllable):
    """pairs = [(utt_id, ref_string, hyp_string)]. Micro aggregation: EFP_1000 = 1000 * sum(English insertions + English substitutions) / sum(reference tokens). Utterances with an EMPTY reference are outside both
    numerator and denominator and are reported separately. Returns counts; efp_1000 is None when there are no reference tokens."""
    if not lexicon: raise ValueError("an explicit frozen English lexicon is required")
    t = {"utterances": 0, "ref_tokens": 0, "english_insertions": 0, "english_substitutions": 0, "utterances_with_fp": 0, "fp_spans": 0, "ambiguous_excluded": 0, "other_non_vietnamese": 0,
         "empty_ref_utterances": 0, "empty_ref_english_tokens": 0, "no_english_ref_ref_tokens": 0, "no_english_ref_events": 0, "per_utterance": {}}
    seen = set()
    for uid, ref_s, hyp_s in pairs:
        if uid in seen: raise ValueError("duplicate utterance id %r" % uid)
        seen.add(uid); ref, hyp = ref_s.split(), hyp_s.split()
        if not ref:
            t["empty_ref_utterances"] += 1; t["empty_ref_english_tokens"] += sum(token_class(x, lexicon, is_vi_syllable) == "english" for x in hyp); continue
        events, positions = 0, []
        for op, _, j in align(ref, hyp):
            if op not in ("S", "I"): continue
            c = token_class(hyp[j], lexicon, is_vi_syllable)
            if c == "english": t["english_insertions" if op == "I" else "english_substitutions"] += 1; events += 1; positions.append(j)
            elif c == "ambiguous": t["ambiguous_excluded"] += 1
            elif c == "other": t["other_non_vietnamese"] += 1
        t["utterances"] += 1; t["ref_tokens"] += len(ref); t["utterances_with_fp"] += bool(events); t["per_utterance"][uid] = {"ref_tokens": len(ref), "events": events}
        t["fp_spans"] += sum(1 for k, p in enumerate(positions) if k == 0 or p != positions[k - 1] + 1)
        if not any(token_class(x, lexicon, is_vi_syllable) == "english" for x in ref): t["no_english_ref_ref_tokens"] += len(ref); t["no_english_ref_events"] += events
    ev = t["english_insertions"] + t["english_substitutions"]; t["events"] = ev
    t["efp_1000"] = (1000.0 * ev / t["ref_tokens"]) if t["ref_tokens"] else None
    t["efp_1000_refs_without_english"] = (1000.0 * t["no_english_ref_events"] / t["no_english_ref_ref_tokens"]) if t["no_english_ref_ref_tokens"] else None
    t["utterance_fp_rate"] = (t["utterances_with_fp"] / t["utterances"]) if t["utterances"] else None
    return t
