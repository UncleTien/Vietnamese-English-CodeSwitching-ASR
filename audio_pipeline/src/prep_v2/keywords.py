"""English keyword annotation (TEXT-LEVEL). Preserves original target_words; adds normalized_target_words, detected_english_*.

Nothing here is human verified. target_words are source anchors (not gold, not exhaustive); detected_* come from a spelling
heuristic (langdetect.py) and from locating target words in the transcript. No external APIs/LLMs, no Gipbench data, no dictionaries.
Spans are character offsets [start, end) into normalized_text and only exist if the text actually contains them."""
import re, unicodedata
from . import KEYWORD_ANNOTATION_VERSION
from .langdetect import english_kind, classify, core

METHOD = "TARGET_MATCH+SPELLING_HEURISTIC_V1"
_ws = re.compile(r"\s+")

def norm_word(w):
    """Normalise a single target word/phrase exactly like transcript tokens (UPPER, apostrophe join, hyphen/punct -> space)."""
    t = unicodedata.normalize("NFC", w or "")
    t = re.sub(r"(?<=\w)['’](?=\w)", "", t).upper()
    t = re.sub(r"[^\w\s]|_", " ", t)
    return _ws.sub(" ", t).strip()

def _find_seq(tokens, seq):
    n = len(seq); out = []
    if not n:
        return out
    for i in range(len(tokens) - n + 1):
        if tokens[i:i + n] == seq:
            out.append(i)
    return out

def _offsets(tokens):
    offs, pos = [], 0
    for t in tokens:
        offs.append((pos, pos + len(t))); pos += len(t) + 1
    return offs

def _exact_in_raw(raw_text, word):
    if not word:
        return False
    return re.search(r"(?<![\w])" + re.escape(word) + r"(?![\w])", raw_text) is not None

def match_target(raw_text, norm_tokens, word, surface=None):
    """Per-target status + located token position (first occurrence) or None."""
    cands = [w for w in (word, surface) if w]
    nw = [norm_word(w) for w in cands]
    cls = classify(word) if word else "other"
    for w in cands:
        if _exact_in_raw(raw_text, w):
            seq = norm_word(w).split()
            pos = _find_seq(norm_tokens, seq)
            status = "AMBIGUOUS" if cls == "ascii_ambig" else "EXACT_MATCH"
            return status, (pos[0], len(seq)) if pos else None
    for x in nw:
        seq = x.split(); pos = _find_seq(norm_tokens, seq)
        if pos:
            return ("AMBIGUOUS" if cls == "ascii_ambig" else "NORMALIZED_MATCH"), (pos[0], len(seq))
    for x in nw:  # partial: target is a proper prefix/substring of a token, or a token of >=3 chars is a prefix of target
        if len(x) >= 3 and " " not in x:
            for i, t in enumerate(norm_tokens):
                if (x in t or (len(t) >= 3 and t in x)) and t != x:
                    return "PARTIAL_MATCH", (i, 1)
    return "NO_MATCH", None

def aggregate_status(statuses):
    if not statuses:
        return "MISSING_LABEL"
    if all(s == "NO_MATCH" for s in statuses):
        return "NO_MATCH"
    if any(s in ("NO_MATCH", "PARTIAL_MATCH") for s in statuses):
        return "PARTIAL_MATCH"
    if any(s == "AMBIGUOUS" for s in statuses):
        return "AMBIGUOUS"
    if any(s == "NORMALIZED_MATCH" for s in statuses):
        return "NORMALIZED_MATCH"
    return "EXACT_MATCH"

def annotate(raw_text, norm, target_words, targets=None):
    """norm = textnorm.normalize(...) result. Returns the annotation dict (JSON-serialisable)."""
    segs = norm["segments"]
    tokens = [t for s in segs for t in s["norm_tokens"]]
    offs = _offsets(tokens)
    # token index range per raw segment
    ranges, k = [], 0
    for s in segs:
        ranges.append((k, k + len(s["norm_tokens"]))); k += len(s["norm_tokens"])
    # heuristic English raw tokens
    h_tok = set(); kinds = {}
    for si, s in enumerate(segs):
        if s["kind"] == "number":
            continue
        kd = english_kind(s["raw"])
        if kd and ranges[si][1] > ranges[si][0]:
            kinds[si] = kd
            h_tok.update(range(*ranges[si]))
    tw = list(target_words or [])
    surf = {}
    for t in (targets or []):
        surf.setdefault(t.get("word"), t.get("surface"))
    per, located = [], set()
    for w in tw:
        st, loc = match_target(raw_text, tokens, w, surf.get(w))
        entry = {"word": w, "normalized": norm_word(w), "status": st}
        if loc:
            a, n = loc; entry["token_start"], entry["token_end"] = a, a + n
            entry["start"], entry["end"] = offs[a][0], offs[a + n - 1][1]
            located.update(range(a, a + n))
        per.append(entry)
    status = aggregate_status([e["status"] for e in per])
    # detected spans = maximal runs of heuristic-English tokens (plus located targets), merged
    flagged = sorted(h_tok | located)
    spans, run = [], []
    for i in flagged + [None]:
        if run and (i is None or i != run[-1] + 1):
            a, b = run[0], run[-1]
            src = []
            if any(j in h_tok for j in run): src.append("HEURISTIC")
            if any(j in located for j in run): src.append("TARGET_MATCH")
            raw_caps = False
            for si, (x, y) in enumerate(ranges):
                if x <= a < y and si > 0 and segs[si]["raw"][:1].isupper() and not re.search(r"[.?!]$", segs[si - 1]["raw"]):
                    raw_caps = True
            spans.append({"start": offs[a][0], "end": offs[b][1], "text": " ".join(tokens[a:b + 1]), "token_start": a, "token_end": b + 1,
                          "n_tokens": b - a + 1, "sources": src,
                          "kind": "ACRONYM" if any(kinds.get(si) == "ACRONYM" for si, (x, y) in enumerate(ranges) if x <= a < y) else "WORD",
                          "proper_name_possible": raw_caps})
            run = []
        if i is not None:
            run.append(i)
    detected_words = [tokens[i] for i in flagged]
    assert all(norm["normalized_text"][s["start"]:s["end"]] == s["text"] for s in spans)
    labeled_located = bool(located)
    heur_overlap = bool(located & h_tok)
    if not tw:
        conf = "HEURISTIC_ONLY" if h_tok else "NO_EVIDENCE"
    elif status in ("EXACT_MATCH", "NORMALIZED_MATCH"):
        conf = "SOURCE_LABEL_AND_HEURISTIC" if heur_overlap else "SOURCE_LABEL_ONLY"
    elif labeled_located:
        conf = "SOURCE_LABEL_PARTIAL"
    else:
        conf = "LABEL_NOT_FOUND_IN_TEXT"
    unlabeled = len(h_tok - located)
    return {
        "target_words": tw,
        "normalized_target_words": [e["normalized"] for e in per],
        "detected_english_words": detected_words,
        "detected_english_spans": spans,
        "target_word_matches": per,
        "keyword_match_status": status,
        "keyword_annotation_method": METHOD,
        "keyword_annotation_version": KEYWORD_ANNOTATION_VERSION,
        "keyword_annotation_confidence_category": conf,
        "detected_english_token_count": len(h_tok | located),
        "heuristic_english_tokens_not_in_targets": unlabeled,
    }
