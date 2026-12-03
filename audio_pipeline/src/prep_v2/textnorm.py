"""Transcript normalisation compatible with the audited Gipformer1.5 tokenizer (UPPER-case vocabulary, no digits, no punctuation).

Base rule = notebook C83/C84 (NFC, upper, [^\\w\\s] -> space, collapse whitespace) plus controlled extensions:
  * digit tokens: controlled verbalisation (numbers.py) with NEEDS_REVIEW for uncertain cases;
  * apostrophe inside a word is JOINED (don't -> DONT) instead of splitting into "DON T" (English word preserved);
  * hyphen -> space (as notebook); underscore -> space (flagged);
  * meaning-bearing symbols that would be silently dropped (& + @ # = < > $ € ° ^ { } ~ | \\ * and '/' / '%' outside handled numbers)
    are recorded as SYMBOL_UNHANDLED (-> NEEDS_REVIEW) rather than silently deleted.
raw_text is never modified. Output keeps a per-raw-token alignment so downstream annotation can locate spans."""
import re, unicodedata
from . import NORMALIZATION_VERSION
from .numbers import verbalize
from .langdetect import core, VI_LETTERS

_ZW = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)
_ws = re.compile(r"\s+", re.UNICODE)
_apos_join = re.compile(r"(?<=\w)['’](?=\w)")
UNHANDLED_SYMBOLS = set("&+@#=<>$€°^{}~|\\*")
ALLOWED_LETTERS = set(VI_LETTERS) | set("abcdefghijklmnopqrstuvwxyz")

def nfc_ws(text):
    t = unicodedata.normalize("NFC", text or "").translate(_ZW)
    return _ws.sub(" ", t).strip()

def normalize(raw_text, cfg=None):
    """Return dict: normalized_text, candidate_text, segments (alignment), flags, number info, rules applied."""
    cfg = cfg or {}
    t = nfc_ws(raw_text)
    rules, flags = set(), set()
    if t != (raw_text or ""):
        rules.add("NFC_WS")
    toks = t.split(" ") if t else []
    segments = []
    num_types, num_notes, num_rules = [], [], set()
    n_conv = n_review = 0
    variant = False
    unhandled_syms = set()
    for i, tok in enumerate(toks):
        # keep sign/percent characters for number classification
        m = re.match(r"^[^\w$€]*(?P<c>[$€]?\w[\w.,:/%'’-]*?%?)[^\w%]*$", tok, re.UNICODE)
        c = m.group("c") if m else core(tok)
        seg = {"raw": tok, "kind": "plain", "number": None}
        replacement = tok
        if re.search(r"\d", c):
            prev = toks[i - 1] if i > 0 else None
            nxt = toks[i + 1] if i + 1 < len(toks) else None
            r = verbalize(c, prev, nxt, cfg)
            num_types.append(r["number_type"]); num_notes += r["notes"]
            seg["kind"] = "number"; seg["number"] = {k: r[k] for k in ("status", "number_type", "confidence", "notes", "candidate")}
            if r["status"] == "CONVERTED":
                n_conv += 1; num_rules.update(r["rules"])
                if r["confidence"] == "MEDIUM":
                    variant = True
                replacement = tok.replace(c, " ".join(r["words"]), 1)
                rules.update(r["rules"])
            else:
                n_review += 1
                if r["candidate"]:
                    seg["number"]["candidate_replacement"] = tok.replace(c, r["candidate"], 1)
        seg["pre"] = replacement
        segments.append(seg)
    # second pass: symbol/punctuation handling per segment
    out_tokens_all = []
    cand_tokens_all = []
    for seg in segments:
        s = seg["pre"]
        if _apos_join.search(s):
            rules.add("APOSTROPHE_JOIN"); s = _apos_join.sub("", s)
        if "-" in s.replace("–", "-"):
            rules.add("HYPHEN_TO_SPACE")
        if "_" in s:
            rules.add("UNDERSCORE_TO_SPACE"); flags.add("SYMBOL_UNDERSCORE"); unhandled_syms.add("_")
        for ch in s:
            if ch in UNHANDLED_SYMBOLS or (ch == "/" ) or (ch == "%"):
                unhandled_syms.add(ch)
        s2 = unicodedata.normalize("NFC", s).upper()
        s2 = re.sub(r"[^\w\s]|_", " ", s2, flags=re.UNICODE)
        words = [w for w in _ws.split(s2) if w]
        seg["norm_tokens"] = words
        out_tokens_all.append(words)
        cand = seg["number"].get("candidate_replacement") if seg["number"] else None
        if cand:
            c2 = re.sub(r"[^\w\s]|_", " ", unicodedata.normalize("NFC", cand).upper(), flags=re.UNICODE)
            cand_tokens_all.append([w for w in _ws.split(c2) if w])
        else:
            cand_tokens_all.append(words)
    flat = [w for ws in out_tokens_all for w in ws]
    normalized = " ".join(flat)
    candidate = " ".join(w for ws in cand_tokens_all for w in ws)
    if any(ch not in ALLOWED_LETTERS and ch.isalpha() and unicodedata.normalize("NFC", ch.lower()) not in ALLOWED_LETTERS
           for ch in normalized.lower() if ch.isalpha()):
        flags.add("ABNORMAL_CHAR")
    if unhandled_syms:
        flags.add("SYMBOL_UNHANDLED")
    if raw_text and (raw_text != raw_text.upper() or True):
        rules.add("UPPER"); rules.add("PUNCT_TO_SPACE") if re.search(r"[^\w\s]", t) else None
    if not toks:
        flags.add("EMPTY_AFTER_NORMALIZATION")
    if n_review and n_conv:
        nstatus = "PARTIAL_NEEDS_REVIEW"
    elif n_review:
        nstatus = "NEEDS_REVIEW"
    elif n_conv:
        nstatus = "ALL_CONVERTED"
    else:
        nstatus = "NO_NUMBER"
    if nstatus == "NO_NUMBER":
        conf = "NOT_APPLICABLE"
    elif n_review:
        conf = "REVIEW_REQUIRED"
    else:
        conf = "MEDIUM" if variant else "HIGH"
    return {
        "normalized_text": normalized, "candidate_text": candidate if candidate != normalized else None,
        "segments": segments, "flags": sorted(flags), "unhandled_symbols": sorted(unhandled_syms),
        "contains_number": bool(num_types), "number_type": sorted(set(num_types)),
        "number_normalization_status": nstatus, "normalization_confidence_category": conf,
        "normalization_notes": sorted(set(num_notes)),
        "normalization_rules_applied": sorted(r for r in rules if r),
        "numbers_converted": n_conv, "numbers_needing_review": n_review,
        "normalization_version": NORMALIZATION_VERSION,
    }

def baseline_notebook_norm(text):
    """Exactly the notebook C83/C84 function (used only to measure 'UNK before')."""
    t = unicodedata.normalize("NFC", str(text)).upper()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()
