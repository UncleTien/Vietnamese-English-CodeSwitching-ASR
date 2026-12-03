"""Rule-based token language heuristic (TEXT-LEVEL, not gold, not human verified). Deterministic, no external word lists.

Token classes (on a CORE token = surface token without surrounding punctuation):
  vi_diacritic : all letters in the Vietnamese alphabet and >=1 diacritic/tone letter
  acronym      : ASCII letters, all upper-case, len>=2
  en_strong    : ASCII letters, len>=2, does NOT fit Vietnamese syllable grammar (e.g. help, hopefully, app, and)
  ascii_ambig  : ASCII letters that fit the grammar (the, to, me, so, can, an, ba, anh ...) -> undecidable here
  number / other
Hyphen/apostrophe compounds are split into parts (part-time, e-mail, don't). A raw token is `likely_english` iff it has >=1
acronym/en_strong part and no vi_diacritic part. Ambiguous tokens are never counted as English by themselves.
Known blind spots (documented, tested): proper names/brands are indistinguishable from English; English words that fit the
Vietnamese syllable grammar (deep, tip, meet, eat, try, out ...); English transliterated into Vietnamese orthography; toneless Vietnamese
typed without diacritics that does not fit the grammar."""
import re, unicodedata

VI_LETTERS = set("aàáảãạăằắẳẵặâầấẩẫậbcdđeèéẻẽẹêềếểễệghiìíỉĩịklmnoòóỏõọôồốổỗộơờớởỡợpqrstuùúủũụưừứửữựvxyỳýỷỹỵ")
SYL = re.compile(r"^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|b|c|d|g|h|k|l|m|n|p|r|s|t|v|x)?[aeiouy]{1,3}(ch|ng|nh|c|m|n|p|t)?$")
_strip = re.compile(r"^[^\w]+|[^\w]+$", re.UNICODE)
_part_split = re.compile(r"[-'’]")
_contraction = re.compile(r"^[A-Za-z]+['’](?:t|s|re|ll|ve|d|m)$", re.I)

def core(tok):
    return unicodedata.normalize("NFC", _strip.sub("", tok))

def classify_part(p):
    if not p:
        return "other"
    if p.isdigit():
        return "number"
    if p.isascii() and p.isalpha():
        if len(p) >= 2 and p.isupper():
            return "acronym"
        lo = p.lower()
        if len(lo) == 1:
            return "ascii_ambig"
        return "ascii_ambig" if SYL.match(lo) else "en_strong"
    lo = p.lower()
    if lo.isalpha() and all(c in VI_LETTERS for c in lo):
        return "vi_diacritic"
    return "other"

def classify(tok):
    """Class of a raw token. Compounds: returns the 'strongest' class among parts (en_strong/acronym win over ambig)."""
    c = core(tok)
    if not c:
        return "other"
    if _contraction.search(c):       # English clitics (don't, it's, we're, I'll, they've): apostrophe + t/s/re/ll/ve/d/m
        return "en_strong"
    parts = [p for p in _part_split.split(c) if p]
    classes = [classify_part(p) for p in parts] or ["other"]
    if "vi_diacritic" in classes:
        return "vi_diacritic"
    for k in ("acronym", "en_strong"):
        if k in classes:
            return k
    for k in ("ascii_ambig", "number"):
        if k in classes:
            return k
    return "other"

def likely_english(tok):
    return classify(tok) in ("acronym", "en_strong")

def english_kind(tok):
    """'ACRONYM' | 'WORD' | None for a raw token."""
    k = classify(tok)
    return {"acronym": "ACRONYM", "en_strong": "WORD"}.get(k)
