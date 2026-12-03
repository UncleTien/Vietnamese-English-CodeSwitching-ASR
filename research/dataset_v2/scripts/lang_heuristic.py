"""Rule-based (documented) token language heuristic for Vietnamese text. TEXT-LEVEL ONLY, not gold.

Classes for a surface token (after NFC, punctuation stripped):
  vi_diacritic : letters all in the Vietnamese alphabet and at least one carries a Vietnamese diacritic/tone
  acronym      : ASCII letters, all upper-case, len>=2           (likely English/foreign acronym; also Vietnamese abbreviations!)
  en_strong    : ASCII letters only, len>=2, FAILS Vietnamese syllable grammar (e.g. help, hopefully, app, and)
  ascii_ambig  : ASCII letters only, PASSES Vietnamese syllable grammar (e.g. the, to, me, so, can, an) -> cannot decide
  other        : digits / mixed / non-Vietnamese letters
`likely_english` = acronym or en_strong. Ambiguous tokens are never counted as English.
Known failure modes: proper names (Vietnamese or foreign), brand names, toneless Vietnamese typed without diacritics,
foreign non-English words, English words that happen to be valid Vietnamese syllables, Vietnamese transliteration of English
(looks Vietnamese -> missed)."""
import re, unicodedata

VI_LETTERS = set("aàáảãạăằắẳẵặâầấẩẫậbcdđeèéẻẽẹêềếểễệghiìíỉĩịklmnoòóỏõọôồốổỗộơờớởỡợpqrstuùúủũụưừứửữựvxyỳýỷỹỵ")
ASCII_ONLY = re.compile(r"^[a-z]+$")
SYL = re.compile(r"^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|b|c|d|g|h|k|l|m|n|p|r|s|t|v|x)?[aeiouy]{1,3}(ch|ng|nh|c|m|n|p|t)?$")
_strip = re.compile(r"^[^\w]+|[^\w]+$", re.UNICODE)

def load_english_wordlist(path="/usr/share/dict/words"):
    try:
        return {w.strip().lower() for w in open(path, encoding="latin-1") if len(w.strip()) >= 2}
    except OSError:
        return set()

def classify(tok):
    t = unicodedata.normalize("NFC", _strip.sub("", tok))
    if not t:
        return "other"
    if t.isascii() and t.isalpha():
        if len(t) >= 2 and t.isupper():
            return "acronym"
        lo = t.lower()
        if len(lo) == 1:
            return "ascii_ambig"
        return "ascii_ambig" if SYL.match(lo) else "en_strong"
    lo = t.lower()
    if lo.isalpha() and all(c in VI_LETTERS for c in lo):
        return "vi_diacritic"
    return "other"

def likely_english(tok):
    return classify(tok) in ("acronym", "en_strong")
