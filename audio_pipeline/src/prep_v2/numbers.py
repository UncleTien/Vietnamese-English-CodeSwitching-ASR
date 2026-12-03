"""Controlled Vietnamese number verbalisation.

Only unambiguous *rules* are applied automatically; everything else is NEEDS_REVIEW with an optional candidate.
We never assume a digit string is read in Vietnamese: a number adjacent to a likely-English token is AMBIGUOUS_LANGUAGE.
Spoken variants that digits cannot disambiguate (mốt/một, tư/bốn, lăm/năm, linh/lẻ, nghìn/ngàn, phẩy/chấm) are *flagged*
(confidence_category=MEDIUM, note NUMBER_VARIANT_READING_RISK); no numeric confidence score is invented.
"""
import re
from .langdetect import classify, core

D = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
SCALES = ["", "nghìn", "triệu", "tỷ"]

def _group(n, inner):
    """Read 0<n<1000. inner=True when a higher non-zero group exists (so zero hundreds must be said). Returns (words, variants)."""
    h, t, u = n // 100, (n // 10) % 10, n % 10
    w, var = [], set()
    if h:
        w += [D[h], "trăm"]
    elif inner:
        w += ["không", "trăm"]
    if t == 0:
        if u:
            if h or inner:
                w.append("linh"); var.add("LINH_LE")
            w.append(D[u])
    elif t == 1:
        w.append("mười")
        if u:
            w.append("lăm" if u == 5 else D[u])
    else:
        w += [D[t], "mươi"]
        if u == 1: w.append("mốt"); var.add("MOT_MOT")
        elif u == 4: w.append("tư"); var.add("TU_BON")
        elif u == 5: w.append("lăm"); var.add("LAM_NAM")
        elif u: w.append(D[u])
    return w, var

def cardinal(n):
    """Canonical Vietnamese reading of 0 <= n < 10**12 -> (words list, variant set)."""
    if n == 0:
        return ["không"], set()
    groups = []
    while n:
        groups.append(n % 1000); n //= 1000
    words, var = [], set()
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        if g == 0:
            continue
        inner = any(groups[j] for j in range(i + 1, len(groups)))
        w, v = _group(g, inner)
        words += w; var |= v
        if i:
            words.append(SCALES[i]);
            if i == 1: var.add("NGHIN_NGAN")
            if i == 3: var.add("TY_TI")
    return words, var

_RE_INT = re.compile(r"^\d+$")
_RE_PCT = re.compile(r"^(\d+)(?:[.,](\d))?%$")
_RE_DEC1 = re.compile(r"^(\d+)[.,](\d)$")
_RE_THOU = re.compile(r"^\d{1,3}(?:\.\d{3}){2,}$")
_RE_THOU1 = re.compile(r"^\d{1,3}[.,]\d{3}$")
_RE_TIME = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?$")
_RE_SLASH = re.compile(r"^\d+(?:/\d+)+$")
_RE_RANGE = re.compile(r"^\d+(?:[.,]\d+)?-\d+(?:[.,]\d+)?%?$")
_RE_CUR_PRE = re.compile(r"^[$€]\d")
_RE_ALNUM = re.compile(r"^(?=.*\d)(?=.*[^\W\d_]).+$", re.UNICODE)
_RE_VERSION = re.compile(r"^\d+(?:\.\d+){2,}$")
_RE_DEC_ANY = re.compile(r"^\d+[.,]\d+%?$")

EN_NEIGHBOR = ("en_strong", "acronym")
# Vietnamese unit/scale words that make a long digit string a quantity (not an id/zip/phone) when they follow it
UNIT_WORDS = {"đồng", "đ", "vnd", "đô", "nghìn", "ngàn", "triệu", "tỷ", "tỉ", "người", "lượt", "cái", "lần", "năm", "tháng", "ngày", "giờ", "phút",
              "giây", "tuổi", "kg", "km", "cm", "mét", "ký", "tấn", "bạn", "câu", "bài", "trang", "điểm", "con", "chiếc", "hộ", "mẫu", "dòng", "từ"}

def _result(status, ntype, words=None, rules=(), conf=None, notes=(), candidate=None):
    return {"status": status, "number_type": ntype, "words": words, "rules": list(rules), "confidence": conf,
            "notes": list(notes), "candidate": candidate}

def _variant_result(ntype, words, var, rules, extra_notes=()):
    notes = list(extra_notes)
    if var:
        notes.append("NUMBER_VARIANT_READING_RISK:" + "+".join(sorted(var)))
    return _result("CONVERTED", ntype, words, rules, "MEDIUM" if var else "HIGH", notes)

def verbalize(tok_core, prev_tok=None, next_tok=None, cfg=None):
    """Classify and (if safe) verbalise a digit-containing CORE token. prev/next are raw neighbour tokens (or None)."""
    cfg = cfg or {}
    maxd = cfg.get("max_plain_integer_digits", 9)
    ylo, yhi = cfg.get("year_range", [1900, 2099])
    c = tok_core
    en_adj = any(t is not None and classify(t) in EN_NEIGHBOR for t in (prev_tok, next_tok))
    prev_l = (core(prev_tok).lower() if prev_tok else "")

    def review(ntype, note, cand=None):
        return _result("NEEDS_REVIEW", ntype, None, [], None, [note], cand)

    if _RE_CUR_PRE.match(c) or c.endswith(("đ", "₫")) and re.match(r"^[\d.,]+", c):
        return review("CURRENCY", "CURRENCY_READING_UNCERTAIN")
    if _RE_VERSION.match(c) and not _RE_THOU.match(c):
        return review("VERSION_OR_IP", "VERSION_OR_IDENTIFIER")
    if _RE_TIME.match(c):
        return review("TIME", "TIME_READING_UNCERTAIN")
    if _RE_SLASH.match(c):
        return review("FRACTION_OR_DATE", "SLASH_NUMBER_UNCERTAIN")
    if _RE_RANGE.match(c) and not _RE_INT.match(c):
        return review("RANGE", "RANGE_READING_UNCERTAIN")
    if _RE_ALNUM.match(c) and not _RE_PCT.match(c):
        return review("ALPHANUMERIC_IDENTIFIER", "ALPHANUMERIC_NOT_VERBALISED")
    # from here on the token is made of digits and . , %
    if en_adj:
        return review("NUMBER_NEAR_ENGLISH", "AMBIGUOUS_LANGUAGE_NEIGHBOUR_IS_ENGLISH")
    m = _RE_INT.match(c)
    if m:
        if c[0] == "0" and 9 <= len(c) <= 11:
            return review("PHONE_NUMBER_OR_ID", "PHONE_OR_IDENTIFIER_NOT_VERBALISED")
        if len(c) > 1 and c[0] == "0":
            return review("LEADING_ZERO", "LEADING_ZERO_READING_UNCERTAIN")
        if len(c) > maxd:
            return review("LONG_NUMBER", "TOO_LONG_OR_IDENTIFIER")
        n = int(c)
        next_l = core(next_tok).lower() if next_tok else ""
        if len(c) >= 5 and next_l not in UNIT_WORDS:
            return review("LONG_NUMBER_NO_UNIT", "LONG_DIGIT_STRING_MAY_BE_IDENTIFIER_ZIP_PHONE")
        if len(c) == 4 and ylo <= n <= yhi:
            w, v = cardinal(n)
            return review("YEAR_OR_CARDINAL", "YEAR_READING_UNCERTAIN", " ".join(w))
        if prev_l == "thứ" and 1 <= n <= 10:
            w = {1: ["nhất"], 4: ["tư"]}.get(n) or cardinal(n)[0]
            v = {"TU_BON"} if n == 4 else set()
            return _variant_result("ORDINAL", w, v, ["NUM_ORDINAL_THU"])
        if prev_l == "tháng" and 1 <= n <= 12:
            w = ["tư"] if n == 4 else cardinal(n)[0]
            v = {"TU_BON"} if n == 4 else ({"MOT_GIENG"} if n == 1 else set())
            return _variant_result("MONTH", w, v, ["NUM_MONTH"])
        w, v = cardinal(n)
        return _variant_result("CARDINAL", w, v, ["NUM_CARDINAL"])
    m = _RE_PCT.match(c)
    if m:
        ip, fp = m.group(1), m.group(2)
        if len(ip) > 1 and ip[0] == "0" and not (ip == "0"):
            return review("LEADING_ZERO", "LEADING_ZERO_READING_UNCERTAIN")
        if len(ip) > maxd:
            return review("LONG_NUMBER", "TOO_LONG_OR_IDENTIFIER")
        w, v = cardinal(int(ip))
        rules = ["NUM_PERCENT"]
        if fp is not None:
            w = w + ["phẩy", D[int(fp)]]; v = set(v) | {"PHAY_CHAM"}; rules.append("NUM_DECIMAL1")
        return _variant_result("PERCENT", w + ["phần", "trăm"], v, rules)
    m = _RE_DEC1.match(c)
    if m and not _RE_THOU1.match(c):
        ip, fp = m.group(1), m.group(2)
        if len(ip) > 1 and ip[0] == "0":
            return review("LEADING_ZERO", "LEADING_ZERO_READING_UNCERTAIN")
        w, v = cardinal(int(ip))
        return _variant_result("DECIMAL", w + ["phẩy", D[int(fp)]], set(v) | {"PHAY_CHAM"}, ["NUM_DECIMAL1"])
    if _RE_THOU.match(c):
        n = int(c.replace(".", ""))
        w, v = cardinal(n)
        return _variant_result("CARDINAL_THOUSANDS_SEP", w, v, ["NUM_CARDINAL", "NUM_THOUSANDS_DOT"], ["THOUSANDS_DOT_ASSUMED_VIETNAMESE_GROUPING"])
    if _RE_THOU1.match(c):
        return review("AMBIGUOUS_SEPARATOR", "THOUSANDS_OR_DECIMAL_AMBIGUOUS")
    if _RE_DEC_ANY.match(c):
        return review("DECIMAL_MULTI_DIGIT", "DECIMAL_READING_UNCERTAIN")
    return review("OTHER_NUMBER", "UNCLASSIFIED_NUMBER_PATTERN")
