import pytest
from prep_v2.numbers import cardinal, verbalize
from prep_v2.textnorm import normalize, baseline_notebook_norm, nfc_ws

def words(n): return " ".join(cardinal(n)[0])

@pytest.mark.parametrize("n,exp", [(0, "không"), (5, "năm"), (10, "mười"), (11, "mười một"), (15, "mười lăm"), (20, "hai mươi"), (21, "hai mươi mốt"),
    (24, "hai mươi tư"), (25, "hai mươi lăm"), (100, "một trăm"), (105, "một trăm linh năm"), (110, "một trăm mười"), (1000, "một nghìn"),
    (1005, "một nghìn không trăm linh năm"), (1050, "một nghìn không trăm năm mươi"), (50000000, "năm mươi triệu"),
    (123456789, "một trăm hai mươi ba triệu bốn trăm năm mươi sáu nghìn bảy trăm tám mươi chín")])
def test_cardinal(n, exp): assert words(n) == exp

def test_variant_flags():
    assert cardinal(24)[1] == {"TU_BON"} and cardinal(21)[1] == {"MOT_MOT"} and cardinal(105)[1] == {"LINH_LE"} and cardinal(2000)[1] == {"NGHIN_NGAN"}
    assert cardinal(50)[1] == set() and cardinal(7)[1] == set()

def test_converted_high_vs_medium():
    r = verbalize("50", "giá", "triệu"); assert r["status"] == "CONVERTED" and r["confidence"] == "HIGH"
    r = verbalize("24", "giá", "triệu"); assert r["status"] == "CONVERTED" and r["confidence"] == "MEDIUM" and any("VARIANT" in n for n in r["notes"])

def test_percent_decimal_ordinal_month():
    assert " ".join(verbalize("20%", None, None)["words"]) == "hai mươi phần trăm"
    r = verbalize("6.5", "giá", "triệu"); assert " ".join(r["words"]) == "sáu phẩy năm" and r["confidence"] == "MEDIUM"
    assert " ".join(verbalize("2", "thứ", "tuần")["words"]) == "hai" and " ".join(verbalize("4", "thứ", None)["words"]) == "tư"
    assert " ".join(verbalize("4", "tháng", None)["words"]) == "tư"

@pytest.mark.parametrize("tok,prev,nxt,typ", [("2024", "năm", None, "YEAR_OR_CARDINAL"), ("B2", None, None, "ALPHANUMERIC_IDENTIFIER"), ("VN30", None, None, "ALPHANUMERIC_IDENTIFIER"),
    ("2", "phase", "của", "NUMBER_NEAR_ENGLISH"), ("100", None, "million", "NUMBER_NEAR_ENGLISH"), ("07", "tháng", None, "LEADING_ZERO"), ("0912345678", None, None, "PHONE_NUMBER_OR_ID"),
    ("90134", "ở", "ngay", "LONG_NUMBER_NO_UNIT"), ("200.000", "giá", "đồng", "AMBIGUOUS_SEPARATOR"), ("10:30", None, None, "TIME"), ("1-1", None, None, "RANGE"),
    ("$500", None, None, "CURRENCY"), ("2.88%", None, None, "DECIMAL_MULTI_DIGIT"), ("1.0.0", None, None, "VERSION_OR_IP"), ("24/7", None, None, "FRACTION_OR_DATE"), ("250k", None, None, "ALPHANUMERIC_IDENTIFIER")])
def test_ambiguous_goes_to_review(tok, prev, nxt, typ):
    r = verbalize(tok, prev, nxt)
    assert r["status"] == "NEEDS_REVIEW" and r["number_type"] == typ and r["words"] is None and r["confidence"] is None

def test_year_has_candidate_but_not_applied():
    r = verbalize("2024", "năm", None); assert r["candidate"] == "hai nghìn không trăm hai mươi tư"
    n = normalize("năm 2024 rất tốt"); assert "2024" in n["normalized_text"] and n["number_normalization_status"] == "NEEDS_REVIEW" and "HAI NGHÌN" in n["candidate_text"]

def test_long_number_with_unit_converts():
    assert verbalize("50000", "giá", "đồng")["status"] == "CONVERTED"

# ---------------- text normalisation
def test_unicode_nfc_and_whitespace():
    nfd = "Tie\u0302\u0301ng  Việt\u00a0 tốt\u200b"      # decomposed + NBSP + ZWSP
    raw = nfd; n = normalize(raw)
    assert n["normalized_text"] == "TIẾNG VIỆT TỐT" and "NFC_WS" in n["normalization_rules_applied"]
    assert nfc_ws("  a \t b\n") == "a b"

def test_case_punct_diacritics_and_english_preserved():
    n = normalize("Chúng ta review dashboard và KPI, OK? Yes!")
    assert n["normalized_text"] == "CHÚNG TA REVIEW DASHBOARD VÀ KPI OK YES"

def test_apostrophe_join_hyphen_underscore():
    n = normalize("don't part-time snake_case Google’s")
    assert n["normalized_text"] == "DONT PART TIME SNAKE CASE GOOGLES"
    assert {"APOSTROPHE_JOIN", "HYPHEN_TO_SPACE", "UNDERSCORE_TO_SPACE"} <= set(n["normalization_rules_applied"]) and "SYMBOL_UNDERSCORE" in n["flags"]

def test_symbols_not_silently_dropped():
    n = normalize("Q&A và R&D"); assert "SYMBOL_UNHANDLED" in n["flags"] and "&" in n["unhandled_symbols"]
    assert "SYMBOL_UNHANDLED" in normalize("giá $5")["flags"]

def test_abnormal_chars_flagged_not_removed_silently():
    n = normalize("ɪ star 星"); assert "ABNORMAL_CHAR" in n["flags"] and "星" in n["normalized_text"]

def test_raw_text_never_modified_and_deterministic():
    raw = "  Giảm 20%   còn 6.5 triệu "; before = str(raw)
    a, b = normalize(raw), normalize(raw)
    assert raw == before and a["normalized_text"] == b["normalized_text"] and a["normalization_rules_applied"] == b["normalization_rules_applied"]

def test_number_fields():
    n = normalize("sau 2 tuần giảm 10% hoặc 6.5")
    assert n["contains_number"] and n["number_normalization_status"] == "ALL_CONVERTED" and n["normalization_confidence_category"] == "MEDIUM"
    n = normalize("không có số"); assert not n["contains_number"] and n["number_normalization_status"] == "NO_NUMBER" and n["normalization_confidence_category"] == "NOT_APPLICABLE"
    n = normalize("phase 2 và 50 triệu"); assert n["number_normalization_status"] == "PARTIAL_NEEDS_REVIEW" and n["normalization_confidence_category"] == "REVIEW_REQUIRED"

def test_baseline_matches_notebook_function():
    assert baseline_notebook_norm("Hôm nay, 20% OK!") == "HÔM NAY 20 OK"
