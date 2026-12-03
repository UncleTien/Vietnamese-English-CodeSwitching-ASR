import pytest
from prep_v2.langdetect import classify, english_kind
from prep_v2.textnorm import normalize
from prep_v2.keywords import annotate, norm_word, aggregate_status

@pytest.mark.parametrize("tok,cls", [("help", "en_strong"), ("hopefully", "en_strong"), ("GPU", "acronym"), ("Kellogg,", "en_strong"), ("part-time", "en_strong"),
    ("không", "vi_diacritic"), ("anh", "ascii_ambig"), ("ba", "ascii_ambig"), ("the", "ascii_ambig"), ("deep", "ascii_ambig"), ("e-mail", "en_strong"), ("2024", "number"), ("don't", "en_strong")])
def test_classify(tok, cls): assert classify(tok) == cls

def test_known_blind_spots_documented():
    # English words that fit Vietnamese syllable grammar are NOT detected (documented limitation, not a bug to hide)
    assert english_kind("deep") is None and english_kind("tip") is None and english_kind("chain") is None
    # proper names are indistinguishable from English by spelling
    assert english_kind("Starbucks") == "WORD"

def ann(raw, tw, targets=None):
    n = normalize(raw); return n, annotate(raw, n, tw, targets)

def test_exact_and_span_offsets():
    n, a = ann("mình dùng GPU để train model", ["gpu"])
    assert a["keyword_match_status"] in ("NORMALIZED_MATCH", "EXACT_MATCH")
    for s in a["detected_english_spans"]:
        assert n["normalized_text"][s["start"]:s["end"]] == s["text"]          # spans exist in text
    assert "GPU" in a["detected_english_words"] and "MODEL" in a["detected_english_words"]

def test_exact_match_case_sensitive_raw():
    _, a = ann("cái count này", ["count"]); assert a["keyword_match_status"] == "EXACT_MATCH"
    _, a = ann("cổ phiếu BVH hôm qua", ["bvh"]); assert a["keyword_match_status"] == "NORMALIZED_MATCH"

def test_partial_no_match_missing_ambiguous():
    assert ann("submit form rồi validate", ["valid"])[1]["keyword_match_status"] == "PARTIAL_MATCH"
    assert ann("Còn and end value thì", ["everywhere"])[1]["keyword_match_status"] == "NO_MATCH"
    assert ann("hôm nay trời đẹp", [])[1]["keyword_match_status"] == "MISSING_LABEL"
    assert ann("thì can do", ["can"])[1]["keyword_match_status"] == "AMBIGUOUS"          # 'can' is also a valid Vietnamese-looking syllable

def test_hyphenated_and_multiword():
    n, a = ann("làm part-time trong lĩnh vực event", ["part-time"])
    assert a["keyword_match_status"] == "EXACT_MATCH" and a["normalized_target_words"] == ["PART TIME"]
    sp = [s for s in a["detected_english_spans"] if "PART TIME" in s["text"]]
    assert sp and sp[0]["n_tokens"] >= 2
    _, a = ann("decision making cũng hay", ["decision-making"]); assert a["keyword_match_status"] == "NORMALIZED_MATCH"

def test_toneless_vietnamese_not_flagged_as_english():
    _, a = ann("anh em cho ba hai", ["anh"])
    assert a["detected_english_words"] == [] or "ANH" in a["detected_english_words"]   # located target only
    assert not [s for s in a["detected_english_spans"] if "HEURISTIC" in s["sources"]]

def test_proper_name_flag_and_no_gold_claim():
    _, a = ann("hôm qua ở Kellogg em học", ["kellogg"])
    assert any(s["proper_name_possible"] for s in a["detected_english_spans"]) and a["keyword_annotation_confidence_category"].startswith("SOURCE_LABEL")

def test_no_span_for_absent_target_and_target_words_preserved():
    tw = ["Everywhere", "x"]; n, a = ann("không có gì", tw)
    assert a["target_words"] == ["Everywhere", "x"] and tw == ["Everywhere", "x"] and a["detected_english_spans"] == []

def test_aggregate_precedence():
    assert aggregate_status(["EXACT_MATCH", "NO_MATCH"]) == "PARTIAL_MATCH"
    assert aggregate_status(["NO_MATCH", "NO_MATCH"]) == "NO_MATCH"
    assert aggregate_status(["EXACT_MATCH", "NORMALIZED_MATCH"]) == "NORMALIZED_MATCH"
    assert aggregate_status(["EXACT_MATCH", "AMBIGUOUS"]) == "AMBIGUOUS"

def test_norm_word():
    assert norm_word("step-by-step") == "STEP BY STEP" and norm_word("don't") == "DONT"
