"""Synthetic unit tests of the PROPOSED EFP_1000 reference. Toy lexicon and toy syllable set written here: not real resources, no benchmark text, no real data."""
import os, sys
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import efp_reference as E
VI = {"tôi", "thích", "học", "máy", "hôm", "nay", "ai", "to", "can", "me", "an", "em", "đi", "làm", "vi", "đê", "ô"}
LEX = {"meeting", "deadline", "online", "machine", "learning", "ai", "to", "can", "me", "an", "video", "dont", "a"}
S = lambda ref, hyp: E.score([("u", ref, hyp)], LEX, VI.__contains__)

def test_insertions_and_substitutions_count_deletions_and_matches_do_not():
    r = S("tôi thích học máy", "tôi thích meeting học deadline"); assert r["english_insertions"] + r["english_substitutions"] == 2 and r["ref_tokens"] == 4 and r["efp_1000"] == 500.0
    assert S("tôi thích học máy", "tôi học")["events"] == 0
    assert S("tôi thích meeting hôm nay", "tôi thích meeting hôm nay")["events"] == 0                    # English present in the reference and recognised: not a false positive

def test_substitution_vs_insertion_and_wrong_english_for_english():
    r = S("hôm nay", "hôm online"); assert (r["english_substitutions"], r["english_insertions"]) == (1, 0)
    r = S("hôm nay", "hôm nay online"); assert (r["english_substitutions"], r["english_insertions"]) == (0, 1)
    assert S("tôi thích meeting", "tôi thích deadline")["english_substitutions"] == 1

def test_ambiguous_tokens_and_non_lexicon_tokens_are_never_counted_but_are_reported():
    r = S("em đi làm", "em to can me an đi làm"); assert r["events"] == 0 and r["ambiguous_excluded"] == 4
    r = S("em đi", "em zyx nguyễnx đi"); assert r["events"] == 0 and r["other_non_vietnamese"] == 2                   # names / acronyms outside the lexicon: 'other', not FP
    assert S("em đi", "em a đi")["events"] == 0                                                                      # single letters never count
    assert E.token_class("ai", LEX, VI.__contains__) == "ambiguous"

def test_multiword_spans_count_per_token_and_report_spans():
    r = S("tôi thích học máy", "tôi thích machine learning online máy"); assert r["events"] >= 2 and r["fp_spans"] == 1
    r = S("em đi làm hôm nay", "meeting em đi làm hôm nay deadline"); assert r["events"] == 2 and r["fp_spans"] == 2

def test_loanword_spelled_differently_is_counted_and_same_spelling_is_not():
    assert S("em làm video", "em làm video")["events"] == 0
    assert S("em làm vi đê ô", "em làm video")["events"] == 1                                                       # documented limitation of the lower-bound reading

def test_empty_reference_is_outside_numerator_and_denominator_and_reported():
    r = E.score([("a", "", "meeting online"), ("b", "hôm nay", "hôm nay")], LEX, VI.__contains__); assert r["ref_tokens"] == 2 and r["events"] == 0 and r["empty_ref_utterances"] == 1 and r["empty_ref_english_tokens"] == 2
    r = E.score([("a", "", "meeting")], LEX, VI.__contains__); assert r["efp_1000"] is None and r["utterance_fp_rate"] is None

def test_micro_aggregation_is_not_the_mean_of_utterance_rates_and_restricted_variant():
    r = E.score([("a", "em", "em meeting"), ("b", "em đi làm hôm nay em đi làm hôm", "em đi làm hôm nay em đi làm hôm")], LEX, VI.__contains__)
    assert r["efp_1000"] == 100.0 and r["utterance_fp_rate"] == 0.5 and r["per_utterance"]["a"] == {"ref_tokens": 1, "events": 1}
    r = E.score([("a", "em meeting", "em meeting online"), ("b", "em đi", "em đi deadline")], LEX, VI.__contains__); assert r["efp_1000"] == 500.0 and r["efp_1000_refs_without_english"] == 500.0 and r["no_english_ref_ref_tokens"] == 2

def test_alignment_is_deterministic_with_the_documented_tie_break():
    assert E.align(["a", "b"], ["b"]) == [("D", 0, None), ("=", 1, 0)]
    assert E.align(["x"], ["y", "z"]) == [("I", None, 0), ("S", 0, 1)] and E.align([], ["y"]) == [("I", None, 0)] and E.align(["x"], []) == [("D", 0, None)]

def test_guards():
    with pytest.raises(ValueError): E.score([("a", "x", "x")], set(), VI.__contains__)
    with pytest.raises(ValueError): E.score([("a", "x", "x"), ("a", "x", "x")], LEX, VI.__contains__)
