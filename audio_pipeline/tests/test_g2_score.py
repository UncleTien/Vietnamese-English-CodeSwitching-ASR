"""G2 scorer: positive controls on synthetic strings, and the full validation path with a perfect and a damaged hypothesis set (local metadata only)."""
import os, random, sys
import pytest
from conftest import REPO
for p in ("research/training_feasibility/g2",): sys.path.insert(0, os.path.join(REPO, p))
import g2_score as S

def test_error_counts_agree_with_an_independent_edit_distance_and_known_cases():
    rng = random.Random(0); V = "A B C D E".split()
    for _ in range(300):
        r = [rng.choice(V) for _ in range(rng.randint(1, 8))]; h = [rng.choice(V) for _ in range(rng.randint(0, 8))]; e = S.utt_errors(r, h)
        assert e["S"] + e["D"] + e["I"] == S.lev(r, h) and e["N"] == len(r)
    e = S.utt_errors("TÔI UPDATE APP".split(), "TÔI APP MỚI".split()); assert (e["D"], e["I"], e["S"]) == (1, 1, 0) or e["S"] == 2
    assert S.utt_errors(["AB"], ["AB"])["cerr"] == 0 and S.utt_errors(["BREAK", "DOWN"], ["BREAKDOWN"])["cerr"] == 0

def test_hypotheses_are_normalised_like_references():
    assert S.norm("Xin chào, mấy bạn!") == ["XIN", "CHÀO", "MẤY", "BẠN"] and S.norm("") == []

@pytest.mark.parametrize("hyp,cat", [("MÌNH BREAK DOWN NÓ", "spacing_only"), ("MÌNH NÓ", "deleted"), ("MÌNH PHÂN TÍCH NÓ", "replaced_by_vietnamese_with_diacritics"), ("MÌNH BRING NÓ", "replaced_by_ascii"), ("MÌNH BREAKDOWNS NÓ", "inflection")])
def test_miss_categories(hyp, cat):
    ref = "MÌNH BREAKDOWN NÓ".split(); h = hyp.split(); assert S.miss_category(ref, h, S.align(ref, h), (1, 2), "BREAKDOWN").startswith(cat)

def test_bootstrap_is_deterministic_and_clustered():
    rows = [{"we": i % 3, "N": 10, "c": i // 10} for i in range(100)]; a = S.boot(rows, "we", "N", "c"); assert a == S.boot(rows, "we", "N", "c") and a[0] <= S.rate(rows) <= a[1]

def test_validation_scoring_positive_and_negative_controls():
    M, dup, dis = S.load_context(); val = {s: r for s, r in M.items() if r["_split"] == "validation"}; assert len(val) == 1436
    perfect, *_ = S.score_validation({s: r["normalized_text"].lower() for s, r in val.items()}, M, dup, dis)
    k = perfect["keyword_recall"]
    assert perfect["overall"]["wer"] == 0 and perfect["overall"]["cer"] == 0 and (k["strict"]["hits"], k["strict"]["denominator"], k["strict"]["excluded_occurrences"]) == (1419, 1419, 101) and (k["normalized"]["denominator"], k["normalized"]["excluded_occurrences"]) == (1422, 98) and k["normalized"]["recall"] == 1.0
    assert k["strict"]["seen_in_train"]["denominator"] + k["strict"]["unseen_in_train"]["denominator"] == 1419 and sum(b["denominator"] for b in k["strict"]["by_train_frequency"].values()) == 1419
    empty, *_ = S.score_validation({s: "" for s in val}, M, dup, dis)
    assert empty["overall"]["wer"] == 1.0 and empty["keyword_recall"]["strict"]["hits"] == 0 and empty["english_keyword_error_analysis"]["strict_misses"] == 1419 and empty["english_keyword_error_analysis"]["categories"] == {"deleted": 1419}
    assert empty["heuristic_token_diagnostic"]["heuristic_english"]["token_accuracy"] == 0
    with pytest.raises(AssertionError): S.score_validation({s: "" for s in list(val)[1:]}, M, dup, dis)
