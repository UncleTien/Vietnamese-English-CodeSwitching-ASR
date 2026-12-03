"""G6 registered evaluation on synthetic fixtures (numpy only)."""
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/training_feasibility/g6/eval"))
import g6_evaluate as E
from g3 import metrics as M

norm = lambda t: t.split()
MODELS = ("A0", "E3", "control_pre", "control_post", "diverse_pre", "diverse_post")

def fixture(good_for=("diverse_post",), channels=20, per=2):
    refs, fl = {}, {}
    for i in range(channels * per):
        refs["u%03d" % i] = {"normalized_text": "XIN RAREWORD CHAO COMMON NEWWORD", "normalized_target_words": ["RAREWORD", "COMMON", "NEWWORD"], "channel_id": "c%d" % (i % channels)}
        fl["f%03d" % i] = {"text": "MOT HAI BA BON", "sentence_id": "s%d" % (i % channels)}
    hy = {}
    for m in MODELS:
        text = "XIN RAREWORD CHAO COMMON NEWWORD" if m in good_for else "XIN SAI CHAO COMMON SAI"
        hy[m] = {"confirmation": {i: text for i in refs}, "fleurs": {i: "MOT HAI BA BON" for i in fl}}
    return refs, fl, hy

def run(refs, fl, hy, freq={"RAREWORD": 2, "COMMON": 50}, dtypes={"RAREWORD", "COMMON", "NEWWORD"}):
    return E.analyse(refs, fl, hy, freq, dtypes, M.by_first(["COMMON", "RAREWORD"]), norm, replicates=500, seed=0)

def test_primary_shown_and_groups():
    r = run(*fixture())
    assert r["primary"]["verdict"] == "IMPROVEMENT_SHOWN" and r["primary"]["result"]["diff"] == 100.0 and r["primary"]["result"]["occurrences"] == 40
    assert r["noninferiority_overall_recall"]["shown"]
    g = r["lexical_groups"]["diverse_post"]
    assert (g["both"]["occurrences"], g["diverse_only"]["occurrences"], g["neither"]["occurrences"], g["control_only"]["occurrences"]) == (80, 40, 0, 0)
    assert r["bands"]["diverse_post"]["unseen"]["recall"] == 100.0 and r["bands"]["control_post"]["frequent"]["recall"] == 100.0
    assert r["exploratory_groups_diverse_vs_control"]["lexical_neither"]["diff"] is None
    assert r["confirmation"]["diverse_post"]["wer"] == 0 and r["confirmation"]["control_post"]["wer"] == 40.0

def test_no_difference_is_not_shown():
    r = run(*fixture(good_for=()))
    assert r["primary"]["verdict"] == "IMPROVEMENT_NOT_SHOWN" and r["primary"]["result"]["ci95"] == [0.0, 0.0]

def test_insufficient_channels_is_not_confirmatory():
    r = run(*fixture(channels=5, per=10))
    assert r["primary"]["verdict"].startswith("NOT_CONFIRMATORY") and "insufficient support" in r["primary"]["verdict"]

def test_missing_prediction_withholds_claim_and_is_removed_everywhere():
    refs, fl, hy = fixture(); del hy["control_pre"]["confirmation"]["u000"]
    r = run(refs, fl, hy)
    assert r["missing_predictions"]["confirmation"] == ["u000"] and r["counts"]["confirmation_utterances"] == 39
    assert r["primary"]["verdict"].startswith("NOT_CONFIRMATORY") and not r["noninferiority_overall_recall"]["shown"]
    assert r["confirmation"]["diverse_post"]["utterances"] == 39

def test_overall_noninferiority_fails_when_diverse_worse():
    r = run(*fixture(good_for=("control_post",)))
    assert not r["noninferiority_overall_recall"]["shown"] and r["primary"]["verdict"] == "IMPROVEMENT_NOT_SHOWN"

def test_false_positive_proxy_and_vietnamese_criteria():
    refs, fl, hy = fixture()
    hy["diverse_post"]["confirmation"] = {i: "XIN RAREWORD CHAO COMMON NEWWORD COMMON COMMON" for i in refs}
    hy["diverse_post"]["fleurs"] = {i: "MOT HAI BA SAI" for i in fl}
    v = run(refs, fl, hy)["vs_pretrained"]["diverse_post"]
    assert v["kfp_rate"]["diff"] == pytest.approx(40.0) and not v["T3"] and not v["T2_point"] and not v["T2_noninferiority_shown"]

def test_zero_denominator_and_holm():
    b = E.Boot({"a": 1, "b": 2}, ["a", "b"], 100, 0)
    assert b.compare([0, 0], [0, 0], [0, 0])["diff"] is None
    assert E.holm({"x": 0.01, "y": 0.04, "z": None}) == {"x": 0.02, "y": 0.04, "z": None}

def test_keyword_frequency_uses_labelled_occurrences():
    f = E.keyword_frequency([{"normalized_text": "A B A", "normalized_target_words": ["A"]}, {"normalized_text": "B", "normalized_target_words": ["C"]}])
    assert f == {"A": 1}
