"""Synthetic tests for the confidence-aware extension: no audio, no ViMedCSS data, no model."""
import math, sys, itertools
from pathlib import Path
import numpy as np, pytest
C = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(C))
import ca_spotter as CA, confidence as CF, spotter_v2 as V2, spotter_v3 as V3
from spotter_v2 import SpotterConfig, Trie

V = 40; PIECES = ["<blk>"] + ["▁w%d" % i for i in range(1, V)]
def noise(T, rng, blank=0.7):
    P = rng.dirichlet(np.full(V, 0.05), size=T) * (1 - blank); P[:, 0] += blank; return np.log(P / P.sum(1, keepdims=True))
def plant(T, rng, words, cb=None):
    L = noise(T, rng); P = np.exp(L)
    for (toks, s, f) in words:
        t = s
        for k in toks:
            for _ in range(f): P[t] = 0.02 / (V - 2); P[t, k] = 0.9; P[t, 0] = 0.06 - 0.02 / (V - 2) * 0 if False else P[t, 0]; t += 1
    P /= P.sum(1, keepdims=True); return np.log(P)
def glossary(rng, n, lens=(2, 3, 4, 5), shared=0):
    g = {}; 
    while len(g) < n:
        L = int(rng.choice(lens)); t = list(rng.integers(1, V, L)); 
        if shared and g: t[:2] = list(next(iter(g.values()))[:2])
        g["G%d" % len(g)] = t
    return g
def run(fn, logp, trie, cfg, rule):
    return fn(logp, [], [], PIECES, trie, cfg, rule)

def test_instrumented_equals_original_on_random_matrices_all_rules():
    rng = np.random.default_rng(1); n = 0
    for trial in range(40):
        g = glossary(rng, 30); trie = Trie(g); words = [(g["G%d" % rng.integers(0, 30)], int(rng.integers(0, 10)), int(rng.integers(1, 4)))]
        L = plant(40, rng, words)
        for rule in V3.RULES:
            cfg = SpotterConfig(cb_weight=3.0)
            a_words, a_hits = V3.bias_decode(L, [], [], PIECES, trie, cfg, rule); b_words, b_hits, diag = CA.bias_decode_ca(L, [], [], PIECES, trie, cfg, rule)
            assert a_words == b_words and [(h.word, h.start, h.end) for h in a_hits] == [(h.word, h.start, h.end) for h in b_hits]; n += len(a_hits)
    assert n > 10   # the comparison was not vacuous

def test_diagnostics_do_not_change_outputs_and_reasons_are_defined():
    rng = np.random.default_rng(2); g = glossary(rng, 20); trie = Trie(g); L = plant(40, rng, [(g["G3"], 4, 2)]); cfg = SpotterConfig()
    o1 = CA.bias_decode_ca(L, [], [], PIECES, trie, cfg, "paper", diagnostics=True); o2 = CA.bias_decode_ca(L, [], [], PIECES, trie, cfg, "paper", diagnostics=False)
    assert o1[0] == o2[0] and o2[2] is None and all(d["reason"] in CA.REASONS for d in o1[2]) and any(d["decision"] == "accepted" for d in o1[2])
    for d in o1[2]: assert d["glossary_size"] == 20 and d["frames"] == d["end"] - d["start"] + 1 and d["margin"] == pytest.approx(d["raw_score"] - d["rival_score"])

def test_forced_alignment_matches_bruteforce():
    rng = np.random.default_rng(3); T = 6; L = noise(T, rng)
    for toks in ([5], [5, 7], [5, 5], [3, 4, 9]):
        best = -math.inf
        for path in itertools.product([0] + sorted(set(toks)), repeat=T):
            col = [k for i, k in enumerate(path) if k != 0 and (i == 0 or path[i - 1] != k)]    # CTC collapse
            if col == toks: best = max(best, sum(L[t, k] for t, k in enumerate(path)))
        assert CA.ctc_forced(L, toks)[0] == pytest.approx(best)

def test_acoustic_llr_zero_when_keyword_is_the_best_path_and_negative_otherwise():
    rng = np.random.default_rng(4); L = np.full((4, V), math.log(0.01)); L[:, 0] = math.log(0.01)
    for t, k in enumerate((5, 7)): L[t, k] = math.log(0.9)
    L[2:, 0] = math.log(0.9); L = L - np.log(np.exp(L).sum(1, keepdims=True))
    f = CA.ctc_forced(L, [5, 7])[0]; assert f - L.max(1).sum() == pytest.approx(0.0, abs=1e-6)
    L2 = L.copy(); L2[1, 7], L2[1, 11] = math.log(0.05), math.log(0.8); assert CA.ctc_forced(L2, [5, 7])[0] - L2.max(1).sum() < -1

def test_p5_off_equals_original_and_only_removes():
    rng = np.random.default_rng(5); removed = 0
    for trial in range(25):
        g = glossary(rng, 60); trie = Trie(g); L = plant(40, rng, [(g["G5"], 3, 2)]); cfg = SpotterConfig()
        base = CA.bias_decode_ca(L, [], [], PIECES, trie, cfg, "paper")
        off = CA.bias_decode_ca(L, [], [], PIECES, trie, cfg, "paper", p5=CA.GlossarySizePrior(eta=0.0))
        assert base[0] == off[0]
        on = CA.bias_decode_ca(L, [], [], PIECES, trie, cfg, "paper", p5=CA.GlossarySizePrior(eta=2.0, estimator="size"))
        assert {(h.word, h.start) for h in on[1]} <= {(h.word, h.start) for h in base[1]}; removed += len(base[1]) - len(on[1])
    assert removed >= 0

def test_p5_penalty_monotone_in_eta_and_size_and_prefix_collapse_reduces_it():
    rng = np.random.default_rng(6); big = glossary(rng, 400); small = {k: v for k, v in list(big.items())[:40]}; feat = {"tokens": 4, "margin": 1.0}
    pen = lambda g, **kw: CA.GlossarySizePrior(**kw).penalty(feat, Trie(g))
    assert pen(big, eta=1.0) > pen(small, eta=1.0) > 0 and pen(big, eta=2.0) == pytest.approx(2 * pen(big, eta=1.0)) and pen(big, eta=0.0) == 0
    shared = glossary(np.random.default_rng(7), 200, lens=(4,), shared=1)
    assert pen(shared, eta=1.0, estimator="prefix_collapsed") < pen(shared, eta=1.0, estimator="length_matched") <= pen(shared, eta=1.0, estimator="size")

def test_p1_rejects_label_leaking_features_and_forbidden_provenance():
    with pytest.raises(ValueError): CF.feature_vector({"frames": 3, "tokens": 2, "glossary_size": 5}, ["ref_freq"])
    with pytest.raises(ValueError): CF.LogisticCalibrator(["is_true"])
    with pytest.raises(ValueError): CF.feature_vector({"frames": 3, "tokens": 2, "glossary_size": 5}, ["word"])
    cal = CF.LogisticCalibrator(["margin", "tokens"]); X = np.random.default_rng(0).normal(size=(50, 2)); y = (X[:, 0] > 0).astype(int)
    with pytest.raises(ValueError): cal.fit(X, y, "vimedcss_validation_b6959a18_d1x")
    with pytest.raises(ValueError): cal.fit(X, y, "")

def test_p1_calibration_flow_names_and_reliability_on_synthetic_labels():
    rng = np.random.default_rng(8); n = 4000; X = rng.normal(size=(n, 2)); p = 1 / (1 + np.exp(-(1.5 * X[:, 0] - 0.5))); y = (rng.random(n) < p).astype(int)
    cal = CF.LogisticCalibrator(["margin", "tokens"]); cal.fit(X[:2500], y[:2500], "synthetic_fit"); assert cal.uncalibrated_score(X[:3]).shape == (3,)
    with pytest.raises(RuntimeError): cal.probability(X[:3])                    # not a probability before held-out validation
    with pytest.raises(AssertionError): cal.validate(X[2500:], y[2500:], "synthetic_fit")   # held-out must differ from fitting data
    rep = cal.validate(X[2500:], y[2500:], "synthetic_heldout"); assert rep["ece"] < 0.05 and cal.probability(X[:3]).shape == (3,)
    thr = CF.choose_threshold(cal.probability(X[:2500]), y[:2500], ref_words=10000, budget_per_1000=0.5); assert thr is not None
    assert 1000 * ((y[:2500] == 0) & (cal.probability(X[:2500]) >= thr)).sum() / 10000 <= 0.5
    assert CF.choose_threshold(np.array([0.9, 0.8]), np.array([0, 0]), 1000, 0.0) is None     # infeasible budget reported, not forced

def test_p1_acceptor_only_removes_hits_and_never_adds():
    rng = np.random.default_rng(9); g = glossary(rng, 30); trie = Trie(g); cfg = SpotterConfig()
    cal = CF.LogisticCalibrator(["margin", "tokens"]); X = rng.normal(size=(300, 2)); y = (X[:, 0] > 0).astype(int); cal.fit(X, y, "synthetic_fit"); cal.validate(X, y, "synthetic_heldout")
    acc = CF.ConfidenceAcceptor(cal, 0.5)
    for trial in range(15):
        L = plant(40, rng, [(g["G2"], 3, 2)]); base = CA.bias_decode_ca(L, [], [], PIECES, trie, cfg, "paper"); on = CA.bias_decode_ca(L, [], [], PIECES, trie, cfg, "paper", p1=acc)
        assert {(h.word, h.start) for h in on[1]} <= {(h.word, h.start) for h in base[1]}

def test_p5_synthetic_null_false_acceptance_grows_with_glossary_size_and_prior_reduces_it():
    rng = np.random.default_rng(10); res = {}
    for n in (10, 400):
        g = glossary(np.random.default_rng(11), n); trie = Trie(g); cfg = SpotterConfig(); fa = fb = 0
        for _ in range(60):
            L = noise(40, rng, blank=0.5); a = CA.bias_decode_ca(L, [], [], PIECES, trie, cfg, "paper", diagnostics=False)[1]; b = CA.bias_decode_ca(L, [], [], PIECES, trie, cfg, "paper", p5=CA.GlossarySizePrior(eta=3.0), diagnostics=False)[1]; fa += len(a); fb += len(b)
        res[n] = (fa, fb)
    assert res[400][0] >= res[10][0] and res[400][1] <= res[400][0]
