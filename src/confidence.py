"""P1: confidence-aware acceptance for the CTC word spotter. NumPy only.

Separation of concerns: features come from ca_spotter.candidate_features (acoustic evidence); the spotter score is the keyword score; THIS module estimates a
confidence; ConfidenceAcceptor makes the decision; fusion stays in ca_spotter/spotter_v2.
Rules enforced in code:
  * only features on ALLOWED_FEATURES (computable at decoding time without any reference) can be used; names that encode references/labels are refused;
  * a score is called `uncalibrated_score` until a calibrator is fitted AND a reliability report on held-out data exists; only then `probability` is returned;
  * fitting refuses the provenance of the completed exploratory evaluation data (and anything not declared)."""
import math
import numpy as np

ALLOWED_FEATURES = ("margin", "acoustic_llr", "mean_nonblank_post", "min_token_post", "blank_mean", "blank_max", "tokens", "frames_per_token", "score_per_frame", "score_per_token",
                    "competitor_margin", "n_overlapping_candidates", "n_base_words_replaced", "glossary_size_log", "position_frac")
FORBIDDEN_FEATURES = ("ref_freq", "reference_frequency", "ref_present", "in_reference", "is_true", "label", "tp", "fp", "keyword_in_reference", "term_count_in_reference", "evaluation_label", "baseline_correct")
FORBIDDEN_PROVENANCE = ("vimedcss_validation_b6959a18_d1x",)       # the completed exploratory evaluation set: observed; may not fit or select anything
_CLIP = 30.0

def feature_vector(feat, names):
    for n in names:
        if n in FORBIDDEN_FEATURES: raise ValueError("feature %r would leak reference/label information" % n)
        if n not in ALLOWED_FEATURES: raise ValueError("feature %r is not on the allowlist" % n)
    f = dict(feat); f["frames_per_token"] = f["frames"] / max(1, f["tokens"]); f["glossary_size_log"] = math.log(max(1, f["glossary_size"]))
    out = []
    for n in names:
        v = f.get(n); out.append(0.0 if v is None else float(np.clip(v, -_CLIP, _CLIP)))   # None (e.g. no competitor) -> 0 and an explicit missing flag is not modelled (documented limitation)
    return np.array(out)

class LogisticCalibrator:
    """L2-regularised logistic regression (Newton / IRLS) on standardised features."""
    def __init__(self, names, l2=1.0):
        for n in names: feature_vector({"frames": 1, "tokens": 1, "glossary_size": 1, **{k: 0.0 for k in ALLOWED_FEATURES}}, [n])
        self.names, self.l2, self.fitted, self.report = list(names), float(l2), False, None
    def fit(self, X, y, provenance):
        if provenance in FORBIDDEN_PROVENANCE: raise ValueError("refusing to fit on %r: observed exploratory evaluation data" % provenance)
        if not provenance: raise ValueError("provenance of the calibration data must be declared")
        X = np.asarray(X, float); y = np.asarray(y, float); self.mu, self.sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]; w = np.zeros(Z.shape[1]); R = np.eye(len(w)) * self.l2; R[0, 0] = 0
        for _ in range(100):
            p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30))); g = Z.T @ (p - y) + R @ w; H = (Z * (p * (1 - p))[:, None]).T @ Z + R + 1e-9 * np.eye(len(w))
            step = np.linalg.solve(H, g); w -= step
            if np.abs(step).max() < 1e-8: break
        self.w, self.provenance, self.fitted = w, provenance, True; return self
    def _z(self, X): X = np.asarray(X, float); return np.c_[np.ones(len(X)), (X - self.mu) / self.sd] @ self.w
    def uncalibrated_score(self, X):
        """linear score; NOT a probability, available even before calibration is validated"""
        assert self.fitted; return self._z(X)
    def validate(self, X, y, provenance, bins=10):
        """held-out reliability report (expected calibration error, Brier); only then probabilities are released. Held-out must NOT be the fitting data."""
        assert self.fitted and provenance != self.provenance and provenance not in FORBIDDEN_PROVENANCE, "validate on data different from the fitting data"
        p = 1 / (1 + np.exp(-self._z(X))); y = np.asarray(y, float); edges = np.linspace(0, 1, bins + 1); ece = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            m = (p >= a) & (p < b if b < 1 else p <= b)
            if m.any(): ece += m.mean() * abs(p[m].mean() - y[m].mean())
        self.report = {"n": int(len(y)), "ece": float(ece), "brier": float(np.mean((p - y) ** 2)), "heldout_provenance": provenance}; return self.report
    def probability(self, X):
        if not self.report: raise RuntimeError("no held-out reliability report: output is an uncalibrated score, not a probability")
        return 1 / (1 + np.exp(-self._z(X)))

def choose_threshold(p, y, ref_words, budget_per_1000):
    """smallest probability threshold whose false-accept count on the CALIBRATION set stays within budget (per 1,000 reference words); None if infeasible.
    Counts, not rates, drive the choice; the achieved recall is reported by the caller. Never applied to the evaluation set."""
    p = np.asarray(p, float); y = np.asarray(y, int)
    for thr in sorted(set(p.tolist())):
        acc = p >= thr
        if 1000.0 * float(((~y.astype(bool)) & acc).sum()) / ref_words <= budget_per_1000: return float(thr)
    return None

class ConfidenceAcceptor:
    """decision stage: accept iff calibrated probability >= threshold. Needs a calibrator with a held-out report."""
    def __init__(self, calibrator, threshold): assert calibrator.report, "calibrator not validated"; self.cal, self.thr = calibrator, float(threshold)
    def accepts(self, feat): return bool(self.cal.probability(feature_vector(feat, self.cal.names)[None])[0] >= self.thr)
