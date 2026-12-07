"""P5 multiplicity study on SYNTHETIC null and planted-keyword posteriors (no real data, no labels from any dataset). Purpose: show mechanistically how false acceptances of the
frozen spotter depend on glossary size, keyword length and shared prefixes, and what the prior removes. The noise model is arbitrary: ABSOLUTE rates mean nothing; only the
direction/relative behaviour is reported. Output results/p5_synthetic_study.json."""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import ca_spotter as CA
from spotter_v2 import SpotterConfig, Trie
V = 120; PIECES = ["<blk>"] + ["▁w%d" % i for i in range(1, V)]; CFG = SpotterConfig(cb_weight=3.0)
def noise(T, rng, blank=0.6):
    P = rng.dirichlet(np.full(V, 0.05), size=T) * (1 - blank) + 1e-6; P[:, 0] += blank; return np.log(P / P.sum(1, keepdims=True))
def gloss(rng, n, L, shared=0):
    g = {}; prefix = list(rng.integers(1, V, 2))
    while len(g) < n:
        t = list(rng.integers(1, V, L))
        if shared and rng.random() < shared: t[:2] = prefix
        g["G%d" % len(g)] = t
    return g
def planted(rng, toks, f=2, T=40, p=0.55):
    L = noise(T, rng); P = np.exp(L); s = int(rng.integers(0, T - len(toks) * f - 1)); t = s
    for k in toks:
        for _ in range(f): P[t] *= 0.1; P[t, k] = p; t += 1
    P /= P.sum(1, keepdims=True); return np.log(P)
def study(n, L, shared, N=120, seed=1):
    rng = np.random.default_rng(seed); g = gloss(rng, n, L, shared); trie = Trie(g); out = {"n": n, "L": L, "shared": shared}
    nulls = [noise(40, rng) for _ in range(N)]; plants = [(planted(rng, g["G%d" % int(rng.integers(0, n))] if False else g["G0"]), "G0") for _ in range(N)]
    cfgs = {"original": None, "size_eta1": CA.GlossarySizePrior(1.0, "size"), "size_eta2": CA.GlossarySizePrior(2.0, "size"), "length_eta2": CA.GlossarySizePrior(2.0, "length_matched"), "prefix_eta2": CA.GlossarySizePrior(2.0, "prefix_collapsed")}
    for name, p5 in cfgs.items():
        fa = sum(len(CA.bias_decode_ca(x, [], [], PIECES, trie, CFG, "paper", p5=p5, diagnostics=False)[1]) for x in nulls) / N
        rec = np.mean([any(h.word == w for h in CA.bias_decode_ca(x, [], [], PIECES, trie, CFG, "paper", p5=p5, diagnostics=False)[1]) for x, w in plants])
        out[name] = {"false_accepts_per_null_utt": round(float(fa), 3), "planted_keyword_found": round(float(rec), 3)}
    return out
t0 = time.time(); res = []
for n in (10, 50, 250, 1000): res.append(study(n, 4, 0.0))
for L in (2, 3, 6, 8): res.append(study(250, L, 0.0))
for sh in (0.0, 0.5, 0.9): res.append(study(250, 4, sh))
(HERE.parent / "results/p5_synthetic_study.json").write_text(json.dumps({"note": "synthetic noise model; relative behaviour only", "wall_s": time.time() - t0, "settings": res}, indent=1) + "\n")
for r in res: print(r["n"], r["L"], r["shared"], {k: (v["false_accepts_per_null_utt"], v["planted_keyword_found"]) for k, v in r.items() if isinstance(v, dict)})
print("wall", round(time.time() - t0))
