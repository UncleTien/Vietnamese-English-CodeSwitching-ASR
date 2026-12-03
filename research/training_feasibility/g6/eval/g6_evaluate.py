#!/usr/bin/env python3
"""G6 registered evaluation (G6_04 protocol). Local CPU. Written and frozen BEFORE any E6 training output exists.
usage (env with torch+lhotse+k2+pyarrow+soundfile+sentencepiece; scoring/selftest need numpy only):
  g6_evaluate.py selftest                      scorer reproduces stored G3-G5 development numbers
  g6_evaluate.py freeze                        write G6_evaluation_freeze.json (refuses to overwrite)
  g6_evaluate.py features                      confirmation + FLEURS vi features, hash-checked
  g6_evaluate.py interpolate CHECKPOINT_DIR    alpha=0.50 for both arms from the step-1134 checkpoints
  g6_evaluate.py check-interpolation BASE_PT   the interpolation function reproduces the historical E3 bit for bit
  g6_evaluate.py decode MODEL SPLIT            MODEL = A0|E3|control_pre|control_post|diverse_pre|diverse_post ; SPLIT = confirmation|fleurs
  g6_evaluate.py score                         one pass, only when every hypothesis file of the COMPLETE pair exists"""
import collections, glob, gzip, hashlib, io, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; G6 = HERE.parent; TF = G6.parent; ROOT = TF.parent.parent
for p in (TF / "g2", ROOT / "audio_pipeline/g3_src", ROOT / "audio_pipeline/src", ROOT / "audio_pipeline/scripts/g3", ROOT / "research/runtime_verification/scripts", TF / "scripts"):
    sys.path.insert(0, str(p))
from g3 import metrics as M  # noqa: E402

CFG = json.loads((HERE / "g6_eval_config.json").read_text())
PRIV = ROOT / "audio_pipeline/outputs/g6_eval_private"; HYP = HERE / "hyps"; FREEZE = HERE / "G6_evaluation_freeze.json"; OUT = HERE / "g6_metrics.json"
CKPT = ROOT / "checkpoints/g6"
MODELS = ("A0", "E3", "control_pre", "control_post", "diverse_pre", "diverse_post"); SPLITS = ("confirmation", "fleurs")
BANDS = (("frequent", 20, 10 ** 9), ("medium", 5, 19), ("rare", 1, 4), ("unseen", 0, 0))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jl(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_new(path, text):
    if Path(path).exists():
        raise SystemExit("refusing to overwrite %s" % path)
    tmp = str(path) + ".part"
    Path(tmp).write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ================================================================ scoring (pure; unit-tested on synthetic fixtures)
def keyword_frequency(train_rows):
    """labelled strict occurrences per keyword (the definition used by the registered support gate and exposure plan)."""
    f = collections.Counter()
    for r in train_rows:
        toks = r["normalized_text"].split()
        for k, n in collections.Counter(r["normalized_target_words"]).items():
            d = min(n, M.count_strict(toks, k))
            if d:
                f[k] += d
    return f


def cs_utts(refs, hyps, vocab_first, norm):
    """refs: {id: {normalized_text, normalized_target_words, channel_id}}; hyps: {id: raw text}"""
    import g2_score as S
    per = {}
    for i, r in refs.items():
        ref = r["normalized_text"].split(); h = norm(hyps[i]); e = S.utt_errors(ref, h); cr, ch = "".join(ref), "".join(h)
        fp, _ = M.keyword_false_positives(ref, h, vocab_first)
        kws = []
        for k, c in collections.Counter(r["normalized_target_words"]).items():
            d = min(c, M.count_strict(ref, k))
            if d:
                kws.append((k, d, min(d, M.count_strict(h, k))))
        per[i] = {"we": e["S"] + e["D"] + e["I"], "S": e["S"], "D": e["D"], "I": e["I"], "N": len(ref), "cerr": M.lev(cr, ch), "cN": len(cr), "fp": fp,
                  "kws": kws, "hit": sum(x[2] for x in kws), "den": sum(x[1] for x in kws), "channel": r["channel_id"], "empty": not h}
    return per


def fl_utts(refs, hyps, norm):
    import g2_score as S
    per = {}
    for i, r in refs.items():
        ref = norm(r["text"]); h = norm(hyps[i]); e = S.utt_errors(ref, h)
        per[i] = {"we": e["S"] + e["D"] + e["I"], "N": len(ref), "cerr": M.lev("".join(ref), "".join(h)), "cN": len("".join(ref)), "channel": r["sentence_id"], "empty": not h}
    return per


class Boot:
    """paired percentile bootstrap, resampling whole clusters; the same resample for both systems."""
    def __init__(self, clusters_by_id, ids, replicates, seed):
        import numpy as np
        self.np, self.ids, self.B = np, list(ids), replicates
        cl = sorted({clusters_by_id[i] for i in self.ids}); at = {c: n for n, c in enumerate(cl)}
        self.n = len(cl); self.map = np.array([at[clusters_by_id[i]] for i in self.ids])
        self.W = np.random.default_rng(seed).multinomial(self.n, np.full(self.n, 1.0 / self.n), size=replicates).astype(np.float64)

    def compare(self, num_a, num_b, den_a, den_b=None):
        np = self.np; den_b = den_a if den_b is None else den_b
        s = lambda v: np.bincount(self.map, weights=np.asarray(v, dtype=np.float64), minlength=self.n)
        na, nb, da, db = s(num_a), s(num_b), s(den_a), s(den_b)
        if da.sum() == 0 or db.sum() == 0:
            return {"diff": None, "ci95": None, "p_two_sided": None, "replicates": 0, "reason": "zero denominator"}
        point = 100.0 * (na.sum() / da.sum() - nb.sum() / db.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            d = 100.0 * ((self.W @ na) / (self.W @ da) - (self.W @ nb) / (self.W @ db))
        d = np.sort(d[np.isfinite(d)])
        if len(d) < CFG["min_valid_replicates_fraction"] * self.B:
            return {"diff": float(point), "ci95": None, "p_two_sided": None, "replicates": int(len(d)), "reason": "too few valid replicates"}
        lo, hi = d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]
        p = min(1.0, 2 * min((1 + int((d <= 0).sum())) / (len(d) + 1), (1 + int((d >= 0).sum())) / (len(d) + 1)))
        return {"diff": float(point), "ci95": [float(lo), float(hi)], "p_two_sided": float(p), "replicates": int(len(d))}


def holm(pvalues):
    """{name: p} -> {name: adjusted p}; None stays None and does not count in the family size."""
    items = sorted((p, n) for n, p in pvalues.items() if p is not None)
    out = {n: None for n in pvalues}; run = 0.0
    for rank, (p, n) in enumerate(items):
        run = max(run, min(1.0, (len(items) - rank) * p)); out[n] = run
    return out


def kw_vectors(per, ids, keep):
    hit = [sum(h for k, d, h in per[i]["kws"] if keep(k)) for i in ids]
    den = [sum(d for k, d, h in per[i]["kws"] if keep(k)) for i in ids]
    return hit, den


def subset_report(per, ids, keep):
    hit, den = kw_vectors(per, ids, keep)
    types = {k for i in ids for k, d, h in per[i]["kws"] if keep(k)}
    covered = {k for i in ids for k, d, h in per[i]["kws"] if keep(k) and h}
    return {"hits": sum(hit), "occurrences": sum(den), "channels": len({per[i]["channel"] for i, d in zip(ids, den) if d}), "types": len(types), "types_with_a_hit": len(covered),
            "recall": 100.0 * sum(hit) / sum(den) if sum(den) else None}


def summary(per, ids, cs=True):
    t = collections.Counter()
    for i in ids:
        for k in ("we", "N", "cerr", "cN") + (("hit", "den", "fp", "S", "D", "I") if cs else ()):
            t[k] += per[i][k]
    out = {"utterances": len(ids), "ref_words": t["N"], "wer": 100.0 * t["we"] / t["N"], "cer": 100.0 * t["cerr"] / t["cN"], "empty_hypotheses": sum(per[i]["empty"] for i in ids)}
    if cs:
        out.update(kw_hits=t["hit"], kw_occurrences=t["den"], kw_recall=100.0 * t["hit"] / t["den"] if t["den"] else None, kfp_count=t["fp"], kfp_rate=100.0 * t["fp"] / t["N"], S=t["S"], D=t["D"], I=t["I"])
    return out


def analyse(cs_refs, fl_refs, hyps, control_freq, diverse_types, vocab_first, norm, replicates=None, seed=None):
    """hyps: {model: {split: {id: text}}} -> the full registered report. Pure function."""
    B = replicates or CFG["replicates"]; seed = CFG["bootstrap_seed"] if seed is None else seed
    models = sorted(hyps)
    missing = {"confirmation": sorted(i for i in cs_refs if any(i not in hyps[m]["confirmation"] for m in models)),
               "fleurs": sorted(i for i in fl_refs if any(i not in hyps[m]["fleurs"] for m in models))}
    cids = sorted(set(cs_refs) - set(missing["confirmation"])); fids = sorted(set(fl_refs) - set(missing["fleurs"]))
    CS = {m: cs_utts({i: cs_refs[i] for i in cids}, hyps[m]["confirmation"], vocab_first, norm) for m in models}
    FL = {m: fl_utts({i: fl_refs[i] for i in fids}, hyps[m]["fleurs"], norm) for m in models}
    freq = lambda k: control_freq.get(k, 0)
    out = {"missing_predictions": missing, "confirmation": {}, "fleurs": {}, "bands": {}, "lexical_groups": {}}
    for m in models:
        out["confirmation"][m] = summary(CS[m], cids); out["fleurs"][m] = summary(FL[m], fids, cs=False)
        out["bands"][m] = {n: subset_report(CS[m], cids, lambda k, lo=lo, hi=hi: lo <= freq(k) <= hi) for n, lo, hi in BANDS}
    groups = {"both": lambda k: freq(k) > 0 and k in diverse_types, "diverse_only": lambda k: freq(k) == 0 and k in diverse_types,
              "neither": lambda k: freq(k) == 0 and k not in diverse_types, "control_only": lambda k: freq(k) > 0 and k not in diverse_types}
    out["lexical_groups"] = {m: {g: subset_report(CS[m], cids, f) for g, f in groups.items()} for m in models}
    cb = Boot({i: cs_refs[i]["channel_id"] for i in cids}, cids, B, seed); fb = Boot({i: fl_refs[i]["sentence_id"] for i in fids}, fids, B, seed)
    col = lambda P, boot, k: [P[i][k] for i in boot.ids]
    cs_cmp = lambda a, b, num, den: cb.compare(col(CS[a], cb, num), col(CS[b], cb, num), col(CS[a], cb, den))
    fl_cmp = lambda a, b, num, den: fb.compare(col(FL[a], fb, num), col(FL[b], fb, num), col(FL[a], fb, den))

    def band_cmp(a, b, keep):
        ha, den = kw_vectors(CS[a], cb.ids, keep); hb, _ = kw_vectors(CS[b], cb.ids, keep)
        sup = subset_report(CS[a], cb.ids, keep)
        ok = sup["occurrences"] >= CFG["min_occurrences"] and sup["channels"] >= CFG["min_channels"]
        r = cb.compare(ha, hb, den) if ok else {"diff": 100.0 * (sum(ha) - sum(hb)) / sum(den) if sum(den) else None, "ci95": None, "p_two_sided": None, "replicates": 0, "reason": "insufficient support"}
        r.update(occurrences=sup["occurrences"], channels=sup["channels"], sufficient_support=ok)
        return r

    A, C = "diverse_post", "control_post"
    rare = band_cmp(A, C, lambda k: 1 <= freq(k) <= 4)
    blocked = []
    if not rare["sufficient_support"]:
        blocked.append("insufficient support")
    if missing["confirmation"]:
        blocked.append("missing predictions")
    if rare["ci95"] is None:
        blocked.append("no confidence interval")
    if blocked:
        verdict = "NOT_CONFIRMATORY: " + ", ".join(blocked)
    elif rare["diff"] > 0 and rare["ci95"][0] > 0:
        verdict = "IMPROVEMENT_SHOWN"
    else:
        verdict = "IMPROVEMENT_NOT_SHOWN"
    out["primary"] = {"contrast": "diverse_post - control_post, strict recall, types with 1-4 labelled occurrences in Pool A", "result": rare, "verdict": verdict}
    overall = cs_cmp(A, C, "hit", "den")
    out["noninferiority_overall_recall"] = {"margin_points": -CFG["overall_recall_margin"], "result": overall,
                                            "shown": bool(overall["ci95"] and overall["ci95"][0] > -CFG["overall_recall_margin"] and not missing["confirmation"])}
    sec = {"kw_recall_all": overall, "wer": cs_cmp(A, C, "we", "N"), "cer": cs_cmp(A, C, "cerr", "cN"), "kfp_rate": cs_cmp(A, C, "fp", "N"), "fleurs_wer": fl_cmp(A, C, "we", "N"), "fleurs_cer": fl_cmp(A, C, "cerr", "cN")}
    adj = holm({k: v["p_two_sided"] for k, v in sec.items()})
    out["secondary_diverse_vs_control"] = {k: dict(v, p_holm=adj[k]) for k, v in sec.items()}
    bands = {n: band_cmp(A, C, lambda k, lo=lo, hi=hi: lo <= freq(k) <= hi) for n, lo, hi in BANDS}
    bands.update({"lexical_" + g: band_cmp(A, C, f) for g, f in groups.items()})
    adj = holm({k: v["p_two_sided"] for k, v in bands.items()})
    out["exploratory_groups_diverse_vs_control"] = {k: dict(v, p_holm=adj[k]) for k, v in bands.items()}
    out["vs_pretrained"] = {}
    for m in models:
        if m == "A0":
            continue
        dw = fl_cmp(m, "A0", "we", "N"); kfp = cs_cmp(m, "A0", "fp", "N")
        out["vs_pretrained"][m] = {"kw_recall": cs_cmp(m, "A0", "hit", "den"), "wer": cs_cmp(m, "A0", "we", "N"), "cer": cs_cmp(m, "A0", "cerr", "cN"), "kfp_rate": kfp, "fleurs_wer": dw,
                                   "T2_point": bool(dw["diff"] <= CFG["T2_margin"]), "T2_noninferiority_shown": bool(dw["ci95"] and dw["ci95"][1] < CFG["T2_margin"]), "T3": bool(kfp["diff"] <= CFG["T3_margin"])}
    out["interpolation_effect"] = {arm: {"kw_recall": cs_cmp(arm + "_post", arm + "_pre", "hit", "den"), "wer": cs_cmp(arm + "_post", arm + "_pre", "we", "N"), "fleurs_wer": fl_cmp(arm + "_post", arm + "_pre", "we", "N")} for arm in ("control", "diverse")}
    out["counts"] = {"confirmation_utterances": len(cids), "confirmation_channels": cb.n, "fleurs_utterances": len(fids), "fleurs_sentences": fb.n, "replicates": B, "bootstrap_seed": seed}
    return out


# ================================================================ data
def pool_and_diverse():
    batches = json.loads((G6 / "G6_control_batches.json").read_text()); pool = {i for b in batches for i in b}
    div = {i for b in json.loads((G6 / "G6_diverse_batches_amendment1.json").read_text()) for i in b}
    rows = jl(ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/train_candidate.jsonl.gz")
    P = [r for r in rows if r["sample_id"] in pool]; D = [r for r in rows if r["sample_id"] in div]
    assert len(P) == 12597 and len(D) == 36553
    return P, D


def train_context():
    P, D = pool_and_diverse()
    vocab = M.train_vocabulary([{"text": r["normalized_text"], "normalized_target_words": r["normalized_target_words"]} for r in P])
    assert len(vocab) == 1922, len(vocab)
    return keyword_frequency(P), set(keyword_frequency(D)), M.by_first(vocab)


def confirmation_refs():
    ids = set((G6 / "confirmation_eval_ids_frozen.csv").read_text().split()[1:]); assert len(ids) == 1258
    R = {r["sample_id"]: r for r in jl(ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/validation_candidate.jsonl.gz") if r["sample_id"] in ids}
    assert set(R) == ids
    return R


def fleurs_refs():
    R = {r["sample_id"]: r for r in jl(ROOT / "audio_pipeline/outputs/g6_fleurs_eval_only/evaluation_manifest.jsonl")}
    assert len(R) == 2990
    return R


def check_freeze():
    fz = json.loads(FREEZE.read_text())
    bad = [p for p, h in fz["files"].items() if sha(ROOT / p) != h]
    if bad:
        raise SystemExit("frozen evaluation files changed: %s" % bad)
    return fz


def selftest():
    import g2_score as S
    from keyword_policy_reference import count_strict as ref_strict
    G3 = json.loads((TF / "g3/metrics_all.json").read_text()); sel = json.loads((TF / "g4/results/g4_selection_after_E3.json").read_text())["systems"]
    Mn, _, _ = S.load_context()
    val = {s: dict(r, channel_id=r.get("channel_id", s)) for s, r in Mn.items() if r["_split"] == "validation"}
    vocab = M.train_vocabulary([{"text": r["normalized_text"], "normalized_target_words": r["normalized_target_words"]} for r in Mn.values() if r["_split"] == "train"])
    assert len(vocab) == 1922
    vf = M.by_first(vocab)
    res = {}
    for name in ("A0", "interp-e3-a050"):
        if name == "A0":
            p = glob.glob(str(TF / "reports/kaggle_runs/g3-stageb-core-run1/extracted_*/smoke/hyps_val_A0.jsonl"))[0]; ref = G3["A0"]
            want = (ref["wer"], ref["cer"], ref["kw_strict"]["recall"], ref["t3_kfp"]["rate_pct_of_ref_tokens"])
        else:
            p = TF / "g4/results/hyps" / (name + "_validation.jsonl"); want = (sel[name]["wer"], sel[name]["cer"], sel[name]["kw_strict"]["recall"], sel[name]["kfp_rate"])
        sm = summary(cs_utts(val, {r["id"]: r["text"] for r in jl(p)}, vf, S.norm), sorted(val))
        got = (sm["wer"], sm["cer"], sm["kw_recall"], sm["kfp_rate"])
        assert all(abs(a - b) < 1e-9 for a, b in zip(got, want)), (name, got, want)
        res[name] = got
    assert all(M.count_strict(r["normalized_text"].split(), k) == ref_strict(r["normalized_text"].split(), k) for r in list(val.values())[:500] for k in r["normalized_target_words"])
    freq, dtypes, _ = train_context(); refs = confirmation_refs()
    occ = [(k, min(n, M.count_strict(r["normalized_text"].split(), k)), r["channel_id"]) for r in refs.values() for k, n in collections.Counter(r["normalized_target_words"]).items()]
    rare = [(d, c) for k, d, c in occ if d and 1 <= freq.get(k, 0) <= 4]
    support = {"rare_occurrences": sum(d for d, _ in rare), "rare_channels": len({c for _, c in rare}), "rare_types_in_pool": sum(1 <= v <= 4 for v in freq.values())}
    assert support["rare_types_in_pool"] == 787 and support["rare_occurrences"] >= CFG["min_occurrences"] and support["rare_channels"] >= CFG["min_channels"], support
    print("SELFTEST_OK", json.dumps({"reproduced": res, "confirmation_support": support}))
    return support


def freeze():
    support = selftest()
    rel = lambda p: str(Path(p).resolve().relative_to(ROOT))
    files = [Path(__file__), HERE / "g6_eval_config.json", G6 / "G6_04_evaluation_protocol.md", G6 / "confirmation_eval_ids_frozen.csv", G6 / "G6_control_batches.json", G6 / "G6_diverse_batches_amendment1.json",
             ROOT / "audio_pipeline/g3_src/g3/metrics.py", ROOT / "audio_pipeline/g3_src/g3/plan.py", TF / "g2/g2_score.py", TF / "scripts/efp_reference.py", TF / "g14/keyword_policy_reference.py", ROOT / "audio_pipeline/config/prep_v2.json",
             ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/train_candidate.jsonl.gz", ROOT / "audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/validation_candidate.jsonl.gz",
             ROOT / "audio_pipeline/outputs/g6_fleurs_eval_only/evaluation_manifest.jsonl", ROOT / "checkpoints/g4/interp/interp-e3-a050.pt", ROOT / "research/dataset_v2/outputs/tokenizer_artifacts/bpe.model"]
    write_new(FREEZE, json.dumps({"status": "FROZEN_BEFORE_ANY_E6_TRAINING_OUTPUT", "local_time": time.strftime("%Y-%m-%d %H:%M:%S"), "support": support, "files": {rel(p): sha(p) for p in files}}, indent=1) + "\n")
    print("FROZEN", sha(FREEZE))


def features():
    import numpy as np, soundfile as sf, torch, pyarrow.parquet as pq
    from lhotse import Fbank, FbankConfig
    check_freeze(); PRIV.mkdir(parents=True, exist_ok=True); os.chmod(PRIV, 0o700); ex = Fbank(FbankConfig(num_mel_bins=80))
    pcm = lambda x: hashlib.sha256(np.clip(np.rint(x.astype(np.float64) * 32768.0), -32768, 32767).astype("<i2").tobytes()).hexdigest()

    def save(split, F, N):
        assert not (PRIV / (split + "_feats.pt")).exists()
        torch.save({"F": F, "nsamp": N}, PRIV / (split + "_feats.pt")); print("FEATURES", split, len(F), flush=True)
    d = ROOT / "audio_pipeline/outputs/g6_confirmation_only"
    recs = {r["sample_id"]: r for p in sorted((d / "group_records").glob("*.json")) for r in json.loads(p.read_text())["records"] if r["status"] == "VALID"}
    F, N = {}, {}
    for i in confirmation_refs():
        r = recs[i]; x, sr = sf.read(d / "flac" / r["flac_name"], dtype="float32")
        assert sr == 16000 and x.ndim == 1 and np.any(x) and pcm(x) == r["pcm_sha256"], i
        F[i] = torch.from_numpy(np.array(ex.extract(x, sr), dtype=np.float32)); N[i] = len(x)
    save("confirmation", F, N)
    R = fleurs_refs(); path = ROOT / "audio_pipeline/outputs/g6_fleurs_eval_only/train.parquet"
    assert sha(path) == next(iter(R.values()))["source_parquet_sha256"]
    pf = pq.ParquetFile(path); F, N = {}, {}
    by_group = collections.defaultdict(list)
    for i, r in R.items():
        by_group[r["source_row_group"]].append((r["source_row_index"], i))
    for g, items in sorted(by_group.items()):
        col = pf.read_row_group(g, columns=["audio"]).column("audio").to_pylist()
        for idx, i in items:
            x, sr = sf.read(io.BytesIO(col[idx]["bytes"]), dtype="float32")
            assert sr == 16000 and x.ndim == 1 and np.any(x) and len(x) == R[i]["num_samples"] and pcm(x) == R[i]["pcm_sha256"], (i, "row index must be within its row group")
            F[i] = torch.from_numpy(np.array(ex.extract(x, sr), dtype=np.float32)); N[i] = len(x)
    save("fleurs", F, N)


def interpolate_state(t0, t1, a):
    """(1-a)*theta0 + a*theta1; non-floating tensors are copied from theta0 (same rule as G4 interp_run.interpolate)."""
    assert set(t0) == set(t1), "key sets differ"
    out = {}
    for k, v0 in t0.items():
        v1 = t1[k]; assert v0.shape == v1.shape and v0.dtype == v1.dtype, k
        out[k] = (1.0 - a) * v0 + a * v1 if v0.is_floating_point() else v0.clone()
    return out


def base_state(path):
    import torch
    assert sha(path) == CFG["pretrained_sha256"]
    return {k: v for k, v in torch.load(path, map_location="cpu", weights_only=True)["model"].items() if not k.startswith("ctc_output.")}


def base_path():
    return os.environ["G6_BASE_PT"]


def check_interpolation(base):
    import torch
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    stored = torch.load(ROOT / "checkpoints/g4/interp/interp-e3-a050.pt", map_location="cpu", weights_only=True); pv = stored["provenance"]
    assert sha(ROOT / pv["source_checkpoint"]) == pv["source_sha256"]
    src = torch.load(ROOT / pv["source_checkpoint"], map_location="cpu", weights_only=True)
    st = interpolate_state(base_state(base), src["state"], stored["config"]["alpha"])
    bad = sum(not torch.equal(st[k], stored["state"][k]) for k in st)
    assert bad == 0 and set(st) == set(stored["state"]), bad
    print("INTERPOLATION_OK: E3 reproduced bit for bit,", len(st), "tensors")


def arm_checkpoint(directory, arm):
    return Path(directory) / ("g6-e6-%s-s1" % arm) / "step1134.pt"


def interpolate(directory):
    import torch
    check_freeze()
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    run_hashes = json.loads((CKPT / "expected_checkpoints.json").read_text())      # written from the accepted run.json files
    assert set(run_hashes) == {"control", "diverse"}, "the pair is incomplete"
    for arm in ("control", "diverse"):
        src = arm_checkpoint(directory, arm); assert sha(src) == run_hashes[arm], arm
        P = torch.load(src, map_location="cpu", weights_only=True)
        assert P["kind"] == "full" and P["global_step"] == 1134 and P["base_checkpoint_sha256"] == CFG["pretrained_sha256"]
        st = interpolate_state(base_state(base_path()), P["state"], CFG["alpha"])
        out = CKPT / ("%s_post_a050.pt" % arm); assert not out.exists()
        torch.save(dict(P, state=st, provenance={"source_sha256": run_hashes[arm], "alpha": CFG["alpha"]}), out)
        print("INTERPOLATED", arm, sha(out))


def decode(model_id, split):
    import torch, sentencepiece as spm
    from cp3_build import add_paths
    import cp33_core as C, g3_stage_train as T
    from g3 import plan
    check_freeze(); assert model_id in MODELS and split in SPLITS
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); torch.set_num_threads(int(os.environ.get("G6_THREADS", "4")))
    ice = os.environ["G6_ICEFALL"]; add_paths(ice)
    X = T.Ctx.__new__(T.Ctx); X.J = {"icefall": ice, "checkpoint": base_path()}; X.torch, X.C, X.dev, X.ck_state = torch, C, torch.device("cpu"), None
    X.sp = spm.SentencePieceProcessor(model_file=str(ROOT / "research/dataset_v2/outputs/tokenizer_artifacts/bpe.model"))
    assert sha(base_path()) == CFG["pretrained_sha256"]
    path = {"A0": None, "E3": ROOT / "checkpoints/g4/interp/interp-e3-a050.pt", "control_pre": arm_checkpoint(CKPT / "run", "control"), "diverse_pre": arm_checkpoint(CKPT / "run", "diverse"),
            "control_post": CKPT / "control_post_a050.pt", "diverse_post": CKPT / "diverse_post_a050.pt"}[model_id]
    model = X.stock_model().eval() if path is None else T.load_for_inference(X, str(path))
    D = torch.load(PRIV / (split + "_feats.pt"), weights_only=True); F, N = D["F"], D["nsamp"]
    d = HYP / split; d.mkdir(parents=True, exist_ok=True); out = d / (model_id + ".jsonl")
    assert not out.exists(), "refusing to overwrite hypotheses"
    from beam_search import greedy_search_batch
    batches = plan.cut_batches(sorted(N, key=lambda i: (-N[i], i)), N, 30000); hy = {}; t = time.time()
    with torch.no_grad():
        for n, b in enumerate(batches):
            fs = [F[i] for i in b]; x = torch.nn.utils.rnn.pad_sequence(fs, batch_first=True, padding_value=T.LOG_EPS)
            eo, el = model.forward_encoder(x, torch.tensor([f.shape[0] for f in fs]))
            for i, h in zip(b, greedy_search_batch(model=model, encoder_out=eo, encoder_out_lens=el)):
                hy[i] = [int(v) for v in h]
            if n % 25 == 0:
                print(model_id, split, n, "/", len(batches), round(time.time() - t), "s", flush=True)
    write_new(out, "".join(json.dumps({"id": i, "tokens": hy[i], "text": X.sp.decode(hy[i])}, ensure_ascii=False) + "\n" for i in sorted(hy)))
    write_new(d / (model_id + "_meta.json"), json.dumps({"model": model_id, "split": split, "weights_sha256": CFG["pretrained_sha256"] if path is None else sha(path), "hyps_sha256": sha(out), "utterances": len(hy),
                                                          "freeze_sha256": sha(FREEZE), "seconds": round(time.time() - t, 1), "device": "cpu fp32", "torch": torch.__version__}, indent=1) + "\n")


def score():
    import g2_score as S
    check_freeze()
    if OUT.exists():
        raise SystemExit("already scored: no re-scoring")
    hyps = {}; files = {}
    for m in MODELS:
        hyps[m] = {}
        for s in SPLITS:
            p = HYP / s / (m + ".jsonl"); meta = HYP / s / (m + "_meta.json")
            if not p.is_file() or not meta.is_file():
                raise SystemExit("incomplete pair or missing decode (%s, %s): nothing is scored" % (m, s))
            md = json.loads(meta.read_text()); assert md["hyps_sha256"] == sha(p) and md["freeze_sha256"] == sha(FREEZE)
            os.chmod(p, 0o444); hyps[m][s] = {r["id"]: r["text"] for r in jl(p)}; files["%s/%s" % (s, m)] = md
    freq, dtypes, vf = train_context()
    out = analyse(confirmation_refs(), fleurs_refs(), hyps, freq, dtypes, vf, S.norm)
    out["references"] = "confirmation references are machine generated; no human audit"
    out["hypotheses"] = files
    write_new(OUT, json.dumps(out, indent=1) + "\n"); os.chmod(OUT, 0o444)
    print(json.dumps({"primary": out["primary"], "noninferiority": out["noninferiority_overall_recall"]}, indent=1))


if __name__ == "__main__":
    cmd = {"selftest": selftest, "freeze": freeze, "features": features, "interpolate": interpolate, "check-interpolation": check_interpolation, "decode": decode, "score": score}[sys.argv[1]]
    cmd(*sys.argv[2:])
