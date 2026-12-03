"""AUTOMATED (not human) review of the 78-sample QA package and the 9 cross-video near-duplicate pairs. CPU only, local; no audio leaves the machine.
Independent ASR: faster-whisper (NOT Gipformer). Disagreement is an indicator, never proof that a reference is wrong. The human review forms are only READ.
usage: uv run --with faster-whisper --with soundfile --with numpy python research/training_feasibility/g3/automated_qa/automated_qa.py [MODEL]"""
import csv, hashlib, json, os, sys, time
import numpy as np, soundfile as sf
REPO = os.getcwd(); sys.path[:0] = [os.path.join(REPO, "audio_pipeline/src"), os.path.join(REPO, "audio_pipeline/g3_src")]
from prep_v2 import textnorm
from g3 import metrics as M
from faster_whisper import WhisperModel
QA = os.path.join(REPO, "audio_pipeline/outputs/g14_human_qa"); OUT = os.path.dirname(os.path.abspath(__file__)); MODEL = sys.argv[1] if len(sys.argv) > 1 else "large-v3-turbo"
NCFG = json.load(open("audio_pipeline/config/prep_v2.json"))["stages"]["normalize"]
norm = lambda t: " ".join(textnorm.normalize(t, NCFG)["normalized_text"].split())
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
forms = {n: sha(os.path.join(QA, n)) for n in ("review_form.csv", "review_form_pairs.csv")}
t0 = time.time(); model = WhisperModel(MODEL, device="cpu", compute_type="int8", cpu_threads=6)
def transcribe(path):
    audio, sr = sf.read(path, dtype="float32"); assert sr == 16000 and audio.ndim == 1          # pass samples directly (no PyAV decoding)
    seg, info = model.transcribe(audio, language="vi", beam_size=5, condition_on_previous_text=False, vad_filter=False, temperature=0.0)
    seg = list(seg); return " ".join(s.text.strip() for s in seg), (sum(s.avg_logprob for s in seg) / len(seg) if seg else None)
def audio_stats(path):
    x, sr = sf.read(path, dtype="int16"); f = x.astype(np.float64) / 32768; fr = f[: len(f) // 400 * 400].reshape(-1, 400); db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)
    return {"readable": True, "sample_rate": sr, "duration_sec": round(len(x) / sr, 3), "rms_dbfs": round(float(10 * np.log10(np.mean(f ** 2) + 1e-12)), 2), "silence_frame_fraction": round(float(np.mean(db < -50)), 3),
            "clip_fraction_ge_32700": round(float(np.mean(np.abs(x.astype(np.int32)) >= 32700)), 6), "p95_minus_p10_frame_db": round(float(np.percentile(db, 95) - np.percentile(db, 10)), 1)}, x
rows = []
for r in csv.DictReader(open(os.path.join(QA, "review_form.csv"), encoding="utf-8-sig")):
    p = os.path.join(QA, r["audio_file"]); st, _ = audio_stats(p); hyp_raw, lp = transcribe(p); hyp = norm(hyp_raw); ref = r["transcript_normalized"]
    rt, ht = ref.split(), hyp.split(); wer = M.lev(rt, ht) / max(1, len(rt)); cer = M.lev("".join(rt), "".join(ht)) / max(1, len("".join(rt))); ratio = len(ht) / max(1, len(rt))
    labels = [norm(k) for k in r["labelled_keywords"].replace(";", "|").split("|") if k.strip()]
    kw = [{"keyword": k, "in_reference": M.count_normalized(rt, k) > 0, "in_independent_asr": M.count_normalized(ht, k) > 0} for k in labels]
    flags = []
    if st["silence_frame_fraction"] > 0.5: flags.append("MOSTLY_SILENCE")
    if st["clip_fraction_ge_32700"] >= 0.01: flags.append("SEVERE_CLIPPING")
    if cer > 0.5: flags.append("AUDIO_TEXT_MISMATCH_SUSPECTED")
    elif cer > 0.25: flags.append("HIGH_DISAGREEMENT")
    if ratio < 0.75: flags.append("ASR_MUCH_SHORTER_THAN_REFERENCE")
    if ratio > 1.3: flags.append("POSSIBLE_WORDS_MISSING_FROM_REFERENCE")
    if any(k["in_reference"] and not k["in_independent_asr"] for k in kw): flags.append("KEYWORD_IN_REFERENCE_NOT_CONFIRMED")
    if any(not k["in_reference"] and k["in_independent_asr"] for k in kw): flags.append("ASR_HEARS_LABELLED_KEYWORD_MISSING_FROM_REFERENCE")
    rows.append({"n": int(r["n"]), "sample_id": r["sample_id"], "screen_set": r["SCREEN_set"], "manifest": r["manifest"], "strata": r["strata"], "audio": st, "reference": ref, "independent_asr": hyp, "asr_avg_logprob": None if lp is None else round(lp, 3),
                 "disagreement_wer": round(wer, 4), "disagreement_cer": round(cer, 4), "length_ratio": round(ratio, 3), "keywords": kw, "flags": flags})
    print(r["n"], round(cer, 3), flags, flush=True)
    json.dump(rows, open(os.path.join(OUT, "samples_partial.json"), "w"), ensure_ascii=False, indent=1)
pairs = []
for r in csv.DictReader(open(os.path.join(QA, "review_form_pairs.csv"), encoding="utf-8-sig")):
    pa, pb = os.path.join(QA, r["audio_a"]), os.path.join(QA, r["audio_b"]); sa, a = audio_stats(pa); sb, b = audio_stats(pb); a = a.astype(np.float64); b = b.astype(np.float64)
    exact = len(a) == len(b) and bool(np.array_equal(a, b))
    off = int(round(float(r["offset_seconds_a_minus_b"]) * 16000)); best = (0.0, None, 0)
    # a[t] aligns with b[t - off]; search +-0.2 s around the fingerprint offset (both sign conventions) in 1-second windows
    for base in (off, -off):
        i0, j0 = max(0, base), max(0, -base); L = min(len(a) - i0, len(b) - j0)
        if L < 16000: continue
        aa, bb = a[i0:i0 + L], b[j0:j0 + L]; n = 1
        while n < 2 * L: n *= 2
        cc = np.fft.irfft(np.fft.rfft(aa, n) * np.conj(np.fft.rfft(bb, n)), n); lags = np.concatenate([np.arange(0, 3201), np.arange(-3200, 0)])
        lag = int(lags[np.argmax(np.abs(np.concatenate([cc[:3201], cc[-3200:]])))])
        ii, jj = max(0, lag), max(0, -lag); M2 = L - abs(lag); x1, y1 = aa[ii:ii + M2], bb[jj:jj + M2]
        wins = [float(np.corrcoef(x1[k:k + 16000], y1[k:k + 16000])[0, 1]) for k in range(0, M2 - 15999, 16000) if x1[k:k + 16000].std() > 1 and y1[k:k + 16000].std() > 1]
        if wins:
            hi = float(np.mean([abs(w) > 0.5 for w in wins])); score = float(np.median(np.abs(wins)))
            if score >= best[0]: best = (score, {"overlap_seconds_compared": round(M2 / 16000, 2), "lag_correction_samples": lag, "windows": len(wins), "median_abs_window_corr": round(score, 3), "share_windows_abs_corr_gt_0.5": round(hi, 3)}, hi)
    ha, _ = transcribe(pa); hb, _ = transcribe(pb); ha, hb = norm(ha).split(), norm(hb).split()
    grams = lambda t: {tuple(t[i:i + 4]) for i in range(len(t) - 3)}
    shared4 = len(grams(ha) & grams(hb)); ber = float(r["bit_error_rate"])
    if exact: cls = "EXACT_DUPLICATE"
    elif best[1] and best[2] >= 0.6: cls = "PROBABLE_SHARED_RECORDING" if best[1]["overlap_seconds_compared"] >= 0.8 * min(sa["duration_sec"], sb["duration_sec"]) else "PARTIAL_OVERLAP"
    elif best[1] and best[2] >= 0.2: cls = "PARTIAL_OVERLAP"
    elif ber < 0.15 and shared4 > 0: cls = "PARTIAL_OVERLAP"
    elif best[1] and best[0] < 0.15 and shared4 == 0 and ber >= 0.25: cls = "PROBABLE_DIFFERENT_RECORDING"
    else: cls = "UNCERTAIN"
    pairs.append({"pair": int(r["pair"]), "sample_a": r["sample_a"], "sample_b": r["sample_b"], "fingerprint_ber": ber, "fingerprint_offset_s": float(r["offset_seconds_a_minus_b"]), "pcm_identical": exact, "waveform": best[1], "shared_asr_4grams": shared4,
                  "reference_texts_identical": r["transcript_a"] == r["transcript_b"], "asr_a": " ".join(ha), "asr_b": " ".join(hb), "classification": cls})
    print("pair", r["pair"], cls, best[1], shared4, flush=True)
assert forms == {n: sha(os.path.join(QA, n)) for n in forms}, "a human review form changed"
json.dump({"model": MODEL, "engine": "faster-whisper (CTranslate2), CPU int8, language=vi, beam 5", "wall_seconds": round(time.time() - t0, 1), "human_review_forms_unchanged_sha256": forms, "samples": rows, "pairs": pairs}, open(os.path.join(OUT, "automated_qa_results.json"), "w"), ensure_ascii=False, indent=1)
os.remove(os.path.join(OUT, "samples_partial.json")); print("DONE", len(rows), len(pairs), round(time.time() - t0))
