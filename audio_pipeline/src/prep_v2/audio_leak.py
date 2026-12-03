"""Audio-level QA / leakage helpers for G1 (SYNTHETIC-tested). Reuses audio.validate_wav (duration/clipping/silence/validity), audio_policy.classify and
audio_dedup (exact PCM duplicates); this module ADDS: near-duplicate fingerprinting, clip-overlap confirmation, transcript-rate plausibility, Gipbench
hash-set comparison, and the leak_audit export/gate. NO thresholds are chosen here: every decision threshold is a REQUIRED argument with no default (final values must
come from the real-data pilot, never from synthetic data). Absence of a match is never evidence of leakage-freeness."""
import json, numpy as np

class ThresholdRequired(ValueError): pass
def _req(**kw):
    miss = [k for k, v in kw.items() if v is None]
    if miss: raise ThresholdRequired("threshold(s) must be supplied explicitly (no defaults, not tunable on synthetic data): " + ", ".join(miss))

# ---------------- near-duplicate: Haitsma-Kalker style sub-fingerprints (32 bits/frame)
def subfingerprints(x_int16, sr=16000, n_fft=2048, hop=256, lo=300.0, hi=3000.0):
    x = np.asarray(x_int16, dtype=np.float32) / 32768.0
    if len(x) < n_fft + hop: return np.zeros(0, dtype=np.uint32)
    n = 1 + (len(x) - n_fft) // hop; win = np.hanning(n_fft).astype(np.float32)
    S = np.abs(np.fft.rfft(x[np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]] * win, axis=1)) ** 2
    f = np.fft.rfftfreq(n_fft, 1 / sr); edges = np.geomspace(lo, hi, 34)
    E = np.stack([S[:, (f >= edges[i]) & (f < edges[i + 1])].sum(axis=1) for i in range(33)], axis=1)
    d = (E[1:, :-1] - E[1:, 1:]) - (E[:-1, :-1] - E[:-1, 1:])
    bits = (d > 0).astype(np.uint32)
    return (bits << np.arange(32, dtype=np.uint32)[None, :]).sum(axis=1).astype(np.uint32)

def _popcount(a): return np.unpackbits(a.astype("<u4").view(np.uint8)).reshape(len(a), 32).sum(axis=1)

def best_ber(a, b, max_offset=None):
    """Lowest bit-error-rate of the shorter fingerprint inside the longer one over all frame offsets (handles trims/extra margins).
    Returns (ber, offset). max_offset limits the search (frames)."""
    if len(a) == 0 or len(b) == 0: return 1.0, 0
    s, l = (a, b) if len(a) <= len(b) else (b, a); best = (1.0, 0)
    for off in range(0, len(l) - len(s) + 1 if max_offset is None else min(max_offset, len(l) - len(s)) + 1):
        ber = float(_popcount(s ^ l[off:off + len(s)]).sum()) / (32 * len(s))
        if ber < best[0]: best = (ber, off)
    return best

def _band_values(words, band):
    lo, hi = band; return ((words.astype(np.uint64) >> np.uint64(lo)) & np.uint64((1 << (hi - lo)) - 1)).astype(np.uint64)

def candidate_pairs(fps, bands=((0, 32),), max_bucket=None, min_shared=None):
    """BLOCKING (not O(N^2)): numpy inverted index over sub-fingerprint words (or bit-bands of them, e.g. ((0,16),(16,32)) for noise tolerance). A bucket shared by more
    than `max_bucket` clips (silence / DC / music-bed words) is SKIPPED (counted), so work is bounded by sum(min(b,cap)^2) instead of N^2. Returns
    ({(a,b): shared_words}, stats). Recall for heavy-noise duplicates is NOT measured (needs the pilot); stats say how much was skipped."""
    _req(max_bucket=max_bucket, min_shared=min_shared)
    names = sorted(fps); parts_w, parts_c = [], []
    for i, n in enumerate(names):
        w = np.asarray(fps[n], dtype=np.uint32)
        if len(w): parts_w.append(w); parts_c.append(np.full(len(w), i, dtype=np.uint64))
    stats = {"clips": len(names), "indexed_words": 0, "buckets_ge2": 0, "buckets_skipped_over_cap": 0, "pair_increments": 0}
    if not parts_w: return {}, stats
    W = np.concatenate(parts_w); C = np.concatenate(parts_c); counts = {}
    for bi, band in enumerate(bands):
        key = (_band_values(W, band) << np.uint64(32)) | C                      # (band value, clip) -> unique per clip
        key = np.unique(key); val = key >> np.uint64(32); clip = (key & np.uint64(0xFFFFFFFF)).astype(np.int64)
        stats["indexed_words"] += int(len(key))
        edges = np.flatnonzero(np.diff(val)) + 1; starts = np.concatenate([[0], edges]); ends = np.concatenate([edges, [len(val)]])
        for st, en in zip(starts, ends):
            m = en - st
            if m < 2: continue
            stats["buckets_ge2"] += 1
            if m > max_bucket: stats["buckets_skipped_over_cap"] += 1; continue
            grp = clip[st:en]
            for x in range(m):
                for y in range(x + 1, m):
                    k = (int(grp[x]), int(grp[y])); counts[k] = counts.get(k, 0) + 1; stats["pair_increments"] += 1
    out = {(names[i], names[j]): c for (i, j), c in counts.items() if c >= min_shared}
    stats["candidate_pairs"] = len(out); stats["all_pairs_would_be"] = len(names) * (len(names) - 1) // 2
    return out, stats

def near_duplicate_pairs(fps, ber_threshold=None, min_frames=None, min_shared_words=None, max_bucket=None, bands=((0, 32),), return_stats=False):
    """Candidates via candidate_pairs() (blocking), verified by best_ber <= ber_threshold. Thresholds REQUIRED (no defaults, never tuned on synthetic data)."""
    _req(ber_threshold=ber_threshold, min_frames=min_frames, min_shared_words=min_shared_words, max_bucket=max_bucket)
    cand, stats = candidate_pairs(fps, bands, max_bucket, min_shared_words); out = []
    for (a, b), c in sorted(cand.items()):
        if min(len(fps[a]), len(fps[b])) < min_frames: continue
        ber, _ = best_ber(fps[a], fps[b])
        if ber <= ber_threshold: out.append((min(a, b), max(a, b), round(ber, 4)))
    out.sort(); return (out, stats) if return_stats else out

def cross_split_findings(pairs, split_of):
    """Classify pairs by splits: train<->eval and validation<->internal_test pairs are LEAK CANDIDATES (need human review); within-split = redundancy."""
    res = {"leak_candidates": [], "within_split": []}
    for a, b, ber in pairs:
        (res["within_split"] if split_of[a] == split_of[b] else res["leak_candidates"]).append({"a": a, "b": b, "ber": ber, "splits": sorted({split_of[a], split_of[b]})})
    return res

# ---------------- overlapping clips inside one video (metadata interval + audio confirmation)
def interval_overlaps(rows, min_overlap_sec=None):
    """rows with youtube_id, yt_start, yt_end (seconds). -> [(id_a, id_b, overlap_sec)] for the same video."""
    _req(min_overlap_sec=min_overlap_sec)
    by = {}
    for r in rows: by.setdefault(r["youtube_id"], []).append(r)
    out = []
    for v, rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: (r["yt_start"], r["sample_id"]))
        for i, a in enumerate(rs):
            for b in rs[i + 1:]:
                if b["yt_start"] >= a["yt_end"]: break
                ov = min(a["yt_end"], b["yt_end"]) - b["yt_start"]
                if ov >= min_overlap_sec: out.append((a["sample_id"], b["sample_id"], round(ov, 3)))
    return out

def confirm_overlap_by_audio(fa, fb, ber_threshold=None):
    _req(ber_threshold=ber_threshold); ber, off = best_ber(fa, fb); return {"ber": round(ber, 4), "offset_frames": off, "confirmed": ber <= ber_threshold}

# ---------------- transcript/audio alignment REVIEW (plausibility only; not forced alignment, not verification)
def speech_rate_flags(rows, min_cps=None, max_cps=None):
    """chars-per-second of the normalised text (spaces excluded). Flags are REVIEW prompts, not exclusions."""
    _req(min_cps=min_cps, max_cps=max_cps); out = []
    for r in rows:
        d = r["duration_sec"]; n = len((r.get("normalized_text") or "").replace(" ", ""))
        cps = n / d if d > 0 else float("inf")
        if cps < min_cps or cps > max_cps: out.append({"sample_id": r["sample_id"], "chars_per_sec": round(cps, 2), "flag": "RATE_TOO_LOW" if cps < min_cps else "RATE_TOO_HIGH"})
    return out

# ---------------- hashing protocol (FOUR different things; never compared across kinds)
CANON_PCM = "canonical_pcm16_16k_mono_sha256"
FILE_SHA = "file_bytes_sha256"
TRANSCRIPT = "normalized_transcript_sha256"
class HashKindMismatch(ValueError): pass

def canonical_pcm_sha256(audio_bytes, target_sr=16000):
    """Protocol (apply IDENTICALLY to our audio and to benchmark audio): decode with soundfile -> mono (channel mean) -> polyphase resample to 16 kHz if needed ->
    clip to [-1,1] -> PCM_16 via the project's WAV encoder -> SHA-256 of the int16 little-endian samples. No trimming, no gain normalisation. Reuses prep_v2.audio."""
    import io, hashlib, soundfile as sf
    from . import audio as A
    x, sr, _ = A.decode_bytes(audio_bytes); mono, _conv = A.to_target(x, sr, target_sr)
    pcm, _ = sf.read(io.BytesIO(A.encode_wav_pcm16(mono, target_sr)), dtype="int16")
    return hashlib.sha256(np.ascontiguousarray(pcm, dtype="<i2").tobytes()).hexdigest()

def transcript_sha256(normalized_text):
    import hashlib; return hashlib.sha256(" ".join((normalized_text or "").split()).encode("utf-8")).hexdigest()

class HashSet:
    """A mapping id -> hash that remembers WHAT the hash is. Comparing two sets of different kinds is an error, not a 'no overlap' result."""
    def __init__(self, kind, items):
        if kind not in (CANON_PCM, FILE_SHA, TRANSCRIPT): raise HashKindMismatch("unknown hash kind " + str(kind))
        self.kind, self.items = kind, dict(items)

def compare_hash_sets(ours, other):
    if not (isinstance(ours, HashSet) and isinstance(other, HashSet)): raise HashKindMismatch("both sides must be HashSet (kind-tagged)")
    if ours.kind != other.kind: raise HashKindMismatch(f"cannot compare {ours.kind} with {other.kind}: a mismatch of kinds says NOTHING about overlap")
    inv = {}
    for i, h in other.items.items(): inv.setdefault(h, []).append(i)
    return sorted((s, sorted(inv[h])) for s, h in ours.items.items() if h in inv)

def compare_with_bench_hashes(ours, bench):
    """Exact match on the SAME kind only. The Gipbench manifest's `audio_sha256` is a FILE-bytes hash (FILE_SHA), so it can only be compared with a FILE_SHA of the
    identical file bytes; to compare decoded audio, canonical_pcm_sha256 must be computed on BOTH sides (benchmark audio is not touched at this checkpoint)."""
    return compare_hash_sets(ours, bench)

def export_leak_manifest(rows, path, audio_sha_by_id=None):
    """Rows for `python -m gipbench.dataset.release.leak_audit --train/--dev` : id, text, source, session (= youtube_id: no speaker metadata exists, so `speaker` is OMITTED
    rather than faked), optional audio_sha256 of the stored file bytes."""
    with open(path, "w", encoding="utf-8") as f:
        for r in sorted(rows, key=lambda r: r["sample_id"]):
            d = {"id": r["sample_id"], "text": r.get("raw_text") or r.get("normalized_text") or "", "source": r["youtube_id"], "session": r["youtube_id"]}
            if audio_sha_by_id and r["sample_id"] in audio_sha_by_id: d["audio_sha256"] = audio_sha_by_id[r["sample_id"]]
            f.write(json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n")

def leak_audit_command(test_manifest, train_files, dev_files, out_dir):
    """argv list only (NOT executed). Gate = exit code 0 AND report critical == 0; 'review' groups still need a human."""
    return ["python3", "-m", "gipbench.dataset.release.leak_audit", "--test", test_manifest, "--train", *train_files, "--dev", *dev_files, "--out", out_dir, "--fail-on", "critical"]

class LeakGateFailed(RuntimeError): pass
def leak_gate(report):
    """report = parsed leak_report.json. Passing means 'no CRITICAL finding by these checks' - never 'leak-free'."""
    if "critical" not in report or "review" not in report: raise LeakGateFailed("malformed leak report")
    if report["critical"] != 0: raise LeakGateFailed(f"{report['critical']} critical leak group(s)")
    return {"critical": 0, "review_groups_need_human": report["review"], "statement": "no critical finding; NOT a proof of leak-freeness (near-duplicate & acoustic overlap not covered by hashes)"}
