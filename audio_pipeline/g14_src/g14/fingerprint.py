"""Near-duplicate detection after Haitsma & Kalker, "A Highly Robust Audio Fingerprinting System" (ISMIR 2002): 5.5 kHz mono, 2048-sample Hann frames, 64-sample hop,
33 log-spaced bands 300-2000 Hz, one 32-bit sub-fingerprint per frame from the sign of the time/frequency energy differences; a match is a 256-sub-fingerprint block with bit error rate < 0.35.
Candidates come from identical sub-fingerprints (>= MIN_HITS at the same relative offset). Low-energy frames are invalid (silence would otherwise match silence).
Limits: validated by its authors on music; no tolerance to speed/pitch change, other takes or re-recording; shared audio shorter than one block (~3 s) is not detectable."""
import numpy as np

SR_FP, NFFT, HOP, BLOCK, THRESHOLD = 5500, 2048, 64, 256, 0.35
MIN_HITS, MAX_BUCKET, MIN_VALID = 2, 32, 0.8
ENERGY_GATE = (10 ** (-60 / 20)) ** 2                          # frame mean square below -60 dBFS = invalid
_POP = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)

def fft_resample(x, n_out):
    """Band-limited resampling of a whole clip by truncating / zero-padding its spectrum (numpy only: the verified Kaggle environment has no scipy)."""
    X = np.fft.rfft(x); Y = np.zeros(n_out // 2 + 1, complex); m = min(len(X), len(Y)); Y[:m] = X[:m]
    return np.fft.irfft(Y, n_out) * (n_out / len(x))

def fingerprint(x_int16, sr=16000):
    """-> (uint32 sub-fingerprints [n], bool valid [n])."""
    assert sr == 16000
    x = np.asarray(x_int16, dtype=np.float64) / 32768.0
    if len(x): x = fft_resample(x, int(round(len(x) * 11 / 32)))
    n = 1 + (len(x) - NFFT) // HOP if len(x) >= NFFT else 0
    if n < 2: return np.zeros(0, np.uint32), np.zeros(0, bool)
    win = np.hanning(NFFT); f = np.fft.rfftfreq(NFFT, 1 / SR_FP); edges = np.geomspace(300.0, 2000.0, 34)
    idx = [np.flatnonzero((f >= edges[i]) & (f < edges[i + 1])) for i in range(33)]; assert all(len(i) for i in idx)
    lo, cuts, hi = idx[0][0], [i[0] - idx[0][0] for i in idx], idx[-1][-1] + 1
    E = np.empty((n, 33)); ms = np.empty(n); frames = np.lib.stride_tricks.sliding_window_view(x, NFFT)[::HOP][:n]
    for s in range(0, n, 256):
        fr = frames[s:s + 256]; S = np.abs(np.fft.rfft(fr * win, axis=1)[:, lo:hi]) ** 2
        E[s:s + 256] = np.add.reduceat(S, cuts, axis=1); ms[s:s + 256] = np.mean(fr * fr, axis=1)
    d = (E[1:, :-1] - E[1:, 1:]) - (E[:-1, :-1] - E[:-1, 1:])
    fp = ((d > 0).astype(np.uint64) << np.arange(32, dtype=np.uint64)).sum(axis=1).astype(np.uint32)
    valid = (ms[1:] > ENERGY_GATE) & (ms[:-1] > ENERGY_GATE)
    return fp, valid

def block_ber(a, va, b, vb, offset):
    """a[i] aligned with b[i - offset]. -> (lowest valid-block BER or None, overlap frames)."""
    i0, i1 = max(0, offset), min(len(a), len(b) + offset); n = i1 - i0
    if n < BLOCK: return None, max(0, n)
    xa, xb = a[i0:i1], b[i0 - offset:i1 - offset]; v = va[i0:i1] & vb[i0 - offset:i1 - offset]
    x = np.bitwise_xor(xa, xb); bits = (_POP[x & 0xFFFF].astype(np.int64) + _POP[x >> 16]) * v
    cb = np.concatenate([[0], np.cumsum(bits)]); cv = np.concatenate([[0], np.cumsum(v.astype(np.int64))])
    bw, vw = cb[BLOCK:] - cb[:-BLOCK], cv[BLOCK:] - cv[:-BLOCK]; ok = vw >= MIN_VALID * BLOCK
    if not ok.any(): return None, n
    return float((bw[ok] / (32.0 * vw[ok])).min()), n

def find_matches(fps, min_hits=MIN_HITS, max_bucket=MAX_BUCKET, tries_per_pair=3):
    """fps: {id: (sub_fingerprints, valid)}. -> (matches [{a,b,offset_frames,ber,overlap_frames}], stats)."""
    names = sorted(fps); H, C, P = [], [], []
    for i, nm in enumerate(names):
        s, v = fps[nm]; keep = v & (s != 0) & (s != 0xFFFFFFFF); pos = np.flatnonzero(keep)
        H.append(s[pos]); C.append(np.full(len(pos), i, np.int32)); P.append(pos.astype(np.int32))
    stats = {"clips": len(names), "indexed_subfingerprints": 0, "buckets_skipped_over_cap": 0, "candidate_alignments": 0, "pairs_verified": 0}
    if not H: return [], stats
    H, C, P = np.concatenate(H), np.concatenate(C), np.concatenate(P); stats["indexed_subfingerprints"] = int(len(H))
    o = np.argsort(H, kind="stable"); H, C, P = H[o], C[o], P[o]
    start = np.flatnonzero(np.concatenate([[True], H[1:] != H[:-1]])); size = np.diff(np.concatenate([start, [len(H)]])); bsize = np.repeat(size, size)
    stats["buckets_skipped_over_cap"] = int((size > max_bucket).sum())
    keep = (bsize >= 2) & (bsize <= max_bucket); H, C, P = H[keep], C[keep], P[keep]
    A_, B_, O_ = [], [], []
    for lag in range(1, max_bucket):
        if len(H) <= lag: break
        m = np.flatnonzero((H[lag:] == H[:-lag]) & (C[lag:] != C[:-lag]))
        if not len(m): continue
        ca, cb, pa, pb = C[m], C[m + lag], P[m], P[m + lag]; sw = ca > cb
        ca, cb = np.where(sw, cb, ca), np.where(sw, ca, cb); pa, pb = np.where(sw, pb, pa), np.where(sw, pa, pb)
        A_.append(ca); B_.append(cb); O_.append(pa - pb)
    if not A_: return [], stats
    N = len(names); key = (np.concatenate(A_).astype(np.int64) * N + np.concatenate(B_)) * (1 << 20) + (np.concatenate(O_).astype(np.int64) + (1 << 19))
    uk, cnt = np.unique(key, return_counts=True); sel = cnt >= min_hits; uk, cnt = uk[sel], cnt[sel]; stats["candidate_alignments"] = int(len(uk))
    pair = uk >> 20; off = (uk & ((1 << 20) - 1)) - (1 << 19); order = np.lexsort((-cnt, pair)); out = []; i = 0
    while i < len(order):
        p = pair[order[i]]; j = i; best = None; tried = 0
        while j < len(order) and pair[order[j]] == p:
            if tried < tries_per_pair:
                a, b = names[int(p // N)], names[int(p % N)]; ber, ov = block_ber(*fps[a], *fps[b], int(off[order[j]])); tried += 1
                if ber is not None and (best is None or ber < best["ber"]): best = {"a": a, "b": b, "offset_frames": int(off[order[j]]), "ber": ber, "overlap_frames": int(ov)}
            j += 1
        stats["pairs_verified"] += 1
        if best is not None and best["ber"] < THRESHOLD: out.append(best)
        i = j
    return out, stats

def perturbations(y_int16, seed=0):
    """Controlled positive examples made from a real clip."""
    x = y_int16.astype(np.float64) / 32768.0; rng = np.random.default_rng(seed)
    q = lambda v: np.clip(np.round(v * 32768.0), -32768, 32767).astype(np.int16)
    noise = rng.standard_normal(len(x)); noise *= np.sqrt(np.mean(x * x) / (np.mean(noise * noise) * 100.0))
    return {"gain_-6dB": q(x * 0.5), "noise_snr_20dB": q(x + noise), "leading_crop_1s": y_int16[16000:], "roundtrip_8kHz": q(fft_resample(fft_resample(x, len(x) // 2), len(x)))}
