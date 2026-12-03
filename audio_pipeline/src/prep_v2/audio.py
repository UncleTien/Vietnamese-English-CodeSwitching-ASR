"""Audio conversion + TECHNICAL validation (not audio-transcript verification).
Target: WAV, mono, 16 kHz, PCM_16. No silence trimming, no amplitude normalisation, no augmentation. Conversion (down-mix / resample) is
recorded explicitly; for the pinned dataset the source is already 16 kHz mono, so conversion is expected to be a no-op."""
import hashlib, io, math, os
import numpy as np
import soundfile as sf
from .util import atomic_write_bytes, sha256_file

def decode_bytes(b):
    """-> (float32 array [n, ch], sample_rate, info dict). Raises on undecodable input."""
    with sf.SoundFile(io.BytesIO(b)) as f:
        info = {"format": f.format, "subtype": f.subtype, "channels": f.channels, "samplerate": f.samplerate, "frames": f.frames}
        data = f.read(dtype="float32", always_2d=True)
    return data, info["samplerate"], info

def to_target(data, sr, target_sr=16000):
    """Down-mix to mono (mean) and resample with polyphase filtering if needed. Returns (mono float32, converted: dict)."""
    conv = {"downmixed": False, "resampled": False, "source_sample_rate": int(sr), "source_channels": int(data.shape[1])}
    x = data
    if x.shape[1] > 1:
        x = x.mean(axis=1, keepdims=True); conv["downmixed"] = True
    x = x[:, 0]
    if sr != target_sr:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), int(target_sr))
        x = resample_poly(x, target_sr // g, int(sr) // g).astype(np.float32); conv["resampled"] = True
    return np.clip(x, -1.0, 1.0).astype(np.float32), conv

def encode_wav_pcm16(x, sr=16000):
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()

def write_wav_atomic(path, x, sr=16000):
    """Atomic write (temp file + rename). Returns sha256 of the written file."""
    b = encode_wav_pcm16(x, sr)
    atomic_write_bytes(path, b)
    return hashlib.sha256(b).hexdigest()

def validate_wav(path, expected_duration=None, cfg=None):
    """Technical validation of a WAV file on disk. status: VALID | WARNING | FAILED with reason codes."""
    cfg = cfg or {}
    tol, fail_tol = cfg.get("duration_tolerance_sec", 0.02), cfg.get("duration_fail_sec", 0.15)
    r = {"path": path, "exists": os.path.isfile(path), "status": "FAILED", "reasons": [], "warnings": []}
    if not r["exists"]:
        r["reasons"].append("FILE_MISSING"); return r
    if os.path.getsize(path) <= 44:
        r["reasons"].append("FILE_TOO_SMALL"); return r
    try:
        with sf.SoundFile(path) as f:
            r.update(sample_rate=f.samplerate, channels=f.channels, subtype=f.subtype, format=f.format, n_samples=f.frames)
            pcm = f.read(dtype="int16", always_2d=True)
    except Exception as e:
        r["reasons"].append("DECODE_ERROR:" + type(e).__name__); return r
    r["sha256"] = sha256_file(path)
    if r["format"] != "WAV": r["reasons"].append("NOT_WAV")
    if r["sample_rate"] != cfg.get("target_sample_rate", 16000): r["reasons"].append("WRONG_SAMPLE_RATE")
    if r["channels"] != cfg.get("target_channels", 1): r["reasons"].append("WRONG_CHANNELS")
    if r["subtype"] != cfg.get("target_subtype", "PCM_16"): r["reasons"].append("WRONG_BIT_DEPTH")
    n = r["n_samples"]; dur = n / r["sample_rate"] if r.get("sample_rate") else 0.0
    r["duration_sec"] = round(dur, 5)
    if n == 0 or dur < cfg.get("min_duration_sec", 0.5): r["reasons"].append("EMPTY_OR_TOO_SHORT")
    if expected_duration is not None:
        d = abs(dur - expected_duration); r["duration_diff_sec"] = round(dur - expected_duration, 5)
        if d > fail_tol: r["reasons"].append("DURATION_MISMATCH")
        elif d > tol: r["warnings"].append("DURATION_DRIFT")
    if n:
        x = pcm[:, 0].astype(np.float64) / 32768.0
        rms = float(np.sqrt(np.mean(x ** 2)))
        r["rms_dbfs"] = round(20 * math.log10(rms), 2) if rms > 0 else -120.0
        if rms == 0: r["reasons"].append("ALL_SILENT")
        fl = int(0.02 * r["sample_rate"]) or 1
        nf = len(x) // fl
        if nf:
            fr = np.sqrt((x[: nf * fl].reshape(nf, fl) ** 2).mean(axis=1))
            thr = 10 ** (cfg.get("silence_rms_dbfs_threshold", -60.0) / 20)
            r["silence_fraction"] = round(float((fr < thr).mean()), 4)
            if r["silence_fraction"] >= cfg.get("silence_fraction_flag", 0.98) and rms > 0: r["warnings"].append("ABNORMAL_SILENCE")
        r["clipping_fraction"] = round(float((np.abs(pcm[:, 0].astype(np.int32)) >= 32700).mean()), 6)
        if r["clipping_fraction"] >= cfg.get("clipping_fraction_flag", 0.001): r["warnings"].append("CLIPPING_INDICATOR")
        r["pcm_sha256"] = hashlib.sha256(pcm.tobytes()).hexdigest()
    r["status"] = "FAILED" if r["reasons"] else ("WARNING" if r["warnings"] else "VALID")
    return r
