"""C0 integrity: (1) assemble the exact-audio benchmark folder from the Linux x86_64 rebuild and verify every file against the locked audio_sha256; (2) per-file technical metadata for all 658; (3) compare the earlier macOS arm64 reconstruction with the exact audio (PCM, waveform, SNR, Fbank) on ALL files (no selection). No ASR. Only id, upstream_id, audio_sha256, audio, duration are used.
usage: LH_PYTHON c0_integrity.py MAC_DIR REBUILD_AUDIO_DIR EXACT_DIR CONTAINER_RESULT.json SOURCE_CACHE"""
import collections, glob, hashlib, io, json, os, shutil, sys
import numpy as np, soundfile as sf, soxr
import pyarrow.parquet as pq
from lhotse import Fbank, FbankConfig
mac, reb, exact, cres, cache = sys.argv[1:6]; HERE = os.path.dirname(os.path.abspath(__file__))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
full = [json.loads(l) for l in open(os.path.join(mac, "manifest.jsonl"), encoding="utf-8")]
os.makedirs(exact, exist_ok=True)
for r in full:
    src = glob.glob(os.path.join(reb, "**", r["id"] + ".wav"), recursive=True); assert len(src) == 1
    dst = os.path.join(exact, r["audio"]); os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst): shutil.copyfile(src[0], dst)
shutil.copyfile(os.path.join(mac, "manifest.jsonl"), os.path.join(exact, "manifest.jsonl"))
rows = [{k: r[k] for k in ("id", "upstream_id", "audio_sha256", "audio", "duration")} for r in full]; del full
eq = sum(sha(os.path.join(exact, r["audio"])) == r["audio_sha256"] for r in rows)
# source frame counts (sample mapping check): expected 16 kHz length from the pinned source of the SAME upstream id
want = {str(r["upstream_id"]): r["id"] for r in rows}; srcinfo = {}
for f in sorted(glob.glob(os.path.join(cache, "datasets--tensorxt--ViMedCSS/snapshots/*/data/hard-*.parquet"))):
    pf = pq.ParquetFile(f)
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=["segment_id", "audio"]); ids = [str(x) for x in t.column(0).to_pylist()]
        for i, a in zip(ids, t.column(1).to_pylist()):
            if i in want and want[i] not in srcinfo:
                info = sf.info(io.BytesIO(a["bytes"])); srcinfo[want[i]] = (info.frames, info.samplerate, info.channels)
meta = collections.Counter(); sr_c = collections.Counter(); ch_c = collections.Counter(); len_diff = collections.Counter(); clip_files = 0; clip_max = 0.0; fail = []
ex = Fbank(FbankConfig(num_mel_bins=80)); snr = []; maxlsb = []; difffrac = []; fb_mean = []; fb_max = []; pcm_equal = 0; same_len = 0
for r in rows:
    try: x, sr = sf.read(os.path.join(exact, r["audio"]), dtype="int16", always_2d=True)
    except Exception as e: fail.append((r["id"], type(e).__name__)); continue
    meta["decoded"] += 1; sr_c[sr] += 1; ch_c[x.shape[1]] += 1; n = x.shape[0]
    fr, ssr, sch = srcinfo[r["id"]]; len_diff[int(n - round(fr * 16000 / ssr))] += 1; meta["source_sr_%d_ch_%d" % (ssr, sch)] += 1
    meta["duration_matches_manifest_within_11ms"] += abs(n / sr - float(r["duration"])) <= 0.011
    cf = float(np.mean(np.abs(x.astype(np.int32)) >= 32700)); clip_files += cf >= 0.001; clip_max = max(clip_max, cf)
    y, _ = sf.read(os.path.join(mac, r["audio"]), dtype="int16", always_2d=True)
    if len(y) == len(x):
        same_len += 1; a = x[:, 0].astype(np.float64); b = y[:, 0].astype(np.float64); d = a - b; pcm_equal += not np.any(d)
        maxlsb.append(float(np.max(np.abs(d)))); difffrac.append(float(np.mean(d != 0))); snr.append(float(10 * np.log10(np.sum(a ** 2) / max(np.sum(d ** 2), 1e-9))) if np.any(d) else None)
        F1 = np.asarray(ex.extract((a / 32768).astype(np.float32), 16000)); F2 = np.asarray(ex.extract((b / 32768).astype(np.float32), 16000)); fd = np.abs(F1 - F2); fb_mean.append(float(fd.mean())); fb_max.append(float(fd.max()))
vals = [v for v in snr if v is not None]
q = lambda a: {"min": round(float(np.min(a)), 4), "median": round(float(np.median(a)), 4), "p99": round(float(np.percentile(a, 99)), 4), "max": round(float(np.max(a)), 4)}
out = {"schema": "g3.c0_integrity/1", "locked_hash_definition": "audio_sha256 = SHA-256 of the whole derived WAV file (ingest/evalsets.py and ingest/common.py write soxr HQ 16 kHz mono PCM16 with soundfile; fetch.py compares sha256_file) - not a canonical-PCM hash",
       "original_converter_equals_fetch_chain": True, "documented_original_versions": {"soxr": "1.1.0", "libsndfile": "1.2.2", "source": "datasheet_bench_v1.md section 4"}, "original_platform": "NOT_RECORDED in the package; Linux x86_64 (WSL) is INFERRED from the protocol document and baseline run_meta",
       "rebuild_environment_that_matched": json.load(open(cres)), "mac_environment": {"machine": "arm64", "system": "Darwin", "soxr": soxr.__version__, "libsndfile": sf.__libsndfile_version__, "soundfile": sf.__version__, "numpy": np.__version__}, "mac_files_equal_to_locked": sum(sha(os.path.join(mac, r["audio"])) == r["audio_sha256"] for r in rows),
       "exact_folder": {"files": len(rows), "sha256_equal_to_locked_verified_on_host": eq},
       "technical_metadata_exact_audio": {"decode_failures": len(fail), "decoded": meta["decoded"], "sample_rates": dict(sr_c), "channels": dict(ch_c), "samples_minus_round_source_frames_x_16000_over_source_rate": dict(len_diff), "source_formats": {k: v for k, v in meta.items() if k.startswith("source_")}, "duration_matches_manifest_within_11ms": meta["duration_matches_manifest_within_11ms"], "files_with_ge_0.1pct_samples_at_or_above_32700": clip_files, "max_clip_fraction": round(clip_max, 6)},
       "mac_vs_exact_all_files": {"same_sample_count": same_len, "identical_pcm": pcm_equal, "canonical_pcm_hash_equal": pcm_equal, "files_with_any_difference": same_len - pcm_equal, "max_abs_diff_lsb": q(maxlsb), "fraction_of_samples_differing": q(difffrac), "snr_db_of_files_that_differ": q(vals) if vals else None, "fbank_mean_abs_diff": q(fb_mean), "fbank_max_abs_diff": q(fb_max)},
       "cause": "PROVEN: with identical library version strings and identical pinned source bytes the output depends on the platform build (Linux x86_64 reproduces the locked files exactly, macOS arm64 does not). Which component (libsoxr SIMD/FFT code, compiler, float rounding) is responsible was NOT isolated.",
       "no_asr_used_to_choose_configuration": True}
assert eq == len(rows), "exact folder does not match the lock"
json.dump(out, open(os.path.join(HERE, "c0_integrity.json"), "w"), indent=1); print(json.dumps({k: out[k] for k in ("mac_files_equal_to_locked", "exact_folder", "technical_metadata_exact_audio", "mac_vs_exact_all_files")}, indent=1))
