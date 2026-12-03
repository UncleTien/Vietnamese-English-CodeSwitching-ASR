"""G1.4 criteria v2 checks for the PCM24 -> PCM16 conversion (post-hoc correction of v1 rule P3). New module: the files embedded in the run-1 notebook are unchanged.

DEFINED quantisation (verified exhaustively over all 2^24 inputs for the pipeline path with soundfile 0.14.0 / libsndfile 1.2.2, and re-verified at run time before any audio is read):
    y = floor(v / 256) == v >> 8 (arithmetic shift),  v = signed 24-bit source sample, y = signed 16-bit output.
Why: python-soundfile enables SFC_SET_CLIPPING, so libsndfile converts float -> lrintf(x * 2^31) >> 16.

A (P3A) quantisation correctness: every output sample equals the defined quantisation.
B (P3B) clipping / rail occupancy, written independently of A with integer thresholds on the SOURCE: a 16-bit rail (+32767 or -32768) is occupied exactly where the source lies in that rail's quantisation bin, and no sample wraps or flips sign.
The value -32767 is NOT a rail."""
import hashlib, io
import numpy as np
import soundfile as sf
from prep_v2 import audio as A
from g14 import core as C

RAIL_POS, RAIL_NEG = 32767, -32768
SRC_RAIL_POS, SRC_RAIL_NEG = 2 ** 23 - 1, -2 ** 23
POS_BIN_FROM = 32767 * 256            # v >= this  <=>  floor(v/256) == 32767
NEG_BIN_BELOW = -32767 * 256          # v <  this  <=>  floor(v/256) == -32768

def pipeline_convert_pcm24_ints(v):
    """Run signed 24-bit integers through the REAL pipeline path: FLAC PCM_24 -> decode_bytes -> to_target -> WAV PCM_16 -> int16."""
    b = io.BytesIO(); sf.write(b, (np.asarray(v, np.int64) * 256).astype(np.int32), 16000, format="FLAC", subtype="PCM_24")
    return b.getvalue(), C.to_canonical_pcm16(b.getvalue())

def conversion_selftest(chunk=1 << 22):
    """Exhaustive over the whole signed 24-bit domain, with the libraries of THIS runtime. No dataset audio is involved."""
    mism = 0; rt = 0; n = 0; lo, hi = -2 ** 23, 2 ** 23
    for s in range(lo, hi, chunk):
        v = np.arange(s, min(s + chunk, hi), dtype=np.int64); b, y = pipeline_convert_pcm24_ints(v)
        with sf.SoundFile(io.BytesIO(b)) as f: back = f.read(dtype="int32") >> 8
        rt += int((back != v).sum()); mism += int((y.astype(np.int64) != (v >> 8)).sum()); n += len(v)
    return {"domain_values": n, "flac_pcm24_roundtrip_mismatches": rt, "mismatches_vs_floor_v_div_256": mism, "soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__, "numpy": np.__version__,
            "ok": n == 2 ** 24 and rt == 0 and mism == 0}

def source_pcm24(src_bytes):
    """-> (int64 24-bit samples, info) ; None for samples if the source is not mono PCM_24 at 16 kHz."""
    with sf.SoundFile(io.BytesIO(src_bytes)) as f:
        info = {"subtype": f.subtype, "samplerate": f.samplerate, "channels": f.channels}
        if f.subtype != "PCM_24" or f.channels != 1 or f.samplerate != 16000: return None, info
        return (f.read(dtype="int32", always_2d=True)[:, 0].astype(np.int64)) >> 8, info

def compare(v, y, max_examples=8):
    """Pure integer comparison of source samples v (24-bit) and converted samples y (16-bit). Per-clip findings (numbers only; at most `max_examples` sample values at violating positions)."""
    v = np.asarray(v, np.int64); y = np.asarray(y, np.int64)
    if len(v) != len(y): return {"comparable": False, "n_source": int(len(v)), "n_pcm16": int(len(y))}
    expected = v >> 8; bad = np.flatnonzero(y != expected)
    pos_bin, neg_bin = v >= POS_BIN_FROM, v < NEG_BIN_BELOW; at_pos, at_neg = y == RAIL_POS, y == RAIL_NEG
    spurious = (at_pos & ~pos_bin) | (at_neg & ~neg_bin); missed = (pos_bin & ~at_pos) | (neg_bin & ~at_neg)
    flip = ((v >= 256) & (y <= 0)) | ((v <= -512) & (y >= 0))                          # wrap-around or sign inversion
    src_rail = (v == SRC_RAIL_POS) | (v == SRC_RAIL_NEG); rail = at_pos | at_neg
    # v1 P3 reconstructed, to give DIRECT per-clip evidence about what v1 counted
    v1_src = int((np.abs(v) >= 32767 * 256).sum()); v1_dst = int((np.abs(y) >= 32767).sum())
    v1_only = (np.abs(y) >= 32767) & (np.abs(v) < 32767 * 256)
    r = {"comparable": True, "n_source": int(len(v)), "n_pcm16": int(len(y)), "A_mismatches": int(len(bad)),
         "A_examples": [[int(i), int(v[i]), int(expected[i]), int(y[i])] for i in bad[:max_examples]],
         "B_spurious_rail": int(spurious.sum()), "B_missed_rail": int(missed.sum()), "B_sign_flip_or_wrap": int(flip.sum()),
         "source_rail_samples_24bit": int(src_rail.sum()), "pcm16_rail_pos": int(at_pos.sum()), "pcm16_rail_neg": int(at_neg.sum()),
         "quantisation_induced_rail_samples": int((rail & ~src_rail).sum()),            # at a 16-bit rail although the source was below its own 24-bit rail, by the defined quantisation or otherwise
         "pcm16_minus32767": int((y == -32767).sum()),
         "v1_source_near_full_scale": v1_src, "v1_pcm16_full_scale": v1_dst, "v1_violation": v1_dst > v1_src,
         "v1_counted_only_in_output": int(v1_only.sum()), "v1_counted_only_in_output_that_are_minus32767": int((v1_only & (y == -32767)).sum()), "v1_counted_only_in_output_at_a_rail": int((v1_only & rail).sum())}
    return r

def check_clip(src_bytes):
    v, info = source_pcm24(src_bytes)
    if v is None: return {"comparable": False, **info}
    return compare(v, C.to_canonical_pcm16(src_bytes))

def gates(rows):
    """rows: {sample_id: compare() result}. -> P3A / P3B verdicts plus the v1 diagnostic with its direct explanation."""
    na = sorted(s for s, r in rows.items() if not r.get("comparable"))
    a_bad = sorted(s for s, r in rows.items() if r.get("comparable") and r["A_mismatches"])
    b_bad = sorted(s for s, r in rows.items() if r.get("comparable") and (r["B_spurious_rail"] or r["B_missed_rail"] or r["B_sign_flip_or_wrap"]))
    tot = lambda k: int(sum(r.get(k, 0) for r in rows.values()))
    v1 = sorted(s for s, r in rows.items() if r.get("v1_violation"))
    explained = [s for s in v1 if rows[s]["v1_counted_only_in_output"] == rows[s]["v1_counted_only_in_output_that_are_minus32767"] and rows[s]["v1_counted_only_in_output_at_a_rail"] == 0
                 and not (rows[s]["A_mismatches"] or rows[s]["B_spurious_rail"] or rows[s]["B_missed_rail"] or rows[s]["B_sign_flip_or_wrap"])]
    return {"P3A_bit_exact_quantisation": {"ok": bool(rows) and not na and not a_bad, "clips": len(rows), "not_comparable": len(na), "violating_clips": len(a_bad), "mismatching_samples": tot("A_mismatches"), "examples": (na + a_bad)[:10]},
            "P3B_rail_occupancy": {"ok": bool(rows) and not na and not b_bad, "violating_clips": len(b_bad), "spurious_rail": tot("B_spurious_rail"), "missed_rail": tot("B_missed_rail"), "sign_flip_or_wrap": tot("B_sign_flip_or_wrap"), "examples": b_bad[:10]},
            "occupancy": {k: tot(k) for k in ("source_rail_samples_24bit", "pcm16_rail_pos", "pcm16_rail_neg", "quantisation_induced_rail_samples", "pcm16_minus32767", "n_pcm16")},
            "clips_with_source_rail": sum(1 for r in rows.values() if r.get("source_rail_samples_24bit")), "clips_with_induced_rail": sum(1 for r in rows.values() if r.get("quantisation_induced_rail_samples")),
            "v1_P3_diagnostic_not_a_gate": {"violating_clips": len(v1), "violating_clips_fully_explained_by_non_rail_minus32767": len(explained), "unexplained": sorted(set(v1) - set(explained))[:20],
                                             "samples_counted_only_in_output": tot("v1_counted_only_in_output"), "of_which_minus32767": tot("v1_counted_only_in_output_that_are_minus32767"), "of_which_at_a_rail": tot("v1_counted_only_in_output_at_a_rail"), "violating_ids": v1}}
