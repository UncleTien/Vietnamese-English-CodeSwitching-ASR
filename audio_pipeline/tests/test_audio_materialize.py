import io, json, os, shutil, numpy as np, pytest, soundfile as sf
from prep_v2 import audio as A, materialize as M
from prep_v2.materialize import DictSource, Materializer, TransientSourceError, StorageLow, reconcile_manifest
from prep_v2.util import sha256_file

CFG = {"target_sample_rate": 16000, "target_channels": 1, "target_subtype": "PCM_16", "duration_tolerance_sec": 0.02, "min_duration_sec": 0.5, "batch_size": 3,
       "retry_limit": 3, "backoff_base_sec": 0.01, "backoff_max_sec": 0.02, "min_free_gb": 0.0, "_sleep": lambda s: None}

def tone(sr=16000, dur=2.0, ch=1, amp=0.3, f=440):
    t = np.arange(int(sr * dur)) / sr
    x = (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)
    return np.stack([x] * ch, axis=1) if ch > 1 else x

def wav_bytes(x, sr=16000, subtype="PCM_16", fmt="WAV"):
    b = io.BytesIO(); sf.write(b, x, sr, subtype=subtype, format=fmt); return b.getvalue()

def mkrec(i, dur=2.0): return {"sample_id": f"vid_{i}_0_{int(dur*1000)}", "original_sample_id": f"vid{i}_0_{int(dur*1000)}", "duration_sec": dur,
                               "text_asr_eligibility": "ELIGIBLE", "text_keyword_eligibility": "ELIGIBLE", "split": "train", "audio_validation_status": "PENDING"}

# ---------- conversion/validation
def test_conversion_stereo_44k_to_mono_16k_pcm16(tmp_path):
    data, sr, info = A.decode_bytes(wav_bytes(tone(44100, 1.0, 2), 44100, "PCM_24"))
    x, conv = A.to_target(data, sr, 16000)
    assert conv["downmixed"] and conv["resampled"] and conv["source_sample_rate"] == 44100 and abs(len(x) - 16000) <= 2
    p = str(tmp_path / "a.wav"); A.write_wav_atomic(p, x); v = A.validate_wav(p, 1.0, CFG)
    assert v["status"] == "VALID" and v["sample_rate"] == 16000 and v["channels"] == 1 and v["subtype"] == "PCM_16"
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".part")]            # atomic write left no temp file

def test_16k_mono_is_noop_conversion():
    data, sr, _ = A.decode_bytes(wav_bytes(tone()))
    x, conv = A.to_target(data, sr); assert not conv["downmixed"] and not conv["resampled"] and len(x) == 32000

def test_validation_failures(tmp_path):
    v = A.validate_wav(str(tmp_path / "missing.wav"), 1.0, CFG); assert v["status"] == "FAILED" and "FILE_MISSING" in v["reasons"]
    p = tmp_path / "bad.wav"; p.write_bytes(b"not a wav at all" * 10); assert "DECODE_ERROR:LibsndfileError" in A.validate_wav(str(p), 1.0, CFG)["reasons"]
    p = tmp_path / "sil.wav"; sf.write(str(p), np.zeros(32000, dtype=np.float32), 16000, subtype="PCM_16"); assert "ALL_SILENT" in A.validate_wav(str(p), 2.0, CFG)["reasons"]
    p = tmp_path / "sr.wav"; sf.write(str(p), tone(8000, 1.0), 8000, subtype="PCM_16"); assert "WRONG_SAMPLE_RATE" in A.validate_wav(str(p), 1.0, CFG)["reasons"]
    p = tmp_path / "st.wav"; sf.write(str(p), tone(16000, 1.0, 2), 16000, subtype="PCM_16"); assert "WRONG_CHANNELS" in A.validate_wav(str(p), 1.0, CFG)["reasons"]
    p = tmp_path / "b24.wav"; sf.write(str(p), tone(16000, 1.0), 16000, subtype="PCM_24"); assert "WRONG_BIT_DEPTH" in A.validate_wav(str(p), 1.0, CFG)["reasons"]
    p = tmp_path / "ok.wav"; sf.write(str(p), tone(16000, 1.0), 16000, subtype="PCM_16")
    assert "DURATION_MISMATCH" in A.validate_wav(str(p), 3.0, CFG)["reasons"] and "DURATION_DRIFT" in A.validate_wav(str(p), 1.05, CFG)["warnings"]
    p = tmp_path / "tiny.wav"; sf.write(str(p), tone(16000, 0.1), 16000, subtype="PCM_16"); assert "EMPTY_OR_TOO_SHORT" in A.validate_wav(str(p), 0.1, CFG)["reasons"]

def test_clipping_and_silence_warnings(tmp_path):
    p = tmp_path / "clip.wav"; sf.write(str(p), np.clip(tone(amp=3.0), -1, 1), 16000, subtype="PCM_16")
    assert "CLIPPING_INDICATOR" in A.validate_wav(str(p), 2.0, CFG)["warnings"]
    x = np.zeros(32000, dtype=np.float32); x[:200] = 0.2
    p = tmp_path / "mostlysil.wav"; sf.write(str(p), x, 16000, subtype="PCM_16"); v = A.validate_wav(str(p), 2.0, CFG)
    assert "ABNORMAL_SILENCE" in v["warnings"] and v["status"] == "WARNING"

# ---------- materialisation
def build(tmp_path, n=7, extra=None):
    recs = [mkrec(i) for i in range(n)]
    units = {"u0": {}, "u1": {}}
    for i, r in enumerate(recs): units["u0" if i < 4 else "u1"][r["original_sample_id"]] = wav_bytes(tone(f=300 + 37 * i))
    if extra: extra(recs, units)
    return recs, units

def test_materialize_full_idempotent_and_batches(tmp_path):
    recs, units = build(tmp_path); out = str(tmp_path / "out")
    src = DictSource(units)
    s = Materializer(recs, src, out, CFG).run()
    assert s["status_counts"] == {"VALID": 7} and s["pending_not_attempted"] == 0
    dirs = sorted(os.listdir(os.path.join(out, "audio"))); assert dirs == ["b00000", "b00001", "b00002"]      # batch_size=3
    calls = dict(src.calls)
    s2 = Materializer(recs, src, out, CFG).run()                    # idempotent: nothing re-processed, no source access
    assert s2["plan"]["to_process"] == 0 and dict(src.calls) == calls

def test_resume_after_interruption(tmp_path):
    recs, units = build(tmp_path); out = str(tmp_path / "out")
    m = Materializer(recs, DictSource(units), out, CFG)
    orig = m._process; cnt = {"n": 0}
    def stopping(r, b, u):
        row = orig(r, b, u); cnt["n"] += 1
        if cnt["n"] == 3: m.stop = True
        return row
    m._process = stopping
    s = m.run(); assert s["interrupted"] and 0 < s["ledger_records"] < 7
    s2 = Materializer(recs, DictSource(units), out, CFG).run()      # resume
    assert s2["status_counts"] == {"VALID": 7} and s2["plan"]["to_process"] == 7 - s["ledger_records"]

def test_torn_ledger_line_and_corrupt_file_are_recovered(tmp_path):
    recs, units = build(tmp_path, 4); out = str(tmp_path / "out")
    Materializer(recs, DictSource(units), out, CFG).run()
    with open(os.path.join(out, "ledger.jsonl"), "a") as f: f.write('{"sample_id": "torn')           # crash mid-write
    victim = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(out, "audio")) for f in fs][0]
    with open(victim, "r+b") as f: f.truncate(100)                                                   # corrupt WAV
    s = Materializer(recs, DictSource(units), out, CFG).run()
    assert s["plan"]["to_process"] == 1 and s["status_counts"] == {"VALID": 4}

def test_transient_errors_retry_with_backoff_then_succeed(tmp_path):
    recs, units = build(tmp_path, 4); out = str(tmp_path / "out"); delays = []
    cfg = dict(CFG, _sleep=delays.append, backoff_base_sec=1.0, backoff_max_sec=8.0, retry_limit=3)
    s = Materializer(recs, DictSource(units, fail_first={"u0": 2}), out, cfg).run()
    assert s["status_counts"] == {"VALID": 4} and delays == [1.0, 2.0]

def test_retry_limit_exhausted_is_reported_not_skipped(tmp_path):
    recs, units = build(tmp_path, 4); out = str(tmp_path / "out")
    s = Materializer(recs, DictSource(units, fail_first={"u0": 99}), out, CFG).run()
    assert s["unit_errors"] and s["status_counts"] == {"FAILED": 4} and os.path.exists(os.path.join(out, "failed_samples.csv"))
    assert all(v["reasons"] == ["MISSING_IN_SOURCE_OR_UNIT_FAILED"] for v in Materializer(recs, DictSource(units), out, CFG).ledger.state.values())

def test_invalid_audio_missing_and_duplicate_audio(tmp_path):
    def extra(recs, units):
        units["u1"][recs[5]["original_sample_id"]] = b"garbage"                         # invalid audio bytes
        del units["u1"][recs[6]["original_sample_id"]]                                    # missing in source
        units["u1"][recs[4]["original_sample_id"]] = units["u0"][recs[0]["original_sample_id"]]   # exact audio duplicate
    recs, units = build(tmp_path, 7, extra); out = str(tmp_path / "out")
    s = Materializer(recs, DictSource(units), out, CFG).run(); st = Materializer(recs, DictSource(units), out, CFG).ledger.state
    assert st[recs[5]["sample_id"]]["status"] == "FAILED" and st[recs[5]["sample_id"]]["reasons"][0].startswith("PROCESSING_ERROR")
    assert st[recs[6]["sample_id"]]["reasons"] == ["MISSING_IN_SOURCE_OR_UNIT_FAILED"]
    # exact duplicates are no longer marked by materialisation order; both copies are VALID and share the PCM hash (resolved later by audio_dedup)
    assert st[recs[4]["sample_id"]]["status"] == "VALID" and st[recs[4]["sample_id"]]["pcm_sha256"] == st[recs[0]["sample_id"]]["pcm_sha256"]
    assert s["status_counts"] == {"VALID": 5, "FAILED": 2}

def test_storage_low_stops_before_writing(tmp_path):
    from prep_v2.storage import StoragePreflightError
    recs, units = build(tmp_path, 4); out = str(tmp_path / "out")
    with pytest.raises(StoragePreflightError): Materializer(recs, DictSource(units), out, dict(CFG, min_free_gb=1e9)).run()      # fail-fast preflight
    assert not os.path.exists(os.path.join(out, "audio")) and not os.path.exists(os.path.join(out, "ledger.jsonl"))
    with pytest.raises(StorageLow): Materializer(recs, DictSource(units), str(tmp_path / "o2"), dict(CFG, min_free_gb=1e9, preflight="off")).run()   # runtime guard still there

def test_dry_run_writes_nothing_and_estimates(tmp_path):
    recs, units = build(tmp_path, 4); out = str(tmp_path / "out"); src = DictSource(units)
    plan = Materializer(recs, src, out, CFG).run(dry_run=True)
    assert plan["to_process"] == 4 and plan["estimate_all"]["wav_gb"] == round(4 * 2.0 * 32000 / 1e9, 3) and not src.calls and not os.path.exists(os.path.join(out, "audio"))
    assert not os.path.exists(out) or not os.listdir(out)                    # nothing written at all: no ledger, no fingerprint, no dirs

def test_max_records_smoke(tmp_path):
    recs, units = build(tmp_path, 7); out = str(tmp_path / "out")
    assert Materializer(recs, DictSource(units), out, CFG).run(max_records=2)["status_counts"] == {"VALID": 2}

def test_reconcile_updates_eligibility_never_split(tmp_path):
    recs, units = build(tmp_path, 4, lambda r, u: u["u0"].__setitem__(r[3]["original_sample_id"], b"bad"))
    out = str(tmp_path / "out"); m = Materializer(recs, DictSource(units), out, CFG); m.run()
    rows = [dict(r, normalized_text="X", asr_training_eligibility="PENDING_AUDIO_VALIDATION") for r in recs]
    new = reconcile_manifest(rows, Materializer(recs, DictSource(units), out, CFG).ledger.state)
    e = {r["sample_id"]: r for r in new}
    assert [e[r["sample_id"]]["asr_training_eligibility"] for r in recs] == ["ELIGIBLE", "ELIGIBLE", "ELIGIBLE", "INELIGIBLE"]
    assert all(e[r["sample_id"]]["split"] == "train" for r in recs) and e[recs[0]["sample_id"]]["audio_checksum"] == sha256_file(os.path.join(out, e[recs[0]["sample_id"]]["audio_path"]))
    assert rows[3]["asr_training_eligibility"] == "PENDING_AUDIO_VALIDATION"           # input rows untouched
